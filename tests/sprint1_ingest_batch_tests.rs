use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use mindfall::ingest::{sync_repo_structural_with_edges, STRUCTURAL_COMMIT_BATCH_SIZE};
use mindfall::runtime::HashEmbeddingProvider;
use mindfall::schema::{
    edge_col, mem_col, stats_col, MEMORIES_TABLE, MEMORY_EDGES_TABLE, MEMORY_STATS_TABLE,
    VALID_OPEN_END,
};
use mindfall::store::{MemoryInput, MemoryRecord, MemoryTrustRing, MindfallStore};
use mindfall::tokenizer::encode_boosted_sparse_terms;
use mongreldb_core::query::{Condition, Query};
use mongreldb_core::{
    EmbeddingError, EmbeddingNormalization, EmbeddingProvider, EmbeddingRequest, EmbeddingResponse,
    Value,
};
use tempfile::tempdir;

struct CountingBatchEmbedder {
    inner: HashEmbeddingProvider,
    calls: Arc<AtomicUsize>,
    texts: Arc<AtomicUsize>,
    file_calls: Arc<AtomicUsize>,
    max_file_batch: Arc<AtomicUsize>,
}

impl CountingBatchEmbedder {
    fn new(dim: u32) -> Self {
        Self {
            inner: HashEmbeddingProvider::new(dim),
            calls: Arc::new(AtomicUsize::new(0)),
            texts: Arc::new(AtomicUsize::new(0)),
            file_calls: Arc::new(AtomicUsize::new(0)),
            max_file_batch: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn text_count(&self) -> usize {
        self.texts.load(Ordering::SeqCst)
    }

    fn file_call_count(&self) -> usize {
        self.file_calls.load(Ordering::SeqCst)
    }

    fn max_file_batch_size(&self) -> usize {
        self.max_file_batch.load(Ordering::SeqCst)
    }

    fn reset(&self) {
        self.calls.store(0, Ordering::SeqCst);
        self.texts.store(0, Ordering::SeqCst);
        self.file_calls.store(0, Ordering::SeqCst);
        self.max_file_batch.store(0, Ordering::SeqCst);
    }
}

impl EmbeddingProvider for CountingBatchEmbedder {
    fn provider_id(&self) -> &str {
        "counting-batch-hash"
    }

    fn model_id(&self) -> &str {
        "counting-batch-hash"
    }

    fn model_version(&self) -> &str {
        "1"
    }

    fn dimension(&self) -> u32 {
        self.inner.dimension()
    }

    fn normalization(&self) -> EmbeddingNormalization {
        self.inner.normalization()
    }

    fn preprocessing_version(&self) -> &str {
        self.inner.preprocessing_version()
    }

    fn embed(
        &self,
        req: EmbeddingRequest<'_>,
    ) -> std::result::Result<EmbeddingResponse, EmbeddingError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.texts.fetch_add(req.texts.len(), Ordering::SeqCst);
        if req.trace_id == "mindfall-structural-file" {
            self.file_calls.fetch_add(1, Ordering::SeqCst);
            self.max_file_batch
                .fetch_max(req.texts.len(), Ordering::SeqCst);
        }
        self.inner.embed(req)
    }
}

fn active_memories(store: &MindfallStore, tenant_id: i64, repo_id: i64) -> Vec<MemoryRecord> {
    let rows = store
        .db()
        .query_for_current_principal(
            MEMORIES_TABLE,
            &Query {
                conditions: vec![
                    Condition::BitmapEq {
                        column_id: mem_col::TENANT_ID,
                        value: tenant_id.to_be_bytes().to_vec(),
                    },
                    Condition::BitmapEq {
                        column_id: mem_col::REPO_ID,
                        value: repo_id.to_be_bytes().to_vec(),
                    },
                    Condition::BitmapEq {
                        column_id: mem_col::STATE,
                        value: b"active".to_vec(),
                    },
                ],
                limit: None,
                offset: 0,
            },
            None,
        )
        .unwrap();
    rows.iter().filter_map(MemoryRecord::from_row).collect()
}

fn open_edges(store: &MindfallStore, tenant_id: i64, repo_id: i64) -> Vec<(i64, i64, i64, String)> {
    let rows = store
        .db()
        .query_for_current_principal(
            MEMORY_EDGES_TABLE,
            &Query {
                conditions: vec![
                    Condition::BitmapEq {
                        column_id: edge_col::TENANT_ID,
                        value: tenant_id.to_be_bytes().to_vec(),
                    },
                    Condition::BitmapEq {
                        column_id: edge_col::REPO_ID,
                        value: repo_id.to_be_bytes().to_vec(),
                    },
                    Condition::Range {
                        column_id: edge_col::VALID_TO_TS,
                        lo: VALID_OPEN_END,
                        hi: VALID_OPEN_END,
                    },
                ],
                limit: None,
                offset: 0,
            },
            None,
        )
        .unwrap();
    let mut out = Vec::new();
    for row in &rows {
        let Some(Value::Int64(eid)) = row.columns.get(&edge_col::EDGE_ID) else {
            continue;
        };
        let Some(Value::Int64(src)) = row.columns.get(&edge_col::SRC_MEMORY_ID) else {
            continue;
        };
        let Some(Value::Int64(dst)) = row.columns.get(&edge_col::DST_MEMORY_ID) else {
            continue;
        };
        let Some(Value::Bytes(kind)) = row.columns.get(&edge_col::EDGE_KIND) else {
            continue;
        };
        out.push((*eid, *src, *dst, String::from_utf8_lossy(kind).into_owned()));
    }
    out.sort_by_key(|(eid, _, _, _)| *eid);
    out
}

fn all_stats_memory_ids(store: &MindfallStore) -> BTreeSet<i64> {
    let rows = store
        .db()
        .query_for_current_principal(
            MEMORY_STATS_TABLE,
            &Query {
                conditions: vec![],
                limit: None,
                offset: 0,
            },
            None,
        )
        .unwrap();
    rows.iter()
        .filter_map(|r| match r.columns.get(&stats_col::MEMORY_ID) {
            Some(Value::Int64(id)) => Some(*id),
            _ => None,
        })
        .collect()
}

fn make_mem_input(
    id: i64,
    sym: &str,
    content: &str,
    dense_vec: Option<Vec<f32>>,
    trust_ring: MemoryTrustRing,
) -> MemoryInput {
    MemoryInput {
        id,
        tenant_id: 1,
        repo_id: 1,
        state: "active".into(),
        memory_kind: "code".into(),
        origin_lineage_id: id,
        symbol_path: sym.into(),
        content: content.into(),
        dense_vec,
        sparse_terms: encode_boosted_sparse_terms(content, 2.5),
        valid_from_ts: 1_000,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: 1_000,
        superseded_by: None,
        trust_ring,
    }
}

#[test]
fn structural_sync_lifecycle_duplicate_stems_and_self_edge_exclusion() {
    let db_dir = tempdir().unwrap();
    let repo_dir = tempdir().unwrap();
    fs::create_dir_all(repo_dir.path().join("src/a")).unwrap();
    fs::create_dir_all(repo_dir.path().join("src/b")).unwrap();

    // Two distinct files sharing the exact stem `utils`, where `src/a/utils.rs` also
    // imports `utils` (must link to `src/b/utils.rs` and NEVER self-edge to `src/a/utils.rs`).
    fs::write(
        repo_dir.path().join("src/a/utils.rs"),
        "use crate::utils;\n\npub fn alpha_util() -> i32 {\n    11\n}\n",
    )
    .unwrap();
    fs::write(
        repo_dir.path().join("src/b/utils.rs"),
        "pub fn beta_util() -> i32 {\n    22\n}\n",
    )
    .unwrap();
    fs::write(
        repo_dir.path().join("src/main.rs"),
        "use crate::utils;\n\npub fn entry() -> i32 {\n    alpha_util() + beta_util()\n}\n",
    )
    .unwrap();
    fs::write(
        repo_dir.path().join("src/obsolete.rs"),
        "pub fn legacy_fn() -> i32 {\n    99\n}\n",
    )
    .unwrap();

    let store = MindfallStore::create(db_dir.path(), 16).unwrap();
    let embedder = CountingBatchEmbedder::new(16);

    // 1. Initial sync: verify file nodes are embedded in one batched call, not 1-per-file.
    let r1 =
        sync_repo_structural_with_edges(&store, &embedder, repo_dir.path(), 1, 1, 1_000).unwrap();
    assert_eq!(r1.files_scanned, 4);
    assert_eq!(embedder.file_call_count(), 1);
    assert_eq!(embedder.max_file_batch_size(), 4);

    let active1 = active_memories(&store, 1, 1);
    let sym_to_id: BTreeMap<String, i64> = active1
        .iter()
        .map(|m| (m.symbol_path.clone(), m.id))
        .collect();
    let id_to_sym: BTreeMap<i64, String> = active1
        .iter()
        .map(|m| (m.id, m.symbol_path.clone()))
        .collect();

    // Every active memory must have a matching memory_stats row.
    let stats_ids = all_stats_memory_ids(&store);
    for rec in &active1 {
        assert!(
            stats_ids.contains(&rec.id),
            "missing memory_stats row for id={}",
            rec.id
        );
    }

    let main_id = sym_to_id["src/main.rs"];
    let a_utils_id = sym_to_id["src/a/utils.rs"];
    let b_utils_id = sym_to_id["src/b/utils.rs"];
    let entry_id = sym_to_id["src/main.rs::entry"];
    let alpha_id = sym_to_id["src/a/utils.rs::alpha_util"];
    let alpha_lineage = active1
        .iter()
        .find(|m| m.id == alpha_id)
        .unwrap()
        .origin_lineage_id;

    // Inspect imports edges: deterministic sorted duplicate-stem order + zero self-edges.
    let edges1 = open_edges(&store, 1, 1);
    let main_imports: Vec<(i64, String)> = edges1
        .iter()
        .filter(|(_, src, _, kind)| *src == main_id && kind == "imports")
        .map(|(_, _, dst, _)| (*dst, id_to_sym[dst].clone()))
        .collect();
    assert_eq!(
        main_imports,
        vec![
            (a_utils_id, "src/a/utils.rs".to_string()),
            (b_utils_id, "src/b/utils.rs".to_string()),
        ],
        "expected deterministic duplicate-stem imports ordering for src/main.rs"
    );

    let a_imports: Vec<(i64, String)> = edges1
        .iter()
        .filter(|(_, src, _, kind)| *src == a_utils_id && kind == "imports")
        .map(|(_, _, dst, _)| (*dst, id_to_sym[dst].clone()))
        .collect();
    assert_eq!(
        a_imports,
        vec![(b_utils_id, "src/b/utils.rs".to_string())],
        "src/a/utils.rs must link to src/b/utils.rs and exclude self-edge"
    );

    // Verify defines / parent_of topology exists for committed endpoints.
    assert!(edges1
        .iter()
        .any(|(_, s, d, k)| *s == main_id && *d == entry_id && k == "defines"));
    assert!(edges1
        .iter()
        .any(|(_, s, d, k)| *s == entry_id && *d == main_id && k == "parent_of"));

    // 2. Unchanged re-sync: strictly ZERO embeddings, ZERO writes, ZERO edge changes.
    embedder.reset();
    let r2 =
        sync_repo_structural_with_edges(&store, &embedder, repo_dir.path(), 1, 1, 2_000).unwrap();
    assert_eq!(r2.chunks_inserted, 0);
    assert_eq!(r2.chunks_superseded, 0);
    assert_eq!(r2.chunks_renamed, 0);
    assert_eq!(r2.chunks_deleted, 0);
    assert_eq!(r2.embeddings_computed, 0);
    assert_eq!(r2.edges_inserted, 0);
    assert_eq!(embedder.call_count(), 0);
    assert_eq!(embedder.text_count(), 0);
    assert_eq!(open_edges(&store, 1, 1), edges1);

    // 3. Modify alpha_util (supersede), add new function to src/b/utils.rs (insert),
    //    and delete src/obsolete.rs (retire file node + code chunk).
    fs::write(
        repo_dir.path().join("src/a/utils.rs"),
        "use crate::utils;\n\npub fn alpha_util() -> i32 {\n    111\n}\n",
    )
    .unwrap();
    fs::write(
        repo_dir.path().join("src/b/utils.rs"),
        "pub fn beta_util() -> i32 {\n    22\n}\npub fn gamma_util() -> i32 {\n    33\n}\n",
    )
    .unwrap();
    fs::remove_file(repo_dir.path().join("src/obsolete.rs")).unwrap();

    embedder.reset();
    let r3 =
        sync_repo_structural_with_edges(&store, &embedder, repo_dir.path(), 1, 1, 3_000).unwrap();
    assert_eq!(r3.chunks_superseded, 1);
    assert_eq!(r3.chunks_inserted, 1);
    assert_eq!(r3.chunks_deleted, 2); // obsolete file node + obsolete::legacy_fn
    assert_eq!(embedder.file_call_count(), 0);
    assert!(r3.mutated_memory_ids.contains(&alpha_id));

    let active3 = active_memories(&store, 1, 1);
    assert!(!active3
        .iter()
        .any(|m| m.symbol_path.starts_with("src/obsolete.rs")));
    let new_alpha = active3
        .iter()
        .find(|m| m.symbol_path == "src/a/utils.rs::alpha_util")
        .unwrap();
    assert_ne!(new_alpha.id, alpha_id);
    assert_eq!(
        new_alpha.origin_lineage_id, alpha_lineage,
        "superseded chunk must preserve origin_lineage_id"
    );
    assert!(active3
        .iter()
        .any(|m| m.symbol_path == "src/b/utils.rs::gamma_util"));

    // Confirm old alpha_util is superseded with exact superseded_by link and supersedes edge.
    let old_alpha = store.get_memory(alpha_id).unwrap().unwrap();
    assert_eq!(old_alpha.state, "superseded");
    assert_eq!(old_alpha.superseded_by, Some(new_alpha.id));

    let edges3 = open_edges(&store, 1, 1);
    assert!(edges3
        .iter()
        .any(|(_, s, d, k)| *s == new_alpha.id && *d == alpha_id && k == "supersedes"));
    // No open structural edge should reference any retired obsolete ID.
    let active3_ids: BTreeSet<i64> = active3.iter().map(|m| m.id).collect();
    for (_, src, dst, kind) in &edges3 {
        if kind != "supersedes" {
            assert!(active3_ids.contains(src), "stale edge src={src} ({kind})");
            assert!(active3_ids.contains(dst), "stale edge dst={dst} ({kind})");
        }
    }
}

#[test]
fn multi_batch_structural_ingest_preserves_ids_edges_and_batched_embedding() {
    let db_dir = tempdir().unwrap();
    let repo_dir = tempdir().unwrap();
    fs::create_dir_all(repo_dir.path().join("src")).unwrap();

    // Create 36 files x 8 declarations = 288 chunks (> STRUCTURAL_COMMIT_BATCH_SIZE = 256)
    // plus 36 file nodes (> EMBED_BATCH_SIZE = 16) to cross BOTH embed and commit boundaries.
    let num_files = 36usize;
    let fns_per_file = 8usize;
    let expected_chunks = num_files * fns_per_file;
    assert!(
        expected_chunks > STRUCTURAL_COMMIT_BATCH_SIZE,
        "test must span multiple structural commit batches"
    );

    for f in 0..num_files {
        let mut src = String::new();
        if f > 0 {
            src.push_str(&format!("use crate::mod_{:03};\n\n", f - 1));
        }
        for k in 0..fns_per_file {
            src.push_str(&format!(
                "pub fn f_{f:03}_{k:02}(x: i64) -> i64 {{\n    x + {}\n}}\n\n",
                f * 100 + k
            ));
        }
        fs::write(repo_dir.path().join(format!("src/mod_{f:03}.rs")), src).unwrap();
    }

    let store = MindfallStore::create(db_dir.path(), 16).unwrap();
    let embedder = CountingBatchEmbedder::new(16);

    let r1 =
        sync_repo_structural_with_edges(&store, &embedder, repo_dir.path(), 1, 1, 10_000).unwrap();
    assert_eq!(r1.files_scanned, num_files);
    // File 0 has 8 declarations; files 1..35 also have a header chunk for `use crate::...` (1 preamble + 8 decls).
    let expected_total_chunks = expected_chunks + (num_files - 1);
    assert_eq!(r1.chunks_inserted, expected_total_chunks);
    assert_eq!(r1.embeddings_computed, num_files + expected_total_chunks);
    // File nodes must be embedded in bounded batches (EMBED_BATCH_SIZE = 256 -> 1 batched call, NEVER 36!).
    assert_eq!(embedder.file_call_count(), 1);
    assert_eq!(embedder.max_file_batch_size(), num_files);

    let active = active_memories(&store, 1, 1);
    assert_eq!(active.len(), num_files + expected_total_chunks);
    let active_ids: BTreeSet<i64> = active.iter().map(|m| m.id).collect();
    assert_eq!(
        active_ids.len(),
        active.len(),
        "every committed record must have a distinct memory_id"
    );

    let stats_ids = all_stats_memory_ids(&store);
    assert_eq!(stats_ids, active_ids);

    // Every edge endpoint must exist in the committed active set.
    let edges = open_edges(&store, 1, 1);
    let defines_count = edges.iter().filter(|(_, _, _, k)| k == "defines").count();
    let parent_of_count = edges.iter().filter(|(_, _, _, k)| k == "parent_of").count();
    let imports_count = edges.iter().filter(|(_, _, _, k)| k == "imports").count();
    assert_eq!(defines_count, expected_total_chunks);
    assert_eq!(parent_of_count, expected_total_chunks);
    assert_eq!(imports_count, num_files - 1);
    for (_, src, dst, _) in &edges {
        assert!(active_ids.contains(src), "dangling edge src={src}");
        assert!(active_ids.contains(dst), "dangling edge dst={dst}");
    }

    // Re-sync unchanged multi-batch repo: strictly zero embeddings and zero writes.
    embedder.reset();
    let r2 =
        sync_repo_structural_with_edges(&store, &embedder, repo_dir.path(), 1, 1, 20_000).unwrap();
    assert_eq!(r2.chunks_inserted, 0);
    assert_eq!(r2.chunks_superseded, 0);
    assert_eq!(r2.chunks_deleted, 0);
    assert_eq!(r2.embeddings_computed, 0);
    assert_eq!(r2.edges_inserted, 0);
    assert_eq!(embedder.call_count(), 0);
    assert_eq!(open_edges(&store, 1, 1), edges);

    // Mixed update: modify 1 function in mod_000.rs AND add a brand-new file with 5 functions.
    let mut mod0 = fs::read_to_string(repo_dir.path().join("src/mod_000.rs")).unwrap();
    mod0 = mod0.replace("x + 0", "x + 9999");
    fs::write(repo_dir.path().join("src/mod_000.rs"), mod0).unwrap();
    let mut new_file = String::from("use crate::mod_035;\n\n");
    for k in 0..5 {
        new_file.push_str(&format!(
            "pub fn extra_{k}(v: i64) -> i64 {{\n    v * {}\n}}\n\n",
            k + 2
        ));
    }
    fs::write(repo_dir.path().join("src/mod_extra.rs"), new_file).unwrap();

    embedder.reset();
    let r3 =
        sync_repo_structural_with_edges(&store, &embedder, repo_dir.path(), 1, 1, 30_000).unwrap();
    assert_eq!(r3.chunks_superseded, 1);
    assert_eq!(r3.chunks_inserted, 6); // 1 import preamble + 5 functions
    assert_eq!(embedder.file_call_count(), 1);
    assert_eq!(r3.mutated_memory_ids.len(), 1);
}

#[test]
fn insert_memory_batch_put_batch_is_atomic_and_rolls_back_cleanly_on_error() {
    let db_dir = tempdir().unwrap();
    let store = MindfallStore::create(db_dir.path(), 16).unwrap();
    let emb = HashEmbeddingProvider::new(16);

    // 1. Valid multi-row batch: verify exact IDs, MemoryRecord fields, and matching memory_stats rows.
    let mut valid_batch = Vec::new();
    let mut expected_ids = Vec::new();
    for i in 0..40 {
        let id = store.next_memory_id();
        expected_ids.push(id);
        let content = format!("pub fn batch_item_{i}() -> i64 {{ {i} }}");
        valid_batch.push(make_mem_input(
            id,
            &format!("src/b_{i}.rs::batch_item_{i}"),
            &content,
            Some(emb.embed_one(&content)),
            MemoryTrustRing::AssistantDerived,
        ));
    }
    store.insert_memory_batch(&valid_batch).unwrap();

    let active_after_valid = active_memories(&store, 1, 1);
    assert_eq!(active_after_valid.len(), 40);
    let stats_after_valid = all_stats_memory_ids(&store);
    assert_eq!(stats_after_valid.len(), 40);
    for (idx, id) in expected_ids.iter().enumerate() {
        let rec = store.get_memory(*id).unwrap().unwrap();
        assert_eq!(rec.id, *id);
        assert_eq!(rec.symbol_path, format!("src/b_{idx}.rs::batch_item_{idx}"));
        assert_eq!(rec.state, "active");
        assert_eq!(rec.origin_lineage_id, *id);
        assert!(stats_after_valid.contains(id));
    }

    // 2. Commit-time failure (embedding dimension mismatch on final row in batch):
    //    must roll back ALL rows in BOTH `memories` and `memory_stats` atomically!
    let bad_id_1 = store.next_memory_id();
    let bad_id_2 = store.next_memory_id();
    let bad_id_3 = store.next_memory_id();
    let bad_dim_batch = vec![
        make_mem_input(
            bad_id_1,
            "src/fail.rs::ok_1",
            "ok 1",
            Some(emb.embed_one("ok 1")),
            MemoryTrustRing::AssistantDerived,
        ),
        make_mem_input(
            bad_id_2,
            "src/fail.rs::ok_2",
            "ok 2",
            Some(emb.embed_one("ok 2")),
            MemoryTrustRing::AssistantDerived,
        ),
        make_mem_input(
            bad_id_3,
            "src/fail.rs::wrong_dim",
            "wrong dim",
            Some(vec![1.0, 0.0, 0.0]), // 3 != 16 -> commit-time MongrelDB rejection
            MemoryTrustRing::AssistantDerived,
        ),
    ];
    let err = store
        .insert_memory_batch(&bad_dim_batch)
        .expect_err("batch with wrong embedding dimension must fail");
    assert!(
        err.to_string().contains("dimension") || err.to_string().contains("expected"),
        "unexpected error: {err}"
    );
    assert_eq!(active_memories(&store, 1, 1).len(), 40);
    assert_eq!(all_stats_memory_ids(&store), stats_after_valid);
    for id in [bad_id_1, bad_id_2, bad_id_3] {
        assert!(
            store.get_memory(id).unwrap().is_none(),
            "rolled-back memory id={id} must not exist"
        );
    }

    // 3. Pre-commit validation error (non-positive ID on second row): zero partial writes.
    let pre_id = store.next_memory_id();
    let invalid_id_batch = vec![
        make_mem_input(
            pre_id,
            "src/fail2.rs::ok",
            "ok",
            Some(emb.embed_one("ok")),
            MemoryTrustRing::AssistantDerived,
        ),
        make_mem_input(
            0,
            "src/fail2.rs::zero_id",
            "zero id",
            Some(emb.embed_one("zero id")),
            MemoryTrustRing::AssistantDerived,
        ),
    ];
    assert!(store.insert_memory_batch(&invalid_id_batch).is_err());
    assert_eq!(active_memories(&store, 1, 1).len(), 40);
    assert_eq!(all_stats_memory_ids(&store), stats_after_valid);
    assert!(store.get_memory(pre_id).unwrap().is_none());
}
