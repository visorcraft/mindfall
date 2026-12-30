use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use mindfall::evidence_ir::{EvidenceIr, EvidenceSpan};
use mindfall::ingest::{
    chunk_source_declaration_aware, extract_file_imports, sync_repo_structural_with_edges,
};
use mindfall::retrieval::{expand_one_hop, GraphAuthFilter};
use mindfall::runtime::HashEmbeddingProvider;
use mindfall::schema::VALID_OPEN_END;
use mindfall::store::{ConflictKind, MemoryInput, MindfallStore};
use mindfall::tokenizer::encode_boosted_sparse_terms;
use mongreldb_core::{
    EmbeddingError, EmbeddingNormalization, EmbeddingProvider, EmbeddingRequest, EmbeddingResponse,
};
use tempfile::tempdir;

struct CountingEmbedder {
    inner: HashEmbeddingProvider,
    calls: Arc<AtomicUsize>,
    texts: Arc<AtomicUsize>,
}

impl CountingEmbedder {
    fn new(dim: u32) -> Self {
        Self {
            inner: HashEmbeddingProvider::new(dim),
            calls: Arc::new(AtomicUsize::new(0)),
            texts: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn text_count(&self) -> usize {
        self.texts.load(Ordering::SeqCst)
    }

    fn reset(&self) {
        self.calls.store(0, Ordering::SeqCst);
        self.texts.store(0, Ordering::SeqCst);
    }
}

impl EmbeddingProvider for CountingEmbedder {
    fn provider_id(&self) -> &str {
        "counting-hash"
    }

    fn model_id(&self) -> &str {
        "counting-hash-embedder"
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
        self.inner.embed(req)
    }
}

fn make_input(id: i64, sym: &str, content: &str, emb: &HashEmbeddingProvider) -> MemoryInput {
    MemoryInput {
        id,
        tenant_id: 1,
        repo_id: 1,
        state: "active".into(),
        memory_kind: "code".into(),
        origin_lineage_id: id,
        symbol_path: sym.into(),
        content: content.into(),
        dense_vec: Some(emb.embed_one(content)),
        sparse_terms: encode_boosted_sparse_terms(content, 2.5),
        valid_from_ts: 100,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: 100,
        superseded_by: None,
        trust_ring: Default::default(),
    }
}

#[test]
fn p21_declaration_aware_chunking_rust_python_ts() {
    let rs_src = r#"use crate::helper;
use std::collections::BTreeMap;

pub struct Widget {
    pub count: usize,
}

pub async fn build_widget(n: usize) -> Widget {
    Widget { count: n }
}
"#;
    let rs_chunks = chunk_source_declaration_aware("src/widget.rs", rs_src, 60);
    assert!(rs_chunks
        .iter()
        .any(|c| c.symbol_path == "src/widget.rs::Widget"));
    assert!(rs_chunks
        .iter()
        .any(|c| c.symbol_path == "src/widget.rs::build_widget"));
    let rs_imports = extract_file_imports("src/widget.rs", rs_src);
    assert!(rs_imports.contains(&"crate::helper".to_string()));
    assert!(rs_imports.contains(&"std::collections::BTreeMap".to_string()));

    let mut py_lines = vec![
        "from utils import parse_value".to_string(),
        "def small_fn():".to_string(),
        "    return 1".to_string(),
        "class BigProcessor:".to_string(),
    ];
    for i in 0..20 {
        py_lines.push(format!("    val_{i} = {i}"));
    }
    let py_src = py_lines.join("\n");
    let py_chunks = chunk_source_declaration_aware("pkg/proc.py", &py_src, 8);
    assert!(py_chunks
        .iter()
        .any(|c| c.symbol_path == "pkg/proc.py::small_fn"));
    let big_parts: Vec<_> = py_chunks
        .iter()
        .filter(|c| c.symbol_path.starts_with("pkg/proc.py::BigProcessor#part"))
        .collect();
    assert!(big_parts.len() >= 3);
    assert_eq!(extract_file_imports("pkg/proc.py", &py_src), vec!["utils"]);

    let ts_src = r#"import { format } from "./fmt";

export interface Report {
  title: string;
}

export async function renderReport(r: Report): Promise<string> {
  return format(r.title);
}
"#;
    let ts_chunks = chunk_source_declaration_aware("web/report.ts", ts_src, 60);
    assert!(ts_chunks
        .iter()
        .any(|c| c.symbol_path == "web/report.ts::Report"));
    assert!(ts_chunks
        .iter()
        .any(|c| c.symbol_path == "web/report.ts::renderReport"));
    assert_eq!(extract_file_imports("web/report.ts", ts_src), vec!["./fmt"]);
}

#[test]
fn p21_p22_structural_sync_zero_reembed_rename_lineage_and_edges() {
    let db_dir = tempdir().unwrap();
    let repo_dir = tempdir().unwrap();
    fs::create_dir_all(repo_dir.path().join("src")).unwrap();
    fs::write(
        repo_dir.path().join("src/helper.rs"),
        "pub fn compute_magic(x: i32) -> i32 {\n    x * 42 + 7\n}\n",
    )
    .unwrap();
    fs::write(
        repo_dir.path().join("src/main.rs"),
        "use crate::helper;\n\npub fn run_entry() -> i32 {\n    helper::compute_magic(2)\n}\n",
    )
    .unwrap();

    let store = MindfallStore::create(db_dir.path(), 16).unwrap();
    let embedder = CountingEmbedder::new(16);

    // First sync populates file nodes, declaration chunks, and structural edges.
    let r1 =
        sync_repo_structural_with_edges(&store, &embedder, repo_dir.path(), 1, 1, 1_000).unwrap();
    assert_eq!(r1.files_scanned, 2);
    assert!(!r1.incomplete_scan);
    assert!(r1.chunks_inserted >= 2);
    assert!(r1.embeddings_computed >= 4);
    assert!(r1.edges_inserted >= 5); // defines + parent_of + imports

    // Verify `imports` edge traversal via authorized expand_one_hop.
    let main_file = store
        .find_by_symbol_path(1, 1, "src/main.rs", None)
        .unwrap();
    assert_eq!(main_file.len(), 1);
    let helper_file = store
        .find_by_symbol_path(1, 1, "src/helper.rs", None)
        .unwrap();
    assert_eq!(helper_file.len(), 1);

    let import_hits = expand_one_hop(
        &store,
        &[(main_file[0].id, 1.0)],
        &GraphAuthFilter {
            tenant_id: 1,
            repo_id: Some(1),
            as_of_ts: None,
            cutoff_ts: 2_000,
            allowed_kinds: Some(vec!["imports".to_string()]),
            read_snapshot: None,
        },
        10,
    )
    .unwrap();
    assert_eq!(import_hits.len(), 1);
    assert_eq!(import_hits[0].memory_id, helper_file[0].id);

    // Cross-tenant graph traversal must return empty (fail closed).
    let wrong_tenant_hits = expand_one_hop(
        &store,
        &[(main_file[0].id, 1.0)],
        &GraphAuthFilter {
            tenant_id: 99,
            repo_id: Some(1),
            as_of_ts: None,
            cutoff_ts: 2_000,
            allowed_kinds: Some(vec!["imports".to_string()]),
            read_snapshot: None,
        },
        10,
    )
    .unwrap();
    assert!(wrong_tenant_hits.is_empty());

    // Snapshot open-edge counts before clean re-sync (Codex R5 P1: must NOT close valid edges!).
    let count_open_edges = |kind_filter: Option<&str>| -> usize {
        use mindfall::schema::{edge_col, MEMORY_EDGES_TABLE, VALID_OPEN_END};
        use mongreldb_core::query::{Condition, Query};
        use mongreldb_core::Value;
        let rows = store
            .db()
            .query_for_current_principal(
                MEMORY_EDGES_TABLE,
                &Query {
                    conditions: vec![Condition::Range {
                        column_id: edge_col::VALID_TO_TS,
                        lo: VALID_OPEN_END,
                        hi: VALID_OPEN_END,
                    }],
                    limit: None,
                    offset: 0,
                },
                None,
            )
            .unwrap();
        rows.into_iter()
            .filter(|r| match kind_filter {
                None => true,
                Some(k) => matches!(
                    r.columns.get(&edge_col::EDGE_KIND),
                    Some(Value::Bytes(b)) if b.as_slice() == k.as_bytes()
                ),
            })
            .count()
    };
    let open_before = count_open_edges(None);
    assert!(
        open_before > 0,
        "expected structural edges after first sync"
    );

    // Second sync with zero changes must perform ZERO embeddings, insert 0 edges,
    // and PRESERVE 100% of existing open structural edges.
    embedder.reset();
    let r2 =
        sync_repo_structural_with_edges(&store, &embedder, repo_dir.path(), 1, 1, 1_000).unwrap();
    assert_eq!(r2.chunks_inserted, 0);
    assert_eq!(r2.chunks_superseded, 0);
    assert_eq!(r2.chunks_renamed, 0);
    assert_eq!(r2.chunks_deleted, 0);
    assert_eq!(r2.embeddings_computed, 0);
    assert_eq!(r2.edges_inserted, 0);
    assert_eq!(embedder.text_count(), 0);
    assert_eq!(
        count_open_edges(None),
        open_before,
        "clean no-op structural sync must preserve all open edges"
    );

    // Rename function in src/helper.rs with identical body -> lineage continuity preserved.
    let old_fn = store
        .find_by_symbol_path(1, 1, "src/helper.rs::compute_magic", None)
        .unwrap();
    assert_eq!(old_fn.len(), 1);
    let original_lineage = old_fn[0].origin_lineage_id;

    fs::write(
        repo_dir.path().join("src/helper.rs"),
        "pub fn compute_magic(x: i32) -> i32 {\n    x * 42 + 7\n}\n",
    )
    .unwrap();
    let renamed_path = repo_dir.path().join("src/helper_v2.rs");
    fs::rename(repo_dir.path().join("src/helper.rs"), &renamed_path).unwrap();

    embedder.reset();
    let r3 =
        sync_repo_structural_with_edges(&store, &embedder, repo_dir.path(), 1, 1, 2_000).unwrap();
    assert_eq!(r3.chunks_renamed, 1);
    assert_eq!(r3.chunks_deleted, 1); // retired obsolete src/helper.rs file node
    assert_eq!(count_open_edges(Some("supersedes")), 1);

    // A subsequent clean no-op sync must preserve the historical `supersedes` edge too.
    let open_after_r3 = count_open_edges(None);
    let r4 =
        sync_repo_structural_with_edges(&store, &embedder, repo_dir.path(), 1, 1, 2_100).unwrap();
    assert_eq!(r4.edges_inserted, 0);
    assert_eq!(count_open_edges(Some("supersedes")), 1);
    assert_eq!(count_open_edges(None), open_after_r3);
    let new_fn = store
        .find_by_symbol_path(1, 1, "src/helper_v2.rs::compute_magic", None)
        .unwrap();
    assert_eq!(new_fn.len(), 1);
    assert_eq!(new_fn[0].origin_lineage_id, original_lineage);

    // Normal point-in-time graph expansion must NOT leak superseded `old_fn` at t=2500.
    let sup_hits = expand_one_hop(
        &store,
        &[(new_fn[0].id, 1.0)],
        &GraphAuthFilter {
            tenant_id: 1,
            repo_id: Some(1),
            as_of_ts: Some(2_500),
            cutoff_ts: 3_000,
            allowed_kinds: Some(vec!["supersedes".to_string()]),
            read_snapshot: None,
        },
        10,
    )
    .unwrap();
    assert!(sup_hits.is_empty());

    // Confirm the `supersedes` edge (new_fn -> old_fn) is durably stored in `memory_edges`.
    let edge_rows = store
        .db()
        .query_for_current_principal(
            mindfall::schema::MEMORY_EDGES_TABLE,
            &mongreldb_core::Query {
                conditions: vec![
                    mongreldb_core::Condition::BitmapEq {
                        column_id: mindfall::schema::edge_col::TENANT_ID,
                        value: 1i64.to_be_bytes().to_vec(),
                    },
                    mongreldb_core::Condition::BitmapEq {
                        column_id: mindfall::schema::edge_col::EDGE_KIND,
                        value: b"supersedes".to_vec(),
                    },
                ],
                limit: None,
                offset: 0,
            },
            None,
        )
        .unwrap();
    let has_rename_edge = edge_rows.iter().any(|row| {
        let src = match row.columns.get(&mindfall::schema::edge_col::SRC_MEMORY_ID) {
            Some(mongreldb_core::Value::Int64(v)) => Some(*v),
            _ => None,
        };
        let dst = match row.columns.get(&mindfall::schema::edge_col::DST_MEMORY_ID) {
            Some(mongreldb_core::Value::Int64(v)) => Some(*v),
            _ => None,
        };
        src == Some(new_fn[0].id) && dst == Some(old_fn[0].id)
    });
    assert!(has_rename_edge, "expected supersedes edge new_fn -> old_fn");

    // Repeating sync at identical timestamp with updated file must not collide on edge IDs.
    fs::write(
        repo_dir.path().join("src/main.rs"),
        "use crate::helper_v2;\n\npub fn run_entry() -> i32 {\n    helper_v2::compute_magic(3)\n}\n",
    )
    .unwrap();
    let r4 =
        sync_repo_structural_with_edges(&store, &embedder, repo_dir.path(), 1, 1, 2_000).unwrap();
    assert!(r4.chunks_superseded >= 1);
    assert!(r4.edges_inserted >= 2);
}

#[test]
fn p26_evidence_ir_trie_stepping_checkpoint_and_attribution() {
    let mut ir = EvidenceIr::new("turn-42", 7);
    ir.push_span(EvidenceSpan {
        memory_id: 101,
        revision_ts: 1000,
        repo_id: 1,
        symbol_path: "src/a.rs::PORT".into(),
        byte_range: (0, 4),
        text: "8080".into(),
        token_ids: vec![10, 20, 30],
    });
    ir.push_span(EvidenceSpan {
        memory_id: 102,
        revision_ts: 1005,
        repo_id: 1,
        symbol_path: "src/b.rs::PORT".into(),
        byte_range: (0, 4),
        text: "8080".into(),
        token_ids: vec![10, 20, 30],
    });
    ir.push_span(EvidenceSpan {
        memory_id: 205,
        revision_ts: 1010,
        repo_id: 1,
        symbol_path: "src/c.rs::HOST".into(),
        byte_range: (0, 5),
        text: "local".into(),
        token_ids: vec![10, 99],
    });

    let trie = ir.build_trie();
    let root = trie.root();
    assert_eq!(trie.allowed_next_tokens(root), vec![10]);
    assert!(trie.step(root, 42).is_none());

    let c1 = trie.step(root, 10).unwrap();
    assert_eq!(trie.allowed_next_tokens(c1), vec![20, 99]);
    assert!(!trie.is_terminal(c1));
    assert_eq!(trie.matching_memory_ids(c1), &[101, 102, 205]);

    // Transactional checkpoint & restore across branch exploration.
    let cp = trie.checkpoint(c1);
    let c2 = trie.step(c1, 20).unwrap();
    assert!(trie.step(c2, 99).is_none());
    let restored = trie.restore(cp);
    let c_host = trie.step(restored, 99).unwrap();
    assert!(trie.is_terminal(c_host));
    assert_eq!(trie.terminal_memory_ids(c_host), &[205]);

    // Full-span validation attributes both shared memories and rejects partial/empty/unauthorized.
    assert_eq!(trie.validate_span(&[10, 20, 30]), Some(vec![101, 102]));
    assert_eq!(trie.validate_span(&[10, 99]), Some(vec![205]));
    assert_eq!(trie.validate_span(&[10, 20]), None);
    assert_eq!(trie.validate_span(&[10, 20, 30, 40]), None);
    assert_eq!(trie.validate_span(&[]), None);
}

#[test]
fn p28_detect_active_conflicts_and_guarded_supersede_fail_closed() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 16).unwrap();
    let emb = HashEmbeddingProvider::new(16);

    let id1 = store.next_memory_id();
    store
        .insert_memory(&make_input(id1, "cfg::port", "port=8080", &emb))
        .unwrap();

    // Missing expected base triggers StaleBaseRevision (plus ContentContradiction for active id1).
    let missing = store
        .detect_active_conflicts(1, 1, "cfg::port", "port=9090", Some(9999))
        .unwrap();
    assert!(missing
        .iter()
        .any(|c| c.kind == ConflictKind::StaleBaseRevision));
    assert!(missing
        .iter()
        .any(|c| c.kind == ConflictKind::ContentContradiction && c.existing_id == id1));

    // Wrong tenant/repo triggers StaleBaseRevision.
    let wrong_scope = store
        .detect_active_conflicts(2, 1, "cfg::port", "port=9090", Some(id1))
        .unwrap();
    assert!(wrong_scope
        .iter()
        .any(|c| c.kind == ConflictKind::StaleBaseRevision));

    // Guarded supersede succeeds when base matches active head with no competitors.
    let id2 = store.next_memory_id();
    let mut v2 = make_input(id2, "cfg::port", "port=9090", &emb);
    v2.origin_lineage_id = id1;
    store.commit_guarded_supersede(id1, &v2, 200).unwrap();

    // Reusing stale base id1 fails closed.
    let id3 = store.next_memory_id();
    let mut v3 = make_input(id3, "cfg::port", "port=7070", &emb);
    v3.origin_lineage_id = id1;
    let stale_err = store.commit_guarded_supersede(id1, &v3, 300).unwrap_err();
    assert!(stale_err.to_string().contains("StaleBaseRevision"));

    // Competing active duplicate/contradiction fails closed under guarded supersede.
    let dup_id = store.next_memory_id();
    store
        .insert_memory(&make_input(dup_id, "cfg::port", "port=9090", &emb))
        .unwrap();
    let c_dup = store
        .detect_active_conflicts(1, 1, "cfg::port", "port=9090", Some(id2))
        .unwrap();
    assert_eq!(c_dup.len(), 1);
    assert_eq!(c_dup[0].kind, ConflictKind::DuplicateActiveSymbol);

    let c_contra = store
        .detect_active_conflicts(1, 1, "cfg::port", "port=5555", Some(id2))
        .unwrap();
    assert_eq!(c_contra.len(), 1);
    assert_eq!(c_contra[0].kind, ConflictKind::ContentContradiction);

    let id4 = store.next_memory_id();
    let mut v4 = make_input(id4, "cfg::port", "port=5555", &emb);
    v4.origin_lineage_id = id1;
    assert!(store.commit_guarded_supersede(id2, &v4, 400).is_err());
}

#[test]
fn multilang_and_indented_method_declaration_chunking() {
    let py_src = "\
class StringMerger:
    def _merge_string_group(self, line, indices):
        return line

    def _split_tokens(self, line):
        return line.split()
";
    let py_chunks = chunk_source_declaration_aware("src/black/trans.py", py_src, 60);
    assert!(
        py_chunks
            .iter()
            .any(|c| c.symbol_path == "src/black/trans.py::_merge_string_group"),
        "expected indented Python method boundary, got {:?}",
        py_chunks.iter().map(|c| &c.symbol_path).collect::<Vec<_>>()
    );
    assert!(py_chunks
        .iter()
        .any(|c| c.symbol_path == "src/black/trans.py::_split_tokens"));

    let go_src = "\
package store

type Cache struct {
    size int
}

func (c *Cache) ResolveKey(k string) int {
    return len(k)
}
";
    let go_chunks = chunk_source_declaration_aware("pkg/cache.go", go_src, 60);
    assert!(go_chunks
        .iter()
        .any(|c| c.symbol_path == "pkg/cache.go::Cache"));
    assert!(go_chunks
        .iter()
        .any(|c| c.symbol_path == "pkg/cache.go::ResolveKey"));

    let java_src = "\
public class GsonBuilder {
    public void addTypeAdaptersForDate(String pattern) {
        System.out.println(pattern);
    }
}
";
    let java_chunks = chunk_source_declaration_aware("GsonBuilder.java", java_src, 60);
    assert!(java_chunks
        .iter()
        .any(|c| c.symbol_path == "GsonBuilder.java::GsonBuilder"));
    assert!(java_chunks
        .iter()
        .any(|c| c.symbol_path == "GsonBuilder.java::addTypeAdaptersForDate"));

    let cpp_src = "\
class ConfiguratorWatchdog {
    void doOnChange() {
        reload();
    }
};
void ConfiguratorWatchdog::checkAndConfigure() {
    doOnChange();
}
";
    let cpp_chunks = chunk_source_declaration_aware("optionconverter.cpp", cpp_src, 60);
    assert!(cpp_chunks
        .iter()
        .any(|c| c.symbol_path == "optionconverter.cpp::ConfiguratorWatchdog"));
    assert!(cpp_chunks
        .iter()
        .any(|c| c.symbol_path == "optionconverter.cpp::checkAndConfigure"));
}

#[test]
fn graph_expand_skips_file_stubs_and_batch_replay_honors_pack_order() {
    use mindfall::batch_replay::{
        execute_batch_replay_request_with_options, BatchReplayOptions, BatchReplayRequest,
    };
    use mindfall::protocol::{EvidenceFormat, HitPackOrder, ProtocolContext, ProtocolExecutor};
    use std::collections::BTreeMap;

    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 16).unwrap();
    let emb = Arc::new(HashEmbeddingProvider::new(16));

    let file_id = store.next_memory_id();
    let mut file_in = make_input(file_id, "src/core.py", "file: src/core.py", emb.as_ref());
    file_in.memory_kind = "file".to_string();
    store.insert_memory(&file_in).unwrap();

    let hit_id = store.next_memory_id();
    store
        .insert_memory(&make_input(
            hit_id,
            "src/core.py::alpha_target#part1",
            "file: src/core.py (lines 10-20)\ndef alpha_target():\n    return beta_helper()",
            emb.as_ref(),
        ))
        .unwrap();

    let part0_id = store.next_memory_id();
    store
        .insert_memory(&make_input(
            part0_id,
            "src/core.py::alpha_target#part0",
            "file: src/core.py (lines 1-9)\n# header for alpha_target",
            emb.as_ref(),
        ))
        .unwrap();

    let callee_id = store.next_memory_id();
    store
        .insert_memory(&make_input(
            callee_id,
            "src/util.py::beta_helper",
            "file: src/util.py (lines 1-5)\ndef beta_helper():\n    return 42",
            emb.as_ref(),
        ))
        .unwrap();

    // Link hit_id -> file_id (defined_in) and hit_id -> callee_id (calls)
    let mut desired = BTreeMap::new();
    desired.insert((hit_id, file_id, "defined_in".to_string()), 1.0);
    desired.insert((hit_id, callee_id, "calls".to_string()), 1.0);
    store
        .reconcile_edges_atomic(1, 1, &["defined_in", "calls"], &desired, 100)
        .unwrap();

    let ctx = ProtocolContext {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 200,
        expand_parent_window: true,
        expand_graph_neighbors: true,
        use_bm25: true,
        ..Default::default()
    };
    let exec = ProtocolExecutor::new(&store, Some(emb.clone()), ctx);
    let xml = exec
        .execute_span(
            r#"<mem_query mode="hybrid" limit="1">def alpha_target return beta_helper</mem_query>"#,
        )
        .unwrap()
        .to_xml();
    // #part0 sibling expanded via parent-window; callee attached; 1-line `file:` stub skipped!
    assert!(
        xml.contains(&format!("[mem:{part0_id}")),
        "missing #part0 neighbor in:\n{xml}"
    );
    assert!(
        xml.contains(&format!("[mem:{callee_id}")),
        "missing callee neighbor in:\n{xml}"
    );
    assert!(
        !xml.contains(&format!("[mem:{file_id}")),
        "file stub should be skipped:\n{xml}"
    );

    // Batch replay honors pack_order = UShape (rank 0 placed last in XML).
    let req = BatchReplayRequest {
        request_id: "u1".to_string(),
        span_xml: r#"<mem_query mode="hybrid" limit="3">alpha_target</mem_query>"#.to_string(),
        tenant_id: Some(1),
        repo_id: Some(1),
        now_ns: Some(200),
        simulate_only: Some(true),
        allow_mutations: Some(false),
        allow_retire: Some(false),
        pin_snapshot: Some(true),
    };
    let resp = execute_batch_replay_request_with_options(
        &store,
        Some(emb),
        None,
        1,
        1,
        200,
        EvidenceFormat::Full,
        false,
        BatchReplayOptions {
            use_bm25: true,
            expand_graph_neighbors: false,
            pack_order: HitPackOrder::UShape,
            ..Default::default()
        },
        &req,
    );
    assert!(resp.ok);
    assert!(resp.cited_ids.len() >= 2);
    let top_id = resp.cited_ids[0];
    let second_id = resp.cited_ids[1];
    let xml_u = resp.xml.unwrap();
    let pos_top = xml_u.find(&format!("[mem:{top_id}")).unwrap();
    let pos_second = xml_u.find(&format!("[mem:{second_id}")).unwrap();
    assert!(
        pos_top > pos_second,
        "UShape must place rank-0 (mem:{top_id}) AFTER rank-1 (mem:{second_id}) in XML:\n{xml_u}"
    );
}
