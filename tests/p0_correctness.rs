use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

use mindfall::schema::{mem_col, MEMORIES_TABLE, VALID_OPEN_END};
use mindfall::store::{build_search_request, MemoryInput, MindfallSearch, MindfallStore};
use mindfall::tokenizer::{term_id, CutoffBm25Index};
use mongreldb_core::query::{Condition, Query, SearchHit, VectorMetric};
use mongreldb_core::{
    Database, EmbeddingError, EmbeddingFailurePolicy, EmbeddingNormalization, EmbeddingProvider,
    EmbeddingRequest, EmbeddingResponse, GeneratedEmbeddingSpec, Permission, PolicyCommand,
    RowPolicy, SecurityCatalog, SecurityExpr, Value,
};
use tempfile::tempdir;

fn hit_ids(hits: &[SearchHit]) -> Vec<i64> {
    let mut ids: Vec<i64> = hits
        .iter()
        .filter_map(|h| {
            h.cells.iter().find_map(|(cid, val)| {
                if *cid == mem_col::ID {
                    match val {
                        Value::Int64(id) => Some(*id),
                        _ => None,
                    }
                } else {
                    None
                }
            })
        })
        .collect();
    ids.sort_unstable();
    ids
}

#[allow(clippy::too_many_arguments)]
fn make_mem(
    id: i64,
    tenant_id: i64,
    repo_id: i64,
    state: &str,
    symbol_path: &str,
    content: &str,
    dense_vec: Option<Vec<f32>>,
    valid_from_ts: i64,
    valid_to_ts: i64,
) -> MemoryInput {
    let mut idx = CutoffBm25Index::new();
    idx.add_document(valid_from_ts, content);
    let sparse_terms = idx.encode_doc_at(content, valid_from_ts);
    MemoryInput {
        id,
        tenant_id,
        repo_id,
        state: state.into(),
        memory_kind: "symbol".into(),
        origin_lineage_id: id,
        symbol_path: symbol_path.into(),
        content: content.into(),
        dense_vec,
        sparse_terms,
        valid_from_ts,
        valid_to_ts,
        ingested_at: valid_from_ts,
        superseded_by: None,
        trust_ring: Default::default(),
    }
}

/// P0 #1: Filtered search excludes superseded, expired, and other-tenant/repo rows.
#[test]
fn p0_01_filtered_search_excludes_superseded_expired_and_other_tenants() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 4).unwrap();
    let v = vec![1.0, 0.0, 0.0, 0.0];

    store
        .insert_memory(&make_mem(
            1,
            10,
            100,
            "active",
            "src/engine.rs::search",
            "hybrid search active row",
            Some(v.clone()),
            1_000,
            VALID_OPEN_END,
        ))
        .unwrap();
    store
        .insert_memory(&make_mem(
            2,
            10,
            100,
            "superseded",
            "src/engine.rs::search",
            "hybrid search superseded row",
            Some(v.clone()),
            1_000,
            2_000,
        ))
        .unwrap();
    store
        .insert_memory(&make_mem(
            3,
            10,
            100,
            "expired",
            "src/engine.rs::search",
            "hybrid search expired row",
            Some(v.clone()),
            1_000,
            2_000,
        ))
        .unwrap();
    store
        .insert_memory(&make_mem(
            4,
            20,
            100,
            "active",
            "src/engine.rs::search",
            "hybrid search other tenant row",
            Some(v.clone()),
            1_000,
            VALID_OPEN_END,
        ))
        .unwrap();
    store
        .insert_memory(&make_mem(
            5,
            10,
            200,
            "active",
            "src/engine.rs::search",
            "hybrid search other repo row",
            Some(v.clone()),
            1_000,
            VALID_OPEN_END,
        ))
        .unwrap();

    let hits = store
        .search(&MindfallSearch {
            tenant_id: 10,
            repo_id: Some(100),
            dense_query: Some(v),
            ..Default::default()
        })
        .unwrap();

    assert_eq!(hit_ids(&hits), vec![1]);
}

/// P0 #2: Exact filter conditions (`BitmapEq`, `BytesPrefix`, `FmContains`) agree
/// between `SearchRequest` and direct `Table::query`.
#[test]
fn p0_02_exact_condition_filters_and_bytes_prefix_consistency() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 4).unwrap();
    let v = vec![1.0, 0.0, 0.0, 0.0];

    store
        .insert_memory(&make_mem(
            1,
            1,
            1,
            "active",
            "crates/core/engine.rs::apply_staged_txn_writes",
            "Database::apply_staged_txn_writes commits MVCC intents",
            Some(v.clone()),
            1_000,
            VALID_OPEN_END,
        ))
        .unwrap();
    store
        .insert_memory(&make_mem(
            2,
            1,
            1,
            "active",
            "crates/query/sql.rs::plan",
            "DataFusion SQL planner",
            Some(v.clone()),
            1_000,
            VALID_OPEN_END,
        ))
        .unwrap();

    let search = MindfallSearch {
        tenant_id: 1,
        repo_id: Some(1),
        symbol_prefix: Some("crates/core/".into()),
        content_contains: Some("apply_staged_txn_writes".into()),
        dense_query: Some(v),
        ..Default::default()
    };
    let search_hits = store.search(&search).unwrap();
    assert_eq!(hit_ids(&search_hits), vec![1]);

    // Cross-check the exact same `must` conditions via Table::query.
    let raw_req = build_search_request(&search).unwrap();
    let tbl_handle = store.db().table(MEMORIES_TABLE).unwrap();
    let mut tbl = tbl_handle.lock();
    let rows = tbl
        .query(&Query {
            conditions: raw_req.must,
            limit: Some(100),
            offset: 0,
        })
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0]
            .columns
            .iter()
            .find(|(c, _)| **c == mem_col::ID)
            .map(|(_, v)| v),
        Some(&Value::Int64(1))
    );
}

/// P0 #3: LearnedRange results match exhaustive scan before AND after flush/reopen.
#[test]
fn p0_03_learned_range_matches_exhaustive_scan_before_and_after_flush_reopen() {
    let dir = tempdir().unwrap();
    let v = vec![1.0, 0.0, 0.0, 0.0];
    {
        let store = MindfallStore::create(dir.path(), 4).unwrap();
        for i in 1..=30i64 {
            let from = i * 1_000;
            let to = if i % 3 == 0 {
                VALID_OPEN_END
            } else {
                from + 2_500
            };
            store
                .insert_memory(&make_mem(
                    i,
                    1,
                    1,
                    "active",
                    &format!("src/m_{i}.rs"),
                    &format!("memory number {i}"),
                    Some(v.clone()),
                    from,
                    to,
                ))
                .unwrap();
        }

        let check = |s: &MindfallStore, probe_ts: i64| {
            let hits = s
                .search(&MindfallSearch {
                    tenant_id: 1,
                    as_of_ts: Some(probe_ts),
                    dense_query: Some(v.clone()),
                    limit: 100,
                    candidate_k: 100,
                    ..Default::default()
                })
                .unwrap();
            let got = hit_ids(&hits);

            let mut expected: Vec<i64> = s
                .db()
                .rows_for(MEMORIES_TABLE, None)
                .unwrap()
                .into_iter()
                .filter_map(|r| {
                    let from = match r.columns.get(&mem_col::VALID_FROM_TS)? {
                        Value::Int64(x) => *x,
                        _ => return None,
                    };
                    let to = match r.columns.get(&mem_col::VALID_TO_TS)? {
                        Value::Int64(x) => *x,
                        _ => return None,
                    };
                    let id = match r.columns.get(&mem_col::ID)? {
                        Value::Int64(x) => *x,
                        _ => return None,
                    };
                    (from <= probe_ts && to >= probe_ts).then_some(id)
                })
                .collect();
            expected.sort_unstable();
            assert_eq!(got, expected, "mismatch at probe_ts={probe_ts}");
        };

        // Before flush (memtable/mutable run).
        check(&store, 12_500);
        check(&store, 25_000);

        // Flush to immutable .sr run + PGM LearnedRange.
        store.flush_all().unwrap();
        check(&store, 12_500);
        check(&store, 25_000);
    }

    // Reopen from disk and re-verify.
    let reopened = MindfallStore::open(dir.path()).unwrap();
    let hits = reopened
        .search(&MindfallSearch {
            tenant_id: 1,
            as_of_ts: Some(12_500),
            dense_query: Some(v),
            limit: 100,
            candidate_k: 100,
            ..Default::default()
        })
        .unwrap();
    let got = hit_ids(&hits);
    assert!(!got.is_empty());
    // Cross-check against exhaustive scan after reopen.
    let mut expected: Vec<i64> = reopened
        .db()
        .rows_for(MEMORIES_TABLE, None)
        .unwrap()
        .into_iter()
        .filter_map(|r| {
            let from = match r.columns.get(&mem_col::VALID_FROM_TS)? {
                Value::Int64(x) => *x,
                _ => return None,
            };
            let to = match r.columns.get(&mem_col::VALID_TO_TS)? {
                Value::Int64(x) => *x,
                _ => return None,
            };
            let id = match r.columns.get(&mem_col::ID)? {
                Value::Int64(x) => *x,
                _ => return None,
            };
            (from <= 12_500 && to >= 12_500).then_some(id)
        })
        .collect();
    expected.sort_unstable();
    assert_eq!(got, expected);
}

/// P0 #4: Nullable `superseded_by` and non-null `i64::MAX` validity boundaries
/// behave identically to exact range semantics.
#[test]
fn p0_04_nullable_and_i64_max_validity_boundaries_exact() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 4).unwrap();
    let v = vec![1.0, 0.0, 0.0, 0.0];

    store
        .insert_memory(&make_mem(
            1,
            1,
            1,
            "active",
            "a.rs",
            "open interval sentinel row",
            Some(v.clone()),
            100,
            VALID_OPEN_END,
        ))
        .unwrap();
    store
        .insert_memory(&make_mem(
            2,
            1,
            1,
            "superseded",
            "a.rs",
            "closed interval row",
            Some(v.clone()),
            100,
            500,
        ))
        .unwrap();
    store.flush_all().unwrap();

    // At t=500 both are valid (inclusive boundary).
    let at_500 = store
        .search(&MindfallSearch {
            tenant_id: 1,
            as_of_ts: Some(500),
            dense_query: Some(v.clone()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(hit_ids(&at_500), vec![1, 2]);

    // At t=501 only the i64::MAX open-interval row matches.
    let at_501 = store
        .search(&MindfallSearch {
            tenant_id: 1,
            as_of_ts: Some(501),
            dense_query: Some(v.clone()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(hit_ids(&at_501), vec![1]);

    // At t=i64::MAX the open-interval row STILL matches.
    let at_max = store
        .search(&MindfallSearch {
            tenant_id: 1,
            as_of_ts: Some(VALID_OPEN_END),
            dense_query: Some(v),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(hit_ids(&at_max), vec![1]);

    // Verify nullable `superseded_by` IsNull condition matches both rows (neither set).
    let tbl_handle = store.db().table(MEMORIES_TABLE).unwrap();
    let mut tbl = tbl_handle.lock();
    let null_rows = tbl
        .query(&Query {
            conditions: vec![Condition::IsNull {
                column_id: mem_col::SUPERSEDED_BY,
            }],
            limit: Some(10),
            offset: 0,
        })
        .unwrap();
    assert_eq!(null_rows.len(), 2);
}

/// P0 #5: Concurrent `memory_stats` increments preserve exact counts without lost updates.
#[test]
fn p0_05_concurrent_memory_stats_increments_preserve_exact_counts() {
    let dir = tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path(), 4).unwrap());
    store
        .insert_memory(&make_mem(
            42,
            1,
            1,
            "active",
            "src/stats.rs",
            "hot memory",
            Some(vec![1.0, 0.0, 0.0, 0.0]),
            1_000,
            VALID_OPEN_END,
        ))
        .unwrap();

    let threads = 8;
    let per_thread = 25;
    let mut handles = Vec::new();
    for t in 0..threads {
        let s = Arc::clone(&store);
        handles.push(thread::spawn(move || {
            for i in 0..per_thread {
                let ts = 10_000 + (t * 100 + i) as i64;
                s.touch_memory_stats(42, ts, Some(1.0)).unwrap();
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let (count, _last, utility, feedback) = store.read_stats(42).unwrap().unwrap();
    assert_eq!(count, (threads * per_thread) as i64);
    assert_eq!(feedback, (threads * per_thread) as i64);
    assert!(utility > 0.99 && utility <= 1.0);
}

struct CountingProvider {
    calls: Arc<AtomicUsize>,
}

impl EmbeddingProvider for CountingProvider {
    fn provider_id(&self) -> &str {
        "mindfall-counting-test"
    }

    fn model_id(&self) -> &str {
        "deterministic-4d"
    }

    fn model_version(&self) -> &str {
        "1"
    }

    fn dimension(&self) -> u32 {
        4
    }

    fn normalization(&self) -> EmbeddingNormalization {
        EmbeddingNormalization::L2
    }

    fn preprocessing_version(&self) -> &str {
        "v1"
    }

    fn embed(&self, request: EmbeddingRequest<'_>) -> Result<EmbeddingResponse, EmbeddingError> {
        self.calls.fetch_add(request.texts.len(), Ordering::SeqCst);
        let vectors = request
            .texts
            .iter()
            .map(|text| {
                let len = (text.len().max(1)) as f32;
                let norm = (len * len + 1.0).sqrt();
                vec![len / norm, 1.0 / norm, 0.0, 0.0]
            })
            .collect();
        Ok(EmbeddingResponse { vectors })
    }
}

/// P0 #6: Zero-re-embed proof — repeated touches & stat updates trigger ZERO
/// extra `EmbeddingProvider::embed` calls.
#[test]
fn p0_06_zero_reembed_proof_on_repeated_touches_and_stat_updates() {
    let dir = tempdir().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let provider = Arc::new(CountingProvider {
        calls: Arc::clone(&calls),
    });
    let spec = GeneratedEmbeddingSpec {
        provider_id: "mindfall-counting-test".into(),
        model_id: "deterministic-4d".into(),
        model_version: "1".into(),
        source_columns: vec![mem_col::CONTENT],
        input_template: "{content}".into(),
        dimension: 4,
        normalization: EmbeddingNormalization::L2,
        failure_policy: EmbeddingFailurePolicy::AbortWrite,
    };

    let store = MindfallStore::create_with_generated_provider(dir.path(), provider, spec).unwrap();

    for id in 1..=3 {
        store
            .insert_memory(&make_mem(
                id,
                1,
                1,
                "active",
                &format!("src/f{id}.rs"),
                &format!("generated embedding memory {id}"),
                None,
                1_000 + id,
                VALID_OPEN_END,
            ))
            .unwrap();
    }
    assert_eq!(calls.load(Ordering::SeqCst), 3);

    // Perform 30 read-side stat touches on `memory_stats` ONLY.
    for step in 0..30 {
        let id = (step % 3) + 1;
        store
            .touch_memory_stats(id, 50_000 + step, Some(0.8))
            .unwrap();
    }
    assert_eq!(
        calls.load(Ordering::SeqCst),
        3,
        "touches on memory_stats must NEVER trigger re-embedding"
    );
}

/// P0 #7: Supersession remains consistent across aborted transactions, flush, and reopen.
#[test]
fn p0_07_supersession_consistent_across_rollback_flush_and_reopen() {
    let dir = tempdir().unwrap();
    let v = vec![1.0, 0.0, 0.0, 0.0];

    {
        let store = MindfallStore::create(dir.path(), 4).unwrap();
        store
            .insert_memory(&make_mem(
                1,
                1,
                1,
                "active",
                "src/cfg.rs::TIMEOUT",
                "default timeout is 30s",
                Some(v.clone()),
                1_000,
                VALID_OPEN_END,
            ))
            .unwrap();

        // Simulate an interrupted/uncommitted supersession (dropped without commit).
        {
            let rows = store.db().rows_for(MEMORIES_TABLE, None).unwrap();
            let old_rid = rows[0].row_id;
            let mut aborted_txn = store.db().begin();
            aborted_txn
                .update_many(
                    MEMORIES_TABLE,
                    vec![(
                        old_rid,
                        vec![
                            (mem_col::STATE, Value::Bytes(b"superseded".to_vec())),
                            (mem_col::VALID_TO_TS, Value::Int64(1_500)),
                        ],
                    )],
                )
                .unwrap();
            drop(aborted_txn);
        }

        // Row 1 must still be active after uncommitted transaction drop.
        let active_before = store
            .search(&MindfallSearch {
                tenant_id: 1,
                dense_query: Some(v.clone()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(hit_ids(&active_before), vec![1]);

        // Now commit a real supersession at t=2_000.
        let mut rev2 = make_mem(
            2,
            1,
            1,
            "active",
            "src/cfg.rs::TIMEOUT",
            "default timeout is 60s",
            Some(v.clone()),
            2_000,
            VALID_OPEN_END,
        );
        rev2.origin_lineage_id = 1;
        store.supersede_memory(1, &rev2, 2_000).unwrap();
        store.flush_all().unwrap();
    }

    // Reopen and confirm active vs. historical as-of consistency.
    let reopened = MindfallStore::open(dir.path()).unwrap();
    let current = reopened
        .search(&MindfallSearch {
            tenant_id: 1,
            dense_query: Some(v.clone()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(hit_ids(&current), vec![2]);

    let historical = reopened
        .search(&MindfallSearch {
            tenant_id: 1,
            as_of_ts: Some(1_500),
            dense_query: Some(v),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(hit_ids(&historical), vec![1]);
}

/// P0 #8: Chronological replay strictly cannot access future documents or future IDF.
#[test]
fn p0_08_chronological_replay_strictly_blocks_future_docs_and_future_idf() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 4).unwrap();
    let mut bm25 = CutoffBm25Index::new();

    let past_text = "alpha_router handles steady traffic";
    let future_text = "quantum_flux_capacitor introduced in future commit";

    bm25.add_document(1_000, past_text);
    bm25.add_document(5_000, future_text);

    // Cutoff at t=2_000 must see ZERO document frequency for future-only terms.
    assert_eq!(bm25.doc_freq_at("alpha_router", 2_000), 1);
    assert_eq!(bm25.doc_freq_at("quantum_flux_capacitor", 2_000), 0);
    assert!(bm25
        .encode_query_at("quantum_flux_capacitor", 2_000)
        .is_empty());

    let v = vec![1.0, 0.0, 0.0, 0.0];
    store
        .insert_memory(&MemoryInput {
            id: 1,
            tenant_id: 1,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "diff".into(),
            origin_lineage_id: 1,
            symbol_path: "src/past.rs".into(),
            content: past_text.into(),
            dense_vec: Some(v.clone()),
            sparse_terms: bm25.encode_doc_at(past_text, 1_000),
            valid_from_ts: 1_000,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 1_000,
            superseded_by: None,
            trust_ring: Default::default(),
        })
        .unwrap();
    store
        .insert_memory(&MemoryInput {
            id: 2,
            tenant_id: 1,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "diff".into(),
            origin_lineage_id: 2,
            symbol_path: "src/future.rs".into(),
            content: future_text.into(),
            dense_vec: Some(v.clone()),
            sparse_terms: bm25.encode_doc_at(future_text, 5_000),
            valid_from_ts: 5_000,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 5_000,
            superseded_by: None,
            trust_ring: Default::default(),
        })
        .unwrap();

    // Replay query at cutoff t=2_000 must NEVER surface future doc #2.
    let hits = store
        .search(&MindfallSearch {
            tenant_id: 1,
            as_of_ts: Some(2_000),
            dense_query: Some(v),
            sparse_query: Some(bm25.encode_query_at("alpha_router", 2_000)),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(hit_ids(&hits), vec![1]);
}

/// P0 #9: Sparse-only (unembedded) rows survive `Rerank::ExactVector` with
/// `exact_rerank_score == None` and `final_score == fused_score`.
#[test]
fn p0_09_sparse_only_unembedded_rows_survive_exact_vector_rerank() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 4).unwrap();
    let q_vec = vec![1.0, 0.0, 0.0, 0.0];
    let special_tid = term_id("err_txn_conflict");

    // Row 1: embedded + sparse.
    let mut r1 = make_mem(
        1,
        1,
        1,
        "active",
        "src/txn.rs",
        "embedded memory row",
        Some(q_vec.clone()),
        1_000,
        VALID_OPEN_END,
    );
    r1.sparse_terms = vec![(term_id("other"), 1.0)];
    store.insert_memory(&r1).unwrap();

    // Row 2: sparse-only (`dense_vec = None` -> `Value::Null`).
    let mut r2 = make_mem(
        2,
        1,
        1,
        "active",
        "src/errors.rs",
        "ERR_TXN_CONFLICT sparse only row",
        None,
        1_000,
        VALID_OPEN_END,
    );
    r2.sparse_terms = vec![(special_tid, 3.0)];
    store.insert_memory(&r2).unwrap();

    let hits = store
        .search(&MindfallSearch {
            tenant_id: 1,
            dense_query: Some(q_vec),
            sparse_query: Some(vec![(special_tid, 2.0)]),
            rerank_exact_vector: true,
            rerank_metric: VectorMetric::Cosine,
            rerank_weight: 1.0,
            limit: 10,
            ..Default::default()
        })
        .unwrap();

    assert_eq!(hit_ids(&hits), vec![1, 2]);
    let sparse_hit = hits
        .iter()
        .find(|h| {
            h.cells
                .iter()
                .any(|(c, v)| *c == mem_col::ID && *v == Value::Int64(2))
        })
        .expect("sparse-only row must survive ExactVector rerank");
    assert_eq!(sparse_hit.exact_rerank_score, None);
    assert!((sparse_hit.final_score - sparse_hit.fused_score).abs() < 1e-12);
}

/// P0 #10: Row-level authorization (`SecurityCatalog` + `RowPolicy`) is enforced
/// across `search_for_current_principal` including exact rerank.
#[test]
fn p0_10_rls_and_principal_authorization_enforced_in_search() {
    let dir = tempdir().unwrap();
    let v = vec![1.0, 0.0, 0.0, 0.0];

    {
        let admin_store =
            MindfallStore::create_with_credentials(dir.path(), 4, "admin", "admin-pass").unwrap();
        let admin = admin_store.db();
        admin.create_user("alice", "alice-pass").unwrap();
        admin.create_role("reader").unwrap();
        admin
            .grant_permission(
                "reader",
                Permission::Select {
                    table: MEMORIES_TABLE.into(),
                },
            )
            .unwrap();
        admin.grant_role("alice", "reader").unwrap();

        // Store rows owned by "alice" and "bob" (owner tagged in `symbol_path`).
        admin_store
            .insert_memory(&make_mem(
                1,
                1,
                1,
                "active",
                "alice",
                "alice private secret",
                Some(v.clone()),
                1_000,
                VALID_OPEN_END,
            ))
            .unwrap();
        admin_store
            .insert_memory(&make_mem(
                2,
                1,
                1,
                "active",
                "bob",
                "bob private secret",
                Some(v.clone()),
                1_000,
                VALID_OPEN_END,
            ))
            .unwrap();

        admin
            .set_security_catalog(SecurityCatalog {
                rls_tables: vec![MEMORIES_TABLE.into()],
                policies: vec![RowPolicy {
                    name: "owner_read_only".into(),
                    table: MEMORIES_TABLE.into(),
                    command: PolicyCommand::Select,
                    subjects: vec!["public".into()],
                    permissive: true,
                    using: Some(SecurityExpr::ColumnEqCurrentUser {
                        column: mem_col::SYMBOL_PATH,
                    }),
                    with_check: None,
                }],
                masks: Vec::new(),
            })
            .unwrap();
    }

    let alice_db = Database::open_with_credentials(dir.path(), "alice", "alice-pass").unwrap();
    let req = build_search_request(&MindfallSearch {
        tenant_id: 1,
        dense_query: Some(v),
        rerank_exact_vector: true,
        limit: 10,
        ..Default::default()
    })
    .unwrap();
    let hits = alice_db
        .search_for_current_principal(MEMORIES_TABLE, &req)
        .unwrap();
    assert_eq!(hit_ids(&hits), vec![1]);
}

#[test]
fn p0_11_in_engine_bm25_ranks_memories_with_hard_filters_and_hybrid_fusion() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 4).unwrap();
    assert!(store.has_bm25_index());

    let v = vec![1.0, 0.0, 0.0, 0.0];
    store
        .insert_memory_batch(&[
            make_mem(
                1,
                1,
                10,
                "active",
                "src/billing/settlement.rs",
                "portfolio losses after quarterly earnings report",
                Some(v.clone()),
                100,
                VALID_OPEN_END,
            ),
            make_mem(
                2,
                1,
                10,
                "active",
                "src/weather/forecast.rs",
                "sunny coastal weather and mountain hiking guide",
                Some(v.clone()),
                100,
                VALID_OPEN_END,
            ),
            make_mem(
                3,
                2,
                10,
                "active",
                "src/billing/tenant2.rs",
                "portfolio losses after quarterly earnings report for tenant two",
                Some(v.clone()),
                100,
                VALID_OPEN_END,
            ),
            make_mem(
                4,
                1,
                10,
                "superseded",
                "src/billing/old.rs",
                "portfolio losses after quarterly earnings report old revision",
                Some(v.clone()),
                100,
                200,
            ),
        ])
        .unwrap();

    // Pure BM25 query (no dense or sparse retriever): Porter stemming ("earning" -> "earnings")
    // plus strict tenant/state hard filters must rank id=1 first and exclude tenant 2 & superseded.
    let bm25_hits = store
        .search_with_records(&MindfallSearch {
            tenant_id: 1,
            repo_id: Some(10),
            bm25_query: Some("portfolio earning settlement".into()),
            limit: 5,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(
        bm25_hits.len(),
        1,
        "expected only active tenant-1 BM25 hit: {bm25_hits:?}"
    );
    assert_eq!(bm25_hits[0].0.id, 1);

    // Bi-temporal as_of query at ts=150 sees both active id=1 and historical id=4, never tenant 2.
    let as_of_hits = store
        .search_with_records(&MindfallSearch {
            tenant_id: 1,
            repo_id: Some(10),
            as_of_ts: Some(150),
            bm25_query: Some("portfolio earnings".into()),
            limit: 5,
            ..Default::default()
        })
        .unwrap();
    let mut as_of_ids: Vec<i64> = as_of_hits.iter().map(|(r, _, _)| r.id).collect();
    as_of_ids.sort_unstable();
    assert_eq!(as_of_ids, vec![1, 4]);

    // Hybrid dense + sparse + BM25 search with identical dense vectors still ranks id=1 #1.
    let hybrid_hits = store
        .search_with_records(&MindfallSearch {
            tenant_id: 1,
            repo_id: Some(10),
            dense_query: Some(v),
            sparse_query: Some(vec![(term_id("portfolio"), 1.0)]),
            bm25_query: Some("quarterly earnings settlement".into()),
            limit: 5,
            ..Default::default()
        })
        .unwrap();
    assert!(!hybrid_hits.is_empty());
    assert_eq!(hybrid_hits[0].0.id, 1);

    // Reopening preserves BM25 capability detection and queryability.
    drop(store);
    let reopened = MindfallStore::open(dir.path()).unwrap();
    assert!(reopened.has_bm25_index());
    let reopened_hits = reopened
        .search(&MindfallSearch {
            tenant_id: 1,
            repo_id: Some(10),
            bm25_query: Some("settlement earnings".into()),
            limit: 5,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(hit_ids(&reopened_hits), vec![1]);
}

#[test]
fn p0_12_legacy_store_without_bm25_column_falls_back_gracefully() {
    use mindfall::schema::{
        memories_schema, memory_stats_schema, recall_telemetry_schema, repos_schema,
        turn_outbox_schema, MEMORY_STATS_TABLE, RECALL_TELEMETRY_TABLE, REPOS_TABLE,
        TURN_OUTBOX_TABLE,
    };

    let dir = tempdir().unwrap();
    {
        let db = Database::create(dir.path()).unwrap();
        let mut legacy_schema =
            memories_schema(4, None, mongreldb_core::schema::AnnQuantization::Dense);
        legacy_schema.columns.retain(|c| c.id != mem_col::BM25_TEXT);
        legacy_schema
            .indexes
            .retain(|i| i.column_id != mem_col::BM25_TEXT);
        db.create_table(MEMORIES_TABLE, legacy_schema).unwrap();
        db.create_table(MEMORY_STATS_TABLE, memory_stats_schema())
            .unwrap();
        db.create_table(RECALL_TELEMETRY_TABLE, recall_telemetry_schema())
            .unwrap();
        db.create_table(TURN_OUTBOX_TABLE, turn_outbox_schema())
            .unwrap();
        db.create_table(REPOS_TABLE, repos_schema()).unwrap();
    }

    let store = MindfallStore::open(dir.path()).unwrap();
    assert!(!store.has_bm25_index());
    let v = vec![1.0, 0.0, 0.0, 0.0];
    store
        .insert_memory_batch(&[make_mem(
            1,
            1,
            10,
            "active",
            "src/legacy.rs",
            "legacy memory without bm25 column",
            Some(v.clone()),
            100,
            VALID_OPEN_END,
        )])
        .unwrap();

    // Hybrid request with bm25_query + dense_query degrades cleanly to dense on legacy stores.
    let hybrid = store
        .search_with_records(&MindfallSearch {
            tenant_id: 1,
            repo_id: Some(10),
            dense_query: Some(v),
            bm25_query: Some("legacy memory".into()),
            limit: 5,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(hybrid.len(), 1);
    assert_eq!(hybrid[0].0.id, 1);

    // Pure BM25-only search on a legacy store fails with a clear validation error.
    let err = store
        .search(&MindfallSearch {
            tenant_id: 1,
            repo_id: Some(10),
            bm25_query: Some("legacy memory".into()),
            limit: 5,
            ..Default::default()
        })
        .unwrap_err();
    assert!(
        err.to_string().contains("lacks in-engine BM25 index"),
        "unexpected error: {err}"
    );
}
