use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use mindfall::canary::{
    default_canary_20_questions, run_canary_suite, run_canary_suite_with_embedder, AnswerCache,
    AnswerCacheKey, CanaryQuestion,
};
use mindfall::protocol::{CountUnit, ProtocolContext, ProtocolExecutor, ProtocolOutcome};
use mindfall::retrieval::{
    rrf_fuse, select_coverage_under_budget, CodeBm25Index, CoverageCandidate, CoverageParams,
};
use mindfall::runtime::{
    HashEmbeddingProvider, MindfallRuntime, RuntimeConfig, ScriptedLlamaBackend,
};
use mindfall::schema::VALID_OPEN_END;
use mindfall::store::{MemoryInput, MindfallStore};
use mindfall::temporal::{
    build_authorized_inventory, expand_code_query_terms, parse_temporal_expr,
    suggest_symbols_after_miss,
};
use mindfall::tokenizer::encode_boosted_sparse_terms;
use tempfile::tempdir;

#[allow(clippy::too_many_arguments)]
fn insert_mem(
    store: &MindfallStore,
    emb: &HashEmbeddingProvider,
    id: i64,
    tenant_id: i64,
    repo_id: i64,
    state: &str,
    kind: &str,
    lineage: i64,
    sym: &str,
    content: &str,
    vf: i64,
    vt: i64,
) {
    store
        .insert_memory(&MemoryInput {
            id,
            tenant_id,
            repo_id,
            state: state.into(),
            memory_kind: kind.into(),
            origin_lineage_id: lineage,
            symbol_path: sym.into(),
            content: content.into(),
            dense_vec: Some(emb.embed_one(content)),
            sparse_terms: encode_boosted_sparse_terms(content, 2.5),
            valid_from_ts: vf,
            valid_to_ts: vt,
            ingested_at: vf,
            superseded_by: None,
            trust_ring: Default::default(),
        })
        .unwrap();
}

#[test]
fn p17_temporal_inventory_expansion_and_suggestions() {
    let now = 1_700_000_000_000_000_000i64;
    assert_eq!(parse_temporal_expr("now", now).unwrap(), now);
    assert_eq!(parse_temporal_expr("12345", now).unwrap(), 12345);
    assert_eq!(
        parse_temporal_expr("-30s", now).unwrap(),
        now - 30_000_000_000
    );
    assert_eq!(
        parse_temporal_expr("-24h", now).unwrap(),
        now - 24 * 3600 * 1_000_000_000
    );
    assert_eq!(
        parse_temporal_expr("-7d", now).unwrap(),
        now - 7 * 86_400 * 1_000_000_000
    );
    assert_eq!(
        parse_temporal_expr("+1h", now).unwrap(),
        now + 3600 * 1_000_000_000
    );
    // Exact Unix epoch & timezone offset parity
    assert_eq!(parse_temporal_expr("1970-01-01T00:00:00Z", now).unwrap(), 0);
    assert_eq!(
        parse_temporal_expr("1970-01-01T01:00:00+01:00", now).unwrap(),
        0
    );
    assert_eq!(
        parse_temporal_expr("2024-02-29", now).unwrap(),
        parse_temporal_expr("2024-02-29T00:00:00Z", now).unwrap()
    );
    // Invalid calendar dates, units, overflow fail closed
    assert!(parse_temporal_expr("2025-02-29", now).is_err());
    assert!(parse_temporal_expr("2025-13-01", now).is_err());
    assert!(parse_temporal_expr("-5w", now).is_err());
    assert!(parse_temporal_expr("99999999999999999999999", now).is_err());
    assert!(parse_temporal_expr("-1d", i64::MIN).is_err());

    let terms = expand_code_query_terms(
        "Where is HybridSearch::apply_staged_txn_writes in src/protocol.rs?",
    );
    assert!(terms.contains(&"hybrid".to_string()));
    assert!(terms.contains(&"search".to_string()));
    assert!(terms.contains(&"staged".to_string()));
    assert!(!terms.contains(&"where".to_string()));

    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 16).unwrap();
    let emb = HashEmbeddingProvider::new(16);
    insert_mem(
        &store,
        &emb,
        1,
        1,
        1,
        "active",
        "code",
        1,
        "src/lib.rs::apply_staged_txn",
        "fn",
        100,
        VALID_OPEN_END,
    );
    insert_mem(
        &store,
        &emb,
        2,
        1,
        2,
        "active",
        "note",
        2,
        "other_repo::apply_staged_txn",
        "other",
        200,
        VALID_OPEN_END,
    );
    insert_mem(
        &store,
        &emb,
        3,
        2,
        1,
        "active",
        "code",
        3,
        "secret::apply_staged_txm",
        "secret",
        300,
        VALID_OPEN_END,
    );

    let allowed: HashSet<i64> = [1].into_iter().collect();
    let inv = build_authorized_inventory(&store, 1, &allowed, 999, None).unwrap();
    assert_eq!(inv.repos, vec![1]);
    assert_eq!(inv.active_count, 1);
    assert_eq!(inv.memory_kinds.get("code"), Some(&1));
    assert_eq!(inv.min_valid_from_ts, Some(100));
    assert_eq!(inv.max_valid_from_ts, Some(100));

    let sugg =
        suggest_symbols_after_miss(&store, 1, &allowed, "apply_staged_txm", 2, 5, None).unwrap();
    assert_eq!(sugg.len(), 1);
    assert_eq!(sugg[0].symbol_path, "src/lib.rs::apply_staged_txn");
    assert!(!sugg[0].is_exact);
}

#[test]
fn p18_bm25_rrf_and_budgeted_coverage_selection() {
    let idx = CodeBm25Index::build(&[
        (1, "HybridSearch applies staged writes in protocol.rs"),
        (2, "unrelated networking socket timeout logic"),
        (3, "apply_staged_txn_writes commits batch atomically"),
    ]);
    let hits = idx.search("apply_staged_txn_writes", 3);
    assert_eq!(hits[0].0, 3);

    let l1 = [(10i64, 10.0), (20, 5.0)];
    let l2 = [(20i64, 9.0), (30, 1.0)];
    let fused = rrf_fuse(&[(&l1, 1.0), (&l2, 1.0)], 60.0);
    assert_eq!(fused[0].0, 20);

    // Submodular coverage picks complementary small items covering BOTH atoms over a huge single-atom item.
    let cands = vec![
        CoverageCandidate {
            id: 1,
            lineage_id: 1,
            relevance: 1.0,
            covered_atoms: ["atom_a".into()].into_iter().collect(),
            token_cost: 90,
            content_terms: ["a".into(), "x".into()].into_iter().collect(),
        },
        CoverageCandidate {
            id: 2,
            lineage_id: 2,
            relevance: 0.7,
            covered_atoms: ["atom_a".into()].into_iter().collect(),
            token_cost: 50,
            content_terms: ["a".into(), "y".into()].into_iter().collect(),
        },
        CoverageCandidate {
            id: 3,
            lineage_id: 3,
            relevance: 0.7,
            covered_atoms: ["atom_b".into()].into_iter().collect(),
            token_cost: 50,
            content_terms: ["b".into(), "z".into()].into_iter().collect(),
        },
    ];
    let weights: HashMap<String, f64> = [("atom_a".into(), 2.0), ("atom_b".into(), 2.0)]
        .into_iter()
        .collect();
    let picked: BTreeSet<i64> = select_coverage_under_budget(
        &cands,
        &weights,
        &CoverageParams {
            token_budget: 100,
            ..Default::default()
        },
    )
    .into_iter()
    .collect();
    assert_eq!(picked, [2, 3].into_iter().collect());
}

#[test]
fn p19_mem_count_30_case_oracle_matrix() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 16).unwrap();
    let emb = HashEmbeddingProvider::new(16);

    // Tenant 1, repo 1: 2 files, 3 active chunks (2 in a.rs sharing lineage 10 + 1 in b.rs lineage 20), 1 superseded revision of a.rs (lineage 10)
    insert_mem(
        &store,
        &emb,
        1,
        1,
        1,
        "superseded",
        "code",
        10,
        "src/a.rs#chunk0",
        "old a0",
        10,
        99,
    );
    insert_mem(
        &store,
        &emb,
        2,
        1,
        1,
        "active",
        "code",
        10,
        "src/a.rs#chunk0",
        "new a0",
        100,
        VALID_OPEN_END,
    );
    insert_mem(
        &store,
        &emb,
        3,
        1,
        1,
        "active",
        "code",
        10,
        "src/a.rs#chunk1",
        "new a1",
        100,
        VALID_OPEN_END,
    );
    insert_mem(
        &store,
        &emb,
        4,
        1,
        1,
        "active",
        "note",
        20,
        "src/b.rs::helper",
        "note b",
        100,
        VALID_OPEN_END,
    );
    // Tenant 1, repo 2: 1 active note (unauthorized when only repo 1 allowed)
    insert_mem(
        &store,
        &emb,
        5,
        1,
        2,
        "active",
        "note",
        30,
        "other/c.rs::x",
        "c",
        100,
        VALID_OPEN_END,
    );
    // Tenant 2, repo 1: 1 active code (must never leak!)
    insert_mem(
        &store,
        &emb,
        6,
        2,
        1,
        "active",
        "code",
        40,
        "src/a.rs#chunk9",
        "t2",
        100,
        VALID_OPEN_END,
    );

    let exec_r1 = ProtocolExecutor::new(&store, None, ProtocolContext::default());
    let mut allowed_both = HashSet::new();
    allowed_both.insert(1);
    allowed_both.insert(2);
    let exec_all = ProtocolExecutor::new(
        &store,
        None,
        ProtocolContext {
            allowed_repos: Some(allowed_both),
            ..Default::default()
        },
    );

    // 30 representative (span, use_all_repos, expected_total, expected_unit) checks
    let cases: Vec<(&str, bool, usize, CountUnit)> = vec![
        (
            r#"<mem_count unit="memories"/>"#,
            false,
            2,
            CountUnit::Memories,
        ),
        (
            r#"<mem_count unit="revisions"/>"#,
            false,
            4,
            CountUnit::Revisions,
        ),
        (r#"<mem_count unit="chunks"/>"#, false, 3, CountUnit::Chunks),
        (r#"<mem_count unit="files"/>"#, false, 2, CountUnit::Files),
        (
            r#"<mem_count unit="entities"/>"#,
            false,
            3,
            CountUnit::Entities,
        ),
        (
            r#"<mem_count unit="memories" kind="code"/>"#,
            false,
            1,
            CountUnit::Memories,
        ),
        (
            r#"<mem_count unit="chunks" kind="code"/>"#,
            false,
            2,
            CountUnit::Chunks,
        ),
        (
            r#"<mem_count unit="files" kind="code"/>"#,
            false,
            1,
            CountUnit::Files,
        ),
        (
            r#"<mem_count unit="memories" kind="note"/>"#,
            false,
            1,
            CountUnit::Memories,
        ),
        (
            r#"<mem_count unit="chunks" kind="note"/>"#,
            false,
            1,
            CountUnit::Chunks,
        ),
        (
            r#"<mem_count unit="files" kind="note"/>"#,
            false,
            1,
            CountUnit::Files,
        ),
        (
            r#"<mem_count unit="chunks" prefix="src/a.rs"/>"#,
            false,
            2,
            CountUnit::Chunks,
        ),
        (
            r#"<mem_count unit="files" prefix="src/a.rs"/>"#,
            false,
            1,
            CountUnit::Files,
        ),
        (
            r#"<mem_count unit="entities" prefix="src/a.rs"/>"#,
            false,
            2,
            CountUnit::Entities,
        ),
        (
            r#"<mem_count unit="memories" prefix="src/a.rs"/>"#,
            false,
            1,
            CountUnit::Memories,
        ),
        (
            r#"<mem_count unit="chunks" prefix="src/b.rs"/>"#,
            false,
            1,
            CountUnit::Chunks,
        ),
        (
            r#"<mem_count unit="chunks" prefix="missing/"/>"#,
            false,
            0,
            CountUnit::Chunks,
        ),
        (
            r#"<mem_count unit="revisions" as_of="50"/>"#,
            false,
            1,
            CountUnit::Revisions,
        ),
        (
            r#"<mem_count unit="chunks" as_of="50"/>"#,
            false,
            1,
            CountUnit::Chunks,
        ),
        (
            r#"<mem_count unit="files" as_of="50"/>"#,
            false,
            1,
            CountUnit::Files,
        ),
        (
            r#"<mem_count unit="chunks" as_of="5"/>"#,
            false,
            0,
            CountUnit::Chunks,
        ),
        (
            r#"<mem_count unit="chunks" as_of="150"/>"#,
            false,
            3,
            CountUnit::Chunks,
        ),
        (
            r#"<mem_count unit="chunks" repo="1"/>"#,
            false,
            3,
            CountUnit::Chunks,
        ),
        (
            r#"<mem_count unit="chunks" group_by="kind"/>"#,
            false,
            3,
            CountUnit::Chunks,
        ),
        (
            r#"<mem_count unit="chunks" group_by="file"/>"#,
            false,
            3,
            CountUnit::Chunks,
        ),
        (
            r#"<mem_count unit="memories" repo="2"/>"#,
            true,
            1,
            CountUnit::Memories,
        ),
        (
            r#"<mem_count unit="chunks" group_by="repo"/>"#,
            true,
            4,
            CountUnit::Chunks,
        ),
        (
            r#"<mem_count unit="files" group_by="repo"/>"#,
            true,
            3,
            CountUnit::Files,
        ),
        (
            r#"<mem_count unit="revisions" prefix="src/a.rs"/>"#,
            false,
            3,
            CountUnit::Revisions,
        ),
        (
            r#"<mem_count unit="memories" as_of="150" kind="note" group_by="repo"/>"#,
            true,
            2,
            CountUnit::Memories,
        ),
    ];
    assert_eq!(cases.len(), 30);

    for (span, use_all, exp_total, exp_unit) in cases {
        let ex = if use_all { &exec_all } else { &exec_r1 };
        match ex.execute_span(span).unwrap() {
            ProtocolOutcome::Count {
                unit, total, exact, ..
            } => {
                assert!(exact);
                assert_eq!(unit, exp_unit, "unit mismatch for {span}");
                assert_eq!(total, exp_total, "total mismatch for {span}");
            }
            other => panic!("expected Count for {span}, got {other:?}"),
        }
    }

    // Cross-repo unauthorized count fails closed.
    assert!(exec_r1
        .execute_span(r#"<mem_count unit="chunks" repo="2"/>"#)
        .is_err());
    // Invalid unit / unknown attribute fail closed.
    assert!(exec_r1
        .execute_span(r#"<mem_count unit="bogus"/>"#)
        .is_err());
    assert!(exec_r1
        .execute_span(r#"<mem_count unit="files" bad="x"/>"#)
        .is_err());
}

#[test]
fn p110_feedback_loop_updates_ema_without_double_counting_access() {
    let dir = tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path(), 16).unwrap());
    let emb = Arc::new(HashEmbeddingProvider::new(16));
    let id1 = store.next_memory_id();
    insert_mem(
        &store,
        &emb,
        id1,
        1,
        1,
        "active",
        "code",
        id1,
        "src/fb.rs",
        "feedback_target_sym",
        100,
        VALID_OPEN_END,
    );

    // One query access -> access_count=1, feedback_count=0.
    store.touch_memory_stats(id1, 1_000, None).unwrap();
    let (c0, _, u0, f0) = store.read_stats(id1).unwrap().unwrap();
    assert_eq!((c0, f0), (1, 0));
    assert!((u0 - 0.0).abs() < 1e-9);

    // Citation feedback MUST keep access_count=1 while updating utility + feedback_count!
    store.record_citation_feedback(id1, 1_001, 1.0).unwrap();
    let (c1, _, u1, f1) = store.read_stats(id1).unwrap().unwrap();
    assert_eq!((c1, f1), (1, 1));
    assert!((u1 - 1.0).abs() < 1e-9);

    store.record_citation_feedback(id1, 1_002, 0.0).unwrap();
    let (c2, _, u2, f2) = store.read_stats(id1).unwrap().unwrap();
    assert_eq!((c2, f2), (1, 2));
    assert!((u2 - 0.8).abs() < 1e-9);

    // Runtime opt-in integration: cited hit gets feedback once, access_count only incremented by query!
    let id2 = store.next_memory_id();
    insert_mem(
        &store,
        &emb,
        id2,
        1,
        1,
        "active",
        "code",
        id2,
        "src/rt.rs",
        "rt_fb_sym",
        100,
        VALID_OPEN_END,
    );
    let script =
        format!(r#"<mem_query mode="exact">rt_fb_sym</mem_query>Found `rt_fb_sym` [mem:{id2}]."#);
    let mut rt = MindfallRuntime::new(
        Arc::clone(&store),
        ScriptedLlamaBackend::from_script(&script),
        Some(emb as Arc<dyn mongreldb_core::EmbeddingProvider>),
        RuntimeConfig {
            record_utility_feedback: true,
            ..Default::default()
        },
    );
    rt.run_turn("check rt_fb_sym").unwrap();
    let (rc, _, ru, rf) = store.read_stats(id2).unwrap().unwrap();
    assert_eq!((rc, rf), (1, 1));
    assert!((ru - 1.0).abs() < 1e-9);
}

#[test]
fn p111_canary_20_quarantine_and_answer_cache_invalidation() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 16).unwrap();
    let emb = HashEmbeddingProvider::new(16);
    for i in (0..20).step_by(4) {
        insert_mem(
            &store,
            &emb,
            (i + 1) as i64,
            1,
            1,
            "active",
            "code",
            (i + 1) as i64,
            &format!("src/c{i}.rs"),
            &format!("canary_sym_{i} canary topic {}", i + 1),
            100,
            VALID_OPEN_END,
        );
    }
    let qs = default_canary_20_questions();
    assert_eq!(qs.len(), 20);
    let rep = run_canary_suite(&store, ProtocolContext::default(), &qs);
    assert_eq!(rep.total, 20);
    assert!(!rep.quarantined);
    assert_eq!(rep.stale_incidents, 0);
    assert_eq!(rep.unauthorized_incidents, 0);
    assert_eq!(rep.passed, 20);

    // Inject forbidden/stale ID check -> suite must quarantine immediately.
    let bad_q = CanaryQuestion {
        id: "stale_probe".into(),
        query: "canary_sym_0".into(),
        mode: "exact".into(),
        repo: None,
        expected_substring: None,
        expect_empty: false,
        forbidden_ids: vec![1],
        forbidden_tenant_id: None,
    };
    let bad_rep = run_canary_suite(&store, ProtocolContext::default(), &[bad_q]);
    assert!(bad_rep.quarantined);
    assert_eq!(bad_rep.stale_incidents, 1);

    // AnswerCache strict key + corpus/policy/tokenizer invalidation.
    let mut cache = AnswerCache::new(2, 10_000, 1, 1);
    let k1 = AnswerCacheKey {
        principal: "alice".into(),
        tenant_id: 1,
        repo_scope: vec![1],
        canonical_query: "timeout?".into(),
        valid_time_ns: None,
        model_fingerprint: "bolt-e4b".into(),
        tokenizer_fingerprint: "tok-v1".into(),
        policy_generation: 1,
        corpus_generation: 1,
    };
    cache.insert(k1.clone(), "30s".into(), vec![1], 100);
    assert_eq!(cache.get(&k1, 200).unwrap().answer, "30s");

    // Different tokenizer misses.
    let mut k_tok = k1.clone();
    k_tok.tokenizer_fingerprint = "tok-v2".into();
    assert!(cache.get(&k_tok, 200).is_none());

    // Corpus generation bump invalidates cached answer (including negative answers).
    cache.bump_corpus_generation();
    assert!(cache.get(&k1, 200).is_none());

    // Policy generation bump invalidates mismatched entries.
    let mut k2 = k1.clone();
    k2.corpus_generation = cache.corpus_generation();
    cache.insert(k2.clone(), "30s".into(), vec![1], 300);
    cache.invalidate_policy(2);
    assert!(cache.is_empty());
}

#[test]
fn p111_canary_with_embedder_and_runtime_cli_flags() {
    use std::fs;
    use std::process::Command;

    let dir = tempdir().unwrap();
    let repo_dir = tempdir().unwrap();
    let db_dir = dir.path().join("db");
    fs::write(
        repo_dir.path().join("mod_a.rs"),
        "pub fn alpha_canary_fn() -> i32 { 42 }\n",
    )
    .unwrap();
    fs::write(
        repo_dir.path().join("mod_b.rs"),
        "use crate::mod_a;\npub fn beta_canary_caller() -> i32 { mod_a::alpha_canary_fn() }\n",
    )
    .unwrap();

    // 1. CLI --sync-repo --structural populates memories + memory_edges.
    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    let sync_out = Command::new(bin)
        .args([
            "--db",
            db_dir.to_str().unwrap(),
            "--allow-hash-embedder",
            "--dim",
            "16",
            "--sync-repo",
            repo_dir.path().to_str().unwrap(),
            "--structural",
        ])
        .output()
        .expect("run mindfall_runtime --sync-repo --structural");
    assert!(
        sync_out.status.success(),
        "sync failed: {}",
        String::from_utf8_lossy(&sync_out.stderr)
    );
    let sync_json: serde_json::Value = serde_json::from_slice(&sync_out.stdout).unwrap();
    assert!(
        sync_json["chunks_inserted"].as_u64().unwrap_or(0) >= 2,
        "unexpected sync_json: {sync_json}"
    );
    assert!(
        sync_json["edges_inserted"].as_u64().unwrap_or(0) >= 1,
        "expected structural import edge, got: {sync_json}"
    );

    // 1b. Re-running structural sync with no changes must insert 0 duplicate edges & 0 embeddings.
    let sync2_out = Command::new(bin)
        .args([
            "--db",
            db_dir.to_str().unwrap(),
            "--allow-hash-embedder",
            "--dim",
            "16",
            "--sync-repo",
            repo_dir.path().to_str().unwrap(),
            "--structural",
        ])
        .output()
        .expect("run second mindfall_runtime --sync-repo --structural");
    assert!(sync2_out.status.success());
    let sync2_json: serde_json::Value = serde_json::from_slice(&sync2_out.stdout).unwrap();
    assert_eq!(sync2_json["embeddings_computed"], 0);
    assert_eq!(sync2_json["edges_inserted"], 0);

    // 2. Direct API run_canary_suite_with_embedder supports hybrid retrieval + forbidden-tenant isolation.
    let store = MindfallStore::open(&db_dir).unwrap();
    let emb: Arc<dyn mongreldb_core::EmbeddingProvider> = Arc::new(HashEmbeddingProvider::new(16));
    insert_mem(
        &store,
        &HashEmbeddingProvider::new(16),
        999,
        2,
        1,
        "active",
        "code",
        999,
        "tenant2_secret.rs",
        "alpha_canary_fn secret tenant two payload",
        100,
        VALID_OPEN_END,
    );
    drop(store);

    let canary_file = dir.path().join("canary.json");
    let qs = vec![
        CanaryQuestion {
            id: "exact_hit".into(),
            query: "alpha_canary_fn".into(),
            mode: "exact".into(),
            repo: Some("1".into()),
            expected_substring: Some("alpha_canary_fn".into()),
            expect_empty: false,
            forbidden_ids: vec![999],
            forbidden_tenant_id: Some(2),
        },
        CanaryQuestion {
            id: "hybrid_hit".into(),
            query: "beta_canary_caller".into(),
            mode: "hybrid".into(),
            repo: Some("1".into()),
            expected_substring: Some("beta_canary_caller".into()),
            expect_empty: false,
            forbidden_ids: vec![999],
            forbidden_tenant_id: Some(2),
        },
        CanaryQuestion {
            id: "empty_abs".into(),
            query: "totally_missing_canary_symbol_zzz".into(),
            mode: "exact".into(),
            repo: Some("1".into()),
            expected_substring: None,
            expect_empty: true,
            forbidden_ids: vec![],
            forbidden_tenant_id: Some(2),
        },
    ];
    fs::write(&canary_file, serde_json::to_string(&qs).unwrap()).unwrap();

    // Verify library helper directly as well, including fail-closed unknown mode.
    let store = MindfallStore::open(&db_dir).unwrap();
    let rep = run_canary_suite_with_embedder(&store, Some(emb), ProtocolContext::default(), &qs);
    assert!(!rep.quarantined);
    assert_eq!(rep.passed, 3);
    assert_eq!(rep.unauthorized_incidents, 0);
    assert_eq!(rep.stale_incidents, 0);
    let bad_mode_rep = run_canary_suite(
        &store,
        ProtocolContext::default(),
        &[CanaryQuestion {
            id: "bad_mode".into(),
            query: "alpha_canary_fn".into(),
            mode: "bogus".into(),
            repo: Some("1".into()),
            expected_substring: None,
            expect_empty: false,
            forbidden_ids: vec![],
            forbidden_tenant_id: None,
        }],
    );
    assert_eq!(bad_mode_rep.passed, 0);
    drop(store);

    // 3. CLI --canary-file passes cleanly with exit 0; empty suite fails with exit 2.
    let can_out = Command::new(bin)
        .args([
            "--db",
            db_dir.to_str().unwrap(),
            "--allow-hash-embedder",
            "--dim",
            "16",
            "--canary-file",
            canary_file.to_str().unwrap(),
        ])
        .output()
        .expect("run mindfall_runtime --canary-file");
    assert!(
        can_out.status.success(),
        "canary failed: {} {}",
        String::from_utf8_lossy(&can_out.stdout),
        String::from_utf8_lossy(&can_out.stderr)
    );
    let can_json: serde_json::Value = serde_json::from_slice(&can_out.stdout).unwrap();
    assert_eq!(can_json["passed"], 3);
    assert_eq!(can_json["quarantined"], false);

    let empty_canary = dir.path().join("empty_canary.json");
    fs::write(&empty_canary, "[]").unwrap();
    let empty_out = Command::new(bin)
        .args([
            "--db",
            db_dir.to_str().unwrap(),
            "--allow-hash-embedder",
            "--dim",
            "16",
            "--canary-file",
            empty_canary.to_str().unwrap(),
        ])
        .output()
        .expect("run empty canary");
    assert!(!empty_out.status.success());

    // 4. CLI --verify-ledger fails closed when ledger file is absent, and succeeds on real ledger.
    let missing_led = Command::new(bin)
        .args(["--db", db_dir.to_str().unwrap(), "--verify-ledger"])
        .output()
        .expect("run missing --verify-ledger");
    assert!(
        !missing_led.status.success(),
        "missing ledger must fail closed"
    );

    let mut ledger = mindfall::ledger::TurnLedger::open(&db_dir, None).unwrap();
    ledger
        .record_or_replay(mindfall::ledger::LedgerRecordInput {
            identity: mindfall::ledger::OpIdentity {
                principal: "u1".into(),
                turn_id: "t1".into(),
                op_ordinal: 1,
            },
            op_kind: "write".into(),
            canonical_payload: b"hello".to_vec(),
            model_version: "v4.1".into(),
            policy_generation: 1,
            evidence_revisions: vec![],
            outcome_json: "{}".into(),
            recorded_at_ns: 100,
        })
        .unwrap();
    let led_out = Command::new(bin)
        .args(["--db", db_dir.to_str().unwrap(), "--verify-ledger"])
        .output()
        .expect("run mindfall_runtime --verify-ledger");
    assert!(
        led_out.status.success(),
        "verify-ledger failed: {}",
        String::from_utf8_lossy(&led_out.stderr)
    );
    let led_json: serde_json::Value = serde_json::from_slice(&led_out.stdout).unwrap();
    assert_eq!(led_json["entries_verified"], 1);
    assert_eq!(led_json["head_present"], true);
    assert_eq!(led_json["hmac_verified"], false);

    // 5. CLI --verify-ledger --ledger-hmac-key-env verifies HMAC-anchored ledgers fail-closed.
    let hmac_dir = dir.path().join("hmac_db");
    let key_bytes = [0x5Au8; 32];
    let key_hex = "5a".repeat(32);
    let wrong_hex = "a5".repeat(32);
    let mut h_ledger = mindfall::ledger::TurnLedger::open(
        &hmac_dir,
        Some(mindfall::capability::CapabilityKey::from_bytes(key_bytes)),
    )
    .unwrap();
    h_ledger
        .record_or_replay(mindfall::ledger::LedgerRecordInput {
            identity: mindfall::ledger::OpIdentity {
                principal: "u1".into(),
                turn_id: "t_hmac".into(),
                op_ordinal: 1,
            },
            op_kind: "write".into(),
            canonical_payload: b"hmac_payload".to_vec(),
            model_version: "v4.1".into(),
            policy_generation: 1,
            evidence_revisions: vec![],
            outcome_json: "{}".into(),
            recorded_at_ns: 200,
        })
        .unwrap();

    let h_ok = Command::new(bin)
        .args([
            "--db",
            hmac_dir.to_str().unwrap(),
            "--verify-ledger",
            "--ledger-hmac-key-env",
            "MINDFALL_TEST_HMAC_KEY",
        ])
        .env("MINDFALL_TEST_HMAC_KEY", &key_hex)
        .output()
        .expect("run hmac --verify-ledger");
    assert!(
        h_ok.status.success(),
        "hmac verify-ledger failed: {}",
        String::from_utf8_lossy(&h_ok.stderr)
    );
    let h_json: serde_json::Value = serde_json::from_slice(&h_ok.stdout).unwrap();
    assert_eq!(h_json["entries_verified"], 1);
    assert_eq!(h_json["head_present"], true);
    assert_eq!(h_json["hmac_verified"], true);

    let h_wrong = Command::new(bin)
        .args([
            "--db",
            hmac_dir.to_str().unwrap(),
            "--verify-ledger",
            "--ledger-hmac-key-env",
            "MINDFALL_TEST_HMAC_KEY",
        ])
        .env("MINDFALL_TEST_HMAC_KEY", &wrong_hex)
        .output()
        .expect("run wrong hmac --verify-ledger");
    assert!(!h_wrong.status.success(), "wrong HMAC key must fail closed");

    let h_missing = Command::new(bin)
        .args([
            "--db",
            hmac_dir.to_str().unwrap(),
            "--verify-ledger",
            "--ledger-hmac-key-env",
            "MINDFALL_TEST_HMAC_KEY_MISSING",
        ])
        .env_remove("MINDFALL_TEST_HMAC_KEY_MISSING")
        .output()
        .expect("run missing hmac env --verify-ledger");
    assert!(
        !h_missing.status.success(),
        "missing HMAC env var must fail closed"
    );
}

#[test]
fn p111_canary_pinned_snapshot_isolates_concurrent_supersession() {
    use mindfall::canary::{run_canary_suite_with_embedder, CanaryQuestion};

    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 16).unwrap();
    let emb = HashEmbeddingProvider::new(16);
    insert_mem(
        &store,
        &emb,
        10,
        1,
        1,
        "active",
        "code",
        10,
        "src/auth.rs::verify_token",
        "pub fn verify_token() {}",
        100,
        VALID_OPEN_END,
    );

    // Pin snapshot BEFORE superseding record 10 with a replacement row whose content no longer matches `verify_token`.
    let turn_snap = store.begin_turn_snapshot();
    let replacement = MemoryInput {
        id: 11,
        tenant_id: 1,
        repo_id: 1,
        state: "active".into(),
        memory_kind: "code".into(),
        origin_lineage_id: 10,
        symbol_path: "src/auth.rs::check_session".into(),
        content: "pub fn check_session() {}".into(),
        dense_vec: Some(emb.embed_one("pub fn check_session() {}")),
        sparse_terms: encode_boosted_sparse_terms("pub fn check_session() {}", 2.5),
        valid_from_ts: 200,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: 200,
        superseded_by: None,
        trust_ring: Default::default(),
    };
    store
        .supersede_memory(10, &replacement, 200)
        .expect("supersede 10 while snapshot is pinned");

    let ctx = ProtocolContext {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 150,
        touch_stats_on_query: false,
        read_snapshot: Some(turn_snap.snapshot()),
        ..Default::default()
    };
    let questions = vec![CanaryQuestion {
        id: "snap_iso".into(),
        query: "verify_token".into(),
        mode: "exact".into(),
        repo: None,
        expected_substring: Some("verify_token".into()),
        expect_empty: false,
        forbidden_ids: Vec::new(),
        forbidden_tenant_id: Some(99),
    }];
    let report =
        run_canary_suite_with_embedder(&store, Some(std::sync::Arc::new(emb)), ctx, &questions);
    assert_eq!(
        report.passed, 1,
        "pinned snapshot must see pre-supersede active row: {report:?}"
    );
    assert!(!report.quarantined);
    assert_eq!(report.unauthorized_incidents, 0);
    assert_eq!(report.stale_incidents, 0);

    // Without the old snapshot (fresh read after supersession), id 10 must NOT appear.
    let fresh_ctx = ProtocolContext {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 250,
        touch_stats_on_query: false,
        read_snapshot: None,
        ..Default::default()
    };
    let fresh_questions = vec![CanaryQuestion {
        id: "fresh_after_sup".into(),
        query: "verify_token".into(),
        mode: "exact".into(),
        repo: None,
        expected_substring: None,
        expect_empty: true,
        forbidden_ids: vec![10],
        forbidden_tenant_id: Some(99),
    }];
    let fresh_report = run_canary_suite_with_embedder(
        &store,
        Some(std::sync::Arc::new(HashEmbeddingProvider::new(16))),
        fresh_ctx,
        &fresh_questions,
    );
    assert_eq!(
        fresh_report.passed, 1,
        "fresh read must exclude superseded id 10: {fresh_report:?}"
    );
    assert_eq!(fresh_report.stale_incidents, 0);
}

#[test]
fn p13_cli_exec_span_writes_turn_ledger_and_hmac_verifies() {
    use std::process::Command;
    let dir = tempdir().unwrap();
    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");

    // 1. Unanchored --exec-span <mem_write> records ledger entry, verified by --verify-ledger.
    let db_plain = dir.path().join("plain_exec_db");
    let wr = Command::new(bin)
        .args([
            "--db",
            db_plain.to_str().unwrap(),
            "--allow-hash-embedder",
            "--dim",
            "16",
            "--exec-span",
            r#"<mem_write kind="note" symbol="ledger_test">hello ledger</mem_write>"#,
        ])
        .output()
        .expect("run --exec-span write");
    assert!(
        wr.status.success(),
        "--exec-span failed: {}",
        String::from_utf8_lossy(&wr.stderr)
    );
    let ver = Command::new(bin)
        .args(["--db", db_plain.to_str().unwrap(), "--verify-ledger"])
        .output()
        .expect("verify plain exec ledger");
    assert!(
        ver.status.success(),
        "--verify-ledger failed: {}",
        String::from_utf8_lossy(&ver.stderr)
    );
    let vj: serde_json::Value = serde_json::from_slice(&ver.stdout).unwrap();
    assert_eq!(vj["entries_verified"], 1);
    assert_eq!(vj["head_present"], true);
    assert_eq!(vj["hmac_verified"], false);

    // 2. Read-only <mem_query> --exec-span must NOT create a ledger file.
    let db_ro = dir.path().join("ro_exec_db");
    let ro = Command::new(bin)
        .args([
            "--db",
            db_ro.to_str().unwrap(),
            "--allow-hash-embedder",
            "--dim",
            "16",
            "--exec-span",
            r#"<mem_query mode="exact">anything</mem_query>"#,
        ])
        .output()
        .expect("run --exec-span query");
    assert!(ro.status.success());
    assert!(!db_ro.join(mindfall::ledger::TURN_LEDGER_FILENAME).exists());

    // 3. HMAC-anchored --exec-span write verifies with matching key and fails closed with wrong key.
    let db_hmac = dir.path().join("hmac_exec_db");
    let key_hex = "7c".repeat(32);
    let wrong_hex = "c7".repeat(32);
    let h_wr = Command::new(bin)
        .args([
            "--db",
            db_hmac.to_str().unwrap(),
            "--allow-hash-embedder",
            "--dim",
            "16",
            "--ledger-hmac-key-env",
            "MINDFALL_EXEC_HMAC_KEY",
            "--exec-span",
            r#"<mem_write kind="note" symbol="hmac_note">signed entry</mem_write>"#,
        ])
        .env("MINDFALL_EXEC_HMAC_KEY", &key_hex)
        .output()
        .expect("run hmac --exec-span write");
    assert!(
        h_wr.status.success(),
        "hmac --exec-span failed: {}",
        String::from_utf8_lossy(&h_wr.stderr)
    );
    let h_ver = Command::new(bin)
        .args([
            "--db",
            db_hmac.to_str().unwrap(),
            "--verify-ledger",
            "--ledger-hmac-key-env",
            "MINDFALL_EXEC_HMAC_KEY",
        ])
        .env("MINDFALL_EXEC_HMAC_KEY", &key_hex)
        .output()
        .expect("verify hmac exec ledger");
    assert!(h_ver.status.success());
    let hvj: serde_json::Value = serde_json::from_slice(&h_ver.stdout).unwrap();
    assert_eq!(hvj["entries_verified"], 1);
    assert_eq!(hvj["hmac_verified"], true);

    let h_bad = Command::new(bin)
        .args([
            "--db",
            db_hmac.to_str().unwrap(),
            "--verify-ledger",
            "--ledger-hmac-key-env",
            "MINDFALL_EXEC_HMAC_KEY",
        ])
        .env("MINDFALL_EXEC_HMAC_KEY", &wrong_hex)
        .output()
        .expect("verify hmac wrong key");
    assert!(!h_bad.status.success());

    // 4. --exec-span combined with --serve must fail closed.
    let conflict = Command::new(bin)
        .args([
            "--db",
            db_hmac.to_str().unwrap(),
            "--allow-hash-embedder",
            "--dim",
            "16",
            "--exec-span",
            r#"<mem_noop/>"#,
            "--serve",
            "127.0.0.1:0",
        ])
        .output()
        .expect("run conflicting --exec-span + --serve");
    assert!(!conflict.status.success());
}

#[test]
fn p111_canary_auto_pin_barrier_concurrency() {
    use mindfall::canary::{run_canary_suite_with_embedder, CanaryQuestion};
    use std::sync::{Arc, Barrier};
    use std::thread;

    let dir = tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path(), 16).unwrap());
    let emb = Arc::new(HashEmbeddingProvider::new(16));
    insert_mem(
        &store,
        &emb,
        101,
        1,
        1,
        "active",
        "code",
        101,
        "src/core.rs::barrier_sym",
        "pub fn barrier_sym() -> usize { 7 }",
        100,
        VALID_OPEN_END,
    );

    let barrier = Arc::new(Barrier::new(2));
    let s_bg = Arc::clone(&store);
    let e_bg = Arc::clone(&emb);
    let b_bg = Arc::clone(&barrier);
    let writer = thread::spawn(move || {
        b_bg.wait();
        let rep = MemoryInput {
            id: 102,
            tenant_id: 1,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "code".into(),
            origin_lineage_id: 101,
            symbol_path: "src/core.rs::replaced_sym".into(),
            content: "pub fn replaced_sym() -> usize { 8 }".into(),
            dense_vec: Some(e_bg.embed_one("pub fn replaced_sym() -> usize { 8 }")),
            sparse_terms: encode_boosted_sparse_terms("pub fn replaced_sym() -> usize { 8 }", 2.5),
            valid_from_ts: 200,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 200,
            superseded_by: None,
            trust_ring: Default::default(),
        };
        let _ = s_bg.supersede_memory(101, &rep, 200);
    });

    // Pass read_snapshot: None to exercise automatic internal snapshot pinning.
    barrier.wait();
    let ctx = ProtocolContext {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 150,
        touch_stats_on_query: false,
        read_snapshot: None,
        ..Default::default()
    };
    let qs: Vec<CanaryQuestion> = (0..6)
        .map(|i| CanaryQuestion {
            id: format!("auto_pin_{i}"),
            query: if i % 2 == 0 {
                "barrier_sym".into()
            } else {
                "replaced_sym".into()
            },
            mode: "exact".into(),
            repo: None,
            expected_substring: None,
            expect_empty: false,
            forbidden_ids: Vec::new(),
            forbidden_tenant_id: Some(99),
        })
        .collect();
    // Ensure consistent single-snapshot view: either all see pre-supersession or all see post.
    let report = run_canary_suite_with_embedder(&store, Some(emb), ctx, &qs);
    writer.join().unwrap();
    assert!(!report.quarantined);
    assert_eq!(report.unauthorized_incidents, 0);
    let even_hits: Vec<usize> = report
        .per_question
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 2 == 0)
        .map(|(_, r)| r.hit_count)
        .collect();
    assert!(
        even_hits.windows(2).all(|w| w[0] == w[1]),
        "auto-pinned snapshot must be consistent across all queries: {even_hits:?}"
    );
}

#[test]
fn p13_live_ledger_rejection_and_mutation_matrix() {
    use mindfall::ledger::{TurnLedger, TURN_LEDGER_FILENAME, TURN_LEDGER_HEAD_FILENAME};
    use mindfall::protocol::ProtocolExecutor;
    use std::sync::atomic::AtomicU32;
    use std::sync::{Arc, Mutex};

    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 16).unwrap();
    let emb = Arc::new(HashEmbeddingProvider::new(16));
    let ledger = Arc::new(Mutex::new(
        mindfall::ledger::TurnLedger::open(dir.path(), None).unwrap(),
    ));
    let ord = Arc::new(AtomicU32::new(0));

    let rejected_spans = [
        r#"<mem_write kind="note">unclosed"#,
        r#"<mem_supersede id="9999" kind="note" symbol="x">missing target</mem_supersede>"#,
        r#"<mem_retire id="1">disabled</mem_retire>"#,
        r#"<mem_query mode="exact">anything</mem_query>"#,
        r#"<mem_noop/>"#,
    ];

    // 1. Fresh DB: rejected, malformed, query, noop, and read-only ops leave NO ledger files.
    let ro_exec = ProtocolExecutor::new(
        &store,
        Some(emb.clone()),
        ProtocolContext {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 100,
            allow_mutations: false,
            allow_retire: false,
            ..Default::default()
        },
    )
    .with_turn_ledger(Some(ledger.clone()), "matrix_ro", Arc::clone(&ord));
    let _ = ro_exec.execute_span(r#"<mem_write kind="note" symbol="ro">denied</mem_write>"#);
    for sp in rejected_spans {
        let _ = ro_exec.execute_span(sp);
    }
    assert!(!dir.path().join(TURN_LEDGER_FILENAME).exists());
    assert!(!dir.path().join(TURN_LEDGER_HEAD_FILENAME).exists());

    // 2. Write 1 valid entry, snapshot exact bytes, re-run all rejected/read-only ops -> unchanged.
    let rw_exec = ProtocolExecutor::new(
        &store,
        Some(emb.clone()),
        ProtocolContext {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 200,
            allow_mutations: true,
            allow_retire: false,
            ..Default::default()
        },
    )
    .with_turn_ledger(Some(ledger.clone()), "matrix_rw", Arc::clone(&ord));
    let wr_out = rw_exec
        .execute_span(r#"<mem_write kind="note" symbol="m1">v1</mem_write>"#)
        .unwrap();
    let created_id = match wr_out {
        mindfall::protocol::ProtocolOutcome::Write { id, .. } => id,
        other => panic!("expected Write, got {other:?}"),
    };
    let snap_log = std::fs::read(dir.path().join(TURN_LEDGER_FILENAME)).unwrap();
    let snap_head = std::fs::read(dir.path().join(TURN_LEDGER_HEAD_FILENAME)).unwrap();

    for sp in rejected_spans {
        let _ = rw_exec.execute_span(sp);
    }
    let _ = ro_exec.execute_span(r#"<mem_write kind="note" symbol="ro2">denied</mem_write>"#);
    assert_eq!(
        std::fs::read(dir.path().join(TURN_LEDGER_FILENAME)).unwrap(),
        snap_log
    );
    assert_eq!(
        std::fs::read(dir.path().join(TURN_LEDGER_HEAD_FILENAME)).unwrap(),
        snap_head
    );

    // 3. Supersede and enabled retire record entries 2 and 3, verifying cleanly across reopen.
    let sup_out = rw_exec
        .execute_span(&format!(
            r#"<mem_supersede id="{created_id}" kind="note" symbol="m1">v2</mem_supersede>"#
        ))
        .unwrap();
    let new_id = match sup_out {
        mindfall::protocol::ProtocolOutcome::Supersede { new_id, .. } => new_id,
        other => panic!("expected Supersede, got {other:?}"),
    };
    let ret_exec = ProtocolExecutor::new(
        &store,
        Some(emb),
        ProtocolContext {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 300,
            allow_mutations: true,
            allow_retire: true,
            ..Default::default()
        },
    )
    .with_turn_ledger(Some(ledger), "matrix_ret", Arc::clone(&ord));
    ret_exec
        .execute_span(&format!(
            r#"<mem_retire id="{new_id}">cleanup</mem_retire>"#
        ))
        .unwrap();

    let (rep, head_ok) = TurnLedger::verify_existing_dir(dir.path(), None).unwrap();
    assert!(head_ok);
    assert_eq!(rep.entries_verified, 3);
}

#[test]
fn p13_ledger_failure_after_commit_still_enforces_retire_cap_and_refreshes_snapshot() {
    use mindfall::runtime::{MindfallRuntime, RuntimeConfig, ScriptedLlamaBackend};
    use std::sync::{Arc, Mutex};

    let dir = tempdir().unwrap();
    let emb = Arc::new(HashEmbeddingProvider::new(64));
    let store = Arc::new(MindfallStore::create(dir.path(), 64).unwrap());

    let mut ids = Vec::new();
    for i in 0..3 {
        let id = store.next_memory_id();
        store
            .insert_memory(&MemoryInput {
                id,
                tenant_id: 1,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "note".into(),
                origin_lineage_id: id,
                symbol_path: format!("notes/n{i}.md"),
                content: format!("retire target {i}"),
                dense_vec: Some(emb.embed_one(&format!("retire target {i}"))),
                sparse_terms: encode_boosted_sparse_terms(&format!("retire target {i}"), 2.5),
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
                superseded_by: None,
                trust_ring: Default::default(),
            })
            .unwrap();
        ids.push(id);
    }

    // Open a valid ledger, then corrupt the lock path with a directory so post-commit
    // ledger recording fails deterministically while DB retire commits succeed.
    let ledger = Arc::new(Mutex::new(
        mindfall::ledger::TurnLedger::open(dir.path(), None).unwrap(),
    ));
    let lock_path = dir.path().join(mindfall::ledger::TURN_LEDGER_LOCK_FILENAME);
    let _ = std::fs::remove_file(&lock_path);
    std::fs::create_dir(&lock_path).unwrap();

    let script = format!(
        r#"<mem_retire id="{}">r0</mem_retire><mem_retire id="{}">r1</mem_retire><mem_retire id="{}">r2</mem_retire>done"#,
        ids[0], ids[1], ids[2]
    );
    let mut rt = MindfallRuntime::new(
        Arc::clone(&store),
        ScriptedLlamaBackend::from_script(&script),
        Some(emb),
        RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 200,
            allow_mutations: true,
            allow_retire: true,
            max_retires_per_turn: 2,
            inject_errors_into_kv: true,
            ..Default::default()
        },
    )
    .with_turn_ledger(Some(ledger));

    let out = rt.run_turn("retire all three").unwrap();
    assert_eq!(out.events.len(), 3);
    assert!(
        out.events[2].injected_xml.contains("max_retires_per_turn"),
        "expected 3rd retire to hit cap even after post-commit ledger errors, got: {}",
        out.events[2].injected_xml
    );

    assert_eq!(
        store.get_memory(ids[0]).unwrap().unwrap().state,
        "superseded"
    );
    assert_eq!(
        store.get_memory(ids[1]).unwrap().unwrap().state,
        "superseded"
    );
    assert_eq!(
        store.get_memory(ids[2]).unwrap().unwrap().state,
        "active",
        "3rd record must remain active because cap=2 still holds"
    );

    // Outbox must retain both committed-but-unflushed retire receipts across the ledger outage.
    assert_eq!(store.pending_outbox_receipts().unwrap().len(), 2);

    let _ = std::fs::remove_dir(&lock_path);

    // Reconcile heals TurnLedger durably and is idempotent on repeat calls.
    let mut healed_ledger = mindfall::ledger::TurnLedger::open(dir.path(), None).unwrap();
    assert_eq!(
        store
            .reconcile_turn_ledger_outbox(&mut healed_ledger)
            .unwrap(),
        2
    );
    assert!(store.pending_outbox_receipts().unwrap().is_empty());
    assert_eq!(
        store
            .reconcile_turn_ledger_outbox(&mut healed_ledger)
            .unwrap(),
        0
    );
    let (rep, head_ok) =
        mindfall::ledger::TurnLedger::verify_existing_dir(dir.path(), None).unwrap();
    assert!(head_ok);
    assert_eq!(rep.entries_verified, 2);
}

#[test]
fn p13_atomic_outbox_write_and_hmac_crash_recovery() {
    use mindfall::capability::CapabilityKey;
    use mindfall::ledger::TurnLedger;
    use mindfall::store::OutboxReceipt;

    let dir = tempdir().unwrap();
    let key = CapabilityKey::from_bytes([0x42; 32]);
    let payload = br#"{"id":1,"note":"crash-safe"}"#.to_vec();
    let payload_sha256 = mindfall::memory_page::sha256_bytes_hex(&payload);

    {
        let store = MindfallStore::create(dir.path(), 16).unwrap();
        let id = store.try_next_memory_id().unwrap();
        let receipt = OutboxReceipt {
            outbox_id: 0,
            principal: "tenant:1".into(),
            turn_id: "crash_t1".into(),
            op_ordinal: 1,
            op_kind: "write".into(),
            payload_sha256: payload_sha256.clone(),
            canonical_payload: payload.clone(),
            model_version: "runtime".into(),
            policy_generation: 1,
            evidence_revisions: Vec::new(),
            outcome_json: r#"{"xml":"<mem_write_ok id=\"1\"/>"}"#.into(),
            recorded_at_ns: 500,
        };
        store
            .insert_memory_with_outbox(
                &MemoryInput {
                    id,
                    tenant_id: 1,
                    repo_id: 1,
                    state: "active".into(),
                    memory_kind: "note".into(),
                    origin_lineage_id: id,
                    symbol_path: "crash/item.md".into(),
                    content: "crash-safe".into(),
                    dense_vec: None,
                    sparse_terms: encode_boosted_sparse_terms("crash-safe", 2.5),
                    valid_from_ts: 500,
                    valid_to_ts: VALID_OPEN_END,
                    ingested_at: 500,
                    superseded_by: None,
                    trust_ring: Default::default(),
                },
                Some(&receipt),
            )
            .unwrap();
        // Simulated crash before TurnLedger flush: DB has memory + pending outbox row.
        assert_eq!(store.pending_outbox_receipts().unwrap().len(), 1);
    }

    // Reopen store and reconcile into a fresh HMAC-anchored TurnLedger.
    let store = MindfallStore::open(dir.path()).unwrap();
    assert_eq!(store.pending_outbox_receipts().unwrap().len(), 1);
    let mut ledger = TurnLedger::open(dir.path(), Some(key.clone())).unwrap();
    assert_eq!(store.reconcile_turn_ledger_outbox(&mut ledger).unwrap(), 1);
    assert!(store.pending_outbox_receipts().unwrap().is_empty());
    assert_eq!(store.reconcile_turn_ledger_outbox(&mut ledger).unwrap(), 0);

    let (rep, head_ok) = TurnLedger::verify_existing_dir(dir.path(), Some(key)).unwrap();
    assert!(head_ok);
    assert_eq!(rep.entries_verified, 1);
}

#[test]
fn p13_dedup_skips_outbox_and_collision_records_hint() {
    use mindfall::ledger::{TurnLedger, TURN_LEDGER_FILENAME};
    use std::sync::{atomic::AtomicU32, Arc, Mutex};

    let dir = tempdir().unwrap();
    let emb = Arc::new(HashEmbeddingProvider::new(16));
    let store = MindfallStore::create(dir.path(), 16).unwrap();
    let ledger = Arc::new(Mutex::new(TurnLedger::open(dir.path(), None).unwrap()));
    let ord = Arc::new(AtomicU32::new(0));
    let exec = ProtocolExecutor::new(
        &store,
        Some(emb),
        ProtocolContext {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 600,
            allow_mutations: true,
            dedup_on_write: true,
            ..Default::default()
        },
    )
    .with_turn_ledger(Some(ledger), "dedup_t1", Arc::clone(&ord));

    let first = exec
        .execute_span(r#"<mem_write kind="note" symbol="cfg/a.md">alpha</mem_write>"#)
        .unwrap();
    let first_id = match first {
        ProtocolOutcome::Write { id, .. } => id,
        other => panic!("expected Write, got {other:?}"),
    };
    assert_eq!(ord.load(std::sync::atomic::Ordering::Relaxed), 1);

    // Exact duplicate must NOT allocate op_ordinal or emit a new outbox/ledger entry.
    let dup = exec
        .execute_span(r#"<mem_write kind="note" symbol="cfg/a.md">alpha</mem_write>"#)
        .unwrap();
    match dup {
        ProtocolOutcome::Write { dedup_of, .. } => assert_eq!(dedup_of, Some(first_id)),
        other => panic!("expected duplicate Write, got {other:?}"),
    }
    assert_eq!(ord.load(std::sync::atomic::Ordering::Relaxed), 1);
    assert!(store.pending_outbox_receipts().unwrap().is_empty());

    // Colliding content on same (kind, symbol) MUST record the exact collision_hint XML.
    let col = exec
        .execute_span(r#"<mem_write kind="note" symbol="cfg/a.md">beta</mem_write>"#)
        .unwrap();
    match col {
        ProtocolOutcome::Write { collision_hint, .. } => {
            assert_eq!(collision_hint, Some(first_id))
        }
        other => panic!("expected colliding Write, got {other:?}"),
    }
    assert_eq!(ord.load(std::sync::atomic::Ordering::Relaxed), 2);
    assert!(store.pending_outbox_receipts().unwrap().is_empty());

    let (rep, head_ok) = TurnLedger::verify_existing_dir(dir.path(), None).unwrap();
    assert!(head_ok);
    assert_eq!(rep.entries_verified, 2);

    let raw = std::fs::read_to_string(dir.path().join(TURN_LEDGER_FILENAME)).unwrap();
    let last_line = raw.lines().last().unwrap();
    assert!(
        last_line.contains(&format!("collision_hint=\\\\\\\"existing_id={first_id}")),
        "expected collision_hint attribute in flushed ledger entry, got: {last_line}"
    );
}

#[test]
fn p13_append_before_head_recovery_and_digest_mismatch_fail_closed() {
    use mindfall::capability::CapabilityKey;
    use mindfall::ledger::{LedgerRecordInput, OpIdentity, TurnLedger, TURN_LEDGER_HEAD_FILENAME};
    use mindfall::store::OutboxReceipt;
    use std::fs;

    let dir = tempdir().unwrap();
    let key = CapabilityKey::from_bytes([0x55; 32]);
    let store = MindfallStore::create(dir.path(), 16).unwrap();

    // Seed entry 1 and snapshot its valid head (simulating head right before crash on entry 2).
    let mut l0 = TurnLedger::open(dir.path(), Some(key.clone())).unwrap();
    let e1_payload = br#"{"op":1}"#.to_vec();
    l0.record_or_replay(LedgerRecordInput {
        identity: OpIdentity {
            principal: "tenant:1".into(),
            turn_id: "rec_t".into(),
            op_ordinal: 1,
        },
        op_kind: "write".into(),
        canonical_payload: e1_payload,
        model_version: "runtime".into(),
        policy_generation: 1,
        evidence_revisions: vec![],
        outcome_json: "{}".into(),
        recorded_at_ns: 10,
    })
    .unwrap();
    let stale_head = fs::read_to_string(dir.path().join(TURN_LEDGER_HEAD_FILENAME)).unwrap();

    // Append entry 2 matching a committed pending outbox receipt, then roll back head file.
    let e2_payload = br#"{"op":2}"#.to_vec();
    let e2_sha = mindfall::memory_page::sha256_bytes_hex(&e2_payload);
    let receipt = OutboxReceipt {
        outbox_id: 0,
        principal: "tenant:1".into(),
        turn_id: "rec_t".into(),
        op_ordinal: 2,
        op_kind: "write".into(),
        payload_sha256: e2_sha,
        canonical_payload: e2_payload.clone(),
        model_version: "runtime".into(),
        policy_generation: 1,
        evidence_revisions: vec![],
        outcome_json: "{}".into(),
        recorded_at_ns: 20,
    };
    store
        .insert_memory_with_outbox(
            &MemoryInput {
                id: store.try_next_memory_id().unwrap(),
                tenant_id: 1,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "note".into(),
                origin_lineage_id: 1,
                symbol_path: "rec/2".into(),
                content: "rec2".into(),
                dense_vec: None,
                sparse_terms: encode_boosted_sparse_terms("rec2", 2.5),
                valid_from_ts: 20,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 20,
                superseded_by: None,
                trust_ring: Default::default(),
            },
            Some(&receipt),
        )
        .unwrap();
    l0.record_or_replay(receipt.clone().into_ledger_input())
        .unwrap();
    fs::write(dir.path().join(TURN_LEDGER_HEAD_FILENAME), &stale_head).unwrap();

    // Strict open & verify MUST still reject the stale head.
    assert!(TurnLedger::verify_existing_dir(dir.path(), Some(key.clone())).is_err());
    // Unmatched pending list MUST fail closed.
    assert!(TurnLedger::open_and_recover(dir.path(), Some(key.clone()), &[]).is_err());
    // Matched pending outbox receipt heals the head cleanly and drains outbox.
    let mut recovered = TurnLedger::open_and_recover(
        dir.path(),
        Some(key.clone()),
        &[receipt.into_ledger_input()],
    )
    .unwrap();
    assert_eq!(
        store.reconcile_turn_ledger_outbox(&mut recovered).unwrap(),
        1
    );
    let (rep, head_ok) = TurnLedger::verify_existing_dir(dir.path(), Some(key.clone())).unwrap();
    assert!(head_ok);
    assert_eq!(rep.entries_verified, 2);

    // P1-02: corrupted stored payload_sha256 MUST fail closed on reconcile.
    let bad_dir = tempdir().unwrap();
    let bad_store = MindfallStore::create(bad_dir.path(), 16).unwrap();
    let bad_receipt = OutboxReceipt {
        outbox_id: 0,
        principal: "tenant:1".into(),
        turn_id: "bad_t".into(),
        op_ordinal: 1,
        op_kind: "write".into(),
        payload_sha256: "00".repeat(32),
        canonical_payload: b"tampered".to_vec(),
        model_version: "runtime".into(),
        policy_generation: 1,
        evidence_revisions: vec![],
        outcome_json: "{}".into(),
        recorded_at_ns: 30,
    };
    bad_store
        .insert_memory_with_outbox(
            &MemoryInput {
                id: bad_store.try_next_memory_id().unwrap(),
                tenant_id: 1,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "note".into(),
                origin_lineage_id: 1,
                symbol_path: "bad/1".into(),
                content: "bad".into(),
                dense_vec: None,
                sparse_terms: encode_boosted_sparse_terms("bad", 2.5),
                valid_from_ts: 30,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 30,
                superseded_by: None,
                trust_ring: Default::default(),
            },
            Some(&bad_receipt),
        )
        .unwrap();
    let mut bad_ledger = TurnLedger::open(bad_dir.path(), None).unwrap();
    assert!(bad_store
        .reconcile_turn_ledger_outbox(&mut bad_ledger)
        .is_err());
    assert_eq!(bad_store.pending_outbox_receipts().unwrap().len(), 1);
}

#[test]
fn p2_01_02_outbox_id_allocated_in_mutation_lock_and_untrusted_principal_fails_closed() {
    use mindfall::error::MindfallError;
    use mindfall::store::OutboxReceipt;
    use mongreldb_core::auth::Permission;
    use sha2::{Digest, Sha256};

    let make_deferred_receipt = |turn: &str, ord: u32, kind: &str, payload: &[u8]| {
        let mut h = Sha256::new();
        h.update(payload);
        let digest = h.finalize();
        let mut sha = String::with_capacity(64);
        for b in digest {
            sha.push_str(&format!("{b:02x}"));
        }
        OutboxReceipt {
            outbox_id: 0, // allocated strictly inside mutation_lock (P2-01)
            principal: "tenant:1".into(),
            turn_id: turn.into(),
            op_ordinal: ord,
            op_kind: kind.into(),
            payload_sha256: sha,
            canonical_payload: payload.to_vec(),
            model_version: "runtime".into(),
            policy_generation: 1,
            evidence_revisions: vec![],
            outcome_json: "{}".into(),
            recorded_at_ns: 100 + i64::from(ord),
        }
    };

    let dir = tempdir().unwrap();
    let store = MindfallStore::create_with_credentials(dir.path(), 16, "admin", "pw").unwrap();
    let m1 = MemoryInput {
        id: 1,
        tenant_id: 1,
        repo_id: 1,
        state: "active".into(),
        memory_kind: "note".into(),
        origin_lineage_id: 1,
        symbol_path: "p2/sym".into(),
        content: "v1".into(),
        dense_vec: None,
        sparse_terms: encode_boosted_sparse_terms("v1", 2.5),
        valid_from_ts: 100,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: 100,
        superseded_by: None,
        trust_ring: Default::default(),
    };
    store
        .insert_memory_with_outbox(&m1, Some(&make_deferred_receipt("t1", 1, "write", b"w1")))
        .unwrap();
    let mut m2 = m1.clone();
    m2.id = 2;
    m2.content = "v2".into();
    store
        .supersede_memory_with_outbox(
            1,
            &m2,
            110,
            Some(&make_deferred_receipt("t1", 2, "supersede", b"s2")),
        )
        .unwrap();
    store
        .retire_memory_with_outbox(
            2,
            120,
            Some(&make_deferred_receipt("t1", 3, "retire", b"r3")),
        )
        .unwrap();

    let pending = store.pending_outbox_receipts().unwrap();
    let ids: Vec<i64> = pending.iter().map(|r| r.outbox_id).collect();
    assert_eq!(ids, vec![1, 2, 3], "outbox IDs must be strictly monotonic");

    // P2-02: create a principal with read-only access to `memories` and NO access to `turn_ledger_outbox`.
    store.db().create_user("reader", "reader_pw").unwrap();
    store.db().create_role("mem_reader").unwrap();
    store
        .db()
        .grant_permission(
            "mem_reader",
            Permission::Select {
                table: "memories".into(),
            },
        )
        .unwrap();
    store.db().grant_role("reader", "mem_reader").unwrap();
    drop(store);

    let ro_store = MindfallStore::open_with_credentials(dir.path(), "reader", "reader_pw").unwrap();
    assert!(matches!(
        ro_store.try_next_outbox_id(),
        Err(MindfallError::Authorization(_))
    ));
    let blocked = ro_store.insert_memory_with_outbox(
        &MemoryInput {
            id: 9,
            tenant_id: 1,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "note".into(),
            origin_lineage_id: 9,
            symbol_path: "p2/blocked".into(),
            content: "blocked".into(),
            dense_vec: None,
            sparse_terms: encode_boosted_sparse_terms("blocked", 2.5),
            valid_from_ts: 200,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 200,
            superseded_by: None,
            trust_ring: Default::default(),
        },
        Some(&make_deferred_receipt("t2", 1, "write", b"wb")),
    );
    assert!(matches!(blocked, Err(MindfallError::Authorization(_))));
    drop(ro_store);

    // R9 P1-02: non-zero caller-supplied outbox_id must be rejected fail-closed.
    let admin_store = MindfallStore::open_with_credentials(dir.path(), "admin", "pw").unwrap();
    let mut explicit = make_deferred_receipt("t3", 1, "write", b"explicit");
    explicit.outbox_id = 42;
    let err = admin_store.insert_memory_with_outbox(
        &MemoryInput {
            id: 10,
            tenant_id: 1,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "note".into(),
            origin_lineage_id: 10,
            symbol_path: "p2/explicit".into(),
            content: "explicit".into(),
            dense_vec: None,
            sparse_terms: encode_boosted_sparse_terms("explicit", 2.5),
            valid_from_ts: 210,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 210,
            superseded_by: None,
            trust_ring: Default::default(),
        },
        Some(&explicit),
    );
    assert!(matches!(err, Err(MindfallError::Validation(_))));
}
