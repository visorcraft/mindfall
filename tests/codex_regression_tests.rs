use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::{Read as _, Write as _};
use std::net::TcpListener;
use std::sync::Arc;
use std::thread;

use mindfall::error::MindfallError;
use mindfall::ingest::{ingest_repo, sync_repo};
use mindfall::protocol::{ProtocolContext, ProtocolExecutor, ProtocolOutcome};
use mindfall::runtime::{
    HashEmbeddingProvider, LlamaBackend, MindfallRuntime, RuntimeConfig, ScriptedLlamaBackend,
    TriPiBackend, TriPiConfig, TriPiMode,
};
use mindfall::schema::VALID_OPEN_END;
use mindfall::store::{MemoryInput, MindfallSearch, MindfallStore};
use mindfall::tokenizer::{term_id, tokenize_code};
use tempfile::tempdir;

fn make_sparse(text: &str) -> Vec<(u32, f32)> {
    let mut counts: BTreeMap<u32, f32> = BTreeMap::new();
    for tok in tokenize_code(text) {
        *counts.entry(term_id(&tok)).or_insert(0.0) += 1.0;
    }
    counts.into_iter().collect()
}

fn make_input(
    id: i64,
    tenant_id: i64,
    repo_id: i64,
    symbol_path: &str,
    content: &str,
    emb: Vec<f32>,
    ts: i64,
) -> MemoryInput {
    MemoryInput {
        id,
        tenant_id,
        repo_id,
        state: "active".into(),
        memory_kind: "symbol".into(),
        origin_lineage_id: id,
        symbol_path: symbol_path.into(),
        content: content.into(),
        dense_vec: Some(emb),
        sparse_terms: make_sparse(content),
        valid_from_ts: ts,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: ts,
        superseded_by: None,
    }
}

#[test]
fn deleted_file_returns_zero_hits_across_dense_sparse_and_hybrid() {
    let repo_dir = tempdir().unwrap();
    let db_dir = tempdir().unwrap();
    let file_path = repo_dir.path().join("ephemeral.rs");
    fs::write(
        &file_path,
        "pub fn ephemeral_unique_symbol_xyz() -> i32 { 42 }\n",
    )
    .unwrap();

    let store = MindfallStore::create(db_dir.path(), 32).unwrap();
    let embedder = HashEmbeddingProvider::new(32);

    let rep1 = ingest_repo(&store, &embedder, repo_dir.path(), 1, 1, 1_000).unwrap();
    assert!(rep1.chunks_inserted >= 1);

    let q_emb = embedder.embed_one("ephemeral_unique_symbol_xyz");
    let q_sparse = make_sparse("ephemeral_unique_symbol_xyz");

    // Confirm retrievable before deletion.
    let before = store
        .search(&MindfallSearch {
            tenant_id: 1,
            repo_id: Some(1),
            dense_query: Some(q_emb.clone()),
            sparse_query: Some(q_sparse.clone()),
            limit: 10,
            candidate_k: 32,
            ..Default::default()
        })
        .unwrap();
    assert!(!before.is_empty());

    // Delete file and sync.
    fs::remove_file(&file_path).unwrap();
    let rep2 = sync_repo(&store, &embedder, repo_dir.path(), 1, 1, 2_000).unwrap();
    assert!(rep2.chunks_deleted >= 1);

    // Must return zero active hits across hybrid, sparse-only, and dense-only retrieval.
    let after_hybrid = store
        .search(&MindfallSearch {
            tenant_id: 1,
            repo_id: Some(1),
            dense_query: Some(q_emb.clone()),
            sparse_query: Some(q_sparse.clone()),
            limit: 10,
            candidate_k: 32,
            ..Default::default()
        })
        .unwrap();
    assert!(
        after_hybrid.is_empty(),
        "deleted file must not appear in hybrid search: {after_hybrid:?}"
    );

    let after_sparse = store
        .search(&MindfallSearch {
            tenant_id: 1,
            repo_id: Some(1),
            dense_query: None,
            sparse_query: Some(q_sparse),
            limit: 10,
            candidate_k: 32,
            ..Default::default()
        })
        .unwrap();
    assert!(
        after_sparse.is_empty(),
        "deleted file must not appear in sparse search"
    );

    let after_dense = store
        .search(&MindfallSearch {
            tenant_id: 1,
            repo_id: Some(1),
            dense_query: Some(q_emb),
            sparse_query: None,
            limit: 10,
            candidate_k: 32,
            ..Default::default()
        })
        .unwrap();
    assert!(
        after_dense.is_empty(),
        "deleted file must not appear in dense search"
    );
}

#[test]
fn temporal_boundary_is_single_revision_and_rejects_obsolete_head_supersede() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 16).unwrap();
    let embedder = HashEmbeddingProvider::new(16);

    let v1_id = store.next_memory_id();
    store
        .insert_memory(&make_input(
            v1_id,
            1,
            1,
            "src/net.rs::RETRY_BUDGET",
            "retry_budget is 3",
            embedder.embed_one("retry_budget is 3"),
            1_000,
        ))
        .unwrap();

    let v2_id = store.next_memory_id();
    store
        .supersede_memory(
            v1_id,
            &make_input(
                v2_id,
                1,
                1,
                "src/net.rs::RETRY_BUDGET",
                "retry_budget is 9",
                embedder.embed_one("retry_budget is 9"),
                2_000,
            ),
            2_000,
        )
        .unwrap();

    // Non-overlapping inclusive intervals: v1 valid [1000, 1999], v2 valid [2000, i64::MAX].
    let v1 = store.get_memory(v1_id).unwrap().unwrap();
    let v2 = store.get_memory(v2_id).unwrap().unwrap();
    assert_eq!(v1.valid_to_ts, 1_999);
    assert_eq!(v2.valid_from_ts, 2_000);

    let q_emb = embedder.embed_one("retry_budget");
    let q_sparse = make_sparse("retry_budget");

    let at_1999 = store
        .search(&MindfallSearch {
            tenant_id: 1,
            repo_id: Some(1),
            as_of_ts: Some(1_999),
            dense_query: Some(q_emb.clone()),
            sparse_query: Some(q_sparse.clone()),
            limit: 10,
            candidate_k: 32,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(at_1999.len(), 1);
    let at_1999_ids: Vec<i64> = store
        .db()
        .rows_for(mindfall::schema::MEMORIES_TABLE, None)
        .unwrap()
        .into_iter()
        .filter(|r| r.row_id == at_1999[0].row_id)
        .filter_map(|r| mindfall::store::MemoryRecord::from_row(&r).map(|m| m.id))
        .collect();
    assert_eq!(at_1999_ids, vec![v1_id]);

    let at_2000 = store
        .search(&MindfallSearch {
            tenant_id: 1,
            repo_id: Some(1),
            as_of_ts: Some(2_000),
            dense_query: Some(q_emb),
            sparse_query: Some(q_sparse),
            limit: 10,
            candidate_k: 32,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(at_2000.len(), 1);
    let at_2000_ids: Vec<i64> = store
        .db()
        .rows_for(mindfall::schema::MEMORIES_TABLE, None)
        .unwrap()
        .into_iter()
        .filter(|r| r.row_id == at_2000[0].row_id)
        .filter_map(|r| mindfall::store::MemoryRecord::from_row(&r).map(|m| m.id))
        .collect();
    assert_eq!(at_2000_ids, vec![v2_id]);

    // Attempting to supersede an already-superseded head must fail closed.
    let v3_id = store.next_memory_id();
    let err = store
        .supersede_memory(
            v1_id,
            &make_input(
                v3_id,
                1,
                1,
                "src/net.rs::RETRY_BUDGET",
                "retry_budget is 99",
                embedder.embed_one("retry_budget is 99"),
                3_000,
            ),
            3_000,
        )
        .unwrap_err();
    assert!(
        matches!(err, MindfallError::Validation(_)),
        "expected Validation error on obsolete head supersede, got {err:?}"
    );
}

#[test]
fn cross_repo_read_write_supersede_fail_closed() {
    let dir = tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path(), 16).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(16));

    let r1_id = store.next_memory_id();
    store
        .insert_memory(&make_input(
            r1_id,
            1,
            1,
            "r1::secret",
            "alpha_token_repo1",
            embedder.embed_one("alpha_token_repo1"),
            1_000,
        ))
        .unwrap();

    let r2_id = store.next_memory_id();
    store
        .insert_memory(&make_input(
            r2_id,
            1,
            2,
            "r2::secret",
            "beta_token_repo2",
            embedder.embed_one("beta_token_repo2"),
            1_000,
        ))
        .unwrap();

    let mut repo_map = BTreeMap::new();
    repo_map.insert("repo1".into(), 1);
    repo_map.insert("repo2".into(), 2);

    let ctx = ProtocolContext {
        tenant_id: 1,
        default_repo_id: 1,
        allowed_repos: Some(HashSet::from([1])),
        now_ns: 2_000,
        repo_map,
        ..Default::default()
    };
    let exec = ProtocolExecutor::new(&store, Some(embedder), ctx);

    // Omitted repo stays scoped to default_repo_id=1 and never leaks repo 2.
    let out = exec
        .execute_span("<mem_query mode=\"hybrid\">beta_token_repo2</mem_query>")
        .unwrap();
    match out {
        ProtocolOutcome::Query { hits, .. } => {
            assert!(
                hits.iter().all(|h| h.repo_id == 1),
                "omitted repo leaked repo 2: {hits:?}"
            );
        }
        other => panic!("expected Query outcome, got {other:?}"),
    }

    // Explicit unauthorized repo on query fails closed.
    let q_err = exec
        .execute_span("<mem_query mode=\"hybrid\" repo=\"repo2\">beta_token_repo2</mem_query>")
        .unwrap_err();
    assert!(matches!(q_err, MindfallError::Authorization(_)));

    // Explicit unauthorized repo on write fails closed.
    let w_err = exec
        .execute_span("<mem_write kind=\"note\" repo=\"repo2\">hijack</mem_write>")
        .unwrap_err();
    assert!(matches!(w_err, MindfallError::Authorization(_)));

    // Superseding a record belonging to unauthorized repo 2 fails closed.
    let s_err = exec
        .execute_span(&format!(
            "<mem_supersede id=\"{r2_id}\">hijack</mem_supersede>"
        ))
        .unwrap_err();
    assert!(matches!(s_err, MindfallError::Authorization(_)));

    // Authorized repo 1 supersede still works.
    let ok = exec
        .execute_span(&format!(
            "<mem_supersede id=\"{r1_id}\">alpha_updated</mem_supersede>"
        ))
        .unwrap();
    assert!(matches!(ok, ProtocolOutcome::Supersede { .. }));
}

#[test]
fn reset_backend_isolates_turns_and_wall_clock_is_monotonic() {
    let dir = tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path(), 16).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(16));

    let script = concat!(
        "<mem_write kind=\"note\" symbol=\"a\">first</mem_write>",
        "<mem_write kind=\"note\" symbol=\"b\">second</mem_write>"
    );
    let backend = ScriptedLlamaBackend::from_script(script);
    let mut rt = MindfallRuntime::new(
        Arc::clone(&store),
        backend,
        Some(embedder),
        RuntimeConfig {
            use_wall_clock: true,
            now_ns: 1_000,
            ..Default::default()
        },
    );

    let out1 = rt.run_turn("turn one").unwrap();
    assert_eq!(out1.events.len(), 2);
    assert!(rt.backend().kv_position() > 0);

    let m1 = store.get_memory(1).unwrap().unwrap();
    let m2 = store.get_memory(2).unwrap().unwrap();
    assert!(
        m2.valid_from_ts > m1.valid_from_ts,
        "wall-clock mutations must be strictly monotonic: {} vs {}",
        m1.valid_from_ts,
        m2.valid_from_ts
    );

    rt.reset_backend().unwrap();
    assert_eq!(rt.backend().kv_position(), 0);
    assert!(rt.backend().ingested_texts().is_empty());
}

#[test]
fn multibyte_utf8_round_trips_through_tripi_and_scripted_backends() {
    let unicode_msg = "café 🚀 日本語 — résumé";

    // 1. ScriptedLlamaBackend UTF-8 round-trip.
    let dir = tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path(), 16).unwrap());
    let script = format!(
        "<mem_write kind=\"note\" symbol=\"utf8\">{unicode_msg}</mem_write> Saved: {unicode_msg}"
    );
    let mut rt = MindfallRuntime::new(
        Arc::clone(&store),
        ScriptedLlamaBackend::from_script(&script),
        None,
        RuntimeConfig::default(),
    );
    let out = rt.run_turn(unicode_msg).unwrap();
    assert!(out.final_answer.contains(unicode_msg));
    let rec = store.get_memory(1).unwrap().unwrap();
    assert_eq!(rec.content, unicode_msg);

    // 2. TriPiBackend Server mode UTF-8 round-trip.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let reply_str = format!("Answer: {unicode_msg}");
    let srv = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buf = vec![0u8; 4096];
        let _ = stream.read(&mut buf);
        let body = serde_json::json!({ "choices": [{ "text": reply_str }] }).to_string();
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(resp.as_bytes()).unwrap();
    });

    let mut tripi = TriPiBackend::new(TriPiConfig {
        mode: TriPiMode::Server {
            host: "127.0.0.1".into(),
            port,
            model_name: "nemotron-bolt-e4b".into(),
        },
        drafter_path: None,
        drafter_k: None,
        mmproj_path: None,
        image_path: None,
        npu_cache_path: None,
        profile: None,
        max_tokens_per_step: 64,
        extra_cli_args: Vec::new(),
    });
    let toks = tripi.tokenize(unicode_msg, true).unwrap();
    tripi.ingest_tokens(&toks).unwrap();
    let mut out_text = String::new();
    while let Some(t) = tripi.sample_next_token().unwrap() {
        out_text.push_str(&tripi.detokenize(t).unwrap());
    }
    srv.join().unwrap();
    assert_eq!(out_text, format!("Answer: {unicode_msg}"));
}
