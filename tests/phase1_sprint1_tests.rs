use std::fs;
use std::sync::Arc;

use mindfall::capability::CapabilityKey;
use mindfall::error::MindfallError;
use mindfall::ledger::{LedgerDecision, LedgerRecordInput, OpIdentity, TurnLedger};
use mindfall::protocol::{CitedHit, ProtocolOutcome, QueryMode};
use mindfall::runtime::{
    HashEmbeddingProvider, LlamaBackend, LlamaToken, MindfallRuntime, RuntimeConfig,
    ScriptedLlamaBackend,
};
use mindfall::schema::VALID_OPEN_END;
use mindfall::session::{ReuseDecision, SessionKey, SessionStore};
use mindfall::store::{MemoryInput, MindfallStore, ID_SEQ_FILENAME};
use mindfall::tokenizer::encode_boosted_sparse_terms;
use mindfall::verifier::{
    verify_answer, CitationAllowlistTrie, TurnEvidenceMap, VerificationOutcome, VerifierPolicy,
};
use tempfile::tempdir;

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
fn p11_durable_id_allocation_reopen_corrupt_sidecar_and_rowid_cache() {
    let dir = tempdir().unwrap();
    let emb = HashEmbeddingProvider::new(16);
    let seq_path = dir.path().join(ID_SEQ_FILENAME);

    let first_id;
    let after_reopen_id;
    {
        let store = MindfallStore::create(dir.path(), 16).unwrap();
        assert!(seq_path.exists());

        // Non-positive ID rejected fail-closed.
        assert!(store
            .insert_memory(&make_input(0, "bad", "bad", &emb))
            .is_err());

        first_id = store.next_memory_id();
        store
            .insert_memory(&make_input(first_id, "src/a.rs", "alpha_body", &emb))
            .unwrap();

        // Populate and verify RowId cache hit + invalidation on retire.
        let (_, fb0) = store.row_id_cache_stats();
        assert!(store.get_memory(first_id).unwrap().is_some());
        let (h1, fb1) = store.row_id_cache_stats();
        assert_eq!(fb1, fb0 + 1);
        assert!(store.get_memory(first_id).unwrap().is_some());
        let (h2, fb2) = store.row_id_cache_stats();
        assert_eq!(h2, h1 + 1);
        assert_eq!(fb2, fb1);

        store.retire_memory(first_id, 200).unwrap();
        let _ = store.get_memory(first_id).unwrap();
        let (_, fb3) = store.row_id_cache_stats();
        assert_eq!(fb3, fb2 + 1);

        // Advance past the 64-stride lease boundary cleanly.
        let mut last = first_id;
        for _ in 0..70 {
            last = store.try_next_memory_id().unwrap();
        }
        assert!(last > 64);
    }

    // Reopen must resume monotonically past previous lease without duplicates.
    {
        let reopened = MindfallStore::open(dir.path()).unwrap();
        after_reopen_id = reopened.try_next_memory_id().unwrap();
        assert!(after_reopen_id > 71);
    }

    // Corrupt sidecar must fail closed on open.
    fs::write(&seq_path, "{corrupt json").unwrap();
    assert!(MindfallStore::open(dir.path()).is_err());

    // Overflow sidecar must fail closed on open.
    fs::write(
        &seq_path,
        format!(
            r#"{{"next_id": {}, "allocated_until": {}}}"#,
            i64::MAX,
            i64::MAX
        ),
    )
    .unwrap();
    let err = MindfallStore::open(dir.path())
        .err()
        .expect("overflow error");
    assert!(matches!(err, MindfallError::Validation(_)));
}

/// Custom backend that injects a concurrent external write into `store` right after
/// the first `<mem_result>` is fed into the KV cache.
struct ConcurrentWriteBackend {
    tokens: Vec<LlamaToken>,
    cursor: usize,
    kv_pos: usize,
    store: Arc<MindfallStore>,
    emb: Arc<HashEmbeddingProvider>,
    injected_external: bool,
    injected_xmls: Vec<String>,
}

impl LlamaBackend for ConcurrentWriteBackend {
    fn tokenize(&self, text: &str, _add_special: bool) -> mindfall::Result<Vec<LlamaToken>> {
        Ok(text.chars().map(|c| (c as i32) + 1).collect())
    }
    fn detokenize(&self, token: LlamaToken) -> mindfall::Result<String> {
        Ok(char::from_u32((token - 1) as u32).unwrap().to_string())
    }
    fn ingest_tokens(&mut self, tokens: &[LlamaToken]) -> mindfall::Result<()> {
        self.kv_pos += tokens.len();
        let text: String = tokens
            .iter()
            .filter_map(|&t| char::from_u32((t - 1) as u32))
            .collect();
        if text.contains("<mem_result") {
            self.injected_xmls.push(text);
            if !self.injected_external {
                self.injected_external = true;
                let id2 = self.store.next_memory_id();
                self.store
                    .insert_memory(&make_input(
                        id2,
                        "src/ext.rs",
                        "shared_snap_token external_late_write",
                        &self.emb,
                    ))
                    .unwrap();
            }
        }
        Ok(())
    }
    fn sample_next_token(&mut self) -> mindfall::Result<Option<LlamaToken>> {
        if self.cursor >= self.tokens.len() {
            return Ok(None);
        }
        let tok = self.tokens[self.cursor];
        self.cursor += 1;
        Ok(Some(tok))
    }
    fn kv_position(&self) -> usize {
        self.kv_pos
    }
    fn reset_kv(&mut self) -> mindfall::Result<()> {
        self.cursor = 0;
        self.kv_pos = 0;
        Ok(())
    }
}

#[test]
fn p12_turn_snapshot_isolates_external_writes_and_allows_ryow() {
    let dir = tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path(), 16).unwrap());
    let emb = Arc::new(HashEmbeddingProvider::new(16));
    let id1 = store.next_memory_id();
    store
        .insert_memory(&make_input(
            id1,
            "src/init.rs",
            "shared_snap_token initial_row",
            &emb,
        ))
        .unwrap();

    // Two exact queries in one turn; external writer inserts doc 2 after hop 1.
    let script = r#"<mem_query mode="exact">shared_snap_token</mem_query><mem_query mode="exact">shared_snap_token</mem_query>Done [mem:1]."#;
    let backend = ConcurrentWriteBackend {
        tokens: script.chars().map(|c| (c as i32) + 1).collect(),
        cursor: 0,
        kv_pos: 0,
        store: Arc::clone(&store),
        emb: Arc::clone(&emb),
        injected_external: false,
        injected_xmls: Vec::new(),
    };
    let mut rt = MindfallRuntime::new(
        Arc::clone(&store),
        backend,
        Some(emb.clone() as Arc<dyn mongreldb_core::EmbeddingProvider>),
        RuntimeConfig {
            default_query_limit: 10,
            ..Default::default()
        },
    );
    let out = rt.run_turn("check shared_snap_token").unwrap();
    assert_eq!(out.events.len(), 2);
    for ev in &out.events {
        match ev.outcome.as_ref().unwrap() {
            ProtocolOutcome::Query { mode, hits, .. } => {
                assert_eq!(*mode, QueryMode::Exact);
                assert_eq!(
                    hits.len(),
                    1,
                    "external write must not leak into pinned turn snapshot"
                );
                assert_eq!(hits[0].id, id1);
            }
            other => panic!("unexpected outcome: {other:?}"),
        }
    }

    // Outside the turn, latest head sees both docs.
    let latest = store
        .find_exact_fm_candidates(1, Some(1), None, None, "shared_snap_token")
        .unwrap();
    assert_eq!(latest.len(), 2);

    // Explicit read-your-committed-write after an in-turn <mem_write>.
    let ryow_script = r#"<mem_write kind="note" symbol="ryow_sym">ryow_unique_marker</mem_write><mem_query mode="exact">ryow_unique_marker</mem_query>Saved."#;
    let mut ryow_rt = MindfallRuntime::new(
        Arc::clone(&store),
        ScriptedLlamaBackend::from_script(ryow_script),
        Some(emb as Arc<dyn mongreldb_core::EmbeddingProvider>),
        RuntimeConfig {
            allow_mutations: true,
            ..Default::default()
        },
    );
    let ryow_out = ryow_rt.run_turn("save ryow").unwrap();
    assert_eq!(ryow_out.events.len(), 2);
    match ryow_out.events[1].outcome.as_ref().unwrap() {
        ProtocolOutcome::Query { hits, .. } => {
            assert_eq!(hits.len(), 1, "in-turn write must be visible on next hop");
            assert!(hits[0].content.contains("ryow_unique_marker"));
        }
        other => panic!("unexpected RYOW outcome: {other:?}"),
    }
}

#[test]
fn p13_turn_ledger_idempotent_replay_conflict_and_tamper_detection() {
    let dir = tempdir().unwrap();
    let key = CapabilityKey::from_bytes([0x42u8; 32]);
    let mut ledger = TurnLedger::open(dir.path(), Some(key.clone())).unwrap();

    let id1 = OpIdentity {
        principal: "alice".into(),
        turn_id: "t1".into(),
        op_ordinal: 0,
    };
    let input1 = LedgerRecordInput {
        identity: id1.clone(),
        op_kind: "mem_write".into(),
        canonical_payload: b"payload_v1".to_vec(),
        model_version: "v4.1".into(),
        policy_generation: 1,
        evidence_revisions: vec![(10, 100)],
        outcome_json: r#"{"id":10}"#.into(),
        recorded_at_ns: 1_000,
    };
    let rec1 = match ledger.record_or_replay(input1.clone()).unwrap() {
        LedgerDecision::Recorded(e) => e,
        other => panic!("expected Recorded, got {other:?}"),
    };
    assert_eq!(rec1.seq, 1);

    // Identical retry replays exact original receipt without appending.
    let rep1 = match ledger.record_or_replay(input1.clone()).unwrap() {
        LedgerDecision::Replayed(e) => e,
        other => panic!("expected Replayed, got {other:?}"),
    };
    assert_eq!(rep1, rec1);
    assert_eq!(ledger.last_seq(), 1);

    // Different payload under same identity is rejected.
    let mut conflict = input1;
    conflict.canonical_payload = b"payload_DIFFERENT".to_vec();
    assert!(ledger.record_or_replay(conflict).is_err());

    // Record second entry and verify clean reopen.
    let input2 = LedgerRecordInput {
        identity: OpIdentity {
            principal: "alice".into(),
            turn_id: "t1".into(),
            op_ordinal: 1,
        },
        op_kind: "mem_query".into(),
        canonical_payload: b"q_payload".to_vec(),
        model_version: "v4.1".into(),
        policy_generation: 1,
        evidence_revisions: vec![(10, 100)],
        outcome_json: r#"{"hits":1}"#.into(),
        recorded_at_ns: 1_001,
    };
    ledger.record_or_replay(input2).unwrap();
    let ledger_path = ledger.ledger_path();
    let head_path = ledger.head_path();
    drop(ledger);

    let reopened = TurnLedger::open(dir.path(), Some(key.clone())).unwrap();
    let rep = reopened.verify_chain().unwrap();
    assert_eq!(rep.entries_verified, 2);

    // 1. Tamper with entry byte (actually mutate persisted op_kind inside JSONL).
    let orig_log = fs::read_to_string(&ledger_path).unwrap();
    let orig_head = fs::read_to_string(&head_path).unwrap();
    let tampered_log = orig_log.replacen("mem_write", "mem_hijck", 1);
    assert_ne!(tampered_log, orig_log, "tamper edit must alter ledger file");
    fs::write(&ledger_path, tampered_log).unwrap();
    assert!(reopened.verify_chain().is_err());
    assert!(TurnLedger::open(dir.path(), Some(key.clone())).is_err());

    // 2. Truncate last entry (head mismatch).
    let first_line = orig_log.lines().next().unwrap();
    fs::write(&ledger_path, format!("{first_line}\n")).unwrap();
    assert!(reopened.verify_chain().is_err());

    // 3. Restore log, tamper HMAC anchor in head file.
    fs::write(&ledger_path, &orig_log).unwrap();
    fs::write(
        &head_path,
        orig_head.replace("anchor_tag_hex\": \"", "anchor_tag_hex\": \"ff"),
    )
    .unwrap();
    assert!(reopened.verify_chain().is_err());
}

#[test]
fn p14_session_store_isolation_warm_cold_ttl_lru_and_policy() {
    let mut store = SessionStore::new(2, 10_000);
    let alice = SessionKey {
        principal: "alice".into(),
        conversation_id: "c1".into(),
    };
    let bob = SessionKey {
        principal: "bob".into(),
        conversation_id: "c1".into(),
    };
    let msgs_t1 = vec![
        ("system".into(), "sys".into()),
        ("user".into(), "hello".into()),
    ];
    assert!(matches!(
        store.prepare_turn(&alice, &msgs_t1, "m1", 1, 100),
        ReuseDecision::ColdMiss { .. }
    ));
    let t1 = store.record_turn_completion(
        alice.clone(),
        &msgs_t1,
        vec![(1, 10)],
        "m1".into(),
        1,
        42,
        100,
    );
    assert_eq!(t1, 1);

    // Warm hit on matching continuation.
    let mut msgs_t2 = msgs_t1.clone();
    msgs_t2.push(("assistant".into(), "hi".into()));
    msgs_t2.push(("user".into(), "follow up".into()));
    assert_eq!(
        store.prepare_turn(&alice, &msgs_t2, "m1", 1, 200),
        ReuseDecision::WarmHit {
            turn_number: 2,
            matched_prefix_messages: 2,
        }
    );

    // Cross-principal same conversation ID must miss.
    assert!(matches!(
        store.prepare_turn(&bob, &msgs_t2, "m1", 1, 200),
        ReuseDecision::ColdMiss {
            reason: "session_not_found"
        }
    ));

    // Diverged history must miss.
    let diverged = vec![
        ("system".into(), "sys".into()),
        ("user".into(), "DIFFERENT".into()),
    ];
    assert!(matches!(
        store.prepare_turn(&alice, &diverged, "m1", 1, 250),
        ReuseDecision::ColdMiss {
            reason: "history_prefix_diverged"
        }
    ));

    // Truncated history must miss.
    let short = vec![("system".into(), "sys".into())];
    assert!(matches!(
        store.prepare_turn(&alice, &short, "m1", 1, 250),
        ReuseDecision::ColdMiss {
            reason: "history_truncated_or_rewound"
        }
    ));

    // LRU eviction with max_sessions=2.
    store.record_turn_completion(bob.clone(), &msgs_t1, vec![], "m1".into(), 1, 10, 300);
    let carol = SessionKey {
        principal: "carol".into(),
        conversation_id: "c3".into(),
    };
    store.record_turn_completion(carol.clone(), &msgs_t1, vec![], "m1".into(), 1, 10, 400);
    assert_eq!(store.len(), 2);
    assert!(matches!(
        store.prepare_turn(&alice, &msgs_t1, "m1", 1, 500),
        ReuseDecision::ColdMiss { .. }
    ));

    // Policy generation invalidation clears mismatched sessions.
    store.invalidate_policy_generation(2);
    assert!(store.is_empty());

    // TTL expiry evicts stale entries.
    store.record_turn_completion(carol.clone(), &msgs_t1, vec![], "m1".into(), 2, 10, 1_000);
    assert!(matches!(
        store.prepare_turn(&carol, &msgs_t1, "m1", 2, 20_000),
        ReuseDecision::ColdMiss { .. }
    ));
}

fn hit(id: i64, sym: &str, content: &str) -> CitedHit {
    CitedHit {
        id,
        state: "active".into(),
        memory_kind: "code".into(),
        symbol_path: sym.into(),
        repo_id: 1,
        valid_from_ts: 100,
        valid_to_ts: VALID_OPEN_END,
        trust_ring: Default::default(),
        score: 1.0,
        content: content.into(),
        neighbors: Vec::new(),
        graph_summary: None,
    }
}

#[test]
fn p15_p16_verifier_aliases_repair_precision_and_latency() {
    let mut ev = TurnEvidenceMap::new();
    ev.register_hits(&[hit(
        10,
        "src/protocol.rs::apply_staged_txn_writes",
        "port 5432 hash deadbeef01 executes apply_staged_txn_writes alpha_unique_fn beta_tie_aa beta_tie_bb",
    )]);
    ev.register_hits(&[hit(
        20,
        "src/cfg.rs::default_timeout_ms",
        "default_timeout_ms = 30000",
    )]);
    // Re-registering existing hit must NOT recycle/advance alias.
    ev.register_hits(&[hit(10, "dup", "dup")]);
    assert_eq!(ev.len(), 2);
    assert_eq!(
        ev.resolve_aliases_in_text("See [1] and [2] (not [9])."),
        "See [mem:10] and [mem:20] (not [9])."
    );

    let policy = VerifierPolicy::default();

    // Valid ordinal citation & exact claim passes fast (< 2 ms).
    let ok_rep = verify_answer("Calls `apply_staged_txn_writes` [1].", &ev, &policy);
    assert_eq!(ok_rep.outcome, VerificationOutcome::Verified);
    assert_eq!(ok_rep.resolved_citations, vec![10]);
    let max_us = if cfg!(debug_assertions) {
        10_000
    } else {
        2_000
    };
    assert!(
        ok_rep.elapsed_us < max_us,
        "elapsed_us={} (budget={max_us})",
        ok_rep.elapsed_us
    );

    // Hallucinated [mem:999] and invalid alias [9] fail closed.
    let hal = verify_answer("See [mem:999] and [9].", &ev, &policy);
    assert!(matches!(
        hal.outcome,
        VerificationOutcome::Unsupported { .. }
    ));

    // Uncited answer with presented evidence fails; [mem:none] abstention passes.
    let uncited = verify_answer("It uses a timeout.", &ev, &policy);
    assert!(matches!(
        uncited.outcome,
        VerificationOutcome::Unsupported { .. }
    ));
    let abst = verify_answer("Insufficient evidence [mem:none].", &ev, &policy);
    assert_eq!(abst.outcome, VerificationOutcome::Verified);

    // Refuse auto-repair on numbers, hex hashes, and ambiguous equidistant ties.
    for risky in ["`5433`", "`deadbeef02`", "`beta_tie_cc`"] {
        let rep = verify_answer(&format!("Value is {risky} [1]."), &ev, &policy);
        assert!(
            matches!(rep.outcome, VerificationOutcome::Unsupported { .. }),
            "must NOT auto-repair risky token {risky}: {rep:?}"
        );
    }

    // 20-case unambiguous identifier typo repair matrix (target precision >= 0.90).
    let cases = [
        ("apply_staged_txn_writex", "apply_staged_txn_writes"),
        ("apply_staged_txn_write", "apply_staged_txn_writes"),
        ("apply_stagd_txn_writes", "apply_staged_txn_writes"),
        ("aply_staged_txn_writes", "apply_staged_txn_writes"),
        ("apply_staged_txm_writes", "apply_staged_txn_writes"),
        ("apply_staged_txn_wrtes", "apply_staged_txn_writes"),
        ("apply_staged_txn_writess", "apply_staged_txn_writes"),
        ("apply_staged_txn_writs", "apply_staged_txn_writes"),
        ("apply_stagex_txn_writes", "apply_staged_txn_writes"),
        ("apply_stged_txn_writes", "apply_staged_txn_writes"),
        ("default_timeout_mss", "default_timeout_ms"),
        ("default_timeout_m", "default_timeout_ms"),
        ("default_timout_ms", "default_timeout_ms"),
        ("default_timeou_ms", "default_timeout_ms"),
        ("default_timeot_ms", "default_timeout_ms"),
        ("defalt_timeout_ms", "default_timeout_ms"),
        ("defualt_timeout_ms", "default_timeout_ms"),
        ("alpha_unique_f", "alpha_unique_fn"),
        ("alpha_unique_fnn", "alpha_unique_fn"),
        ("alpha_uniq_fn", "alpha_unique_fn"),
    ];
    let mut correct = 0usize;
    for (typo, expected) in cases {
        let rep = verify_answer(&format!("Calls `{typo}` [1]."), &ev, &policy);
        if let VerificationOutcome::Repairable { repairs, .. } = rep.outcome {
            if repairs.len() == 1 && repairs[0].replacement == expected {
                correct += 1;
            }
        }
    }
    let precision = (correct as f64) / (cases.len() as f64);
    assert!(
        precision >= 0.90,
        "typo repair precision {precision:.2} below 0.90 ({correct}/{})",
        cases.len()
    );

    // End-to-end runtime integration check with aliases + verifier enabled.
    let dir = tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path(), 16).unwrap());
    let emb = Arc::new(HashEmbeddingProvider::new(16));
    let id1 = store.next_memory_id();
    store
        .insert_memory(&make_input(id1, "src/lib.rs", "unique_runtime_tok", &emb))
        .unwrap();
    let script =
        r#"<mem_query mode="exact">unique_runtime_tok</mem_query>Uses `unique_runtime_tok` [1]."#;
    let mut rt = MindfallRuntime::new(
        store,
        ScriptedLlamaBackend::from_script(script),
        Some(emb as Arc<dyn mongreldb_core::EmbeddingProvider>),
        RuntimeConfig {
            enable_ordinal_aliases: true,
            verify_post_generation: true,
            ..Default::default()
        },
    );
    let out = rt.run_turn("find unique_runtime_tok").unwrap();
    assert_eq!(out.alias_map.get(&1), Some(&id1));
    assert!(out.full_transcript.contains(&format!("[1] [mem:{id1} ")));
    assert_eq!(
        out.verification.unwrap().outcome,
        VerificationOutcome::Verified
    );
}

#[test]
fn p12_native_0704_snapshot_pinned_apis_and_point_lookup_isolation() {
    use mindfall::schema::{mem_col, MEMORIES_TABLE};
    use mindfall::store::MindfallSearch;
    use mongreldb_core::query::{Condition, Query};

    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 16).unwrap();
    let emb = HashEmbeddingProvider::new(16);

    let id1 = store.next_memory_id();
    store
        .insert_memory(&make_input(
            id1,
            "src/before.rs",
            "snap_alpha_visible_token",
            &emb,
        ))
        .unwrap();

    // Capture RowId of id1 before pinning snapshot.
    let q_all = Query {
        conditions: vec![Condition::BitmapEq {
            column_id: mem_col::TENANT_ID,
            value: 1i64.to_be_bytes().to_vec(),
        }],
        limit: None,
        offset: 0,
    };
    let rows_before = store
        .query_for_current_principal_at(MEMORIES_TABLE, &q_all, None, None)
        .unwrap();
    assert_eq!(rows_before.len(), 1);
    let rid1 = rows_before[0].row_id;

    let pinned = store.begin_turn_snapshot();

    // Insert a second memory AFTER the snapshot is pinned.
    let id2 = store.next_memory_id();
    store
        .insert_memory(&make_input(
            id2,
            "src/after.rs",
            "snap_beta_future_token",
            &emb,
        ))
        .unwrap();
    let rows_latest = store
        .query_for_current_principal_at(MEMORIES_TABLE, &q_all, None, None)
        .unwrap();
    assert_eq!(rows_latest.len(), 2);
    let rid2 = rows_latest
        .iter()
        .find(|r| r.row_id != rid1)
        .expect("second row")
        .row_id;

    // 1. query_for_current_principal_at (0.70.4 native API) hides id2 at pinned snapshot.
    let rows_pinned = store
        .query_for_current_principal_at(MEMORIES_TABLE, &q_all, None, Some(pinned.snapshot()))
        .unwrap();
    assert_eq!(rows_pinned.len(), 1);
    assert_eq!(rows_pinned[0].row_id, rid1);

    // 2. get_memories_by_row_ids_at (O(|row_ids|) point lookup) returns only id1 at pinned snapshot.
    let by_rid_pinned = store
        .get_memories_by_row_ids_at(&[rid1, rid2, rid1], Some(pinned.snapshot()))
        .unwrap();
    assert_eq!(by_rid_pinned.len(), 1);
    assert!(by_rid_pinned.contains_key(&id1));
    assert!(!by_rid_pinned.contains_key(&id2));

    let by_rid_latest = store
        .get_memories_by_row_ids_at(&[rid1, rid2], None)
        .unwrap();
    assert_eq!(by_rid_latest.len(), 2);

    // 3. search_at and search_with_records_at (0.70.4 native API) hide id2 at pinned snapshot.
    let req = MindfallSearch {
        tenant_id: 1,
        repo_id: Some(1),
        dense_query: Some(emb.embed_one("snap_beta_future_token")),
        sparse_query: Some(encode_boosted_sparse_terms("snap_beta_future_token", 2.5)),
        limit: 5,
        candidate_k: 10,
        ..Default::default()
    };
    let hits_pinned = store.search_at(&req, Some(pinned.snapshot())).unwrap();
    assert_eq!(hits_pinned.len(), 1);
    assert_eq!(hits_pinned[0].row_id, rid1);

    let recs_pinned = store
        .search_with_records_at(&req, Some(pinned.snapshot()))
        .unwrap();
    assert_eq!(recs_pinned.len(), 1);
    assert_eq!(recs_pinned[0].0.id, id1);

    let recs_latest = store.search_with_records_at(&req, None).unwrap();
    assert_eq!(recs_latest.len(), 2);

    // 4. MemoryRecord::from_row fails closed if any authorization or temporal field is missing.
    use mindfall::store::MemoryRecord;
    for missing_col in [
        mem_col::TENANT_ID,
        mem_col::REPO_ID,
        mem_col::STATE,
        mem_col::VALID_FROM_TS,
        mem_col::VALID_TO_TS,
    ] {
        let mut incomplete = rows_pinned[0].clone();
        incomplete.columns.remove(&missing_col);
        assert!(
            MemoryRecord::from_row(&incomplete).is_none(),
            "from_row must return None when col {missing_col} is missing"
        );
    }
}

#[test]
fn r11_citation_allowlist_trie_constrains_and_audits_citations() {
    let trie = CitationAllowlistTrie::from_retained_ids(&[3, 42, 576]);
    assert!(trie.accepts_prefix("[mem:4"));
    assert!(trie.accepts_prefix("[mem:576]"));
    assert!(!trie.accepts_prefix("[mem:9"));
    assert!(!trie.accepts_prefix("[mem:42,"));
    assert!(trie.is_complete_valid("[mem:42]"));
    assert!(!trie.is_complete_valid("[mem:42, 576]"));
    assert!(!trie.is_complete_valid("[mem:999]"));

    let audit = trie.audit_answer_citations(
        "Use [mem:3] and [mem:42], not [mem:999], [mem:3, 42], or [mem:576",
    );
    assert_eq!(audit.valid_citations, vec![3, 42]);
    assert_eq!(audit.unauthorized_citations, vec![999]);
    assert_eq!(audit.malformed_count, 2);
}
