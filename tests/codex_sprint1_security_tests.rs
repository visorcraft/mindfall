use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use sha2::{Digest, Sha256};
use tempfile::tempdir;

use mindfall::batch_replay::{
    execute_batch_replay_request, execute_batch_replay_request_with_options_at_snapshot,
    BatchReplayOptions, BatchReplayRequest, BatchReplayResponse,
};
use mindfall::contracts::EmbedderFingerprint;
use mindfall::protocol::EvidenceFormat;
use mindfall::schema::VALID_OPEN_END;
use mindfall::store::{
    ConflictKind, MemoryInput, MemoryTrustRing, MindfallStore, RepoRegistration,
    EMBEDDER_FP_FILENAME, ID_SEQ_FILENAME,
};
use mindfall::tokenizer::encode_boosted_sparse_terms;
use mindfall::HashEmbeddingProvider;

#[allow(clippy::too_many_arguments)]
fn make_input(
    id: i64,
    tenant_id: i64,
    repo_id: i64,
    kind: &str,
    symbol_path: &str,
    content: &str,
    trust_ring: MemoryTrustRing,
    ts_ns: i64,
    emb: &HashEmbeddingProvider,
) -> MemoryInput {
    let vec = emb.embed_one(content);
    MemoryInput {
        id,
        tenant_id,
        repo_id,
        state: "active".into(),
        memory_kind: kind.into(),
        origin_lineage_id: id,
        symbol_path: symbol_path.into(),
        content: content.into(),
        dense_vec: Some(vec),
        sparse_terms: encode_boosted_sparse_terms(&format!("{symbol_path} {content}"), 2.0),
        valid_from_ts: ts_ns,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: ts_ns,
        superseded_by: None,
        trust_ring,
    }
}

fn normalize_response_for_indistinguishability(
    resp: &BatchReplayResponse,
    target_id: i64,
) -> String {
    let mut normalized = resp.clone();
    normalized.request_id = "<REQ>".to_string();
    normalized.latency_us = 0;
    if let Some(ref mut sim) = normalized.simulated_mutation {
        if sim.target_id == Some(target_id) {
            sim.target_id = Some(-1);
        }
        for c in &mut sim.conflicts {
            if c.existing_id == target_id {
                c.existing_id = -1;
            }
            c.detail = c
                .detail
                .replace(&format!("memory {target_id} "), "memory <TARGET_ID> ");
        }
    }
    serde_json::to_string(&normalized).expect("serialize BatchReplayResponse")
}

fn capture_tree_hashes(root: &Path) -> BTreeMap<PathBuf, (u64, String)> {
    fn walk(base: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, (u64, String)>) {
        let mut entries: Vec<_> = fs::read_dir(dir)
            .expect("read_dir")
            .map(|e| e.expect("dir entry"))
            .collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let path = entry.path();
            let rel = path.strip_prefix(base).expect("strip prefix").to_path_buf();
            let ft = entry.file_type().expect("file_type");
            if ft.is_dir() {
                out.insert(rel, (0, "<DIR>".to_string()));
                walk(base, &path, out);
            } else if ft.is_file() {
                let bytes = fs::read(&path).expect("read file bytes");
                let digest = Sha256::digest(&bytes);
                let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
                out.insert(rel, (bytes.len() as u64, hex));
            } else {
                panic!("unexpected non-regular entry: {}", path.display());
            }
        }
    }
    let mut map = BTreeMap::new();
    walk(root, root, &mut map);
    map
}

#[test]
fn p0_04_simulated_supersede_and_retire_never_disclose_foreign_tenant_or_repo_metadata() {
    let dir = tempdir().unwrap();
    let emb = Arc::new(HashEmbeddingProvider::new(32));
    let store = MindfallStore::create(dir.path(), 32).unwrap();

    // Own record in (tenant=1, repo=1).
    let id_own = store.next_memory_id();
    store
        .insert_memory(&make_input(
            id_own,
            1,
            1,
            "code",
            "own/visible_symbol",
            "own content",
            MemoryTrustRing::AssistantDerived,
            100,
            emb.as_ref(),
        ))
        .unwrap();

    // Foreign tenant (tenant=2, repo=1): active, superseded, and UserAsserted records.
    let id_t2_active = store.next_memory_id();
    store
        .insert_memory(&make_input(
            id_t2_active,
            2,
            1,
            "code",
            "secret_t2/active_symbol",
            "tenant 2 active secret",
            MemoryTrustRing::AssistantDerived,
            100,
            emb.as_ref(),
        ))
        .unwrap();

    let id_t2_superseded = store.next_memory_id();
    store
        .insert_memory(&make_input(
            id_t2_superseded,
            2,
            1,
            "code",
            "secret_t2/superseded_symbol",
            "tenant 2 old secret",
            MemoryTrustRing::AssistantDerived,
            100,
            emb.as_ref(),
        ))
        .unwrap();
    let id_t2_replacement = store.next_memory_id();
    let mut t2_rep = make_input(
        id_t2_replacement,
        2,
        1,
        "code",
        "secret_t2/superseded_symbol",
        "tenant 2 replacement secret",
        MemoryTrustRing::AssistantDerived,
        200,
        emb.as_ref(),
    );
    t2_rep.origin_lineage_id = id_t2_superseded;
    store
        .supersede_memory(id_t2_superseded, &t2_rep, 200)
        .unwrap();

    let id_t2_rule = store.next_memory_id();
    store
        .insert_memory(&make_input(
            id_t2_rule,
            2,
            1,
            "user_rule",
            "secret_t2/user_rule_symbol",
            "tenant 2 protected policy",
            MemoryTrustRing::UserAsserted,
            100,
            emb.as_ref(),
        ))
        .unwrap();

    // Foreign repository (tenant=1, repo=2): active, superseded, and UserAsserted records.
    let id_r2_active = store.next_memory_id();
    store
        .insert_memory(&make_input(
            id_r2_active,
            1,
            2,
            "code",
            "secret_r2/active_symbol",
            "repo 2 active secret",
            MemoryTrustRing::AssistantDerived,
            100,
            emb.as_ref(),
        ))
        .unwrap();

    let id_r2_superseded = store.next_memory_id();
    store
        .insert_memory(&make_input(
            id_r2_superseded,
            1,
            2,
            "code",
            "secret_r2/superseded_symbol",
            "repo 2 old secret",
            MemoryTrustRing::AssistantDerived,
            100,
            emb.as_ref(),
        ))
        .unwrap();
    let id_r2_replacement = store.next_memory_id();
    let mut r2_rep = make_input(
        id_r2_replacement,
        1,
        2,
        "code",
        "secret_r2/superseded_symbol",
        "repo 2 replacement secret",
        MemoryTrustRing::AssistantDerived,
        200,
        emb.as_ref(),
    );
    r2_rep.origin_lineage_id = id_r2_superseded;
    store
        .supersede_memory(id_r2_superseded, &r2_rep, 200)
        .unwrap();

    let id_r2_rule = store.next_memory_id();
    store
        .insert_memory(&make_input(
            id_r2_rule,
            1,
            2,
            "user_rule",
            "secret_r2/user_rule_symbol",
            "repo 2 protected policy",
            MemoryTrustRing::UserAsserted,
            100,
            emb.as_ref(),
        ))
        .unwrap();

    let missing_id = 999_999i64;
    let out_of_scope_ids = [
        ("t2_active", id_t2_active),
        ("t2_superseded", id_t2_superseded),
        ("t2_rule", id_t2_rule),
        ("r2_active", id_r2_active),
        ("r2_superseded", id_r2_superseded),
        ("r2_rule", id_r2_rule),
    ];
    let forbidden_substrings = [
        "secret_t2",
        "secret_r2",
        "active_symbol",
        "superseded_symbol",
        "user_rule_symbol",
        "superseded_by",
        "state='",
        "user_asserted",
        "TrustRingViolation",
        "different tenant",
        "not active in scope",
    ];

    let run_sim = |req_id: &str, span_xml: String| -> BatchReplayResponse {
        execute_batch_replay_request(
            &store,
            Some(emb.clone()),
            None,
            1,
            1,
            500,
            EvidenceFormat::Full,
            false,
            &BatchReplayRequest {
                request_id: req_id.to_string(),
                span_xml,
                tenant_id: Some(1),
                repo_id: Some(1),
                now_ns: Some(500),
                simulate_only: Some(true),
                allow_mutations: Some(true),
                allow_retire: Some(true),
                pin_snapshot: Some(true),
            },
        )
    };

    // 1. Simulated supersede WITHOUT explicit symbol attribute.
    let baseline_sup_nosym = run_sim(
        "sup-nosym-missing",
        format!(r#"<mem_supersede id="{missing_id}">probe</mem_supersede>"#),
    );
    let baseline_sup_nosym_norm =
        normalize_response_for_indistinguishability(&baseline_sup_nosym, missing_id);
    assert!(baseline_sup_nosym.ok);
    assert!(
        !baseline_sup_nosym
            .simulated_mutation
            .as_ref()
            .unwrap()
            .would_commit
    );
    assert!(baseline_sup_nosym
        .simulated_mutation
        .as_ref()
        .unwrap()
        .symbol_path
        .is_none());

    for (label, target_id) in out_of_scope_ids {
        let resp = run_sim(
            &format!("sup-nosym-{label}"),
            format!(r#"<mem_supersede id="{target_id}">probe</mem_supersede>"#),
        );
        let raw_json = serde_json::to_string(&resp).unwrap();
        for forbidden in forbidden_substrings {
            assert!(
                !raw_json.contains(forbidden),
                "supersede(nosym) for {label} leaked '{forbidden}' in {raw_json}"
            );
        }
        let norm = normalize_response_for_indistinguishability(&resp, target_id);
        assert_eq!(
            norm, baseline_sup_nosym_norm,
            "supersede(nosym) for {label} must be indistinguishable from nonexistent ID"
        );
    }

    // 2. Simulated supersede WITH caller-supplied symbol attribute.
    let baseline_sup_sym = run_sim(
        "sup-sym-missing",
        format!(
            r#"<mem_supersede id="{missing_id}" symbol="caller/probe_sym">probe</mem_supersede>"#
        ),
    );
    let baseline_sup_sym_norm =
        normalize_response_for_indistinguishability(&baseline_sup_sym, missing_id);
    for (label, target_id) in out_of_scope_ids {
        let resp = run_sim(
            &format!("sup-sym-{label}"),
            format!(
                r#"<mem_supersede id="{target_id}" symbol="caller/probe_sym">probe</mem_supersede>"#
            ),
        );
        let raw_json = serde_json::to_string(&resp).unwrap();
        for forbidden in forbidden_substrings {
            assert!(
                !raw_json.contains(forbidden),
                "supersede(with-sym) for {label} leaked '{forbidden}' in {raw_json}"
            );
        }
        let norm = normalize_response_for_indistinguishability(&resp, target_id);
        assert_eq!(
            norm, baseline_sup_sym_norm,
            "supersede(with-sym) for {label} must be indistinguishable from nonexistent ID"
        );
    }

    // 3. Simulated retire (with allow_retire=true).
    let baseline_ret = run_sim(
        "ret-missing",
        format!(r#"<mem_retire id="{missing_id}">probe retire</mem_retire>"#),
    );
    let baseline_ret_norm = normalize_response_for_indistinguishability(&baseline_ret, missing_id);
    assert!(baseline_ret.ok);
    assert!(
        !baseline_ret
            .simulated_mutation
            .as_ref()
            .unwrap()
            .would_commit
    );

    for (label, target_id) in out_of_scope_ids {
        let resp = run_sim(
            &format!("ret-{label}"),
            format!(r#"<mem_retire id="{target_id}">probe retire</mem_retire>"#),
        );
        let raw_json = serde_json::to_string(&resp).unwrap();
        for forbidden in forbidden_substrings {
            assert!(
                !raw_json.contains(forbidden),
                "retire for {label} leaked '{forbidden}' in {raw_json}"
            );
        }
        let norm = normalize_response_for_indistinguishability(&resp, target_id);
        assert_eq!(
            norm, baseline_ret_norm,
            "retire for {label} must be indistinguishable from nonexistent ID"
        );
    }

    // 4. Simulated write targeting an unauthorized repo attribute fails closed without probing repo 2.
    let cross_repo_write = run_sim(
        "write-cross-repo",
        r#"<mem_write repo="2" kind="code" symbol="secret_r2/active_symbol">probe</mem_write>"#
            .to_string(),
    );
    assert!(!cross_repo_write.ok);
    assert!(cross_repo_write.simulated_mutation.is_none());
    let err_msg = cross_repo_write.error.unwrap_or_default();
    assert!(
        err_msg.contains("not authorized"),
        "expected authorization failure for cross-repo simulated write, got: {err_msg}"
    );
}

#[test]
fn p0_04_and_p1_07_detect_active_conflicts_scope_isolation_and_snapshot_pinning() {
    let dir = tempdir().unwrap();
    let emb = Arc::new(HashEmbeddingProvider::new(32));
    let store = MindfallStore::create(dir.path(), 32).unwrap();

    // Seed an active memory in (tenant=1, repo=1) and out-of-scope records (active + superseded).
    let id_v1 = store.next_memory_id();
    store
        .insert_memory(&make_input(
            id_v1,
            1,
            1,
            "code",
            "src/auth.rs::verify_token",
            "fn verify_token() -> bool { true }",
            MemoryTrustRing::AssistantDerived,
            100,
            emb.as_ref(),
        ))
        .unwrap();

    let id_t2_sup = store.next_memory_id();
    store
        .insert_memory(&make_input(
            id_t2_sup,
            2,
            1,
            "code",
            "secret_t2/superseded_fn",
            "t2 v1",
            MemoryTrustRing::AssistantDerived,
            100,
            emb.as_ref(),
        ))
        .unwrap();
    let id_t2_v2 = store.next_memory_id();
    let mut t2_v2 = make_input(
        id_t2_v2,
        2,
        1,
        "code",
        "secret_t2/superseded_fn",
        "t2 v2",
        MemoryTrustRing::AssistantDerived,
        150,
        emb.as_ref(),
    );
    t2_v2.origin_lineage_id = id_t2_sup;
    store.supersede_memory(id_t2_sup, &t2_v2, 150).unwrap();

    let id_r2_sup = store.next_memory_id();
    store
        .insert_memory(&make_input(
            id_r2_sup,
            1,
            2,
            "code",
            "secret_r2/superseded_fn",
            "r2 v1",
            MemoryTrustRing::AssistantDerived,
            100,
            emb.as_ref(),
        ))
        .unwrap();
    let id_r2_v2 = store.next_memory_id();
    let mut r2_v2 = make_input(
        id_r2_v2,
        1,
        2,
        "code",
        "secret_r2/superseded_fn",
        "r2 v2",
        MemoryTrustRing::AssistantDerived,
        150,
        emb.as_ref(),
    );
    r2_v2.origin_lineage_id = id_r2_sup;
    store.supersede_memory(id_r2_sup, &r2_v2, 150).unwrap();

    // P0-04 on detect_active_conflicts & detect_active_conflicts_at:
    // out-of-scope (both active and superseded) MUST be indistinguishable from nonexistent ID.
    let missing_id = 888_888i64;
    let baseline = store
        .detect_active_conflicts(1, 1, "caller/unrelated", "body", Some(missing_id))
        .unwrap();
    assert_eq!(baseline.len(), 1);
    assert_eq!(baseline[0].kind, ConflictKind::StaleBaseRevision);
    assert_eq!(baseline[0].symbol_path, "caller/unrelated");

    let snap_for_scope = store.begin_turn_snapshot();
    for foreign_id in [id_t2_sup, id_t2_v2, id_r2_sup, id_r2_v2] {
        for conflicts in [
            store
                .detect_active_conflicts(1, 1, "caller/unrelated", "body", Some(foreign_id))
                .unwrap(),
            store
                .detect_active_conflicts_at(
                    1,
                    1,
                    "caller/unrelated",
                    "body",
                    Some(foreign_id),
                    Some(snap_for_scope.snapshot()),
                )
                .unwrap(),
        ] {
            let serialized = serde_json::to_string(&conflicts).unwrap();
            assert!(
                !serialized.contains("secret_t2")
                    && !serialized.contains("secret_r2")
                    && !serialized.contains("superseded_fn")
                    && !serialized.contains("superseded_by")
                    && !serialized.contains("state='"),
                "detect_active_conflicts leaked foreign metadata for id={foreign_id}: {serialized}"
            );
            assert_eq!(conflicts.len(), 1);
            assert_eq!(conflicts[0].kind, ConflictKind::StaleBaseRevision);
            assert_eq!(conflicts[0].symbol_path, "caller/unrelated");
            assert_eq!(
                conflicts[0].detail.replace(&foreign_id.to_string(), "<ID>"),
                baseline[0].detail.replace(&missing_id.to_string(), "<ID>"),
                "foreign conflict detail must match nonexistent-ID detail"
            );
        }
    }

    // P1-07: Capture turn_snapshot BEFORE concurrent mutations happen.
    let turn_snap = store.begin_turn_snapshot();

    // Concurrent supersede of id_v1 -> id_v2 AND concurrent write of a brand-new symbol.
    let id_v2 = store.next_memory_id();
    let mut v2_input = make_input(
        id_v2,
        1,
        1,
        "code",
        "src/auth.rs::verify_token",
        "fn verify_token() -> bool { false }",
        MemoryTrustRing::AssistantDerived,
        300,
        emb.as_ref(),
    );
    v2_input.origin_lineage_id = id_v1;
    store.supersede_memory(id_v1, &v2_input, 300).unwrap();

    let id_new_sym = store.next_memory_id();
    store
        .insert_memory(&make_input(
            id_new_sym,
            1,
            1,
            "code",
            "src/new.rs::fresh_fn",
            "fn fresh_fn() {}",
            MemoryTrustRing::AssistantDerived,
            300,
            emb.as_ref(),
        ))
        .unwrap();

    // Direct store API: pinned snapshot still sees id_v1 as active with zero conflicts,
    // while unpinned fresh read sees StaleBaseRevision + ContentContradiction.
    let pinned_conflicts = store
        .detect_active_conflicts_at(
            1,
            1,
            "src/auth.rs::verify_token",
            "fn verify_token() -> bool { check_sig() }",
            Some(id_v1),
            Some(turn_snap.snapshot()),
        )
        .unwrap();
    assert!(
        pinned_conflicts.is_empty(),
        "pinned detect_active_conflicts_at must ignore post-snapshot supersede, got: {pinned_conflicts:?}"
    );
    let fresh_conflicts = store
        .detect_active_conflicts(
            1,
            1,
            "src/auth.rs::verify_token",
            "fn verify_token() -> bool { check_sig() }",
            Some(id_v1),
        )
        .unwrap();
    assert!(fresh_conflicts
        .iter()
        .any(|c| c.kind == ConflictKind::StaleBaseRevision && c.existing_id == id_v1));
    assert!(fresh_conflicts
        .iter()
        .any(|c| c.kind == ConflictKind::ContentContradiction && c.existing_id == id_v2));

    // Batch replay simulated supersede / retire / write pinned to `turn_snap` vs unpinned:
    let run_with_pin = |req_id: &str, span_xml: String, pin: bool| -> BatchReplayResponse {
        execute_batch_replay_request_with_options_at_snapshot(
            &store,
            Some(emb.clone()),
            None,
            1,
            1,
            400,
            EvidenceFormat::Full,
            false,
            BatchReplayOptions::default(),
            Some(&turn_snap),
            &BatchReplayRequest {
                request_id: req_id.to_string(),
                span_xml,
                tenant_id: Some(1),
                repo_id: Some(1),
                now_ns: Some(400),
                simulate_only: Some(true),
                allow_mutations: Some(true),
                allow_retire: Some(true),
                pin_snapshot: Some(pin),
            },
        )
    };

    // 1. Simulated supersede pinned to turn_snap still commits cleanly; unpinned detects stale base.
    let sim_sup_pinned = run_with_pin(
        "snap-sup-pinned",
        format!(
            r#"<mem_supersede id="{id_v1}">fn verify_token() -> bool {{ check_sig() }}</mem_supersede>"#
        ),
        true,
    );
    assert!(sim_sup_pinned.ok);
    assert_eq!(sim_sup_pinned.snapshot_epoch, turn_snap.epoch());
    let sup_p = sim_sup_pinned.simulated_mutation.unwrap();
    assert!(
        sup_p.would_commit && sup_p.conflicts.is_empty(),
        "pinned simulated supersede must ignore post-snapshot supersede: {sup_p:?}"
    );
    assert_eq!(
        sup_p.symbol_path.as_deref(),
        Some("src/auth.rs::verify_token")
    );

    let sim_sup_fresh = run_with_pin(
        "snap-sup-fresh",
        format!(
            r#"<mem_supersede id="{id_v1}">fn verify_token() -> bool {{ check_sig() }}</mem_supersede>"#
        ),
        false,
    );
    let sup_f = sim_sup_fresh.simulated_mutation.unwrap();
    assert!(!sup_f.would_commit);
    assert!(sup_f
        .conflicts
        .iter()
        .any(|c| c.kind == ConflictKind::StaleBaseRevision));

    // 2. Simulated retire pinned to turn_snap still commits cleanly; unpinned detects stale base.
    let sim_ret_pinned = run_with_pin(
        "snap-ret-pinned",
        format!(r#"<mem_retire id="{id_v1}">obsolete</mem_retire>"#),
        true,
    );
    let ret_p = sim_ret_pinned.simulated_mutation.unwrap();
    assert!(
        ret_p.would_commit && ret_p.conflicts.is_empty(),
        "pinned simulated retire must ignore post-snapshot supersede: {ret_p:?}"
    );

    let sim_ret_fresh = run_with_pin(
        "snap-ret-fresh",
        format!(r#"<mem_retire id="{id_v1}">obsolete</mem_retire>"#),
        false,
    );
    let ret_f = sim_ret_fresh.simulated_mutation.unwrap();
    assert!(!ret_f.would_commit);
    assert!(ret_f
        .conflicts
        .iter()
        .any(|c| c.kind == ConflictKind::StaleBaseRevision));

    // 3. Simulated write pinned to turn_snap does not see post-snapshot insert of `fresh_fn`.
    let sim_write_pinned = run_with_pin(
        "snap-write-pinned",
        r#"<mem_write kind="code" symbol="src/new.rs::fresh_fn">fn fresh_fn() {}</mem_write>"#
            .to_string(),
        true,
    );
    let wr_p = sim_write_pinned.simulated_mutation.unwrap();
    assert!(
        wr_p.would_commit && wr_p.conflicts.is_empty(),
        "pinned simulated write must ignore post-snapshot insert: {wr_p:?}"
    );

    let sim_write_fresh = run_with_pin(
        "snap-write-fresh",
        r#"<mem_write kind="code" symbol="src/new.rs::fresh_fn">fn fresh_fn() {}</mem_write>"#
            .to_string(),
        false,
    );
    let wr_f = sim_write_fresh.simulated_mutation.unwrap();
    assert!(!wr_f.would_commit);
    assert!(wr_f
        .conflicts
        .iter()
        .any(|c| c.kind == ConflictKind::DuplicateActiveSymbol));
}

#[test]
fn p1_06_open_existing_read_only_leaves_db_directory_byte_for_byte_identical() {
    let parent = tempdir().unwrap();

    // Fail closed on missing directory without creating it.
    let missing_dir = parent.path().join("does_not_exist");
    assert!(MindfallStore::open_existing_read_only(&missing_dir).is_err());
    assert!(
        !missing_dir.exists(),
        "open_existing_read_only must NEVER create a missing directory"
    );

    // Fail closed on existing empty directory lacking `_meta` / `CATALOG`.
    let empty_dir = parent.path().join("empty_dir");
    fs::create_dir(&empty_dir).unwrap();
    assert!(MindfallStore::open_existing_read_only(&empty_dir).is_err());
    assert!(
        !empty_dir.join("_meta").exists(),
        "open_existing_read_only must NEVER initialize _meta in an empty directory"
    );

    // Create and populate a real store with sidecars (`_mindfall_id_seq.json`, `_mindfall_embedder_fp.json`).
    let db_dir = parent.path().join("populated_store");
    let emb = Arc::new(HashEmbeddingProvider::new(32));
    let fp = EmbedderFingerprint {
        weights_sha256: Some("test-weights-sha256".to_string()),
        tokenizer_sha256: Some("test-tokenizer-sha256".to_string()),
        ..emb.fingerprint()
    };

    let mem_id;
    {
        let rw_store = MindfallStore::create(&db_dir, 32).unwrap();
        assert!(!rw_store.is_read_only());
        assert!(rw_store
            .check_or_persist_embedder_fingerprint(&fp, false)
            .unwrap());
        mem_id = rw_store.next_memory_id();
        rw_store
            .insert_memory(&make_input(
                mem_id,
                1,
                1,
                "code",
                "src/engine.rs::dispatch_frame",
                "fn dispatch_frame(pkt: &[u8]) -> usize { pkt.len() }",
                MemoryTrustRing::AssistantDerived,
                100,
                emb.as_ref(),
            ))
            .unwrap();
        rw_store.flush_all().unwrap();
    }

    assert!(db_dir.join(ID_SEQ_FILENAME).is_file());
    assert!(db_dir.join(EMBEDDER_FP_FILENAME).is_file());

    // Capture exact byte-for-byte snapshot of the entire DB directory BEFORE read-only open.
    let before_tree = capture_tree_hashes(&db_dir);
    let before_parent_entries: Vec<PathBuf> = {
        let mut entries: Vec<_> = fs::read_dir(parent.path())
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        entries.sort();
        entries
    };

    {
        let ro_store =
            MindfallStore::open_existing_read_only_with_embedder(&db_dir, &fp, false).unwrap();
        assert!(ro_store.is_read_only());
        assert_eq!(ro_store.root(), db_dir.as_path());

        // `check_or_persist_embedder_fingerprint` verifies without persisting on read-only handle.
        assert!(!ro_store
            .check_or_persist_embedder_fingerprint(&fp, false)
            .unwrap());
        let mismatched_fp = EmbedderFingerprint {
            weights_sha256: Some("different-weights-sha256".to_string()),
            ..fp.clone()
        };
        assert!(
            ro_store
                .check_or_persist_embedder_fingerprint(&mismatched_fp, true)
                .is_err(),
            "read-only handle must fail closed on fingerprint mismatch even with allow_migrate=true"
        );

        // Run batch_replay (`simulate_only=true`) query + simulated write/supersede/retire.
        let query_resp = execute_batch_replay_request(
            &ro_store,
            Some(emb.clone()),
            None,
            1,
            1,
            200,
            EvidenceFormat::Full,
            false,
            &BatchReplayRequest {
                request_id: "ro-query".into(),
                span_xml: r#"<mem_query mode="hybrid" limit="3">dispatch_frame</mem_query>"#.into(),
                tenant_id: Some(1),
                repo_id: Some(1),
                now_ns: Some(200),
                simulate_only: Some(true),
                allow_mutations: Some(false),
                allow_retire: Some(false),
                pin_snapshot: Some(true),
            },
        );
        assert!(query_resp.ok, "ro query failed: {:?}", query_resp.error);
        assert!(query_resp.cited_ids.contains(&mem_id));
        let (access_count, _, _, _) = ro_store.read_stats(mem_id).unwrap().unwrap();
        assert_eq!(access_count, 0);

        for (req_id, span_xml) in [
            (
                "ro-sim-write",
                r#"<mem_write kind="code" symbol="src/new.rs::helper">fn helper() {}</mem_write>"#
                    .to_string(),
            ),
            (
                "ro-sim-supersede",
                format!(
                    r#"<mem_supersede id="{mem_id}">fn dispatch_frame(pkt: &amp;[u8]) -&gt; usize {{ pkt.len() + 1 }}</mem_supersede>"#
                ),
            ),
            (
                "ro-sim-retire",
                format!(r#"<mem_retire id="{mem_id}">cleanup</mem_retire>"#),
            ),
        ] {
            let resp = execute_batch_replay_request(
                &ro_store,
                Some(emb.clone()),
                None,
                1,
                1,
                200,
                EvidenceFormat::Full,
                false,
                &BatchReplayRequest {
                    request_id: req_id.into(),
                    span_xml,
                    tenant_id: Some(1),
                    repo_id: Some(1),
                    now_ns: Some(200),
                    simulate_only: Some(true),
                    allow_mutations: Some(true),
                    allow_retire: Some(true),
                    pin_snapshot: Some(true),
                },
            );
            assert!(resp.ok, "{req_id} failed: {:?}", resp.error);
            assert!(resp.simulated_mutation.unwrap().would_commit);
        }

        // Live mutation attempt via batch_replay (`simulate_only=false`) fails closed without panicking.
        let live_write_resp = execute_batch_replay_request(
            &ro_store,
            Some(emb.clone()),
            None,
            1,
            1,
            200,
            EvidenceFormat::Full,
            false,
            &BatchReplayRequest {
                request_id: "ro-live-write".into(),
                span_xml: r#"<mem_write kind="code" symbol="src/bad.rs::x">fn x() {}</mem_write>"#
                    .into(),
                tenant_id: Some(1),
                repo_id: Some(1),
                now_ns: Some(200),
                simulate_only: Some(false),
                allow_mutations: Some(true),
                allow_retire: Some(false),
                pin_snapshot: Some(true),
            },
        );
        assert!(!live_write_resp.ok);
        assert!(live_write_resp
            .error
            .unwrap_or_default()
            .contains("read-only"));

        // Direct store mutation methods fail closed with validation errors.
        let dummy = make_input(
            999,
            1,
            1,
            "code",
            "src/x.rs::x",
            "x",
            MemoryTrustRing::AssistantDerived,
            200,
            emb.as_ref(),
        );
        assert!(ro_store.try_next_memory_id().is_err());
        assert!(ro_store.insert_memory(&dummy).is_err());
        assert!(ro_store
            .insert_memory_batch(std::slice::from_ref(&dummy))
            .is_err());
        assert!(ro_store.supersede_memory(mem_id, &dummy, 200).is_err());
        assert!(ro_store
            .commit_guarded_supersede(mem_id, &dummy, 200)
            .is_err());
        assert!(ro_store.retire_memory(mem_id, 200).is_err());
        assert!(ro_store.touch_memory_stats(mem_id, 200, None).is_err());
        assert!(ro_store.touch_memory_stats_batch(&[mem_id], 200).is_err());
        assert!(ro_store.record_citation_feedback(mem_id, 200, 1.0).is_err());
        assert!(ro_store.enable_edges_table().is_err());
        assert!(ro_store.enable_repos_table().is_err());
        assert!(ro_store
            .register_repo(&RepoRegistration {
                tenant_id: 1,
                repo_id: Some(1),
                slug: "acme/repo".into(),
                display_name: None,
                root_path: None,
                languages: Vec::new(),
                git_commit: None,
                now_ns: 200,
            })
            .is_err());
        assert!(ro_store.consolidate_episodes(1, 1, 0.8, 2, 200).is_err());
        assert!(ro_store
            .reconcile_edges_atomic(1, 1, &["calls"], &BTreeMap::new(), 200)
            .is_err());
        assert!(ro_store.flush_all().is_err());
    }

    // Verify 100% byte-for-byte identical DB directory (filenames, sizes, SHA-256) AND
    // zero stray lock files created in parent directory!
    let after_tree = capture_tree_hashes(&db_dir);
    assert_eq!(
        before_tree, after_tree,
        "open_existing_read_only modified the source DB directory!"
    );
    let after_parent_entries: Vec<PathBuf> = {
        let mut entries: Vec<_> = fs::read_dir(parent.path())
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        entries.sort();
        entries
    };
    assert_eq!(
        before_parent_entries, after_parent_entries,
        "open_existing_read_only created unexpected files in the parent directory!"
    );
}

#[test]
fn p1_06_open_existing_read_only_never_creates_embedder_fp_and_handles_unfingerprinted_policy() {
    let dir = tempdir().unwrap();
    let db_dir = dir.path().join("legacy_no_fp");
    let emb = HashEmbeddingProvider::new(16);
    let fp = emb.fingerprint();

    {
        let rw = MindfallStore::create(&db_dir, 16).unwrap();
        let id = rw.next_memory_id();
        rw.insert_memory(&make_input(
            id,
            1,
            1,
            "code",
            "src/a.rs::a",
            "fn a() {}",
            MemoryTrustRing::AssistantDerived,
            100,
            &emb,
        ))
        .unwrap();
    }
    assert!(!db_dir.join(EMBEDDER_FP_FILENAME).exists());
    let before = capture_tree_hashes(&db_dir);

    // Populated store missing _mindfall_embedder_fp.json fails closed when allow_unfingerprinted=false.
    assert!(MindfallStore::open_existing_read_only_with_embedder(&db_dir, &fp, false).is_err());
    assert!(!db_dir.join(EMBEDDER_FP_FILENAME).exists());

    // Succeeds when allow_unfingerprinted=true, STILL without writing _mindfall_embedder_fp.json!
    {
        let ro = MindfallStore::open_existing_read_only_with_embedder(&db_dir, &fp, true).unwrap();
        assert!(ro.is_read_only());
        assert!(!ro.check_or_persist_embedder_fingerprint(&fp, true).unwrap());
    }
    assert!(!db_dir.join(EMBEDDER_FP_FILENAME).exists());
    assert_eq!(before, capture_tree_hashes(&db_dir));
}

#[cfg(unix)]
#[test]
fn p1_06_open_existing_read_only_succeeds_on_chmod_read_only_store_tree() {
    use std::os::unix::fs::PermissionsExt;

    fn chmod_recursive(path: &Path, dir_mode: u32, file_mode: u32) {
        if path.is_dir() {
            // Make dir writable first when restoring permissions.
            if dir_mode & 0o200 != 0 {
                fs::set_permissions(path, fs::Permissions::from_mode(dir_mode)).unwrap();
            }
            for entry in fs::read_dir(path).unwrap() {
                let p = entry.unwrap().path();
                chmod_recursive(&p, dir_mode, file_mode);
            }
            if dir_mode & 0o200 == 0 {
                fs::set_permissions(path, fs::Permissions::from_mode(dir_mode)).unwrap();
            }
        } else {
            fs::set_permissions(path, fs::Permissions::from_mode(file_mode)).unwrap();
        }
    }

    let dir = tempdir().unwrap();
    let db_dir = dir.path().join("ro_perm_db");
    let emb = HashEmbeddingProvider::new(16);
    let mem_id;
    {
        let rw = MindfallStore::create(&db_dir, 16).unwrap();
        mem_id = rw.next_memory_id();
        rw.insert_memory(&make_input(
            mem_id,
            1,
            1,
            "code",
            "src/ro.rs::check",
            "fn check() -> bool { true }",
            MemoryTrustRing::AssistantDerived,
            100,
            &emb,
        ))
        .unwrap();
        rw.flush_all().unwrap();
    }

    // Lock down the entire DB directory tree to read-only (0555 dirs / 0444 files).
    chmod_recursive(&db_dir, 0o555, 0o444);

    let result = (|| -> mindfall::Result<()> {
        let ro = MindfallStore::open_existing_read_only(&db_dir)?;
        let rec = ro.get_memory(mem_id)?.expect("memory readable");
        assert_eq!(rec.symbol_path, "src/ro.rs::check");
        Ok(())
    })();

    // Restore writable permissions so tempdir cleanup succeeds even if the assertion fails.
    chmod_recursive(&db_dir, 0o755, 0o644);
    result.expect("open_existing_read_only must succeed on read-only 0555/0444 directory tree");
}

#[test]
fn p1_06_cli_batch_exec_jsonl_process_leaves_db_byte_identical() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let dir = tempdir().unwrap();
    let db_dir = dir.path().join("cli_ro_db");
    let emb = HashEmbeddingProvider::new(16);
    {
        let rw = MindfallStore::create(&db_dir, 16).unwrap();
        rw.check_or_persist_embedder_fingerprint(&emb.fingerprint(), false)
            .unwrap();
        let id = rw.next_memory_id();
        rw.insert_memory(&make_input(
            id,
            1,
            1,
            "code",
            "src/cli_ro.rs::read_only_probe",
            "fn read_only_probe() -> u32 { 42 }",
            MemoryTrustRing::AssistantDerived,
            100,
            &emb,
        ))
        .unwrap();
        rw.flush_all().unwrap();
    }

    let before_parent = capture_tree_hashes(dir.path());
    let before_db = capture_tree_hashes(&db_dir);

    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    let mut child = Command::new(bin)
        .args([
            "--db",
            db_dir.to_str().unwrap(),
            "--allow-hash-embedder",
            "--dim",
            "16",
            "--batch-exec-jsonl",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn mindfall_runtime --batch-exec-jsonl");

    let req = serde_json::to_string(&BatchReplayRequest {
        request_id: "ro-cli-1".into(),
        span_xml: r#"<mem_query mode="exact">read_only_probe</mem_query>"#.into(),
        tenant_id: Some(1),
        repo_id: Some(1),
        now_ns: Some(500),
        simulate_only: Some(true),
        allow_mutations: Some(false),
        allow_retire: Some(false),
        pin_snapshot: Some(true),
    })
    .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "{req}").unwrap();
    }
    let out = child.wait_with_output().expect("wait batch-exec-jsonl");
    assert!(
        out.status.success(),
        "cli batch-exec-jsonl failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout_s = String::from_utf8(out.stdout).unwrap();
    let resp: BatchReplayResponse = serde_json::from_str(stdout_s.trim()).unwrap();
    assert!(resp.ok, "unexpected error: {:?}", resp.error);
    assert!(
        resp.xml
            .as_deref()
            .unwrap_or("")
            .contains("read_only_probe"),
        "expected read_only_probe hit in {:?}",
        resp.xml
    );

    let after_db = capture_tree_hashes(&db_dir);
    let after_parent = capture_tree_hashes(dir.path());
    assert_eq!(
        before_db, after_db,
        "CLI --batch-exec-jsonl must leave source DB directory 100% byte-for-byte identical"
    );
    assert_eq!(
        before_parent, after_parent,
        "CLI --batch-exec-jsonl must leave parent directory (including lock files) untouched"
    );
}
