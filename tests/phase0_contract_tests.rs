use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use mindfall::capability::{
    check_row_eligibility, close_interval_end, CapabilityIssuer, CapabilityKey, MintRequest,
    PermittedOps, TurnAuthContext,
};
use mindfall::contracts::{
    BoltTopologyContract, CapabilityManifest, EmbedderFingerprint, ObservedRuntimeSpec,
};
use mindfall::decode_txn::{BranchKind, DecodeState, DecodeTransactionManager};
use mindfall::embedder::audit_chunk_truncation_with_tokenizer;
use mindfall::error::MindfallError;
use mindfall::protocol::{
    extract_exact_atoms, MemQueryOp, ProtocolContext, ProtocolExecutor, ProtocolOutcome, QueryMode,
};
use mindfall::runtime::HashEmbeddingProvider;
use mindfall::schema::VALID_OPEN_END;
use mindfall::store::{MemoryInput, MemoryRecord, MindfallStore, EMBEDDER_FP_FILENAME};
use mindfall::tokenizer::encode_boosted_sparse_terms;
use serde::Deserialize;
use tempfile::tempdir;
use tokenizers::Tokenizer;

#[test]
fn p01_capability_manifest_and_topology_contract() {
    let topo = BoltTopologyContract::bolt_e4b_tnpu0004();
    assert_eq!(topo.num_layers, 42);
    assert_eq!(topo.hidden_size, 2560);
    assert_eq!(topo.global_ring_rows, 2112);
    assert_eq!(topo.local_ring_rows, 576);

    // Global layers: 5, 11, 17, 23, 29, 35, 41
    let globals: Vec<usize> = (0..42).filter(|&l| topo.is_global_layer(l)).collect();
    assert_eq!(globals, vec![5, 11, 17, 23, 29, 35, 41]);

    // KV donor mapping
    assert_eq!(topo.kv_source_layer(0), Some(0));
    assert_eq!(topo.kv_source_layer(23), Some(23));
    assert_eq!(topo.kv_source_layer(24), Some(22));
    assert_eq!(topo.kv_source_layer(29), Some(23));
    assert_eq!(topo.kv_source_layer(41), Some(23));
    assert_eq!(topo.kv_source_layer(42), None);

    // Bounded global nonsink ring formula s(p) = 64 + ((p - 64) mod 2048)
    assert_eq!(topo.global_nonsink_ring_slot(0), 0);
    assert_eq!(topo.global_nonsink_ring_slot(63), 63);
    assert_eq!(topo.global_nonsink_ring_slot(64), 64);
    assert_eq!(topo.global_nonsink_ring_slot(64 + 2048), 64);
    assert_eq!(topo.global_nonsink_ring_slot(64 + 2053), 69);

    let mut manifest = CapabilityManifest::default_v1();
    manifest.expected_tokenizer_sha256 = Some("tok_abc".into());
    let mut ok = ObservedRuntimeSpec::matching_bolt_e4b();
    ok.tokenizer_sha256 = Some("tok_abc".into());
    manifest.validate_compatibility(&ok).unwrap();
    assert!(manifest.to_json_pretty().unwrap().contains("TNPU0004"));

    // Fail-closed negative cases
    let mut bad = ok.clone();
    bad.runtime_lora_on_fused_tnpu = true;
    assert!(manifest.validate_compatibility(&bad).is_err());

    let mut bad = ok.clone();
    bad.verify_batch = 13;
    assert!(manifest.validate_compatibility(&bad).is_err());

    let mut bad = ok.clone();
    bad.verify_batch = 0;
    assert!(manifest.validate_compatibility(&bad).is_err());

    let mut bad = ok.clone();
    bad.draft_k = 12;
    assert!(manifest.validate_compatibility(&bad).is_err());

    let mut bad = ok.clone();
    bad.draft_k = 4;
    bad.greedy_only = false;
    assert!(manifest.validate_compatibility(&bad).is_err());

    let mut bad = ok.clone();
    bad.tokenizer_sha256 = Some("tok_wrong".into());
    assert!(manifest.validate_compatibility(&bad).is_err());

    let mut bad = ok.clone();
    bad.global_rope_pairs = 128;
    assert!(manifest.validate_compatibility(&bad).is_err());

    let mut bad = ok.clone();
    bad.global_nonsink_rows = 2000;
    assert!(manifest.validate_compatibility(&bad).is_err());

    let mut bad = ok;
    bad.quantization_format = "fp3".into();
    assert!(manifest.validate_compatibility(&bad).is_err());
}

#[derive(Debug, Deserialize)]
struct ExactFixtureFile {
    corpus: Vec<ExactFixtureRow>,
    cases: Vec<ExactFixtureCase>,
}

#[derive(Debug, Deserialize)]
struct ExactFixtureRow {
    id: i64,
    tenant_id: i64,
    repo_id: i64,
    state: String,
    symbol_path: String,
    content: String,
    valid_from_ts: i64,
    valid_to_ts: i64,
}

#[derive(Debug, Deserialize)]
struct ExactFixtureCase {
    name: String,
    query: String,
    tenant_id: i64,
    repo_id: i64,
    prefix: Option<String>,
    expected_atoms: Vec<String>,
    expected_ids: Vec<i64>,
}

#[test]
fn p04_shared_exact_mode_fixtures_match_rust_protocol() {
    let fixture_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/exact_mode_fixtures.json");
    let raw = fs::read_to_string(&fixture_path).expect("read exact_mode_fixtures.json");
    let fx: ExactFixtureFile = serde_json::from_str(&raw).expect("parse exact_mode_fixtures.json");

    let tmp = tempdir().unwrap();
    let store = MindfallStore::create(tmp.path(), 16).unwrap();
    let emb = Arc::new(HashEmbeddingProvider::new(16));

    for row in &fx.corpus {
        store
            .insert_memory(&MemoryInput {
                id: row.id,
                tenant_id: row.tenant_id,
                repo_id: row.repo_id,
                state: row.state.clone(),
                memory_kind: "code".into(),
                origin_lineage_id: row.id,
                symbol_path: row.symbol_path.clone(),
                content: row.content.clone(),
                dense_vec: Some(emb.embed_one(&row.content)),
                sparse_terms: encode_boosted_sparse_terms(&row.content, 2.5),
                valid_from_ts: row.valid_from_ts,
                valid_to_ts: row.valid_to_ts,
                ingested_at: row.valid_from_ts,
                superseded_by: None,
                trust_ring: Default::default(),
            })
            .unwrap();
    }

    for case in &fx.cases {
        let atom_texts: Vec<String> = extract_exact_atoms(&case.query, &[])
            .into_iter()
            .map(|a| a.text)
            .collect();
        assert_eq!(
            atom_texts, case.expected_atoms,
            "fixture '{}' atom mismatch",
            case.name
        );

        let exec = ProtocolExecutor::new(
            &store,
            Some(emb.clone() as Arc<dyn mongreldb_core::EmbeddingProvider>),
            ProtocolContext {
                tenant_id: case.tenant_id,
                default_repo_id: case.repo_id,
                default_limit: 10,
                touch_stats_on_query: false,
                ..Default::default()
            },
        );
        let op = MemQueryOp {
            mode: QueryMode::Exact,
            repo: Some(case.repo_id.to_string()),
            as_of: None,
            prefix: case.prefix.clone(),
            limit: Some(10),
            symbols: Vec::new(),
            query: case.query.clone(),
        };
        let out = exec
            .execute_query_with_prefetched_ids(&op, &[999, 1, 2, 3, 4])
            .unwrap();
        let got_ids: Vec<i64> = match out {
            ProtocolOutcome::Query { mode, hits, .. } => {
                assert_eq!(mode, QueryMode::Exact);
                hits.into_iter().map(|h| h.id).collect()
            }
            other => panic!("unexpected outcome for '{}': {other:?}", case.name),
        };
        assert_eq!(
            got_ids, case.expected_ids,
            "fixture '{}' hit IDs/ranking mismatch",
            case.name
        );
    }
}

#[test]
fn p05_embedder_fingerprint_persistence_and_truncation_audit() {
    let tmp = tempdir().unwrap();
    let store = MindfallStore::create(tmp.path(), 768).unwrap();

    let fp1 = EmbedderFingerprint {
        provider_id: "mindfall-candle-bert".into(),
        model_id: "p2c-768d".into(),
        model_version: "v1".into(),
        weights_sha256: Some("aaa".into()),
        tokenizer_sha256: Some("bbb".into()),
        preprocessing_version: "bert-cls-384".into(),
        pooling: "cls".into(),
        dimension: 768,
        normalization: "l2".into(),
        max_seq_len: 384,
        sparse_scheme: "mindfall-boosted-sparse-v1".into(),
    };
    assert!(store
        .check_or_persist_embedder_fingerprint(&fp1, false)
        .unwrap());
    assert!(tmp.path().join(EMBEDDER_FP_FILENAME).exists());
    // Re-checking identical fingerprint returns false (no rewrite).
    assert!(!store
        .check_or_persist_embedder_fingerprint(&fp1, false)
        .unwrap());

    // Mismatched dimension vs persisted schema fails closed even with allow_migrate=true (R10B P1-03).
    let mut fp_wrong_dim = fp1.clone();
    fp_wrong_dim.dimension = 16;
    assert!(matches!(
        store.check_or_persist_embedder_fingerprint(&fp_wrong_dim, true),
        Err(MindfallError::Validation(_))
    ));

    // Mismatch fails closed when allow_migrate=false.
    let mut fp2 = fp1.clone();
    fp2.max_seq_len = 512;
    fp2.preprocessing_version = "bert-cls-512".into();
    let err = store
        .check_or_persist_embedder_fingerprint(&fp2, false)
        .unwrap_err();
    assert!(matches!(err, MindfallError::Validation(_)));

    // Explicit migration overwrites and accepts the new fingerprint.
    assert!(store
        .check_or_persist_embedder_fingerprint(&fp2, true)
        .unwrap());
    assert!(!store
        .check_or_persist_embedder_fingerprint(&fp2, false)
        .unwrap());

    // Truncation audit measures true untruncated token lengths.
    let tok_json = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": {"[UNK]": 0, "alpha": 1, "beta": 2, "gamma": 3, "delta": 4, "eps": 5},
            "unk_token": "[UNK]"
        }
    }"#;
    let tok = Tokenizer::from_bytes(tok_json.as_bytes()).unwrap();
    let report = audit_chunk_truncation_with_tokenizer(
        &tok,
        4,
        &[
            ("s1", "alpha beta"),
            ("s2", "alpha beta gamma delta eps alpha"),
        ],
    )
    .unwrap();
    assert_eq!(report.total_chunks, 2);
    assert_eq!(report.truncated_chunks, 1);
    assert_eq!(report.max_observed_tokens, 6);
    assert_eq!(report.truncated_symbols, vec!["s2".to_string()]);
    assert!((report.truncation_rate - 0.5).abs() < 1e-9);
}

#[test]
fn p08_capability_threat_model_and_interval_closure() {
    // Interval closure overflow & non-increasing protection.
    assert_eq!(close_interval_end(100, 200).unwrap(), 199);
    assert!(close_interval_end(100, 100).is_err());
    assert!(close_interval_end(200, 100).is_err());
    assert!(close_interval_end(i64::MIN, i64::MIN).is_err());

    let repos: BTreeSet<i64> = [1, 2].into_iter().collect();
    let auth = TurnAuthContext {
        principal: "alice".into(),
        tenant_id: 7,
        permitted_repos: repos,
        permitted_ops: PermittedOps {
            read: true,
            write: true,
            supersede: false,
            retire: false,
            draft: true,
            attach_device: false,
        },
        policy_generation: 3,
        auth_expires_at_ns: 10_000,
        txn_snapshot_hlc: 42,
        valid_time_ns: Some(500),
        model_fingerprint: "bolt-e4b".into(),
        tokenizer_fingerprint: "tok-v1".into(),
        turn_id: "turn-1".into(),
    };
    let good_rec = MemoryRecord {
        id: 1,
        tenant_id: 7,
        repo_id: 1,
        state: "superseded".into(),
        memory_kind: "code".into(),
        origin_lineage_id: 1,
        symbol_path: "src/a.rs".into(),
        content: "x".into(),
        valid_from_ts: 100,
        valid_to_ts: 600,
        ingested_at: 100,
        superseded_by: Some(2),
        trust_ring: Default::default(),
    };
    assert!(check_row_eligibility(&good_rec, &auth, 1_000, 3).is_ok());

    let mut wrong_tenant = good_rec.clone();
    wrong_tenant.tenant_id = 99;
    assert!(check_row_eligibility(&wrong_tenant, &auth, 1_000, 3).is_err());

    let mut wrong_repo = good_rec.clone();
    wrong_repo.repo_id = 999;
    assert!(check_row_eligibility(&wrong_repo, &auth, 1_000, 3).is_err());

    let mut out_of_time = good_rec.clone();
    out_of_time.valid_to_ts = 499;
    assert!(check_row_eligibility(&out_of_time, &auth, 1_000, 3).is_err());
    // Active read rejects superseded row
    let mut active_auth = auth.clone();
    active_auth.valid_time_ns = None;
    assert!(check_row_eligibility(&good_rec, &active_auth, 1_000, 3).is_err());
    // Expired / stale policy gen rejected
    assert!(check_row_eligibility(&good_rec, &auth, 10_001, 3).is_err());
    assert!(check_row_eligibility(&good_rec, &auth, 1_000, 4).is_err());

    // CapabilityIssuer negative matrix
    let key = CapabilityKey::from_bytes([0x5au8; 32]);
    let mut issuer = CapabilityIssuer::new(key, 3, 1);
    let cap = issuer
        .mint(
            &auth,
            MintRequest {
                handle_id: "cap-1".into(),
                memory_ids: vec![10],
                revisions: vec![1],
                content_sha256: "abc".into(),
                byte_range: Some((0, 12)),
                token_range: Some((0, 4)),
                expires_at_ns: 9_000,
                adapter_fingerprint: "v4.1".into(),
            },
        )
        .unwrap();
    let read_op = PermittedOps::read_only();
    assert!(issuer.verify(&cap, &auth, 1_000, &read_op).is_ok());

    // 1. Forged/tampered field
    let mut forged = cap.clone();
    forged.tenant_id = 999;
    assert!(issuer.verify(&forged, &auth, 1_000, &read_op).is_err());

    // 2. Expired handle
    assert!(issuer.verify(&cap, &auth, 9_001, &read_op).is_err());

    // 3. Cross-tenant / wrong principal / wrong snapshot / wrong model
    let mut wrong_auth = auth.clone();
    wrong_auth.principal = "mallory".into();
    assert!(issuer.verify(&cap, &wrong_auth, 1_000, &read_op).is_err());
    let mut wrong_snap = auth.clone();
    wrong_snap.txn_snapshot_hlc = 99;
    assert!(issuer.verify(&cap, &wrong_snap, 1_000, &read_op).is_err());
    let mut wrong_model = auth.clone();
    wrong_model.model_fingerprint = "other".into();
    assert!(issuer.verify(&cap, &wrong_model, 1_000, &read_op).is_err());

    // 4. Operation escalation
    let mut need_retire = PermittedOps::read_only();
    need_retire.retire = true;
    assert!(issuer.verify(&cap, &auth, 1_000, &need_retire).is_err());

    // 5. Inverted byte range fails mint
    assert!(issuer
        .mint(
            &auth,
            MintRequest {
                handle_id: "bad-range".into(),
                memory_ids: vec![1],
                revisions: vec![1],
                content_sha256: "x".into(),
                byte_range: Some((10, 2)),
                token_range: None,
                expires_at_ns: 9_000,
                adapter_fingerprint: "v4.1".into(),
            }
        )
        .is_err());

    // 6. Derived intersection narrows repos and ops
    let mut auth_narrow = auth.clone();
    auth_narrow.permitted_repos = [1].into_iter().collect();
    auth_narrow.permitted_ops = PermittedOps::read_only();
    let cap_narrow = issuer
        .mint(
            &auth_narrow,
            MintRequest {
                handle_id: "cap-narrow".into(),
                memory_ids: vec![11],
                revisions: vec![2],
                content_sha256: "def".into(),
                byte_range: None,
                token_range: None,
                expires_at_ns: 5_000,
                adapter_fingerprint: "v4.1".into(),
            },
        )
        .unwrap();
    let derived = issuer
        .derive_intersection_capability(
            &[&cap, &cap_narrow],
            &auth,
            1_000,
            "cap-derived".into(),
            "ghi".into(),
            "v4.1".into(),
        )
        .unwrap();
    assert_eq!(derived.permitted_repos, [1].into_iter().collect());
    assert!(!derived.permitted_ops.write);
    assert!(derived.permitted_ops.read);
    assert_eq!(derived.expires_at_ns, 5_000);
    assert_eq!(derived.memory_ids, vec![10, 11]);

    // 7. Revocation, page generation bump, policy generation bump all fail closed
    issuer.revoke("cap-1");
    assert!(issuer.verify(&cap, &auth, 1_000, &read_op).is_err());
    issuer.bump_page_generation();
    assert!(issuer.verify(&cap_narrow, &auth, 1_000, &read_op).is_err());
    issuer.bump_policy_generation();
    assert!(issuer.verify(&derived, &auth, 1_000, &read_op).is_err());

    // Keep VALID_OPEN_END imported check clean
    assert_eq!(VALID_OPEN_END, i64::MAX);
}

#[test]
fn p09_decode_transaction_randomized_wraparound_rollback() {
    // Use tiny rings to force heavy wraparound while keeping sink preservation (2 sinks, 6 nonsinks, 4 local).
    let mut mgr = DecodeTransactionManager::new(DecodeState::new(4, 8, 2, 6));
    let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    for iter in 0..200u64 {
        let before_state = mgr.state().clone();
        let before_events = mgr.committed_events().len();
        let kind = if iter % 3 == 0 {
            BranchKind::ForcedLiteralCopy
        } else {
            BranchKind::LosslessSpeculative
        };
        let memory_enabled = iter % 5 != 0;
        mgr.begin_branch(kind, iter, memory_enabled).unwrap();

        if !memory_enabled {
            assert!(mgr.stage_citation(1).is_err());
            assert!(mgr.stage_mutation("m").is_err());
            assert!(mgr.stage_page_lease("p").is_err());
        }

        let n_steps = ((next_u64() % 11) + 1) as usize;
        for s in 0..n_steps {
            if memory_enabled && (next_u64() % 2 == 0) {
                mgr.stage_citation((iter * 100 + s as u64) as i64).unwrap();
            }
            if memory_enabled && (next_u64() % 3 == 0) {
                mgr.stage_mutation(format!("mut_{iter}_{s}")).unwrap();
            }
            if memory_enabled && (next_u64() % 3 == 0) {
                mgr.stage_page_lease(format!("lease_{iter}_{s}")).unwrap();
            }
            if next_u64() % 4 == 0 {
                mgr.stage_partial_utf8(&[0xe2, 0x82]).unwrap();
            }
            let tok = (next_u64() % 1000) as u32;
            let kv = next_u64();
            let hid = next_u64();
            mgr.propose_token(tok, kv, "x", hid, s as u64, iter)
                .unwrap();
        }

        // Occasionally leave unattached staging after the last proposed token.
        if memory_enabled && (next_u64() % 2 == 0) {
            mgr.stage_citation(999_999).unwrap();
            mgr.stage_page_lease("dangling_lease").unwrap();
        }

        let action = next_u64() % 3;
        if action == 0 {
            // Full rollback must match exact prior state bit-for-bit and emit 0 events.
            mgr.rollback().unwrap();
            assert_eq!(
                mgr.state(),
                &before_state,
                "rollback mismatch at iter {iter}"
            );
            assert_eq!(mgr.committed_events().len(), before_events);
        } else {
            // Partial prefix commit must match re-running ONLY the accepted steps cleanly!
            let k = (next_u64() % (n_steps as u64 + 1)) as usize;
            let accepted = mgr.commit_prefix(k).unwrap();
            assert_eq!(accepted, k);
            assert_eq!(mgr.state().abs_pos, before_state.abs_pos + k as u64);
            assert_eq!(mgr.state().tokens.len(), before_state.tokens.len() + k);
            assert!(!mgr.state().page_leases.contains("dangling_lease"));
            assert!(!mgr.state().pending_citations.contains(&999_999));
            if k == 0 {
                assert_eq!(
                    mgr.state(),
                    &before_state,
                    "commit_prefix(0) mismatch at iter {iter}"
                );
                assert_eq!(mgr.committed_events().len(), before_events);
            } else {
                assert_eq!(mgr.committed_events().len(), before_events + 1);
                let ev = mgr.committed_events().last().unwrap();
                assert_eq!(ev.committed_tokens.len(), k);
                assert_eq!(ev.kind, kind);
            }
        }
    }

    // Confirm sink slots 0 and 1 were written once and NEVER overwritten after wraparound!
    let s0 = mgr.state().global_ring[0].unwrap();
    let s1 = mgr.state().global_ring[1].unwrap();
    assert_eq!(s0.abs_pos, 0);
    assert_eq!(s1.abs_pos, 1);
}
