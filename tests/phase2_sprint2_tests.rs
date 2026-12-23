use mindfall::multi_vec::{
    compare_single_vs_multi_vector, maxsim_score, rank_multi_vector_pool, LabeledVector,
    MultiVectorDoc, MultiVectorQuery, VectorViewKind,
};
use mindfall::protocol::{ExactAtom, ExactQueryKind};
use mindfall::reranker::{
    classify_query_domain, rerank_domain_safe, select_dynamic_rerank_pool,
    DomainSafeRerankerConfig, LexicalSymbolReranker, QueryDomain, RerankCandidate,
};
use mindfall::runtime::HashEmbeddingProvider;
use mindfall::schema::VALID_OPEN_END;
use mindfall::sovereign::{
    evaluate_cdc_catchup, reconcile_offline_journals, redact_secrets, resolve_git_timestamp,
    CdcCatchupDecision, ChangeConsumerWatermark, GitCommitRecord, GitTimeResolution,
    OfflineJournalEntry,
};
use mindfall::store::{MemoryInput, MindfallStore};
use mindfall::structural::{
    certify_exact_atom_coverage, plan_selectivity_order, score_structural_candidates,
    StructuralCandidate, StructuralMetadata, StructuralQueryConstraints,
};
use mindfall::tokenizer::encode_boosted_sparse_terms;
use mindfall::tool_archive::{
    archive_tool_output, find_first_failing_tool_run, find_last_successful_tool_run,
    search_tool_diagnostics, ToolInvocationInput, ToolTrustLevel,
};
use tempfile::tempdir;

fn make_input(
    id: i64,
    tenant_id: i64,
    repo_id: i64,
    sym: &str,
    content: &str,
    emb: &HashEmbeddingProvider,
) -> MemoryInput {
    MemoryInput {
        id,
        tenant_id,
        repo_id,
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
fn p23_structural_selectivity_coverage_certificate_and_ranking() {
    let plan =
        plan_selectivity_order(&[("language=rust", 500), ("symbol=foo", 3), ("kind=fn", 50)]);
    assert_eq!(plan[0].predicate, "symbol=foo");
    assert_eq!(plan[1].predicate, "kind=fn");
    assert_eq!(plan[2].predicate, "language=rust");

    let atoms = vec![
        ExactAtom {
            text: "commit_guarded_supersede".into(),
            kind: ExactQueryKind::Identifier,
        },
        ExactAtom {
            text: "8080".into(),
            kind: ExactQueryKind::Identifier,
        },
    ];
    let cert_ok = certify_exact_atom_coverage(
        10,
        500,
        "src/store.rs::commit_guarded_supersede",
        "pub fn commit_guarded_supersede() { let port = 8080; }",
        &atoms,
    );
    assert!(cert_ok.complete);
    assert_eq!(cert_ok.matched_atoms.len(), 2);
    assert_eq!(cert_ok.byte_intervals.len(), 2);

    let cert_partial = certify_exact_atom_coverage(
        11,
        500,
        "src/store.rs::commit_guarded_supersede",
        "let port = 80801;", // word-boundary must reject 8080 inside 80801
        &atoms,
    );
    assert!(!cert_partial.complete);
    assert_eq!(cert_partial.matched_atoms, vec!["commit_guarded_supersede"]);

    let candidates = vec![
        StructuralCandidate {
            memory_id: 20,
            base_score: 0.70,
            graph_bonus: 9.0, // clamped to max_graph_bonus = 0.25
            metadata: StructuralMetadata {
                memory_id: 20,
                symbol_path: "src/store.rs::commit_guarded_supersede".into(),
                entity_kind: "fn".into(),
                language: "rust".into(),
                parent_symbol: Some("src/store.rs".into()),
                origin_lineage_id: 42,
                normalized_identifiers: vec!["commit_guarded_supersede".into()],
            },
            content: "port = 8080".into(),
            revision_ts: 500,
        },
        StructuralCandidate {
            memory_id: 21,
            base_score: 0.99,
            graph_bonus: 0.20,
            metadata: StructuralMetadata {
                memory_id: 21,
                symbol_path: "src/other.py::commit_guarded_supersede".into(),
                entity_kind: "fn".into(),
                language: "python".into(),
                parent_symbol: Some("src/other.py".into()),
                origin_lineage_id: 42,
                normalized_identifiers: vec!["commit_guarded_supersede".into()],
            },
            content: "port = 8080".into(),
            revision_ts: 500,
        },
        StructuralCandidate {
            memory_id: 22,
            base_score: 0.95,
            graph_bonus: 0.10,
            metadata: StructuralMetadata {
                memory_id: 22,
                symbol_path: "src/store.rs::helper".into(),
                entity_kind: "fn".into(),
                language: "rust".into(),
                parent_symbol: Some("src/store.rs".into()),
                origin_lineage_id: 42,
                normalized_identifiers: vec![],
            },
            content: "port = 9090".into(),
            revision_ts: 500,
        },
    ];
    let constraints = StructuralQueryConstraints {
        required_atoms: vec!["commit_guarded_supersede".into(), "8080".into()],
        entity_kinds: vec!["fn".into()],
        language: Some("rust".into()),
        path_prefix: Some("src/".into()),
        parent_symbol: Some("src/store.rs".into()),
        lineage_id: Some(42),
        max_graph_bonus: 0.25,
    };
    let ranked = score_structural_candidates(&candidates, &constraints);
    assert_eq!(ranked.len(), 1);
    assert_eq!(ranked[0].0, 20);
    assert!(ranked[0].2.complete);
    // base 0.70 + clamped graph 0.25 + ident_bonus 0.5*0.15 = 1.025
    assert!((ranked[0].1 - 1.025).abs() < 1e-6);
}

#[test]
fn p24_multi_vector_maxsim_parent_dedup_and_single_comparison() {
    // Doc 1 has a weak averaged single_vec, but its Signature view aligns with query.
    let d1_v1 = MultiVectorDoc {
        memory_id: 1,
        revision_ts: 100,
        single_vec: vec![0.1, 1.0, 0.0],
        views: vec![
            LabeledVector {
                kind: VectorViewKind::Signature,
                weight: 1.0,
                values: vec![1.0, 0.0, 0.0],
            },
            LabeledVector {
                kind: VectorViewKind::Body,
                weight: 1.0,
                values: vec![0.0, 1.0, 0.0],
            },
        ],
    };
    // Duplicate older revision of memory_id=1 with lower score must dedup.
    let d1_old = MultiVectorDoc {
        memory_id: 1,
        revision_ts: 50,
        single_vec: vec![0.0, 1.0, 0.0],
        views: vec![LabeledVector {
            kind: VectorViewKind::Body,
            weight: 1.0,
            values: vec![0.0, 0.0, 1.0],
        }],
    };
    // Doc 2 matches single_vec better than doc 1, but lacks the exact signature view.
    let d2 = MultiVectorDoc {
        memory_id: 2,
        revision_ts: 100,
        single_vec: vec![0.8, 0.6, 0.0],
        views: vec![LabeledVector {
            kind: VectorViewKind::Documentation,
            weight: 1.0,
            values: vec![0.5, 0.5, 0.0],
        }],
    };

    let mq = MultiVectorQuery {
        query_vecs: vec![(1.0, vec![2.0, 0.0, 0.0])], // non-unit norm exercises L2 norm
    };
    assert!((maxsim_score(&mq, &d1_v1) - 1.0).abs() < 1e-6);

    let ranked = rank_multi_vector_pool(&mq, &[d1_old.clone(), d1_v1.clone(), d2.clone()], 10);
    assert_eq!(ranked.len(), 2);
    assert_eq!(ranked[0].0, 1);
    assert_eq!(ranked[1].0, 2);

    let summary =
        compare_single_vs_multi_vector(&[d1_v1, d2], &[(vec![1.0, 0.0, 0.0], mq, vec![1])]);
    assert_eq!(summary.doc_count, 2);
    assert!(summary.multi_mrr > summary.single_mrr);
    assert!(summary.multi_vec_bytes_per_doc > 0);
}

#[test]
fn p25_domain_safe_reranker_preserves_prose_and_adapts_pool() {
    assert_eq!(
        classify_query_domain("Why did the team pick a clean design?", &[]),
        QueryDomain::Prose
    );
    assert_eq!(
        classify_query_domain("What was the setting as of 2026-05-01?", &[]),
        QueryDomain::Temporal
    );
    assert_eq!(
        classify_query_domain("Explain commit_guarded_supersede behavior", &[]),
        QueryDomain::CodeSymbol
    );
    assert_eq!(
        classify_query_domain("When did commit_guarded_supersede change?", &[]),
        QueryDomain::Mixed
    );

    let cfg = DomainSafeRerankerConfig {
        max_candidates: 4,
        min_candidates: 2,
        margin_skip_threshold: 0.35,
        enable_symbol_coverage_gate: true,
        min_symbol_coverage_ratio: 0.5,
    };
    let reranker = LexicalSymbolReranker::default();

    // Prose query must preserve exact Stage-1 baseline order untouched.
    let prose_cands = vec![
        RerankCandidate {
            id: 10,
            symbol_path: "a".into(),
            content: "first".into(),
            base_score: 0.51,
        },
        RerankCandidate {
            id: 20,
            symbol_path: "b".into(),
            content: "second".into(),
            base_score: 0.50,
        },
    ];
    let (dom, out) = rerank_domain_safe(
        "tell me about the meeting summary",
        &[],
        &prose_cands,
        &reranker,
        &cfg,
    )
    .unwrap();
    assert_eq!(dom, QueryDomain::Prose);
    assert_eq!(out[0].id, 10);
    assert_eq!(out[1].id, 20);

    // Wide margin skips reranking cleanly.
    let wide_cands = vec![
        RerankCandidate {
            id: 1,
            symbol_path: "a".into(),
            content: "x".into(),
            base_score: 0.95,
        },
        RerankCandidate {
            id: 2,
            symbol_path: "b".into(),
            content: "y".into(),
            base_score: 0.10,
        },
    ];
    assert_eq!(select_dynamic_rerank_pool(&wide_cands, &cfg), 0);

    // CodeSymbol query promotes candidate meeting symbol-coverage gate.
    let code_cands = vec![
        RerankCandidate {
            id: 100,
            symbol_path: "docs/notes.md".into(),
            content: "generic overview without target symbols".into(),
            base_score: 0.60,
        },
        RerankCandidate {
            id: 200,
            symbol_path: "src/store.rs::commit_guarded_supersede".into(),
            content: "fn commit_guarded_supersede() -> Result<()>".into(),
            base_score: 0.58,
        },
    ];
    let (dom_code, out_code) = rerank_domain_safe(
        "How does commit_guarded_supersede work?",
        &["commit_guarded_supersede".into()],
        &code_cands,
        &reranker,
        &cfg,
    )
    .unwrap();
    assert_eq!(dom_code, QueryDomain::CodeSymbol);
    assert_eq!(out_code[0].id, 200);
}

#[test]
fn p212_encrypted_store_wrong_key_fail_closed_and_hot_backup_restore() {
    let dir_pass = tempdir().unwrap();
    let dir_backup_parent = tempdir().unwrap();
    let backup_path = dir_backup_parent.path().join("backup");
    let dir_key = tempdir().unwrap();
    let emb = HashEmbeddingProvider::new(16);

    let saved_id;
    {
        let store =
            MindfallStore::create_encrypted(dir_pass.path(), 16, "correct-horse-battery").unwrap();
        saved_id = store.try_next_memory_id().unwrap();
        store
            .insert_memory(&make_input(
                saved_id,
                1,
                1,
                "cfg::secret_port",
                "port=8443 tls=1.3",
                &emb,
            ))
            .unwrap();
        store.flush_all().unwrap();
        let report = store.hot_backup(&backup_path).unwrap();
        assert!(report.files > 0);
    }

    // Wrong passphrase must fail closed on both original and backup.
    assert!(MindfallStore::open_encrypted(dir_pass.path(), "wrong-passphrase").is_err());
    assert!(MindfallStore::open_encrypted(&backup_path, "wrong-passphrase").is_err());

    // Correct passphrase reopens backup with exact content and monotonic ID sequence.
    {
        let restored =
            MindfallStore::open_encrypted(&backup_path, "correct-horse-battery").unwrap();
        let rec = restored.get_memory(saved_id).unwrap().unwrap();
        assert_eq!(rec.content, "port=8443 tls=1.3");
        let hits = restored
            .find_exact_fm_candidates(1, Some(1), None, None, "8443")
            .unwrap();
        assert!(!hits.is_empty());
        let next_id = restored.try_next_memory_id().unwrap();
        assert!(next_id > saved_id);
    }

    // Raw 32-byte key path also enforces fail-closed reopen.
    let key = [0x5au8; 32];
    let wrong_key = [0xa5u8; 32];
    {
        let store = MindfallStore::create_with_key(dir_key.path(), 16, &key).unwrap();
        let id = store.try_next_memory_id().unwrap();
        store
            .insert_memory(&make_input(id, 1, 1, "cfg::keyed", "alpha=999", &emb))
            .unwrap();
    }
    assert!(MindfallStore::open_with_key(dir_key.path(), &wrong_key).is_err());
    let reopened = MindfallStore::open_with_key(dir_key.path(), &key).unwrap();
    let hits = reopened
        .find_by_symbol_path(1, 1, "cfg::keyed", None)
        .unwrap();
    assert_eq!(hits.len(), 1);
}

#[test]
fn p212_cdc_catchup_offline_reconcile_git_ambiguity_and_secret_redaction() {
    // CDC catch-up vs snapshot rebuild.
    let inc = evaluate_cdc_catchup(
        &ChangeConsumerWatermark {
            consumer_id: "idx-a".into(),
            last_applied_epoch: 10,
            retention_floor_epoch: 5,
        },
        15,
    );
    assert_eq!(
        inc,
        CdcCatchupDecision::ApplyIncremental {
            from_epoch: 11,
            to_epoch: 15
        }
    );
    let reb = evaluate_cdc_catchup(
        &ChangeConsumerWatermark {
            consumer_id: "idx-b".into(),
            last_applied_epoch: 3,
            retention_floor_epoch: 5,
        },
        15,
    );
    assert!(matches!(
        reb,
        CdcCatchupDecision::RebuildFromSnapshot { .. }
    ));

    // Offline journal reconciliation: identical converges, divergent conflicts explicitly.
    let left = vec![
        OfflineJournalEntry {
            writer_id: "laptop-a".into(),
            op_seq: 1,
            symbol_path: "cfg::same".into(),
            base_revision_ts: 100,
            new_content: "v=2".into(),
            ts_ns: 200,
        },
        OfflineJournalEntry {
            writer_id: "laptop-a".into(),
            op_seq: 2,
            symbol_path: "cfg::conflict".into(),
            base_revision_ts: 100,
            new_content: "port=8081".into(),
            ts_ns: 210,
        },
    ];
    let right = vec![
        OfflineJournalEntry {
            writer_id: "laptop-b".into(),
            op_seq: 1,
            symbol_path: "cfg::same".into(),
            base_revision_ts: 100,
            new_content: "v=2".into(),
            ts_ns: 205,
        },
        OfflineJournalEntry {
            writer_id: "laptop-b".into(),
            op_seq: 2,
            symbol_path: "cfg::conflict".into(),
            base_revision_ts: 100,
            new_content: "port=9090".into(),
            ts_ns: 212,
        },
    ];
    let rep = reconcile_offline_journals(&left, &right);
    assert_eq!(rep.applied.len(), 1);
    assert_eq!(rep.applied[0].symbol_path, "cfg::same");
    assert_eq!(rep.conflicts.len(), 1);
    assert_eq!(rep.conflicts[0].symbol_path, "cfg::conflict");

    // Git timestamp mapping surfaces exact match, tie ambiguity, and not-found.
    let commits = vec![
        GitCommitRecord {
            commit_hash: "aaa111".into(),
            commit_ts_ns: 1000,
            branch: "main".into(),
        },
        GitCommitRecord {
            commit_hash: "bbb222".into(),
            commit_ts_ns: 2000,
            branch: "main".into(),
        },
        GitCommitRecord {
            commit_hash: "ccc333".into(),
            commit_ts_ns: 2000,
            branch: "feat".into(),
        },
    ];
    assert!(matches!(
        resolve_git_timestamp(&commits, 500),
        GitTimeResolution::NotFound
    ));
    assert!(matches!(
        resolve_git_timestamp(&commits, 1500),
        GitTimeResolution::Exact(ref c) if c.commit_hash == "aaa111"
    ));
    assert!(matches!(
        resolve_git_timestamp(&commits, 2500),
        GitTimeResolution::Ambiguous(ref list) if list.len() == 2
    ));

    // Secret redaction covers PEM, Bearer, prefixes, and kv assignments linearly.
    let leak_sample = concat!(
        "header\n",
        "-----BEGIN RSA PRIVATE KEY-----\n",
        "MIIEowIBAAKCAQEAsecretkeybytes\n",
        "-----END RSA PRIVATE KEY-----\n",
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig\n",
        "openai=sk-1234567890abcdef1234\n",
        "gh=ghp_1234567890abcdef\n",
        "aws=AKIAIOSFODNN7EXAMPLE\n",
        "password=\"hunter2\"\n",
        "ok line\n"
    );
    let redacted = redact_secrets(leak_sample);
    assert!(!redacted.redacted_text.contains("secretkeybytes"));
    assert!(!redacted.redacted_text.contains("eyJhbGciOiJIUzI1NiJ9"));
    assert!(!redacted.redacted_text.contains("sk-1234567890abcdef1234"));
    assert!(!redacted.redacted_text.contains("ghp_1234567890abcdef"));
    assert!(!redacted.redacted_text.contains("AKIAIOSFODNN7EXAMPLE"));
    assert!(!redacted.redacted_text.contains("hunter2"));
    assert!(redacted.redacted_text.contains("ok line"));
    assert!(redacted.redactions_applied >= 6);
}

#[test]
fn p213_tool_output_archive_redaction_truncation_and_scoped_queries() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 16).unwrap();
    let emb = HashEmbeddingProvider::new(16);

    // Run 1: successful build with a secret that must be redacted before indexing.
    let r1 = archive_tool_output(
        &store,
        &emb,
        &ToolInvocationInput {
            tenant_id: 1,
            repo_id: 1,
            tool_name: "cargo_test".into(),
            args_json: r#"["test"]"#.into(),
            invocation_id: "inv-001".into(),
            env_summary: "linux-x64".into(),
            exit_code: 0,
            source_revision: "rev-a".into(),
            started_at_ns: 1000,
            finished_at_ns: 1100,
            trust_level: ToolTrustLevel::VerifiedLocal,
            raw_output: "all ok token=super_secret_xyz\n".into(),
            max_indexed_bytes: 1024,
            chunk_max_bytes: 128,
        },
    )
    .unwrap();
    assert_eq!(r1.redactions_applied, 1);
    assert!(!r1.truncated);
    let rec1 = store.get_memory(r1.memory_ids[0]).unwrap().unwrap();
    assert!(!rec1.content.contains("super_secret_xyz"));
    assert!(rec1.content.contains("[REDACTED:token]"));

    // Run 2: failing build with exact compiler diagnostic and UTF-8 multibyte text.
    let r2 = archive_tool_output(
        &store,
        &emb,
        &ToolInvocationInput {
            tenant_id: 1,
            repo_id: 1,
            tool_name: "cargo_test".into(),
            args_json: r#"["test"]"#.into(),
            invocation_id: "inv-002".into(),
            env_summary: "linux-x64".into(),
            exit_code: 101,
            source_revision: "rev-b".into(),
            started_at_ns: 2000,
            finished_at_ns: 2100,
            trust_level: ToolTrustLevel::SandboxedTool,
            raw_output: "error[E0308]: mismatched types — expected i64\n".into(),
            max_indexed_bytes: 1024,
            chunk_max_bytes: 24,
        },
    )
    .unwrap();
    assert!(r2.chunks_stored >= 2);
    assert!(!r2.truncated);

    // Run 3: oversized output truncated honestly at max_indexed_bytes.
    let r3 = archive_tool_output(
        &store,
        &emb,
        &ToolInvocationInput {
            tenant_id: 1,
            repo_id: 1,
            tool_name: "cargo_test".into(),
            args_json: r#"["check"]"#.into(),
            invocation_id: "inv-003".into(),
            env_summary: "linux-x64".into(),
            exit_code: 101,
            source_revision: "rev-c".into(),
            started_at_ns: 3000,
            finished_at_ns: 3100,
            trust_level: ToolTrustLevel::ExternalUntrusted,
            raw_output: "x".repeat(200),
            max_indexed_bytes: 40,
            chunk_max_bytes: 20,
        },
    )
    .unwrap();
    assert!(r3.truncated);
    assert_eq!(r3.indexed_bytes, 40);
    assert_eq!(r3.total_bytes, 200);

    let last_ok = find_last_successful_tool_run(&store, 1, 1, "cargo_test")
        .unwrap()
        .unwrap();
    assert_eq!(last_ok.source_revision, "rev-a");

    let first_fail = find_first_failing_tool_run(&store, 1, 1, "cargo_test")
        .unwrap()
        .unwrap();
    assert_eq!(first_fail.source_revision, "rev-b");

    let diags = search_tool_diagnostics(&store, 1, 1, Some("cargo_test"), "error[E0308]").unwrap();
    assert_eq!(diags.len(), 1);
    assert_eq!(diags[0].invocation_id, "inv-002");

    // Cross-tenant query must return nothing (fail closed).
    assert!(search_tool_diagnostics(&store, 2, 1, None, "error[E0308]")
        .unwrap()
        .is_empty());
}

#[test]
fn p22_protocol_graph_expand_authorized_and_snapshot_pinned() {
    use mindfall::protocol::{ProtocolContext, ProtocolExecutor, ProtocolOutcome};
    use mindfall::retrieval::{insert_edge_batch, EdgeInput};
    use mindfall::verifier::{verify_answer, TurnEvidenceMap, VerificationOutcome, VerifierPolicy};

    let dir = tempdir().unwrap();
    let emb = HashEmbeddingProvider::new(64);
    let store = MindfallStore::create(dir.path(), 64).unwrap();

    // Primary hit + authorized 1-hop neighbor + cross-tenant forbidden + retired forbidden.
    store
        .insert_memory(&make_input(
            1,
            1,
            1,
            "src/alpha.rs::entry",
            "pub fn entry() { call_helper_target(); }",
            &emb,
        ))
        .unwrap();
    store
        .insert_memory(&make_input(
            2,
            1,
            1,
            "src/beta.rs::helper_target",
            "pub fn helper_target() -> &'static str { \"graph_neighbor_token\" }",
            &emb,
        ))
        .unwrap();
    store
        .insert_memory(&make_input(
            3,
            2,
            1,
            "src/secret.rs::other_tenant",
            "tenant_two_secret_value",
            &emb,
        ))
        .unwrap();
    store
        .insert_memory(&make_input(
            4,
            1,
            1,
            "src/old.rs::retired_target",
            "retired_neighbor_value",
            &emb,
        ))
        .unwrap();
    store.retire_memory(4, 200).unwrap();

    insert_edge_batch(
        &store,
        &[
            EdgeInput {
                edge_id: 1,
                tenant_id: 1,
                repo_id: 1,
                src_memory_id: 1,
                dst_memory_id: 2,
                edge_kind: "calls".into(),
                weight: 1.0,
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
            },
            EdgeInput {
                edge_id: 2,
                tenant_id: 1,
                repo_id: 1,
                src_memory_id: 1,
                dst_memory_id: 3,
                edge_kind: "calls".into(),
                weight: 5.0,
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
            },
            EdgeInput {
                edge_id: 3,
                tenant_id: 1,
                repo_id: 1,
                src_memory_id: 1,
                dst_memory_id: 4,
                edge_kind: "calls".into(),
                weight: 5.0,
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
            },
        ],
    )
    .unwrap();

    // Pre-existing active node 6 used to test edge-only post-snapshot isolation.
    store
        .insert_memory(&make_input(
            6,
            1,
            1,
            "src/existing.rs::edge_only_target",
            "edge_only_post_snapshot_target",
            &emb,
        ))
        .unwrap();

    // Capture MVCC snapshot BEFORE adding post-snapshot node 5 + edges 4 and 5.
    let snap = store.begin_turn_snapshot();
    store
        .insert_memory(&make_input(
            5,
            1,
            1,
            "src/future.rs::post_snap",
            "post_snapshot_neighbor",
            &emb,
        ))
        .unwrap();
    insert_edge_batch(
        &store,
        &[
            EdgeInput {
                edge_id: 4,
                tenant_id: 1,
                repo_id: 1,
                src_memory_id: 1,
                dst_memory_id: 5,
                edge_kind: "calls".into(),
                weight: 9.0,
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
            },
            EdgeInput {
                edge_id: 5,
                tenant_id: 1,
                repo_id: 1,
                src_memory_id: 1,
                dst_memory_id: 6,
                edge_kind: "calls".into(),
                weight: 10.0,
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
            },
        ],
    )
    .unwrap();

    let ctx = ProtocolContext {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 300,
        default_limit: 1,
        expand_graph_neighbors: true,
        touch_stats_on_query: false,
        read_snapshot: Some(snap.snapshot()),
        ..Default::default()
    };
    let exec = ProtocolExecutor::new(&store, Some(std::sync::Arc::new(emb.clone())), ctx.clone());
    let out = exec
        .execute_span(r#"<mem_query mode="hybrid" limit="1">call_helper_target</mem_query>"#)
        .unwrap();
    let ProtocolOutcome::Query { hits, .. } = out else {
        panic!("expected query outcome");
    };
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, 1);
    let nb_ids: Vec<i64> = hits[0].neighbors.iter().map(|n| n.id).collect();
    assert_eq!(
        nb_ids,
        vec![2],
        "only authorized active pre-snapshot neighbor 2 may be attached"
    );

    // TurnEvidenceMap must keep primary alias 1=hit[0] and verify citations to neighbor 2.
    let mut ev_map = TurnEvidenceMap::new();
    ev_map.register_hits(&hits);
    assert_eq!(ev_map.lookup_alias(1).unwrap().memory_id, 1);
    assert_eq!(ev_map.lookup_alias(2).unwrap().memory_id, 2);
    let rep = verify_answer(
        "Found `graph_neighbor_token` in [mem:2].",
        &ev_map,
        &VerifierPolicy::default(),
    );
    assert_eq!(rep.outcome, VerificationOutcome::Verified);

    // mode="exact" must NEVER attach un-matched graph neighbors.
    let exact_out = exec
        .execute_span(r#"<mem_query mode="exact" limit="1">call_helper_target</mem_query>"#)
        .unwrap();
    let ProtocolOutcome::Query {
        hits: exact_hits, ..
    } = exact_out
    else {
        panic!("expected exact query outcome");
    };
    assert_eq!(exact_hits.len(), 1);
    assert!(exact_hits[0].neighbors.is_empty());
}

#[test]
fn p28_protocol_guarded_supersede_rejects_competing_active_head() {
    use mindfall::protocol::{ProtocolContext, ProtocolExecutor, ProtocolOutcome};

    let dir = tempdir().unwrap();
    let emb = HashEmbeddingProvider::new(64);
    let store = MindfallStore::create(dir.path(), 64).unwrap();
    let id1 = store.next_memory_id();
    let id2 = store.next_memory_id();
    let id3 = store.next_memory_id();
    let id4 = store.next_memory_id();

    store
        .insert_memory(&make_input(id1, 1, 1, "cfg/port.toml", "port = 8080", &emb))
        .unwrap();
    store
        .insert_memory(&make_input(id2, 1, 1, "cfg/port.toml", "port = 9090", &emb))
        .unwrap();
    store
        .insert_memory(&make_input(id3, 1, 1, "", "note alpha", &emb))
        .unwrap();
    store
        .insert_memory(&make_input(id4, 1, 1, "", "note beta", &emb))
        .unwrap();

    let ctx = ProtocolContext {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 500,
        allow_mutations: true,
        guarded_supersede: true,
        ..Default::default()
    };
    let exec = ProtocolExecutor::new(&store, Some(std::sync::Arc::new(emb)), ctx);

    // Competing active record with the same non-empty symbol_path must be rejected,
    // even if the replacement tries to rename or clear symbol_path (Codex R7 P1-02).
    for attempt in [
        format!(r#"<mem_supersede id="{id1}">port = 7070</mem_supersede>"#),
        format!(r#"<mem_supersede id="{id1}" symbol="">port = 7070</mem_supersede>"#),
        format!(
            r#"<mem_supersede id="{id1}" symbol="cfg/renamed.toml">port = 7070</mem_supersede>"#
        ),
    ] {
        let err = exec.execute_span(&attempt).unwrap_err();
        assert!(
            err.to_string().contains("guarded supersede conflict"),
            "unexpected error for {attempt}: {err}"
        );
    }

    // Empty-symbol notes must NOT falsely collide under guarded_supersede.
    let ok_note = exec
        .execute_span(&format!(
            r#"<mem_supersede id="{id3}">note alpha v2</mem_supersede>"#
        ))
        .unwrap();
    assert!(matches!(ok_note, ProtocolOutcome::Supersede { old_id, .. } if old_id == id3));

    // Uncontested named symbol supersedes cleanly once the competing head is retired.
    store.retire_memory(id2, 600).unwrap();
    let exec2 = ProtocolExecutor::new(
        &store,
        None,
        ProtocolContext {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 700,
            allow_mutations: true,
            guarded_supersede: true,
            ..Default::default()
        },
    );
    let ok_named = exec2
        .execute_span(&format!(
            r#"<mem_supersede id="{id1}">port = 7070</mem_supersede>"#
        ))
        .unwrap();
    assert!(matches!(ok_named, ProtocolOutcome::Supersede { old_id, .. } if old_id == id1));
}

#[test]
fn p213_cli_archive_tool_json_and_verifier_flags() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("tool_db");
    let tool_json = dir.path().join("tool_inv.json");
    std::fs::write(
        &tool_json,
        serde_json::json!({
            "tool_name": "cargo_test",
            "invocation_id": "inv-cli-1",
            "env_summary": "API_KEY=sk-meta-secret-999999999999",
            "exit_code": 101,
            "source_revision": "abc123",
            "raw_output": "token=sk-test-secret-1234567890abcdef failed error[E0599] unique_tool_marker"
        })
        .to_string(),
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");

    // Reject conflicting --archive-tool-json + --serve.
    let bad = std::process::Command::new(bin)
        .args([
            "--db",
            db_path.to_str().unwrap(),
            "--allow-hash-embedder",
            "--archive-tool-json",
            tool_json.to_str().unwrap(),
            "--serve",
            "127.0.0.1:0",
        ])
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(2));

    // Archive tool output with secret redaction.
    let arch = std::process::Command::new(bin)
        .args([
            "--db",
            db_path.to_str().unwrap(),
            "--allow-hash-embedder",
            "--now-ns",
            "1000",
            "--archive-tool-json",
            tool_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        arch.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&arch.stderr)
    );
    let receipt: serde_json::Value = serde_json::from_slice(&arch.stdout).unwrap();
    assert!(receipt["redactions_applied"].as_u64().unwrap() >= 1);
    assert_eq!(receipt["chunks_stored"].as_u64().unwrap(), 1);

    // Persisted tool_output is retrievable via --exec-span and secret is absent.
    let q = std::process::Command::new(bin)
        .args([
            "--db",
            db_path.to_str().unwrap(),
            "--allow-hash-embedder",
            "--now-ns",
            "2000",
            "--exec-span",
            r#"<mem_query mode="exact">unique_tool_marker</mem_query>"#,
        ])
        .output()
        .unwrap();
    assert!(
        q.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&q.stderr)
    );
    let q_out = String::from_utf8_lossy(&q.stdout);
    assert!(q_out.contains("unique_tool_marker"));
    assert!(!q_out.contains("sk-test-secret-1234567890abcdef"));
    assert!(!q_out.contains("sk-meta-secret-999999999999"));
    assert!(q_out.contains("trust_level=external_untrusted"));

    // Verify --verify-answer, --ordinal-aliases, and --record-utility flags run cleanly.
    let scr = std::process::Command::new(bin)
        .args([
            "--db",
            db_path.to_str().unwrap(),
            "--allow-hash-embedder",
            "--now-ns",
            "3000",
            "--verify-answer",
            "--ordinal-aliases",
            "--record-utility",
            "--scripted",
            r#"<mem_query mode="exact">unique_tool_marker</mem_query> Saw `unique_tool_marker` [mem:1]."#,
        ])
        .output()
        .unwrap();
    assert!(
        scr.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&scr.stderr)
    );
    let err_out = String::from_utf8_lossy(&scr.stderr);
    assert!(
        err_out.contains("verify=verified"),
        "expected verify=verified in stderr, got: {err_out}"
    );
}
