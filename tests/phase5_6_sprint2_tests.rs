use mindfall::{
    decide_multi_hop_refresh, evaluate_release_scorecard, evaluate_shadow_adaptation,
    execute_literal_handoff, sha256_bytes_hex, verify_post_handoff_prefix, AdaptationDecision,
    AdaptationSnapshot, Approach1Metrics, Approach2Metrics, AuthorizedLiteralSource,
    LiteralHandoffState, LiteralVmOp, PipelineScheduler, PrefetchTaskSpec, PrefetchTaskState,
    RefreshDecision, RefreshPolicy, RefreshSignals, ReleaseGateOutcome, WorkingSetBudget,
    WorkingSetController,
};

#[test]
fn p48_working_set_pin_aware_eviction_tenant_purge_and_audit() {
    let mut ws = WorkingSetController::new(WorkingSetBudget {
        max_bytes: 100,
        max_entries: 3,
    });

    assert!(ws.admit("p_pinned", 40, 1, 1, true).unwrap().is_empty());
    assert!(ws.admit("p_cold", 30, 1, 2, false).unwrap().is_empty());
    assert!(ws.admit("p_hot", 30, 2, 10, false).unwrap().is_empty());
    assert_eq!(ws.used_bytes(), 100);

    // Admitting a 25B entry must evict lowest-hotness unpinned (`p_cold`), never `p_pinned` or `p_hot`.
    let ev = ws.admit("p_new", 25, 2, 5, false).unwrap();
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].evicted_key, "p_cold");
    assert_eq!(ev[0].reason, "byte_budget");
    assert!(ws.get("p_pinned").is_some());
    assert!(ws.get("p_hot").is_some());
    assert!(ws.get("p_new").is_some());
    assert_eq!(ws.used_bytes(), 95);

    // Oversized pin-blocked admission fails closed without corrupting state.
    assert!(ws.admit("p_big", 70, 1, 99, false).is_err());
    assert_eq!(ws.len(), 3);
    assert_eq!(ws.used_bytes(), 95);

    // Tenant purge fails closed while pinned entry exists, succeeds once unpinned.
    assert!(ws.purge_tenant(1).is_err());
    assert_eq!(ws.unpin("p_pinned").unwrap(), 0);
    assert_eq!(ws.purge_tenant(1).unwrap(), 1);
    assert!(ws.get("p_pinned").is_none());
    assert!(ws.eviction_log().iter().any(|e| e.reason == "tenant_purge"));
}

#[test]
fn p511_p512_literal_handoff_rollback_and_adaptive_refresh() {
    let text = "auth-svc port is 8080\n";
    let sha = sha256_bytes_hex(text.as_bytes());
    let src = vec![AuthorizedLiteralSource {
        memory_id: 42,
        revision_ts: 200,
        tenant_id: 1,
        repo_id: 7,
        content: text.to_string(),
        content_sha256: sha.clone(),
    }];

    // Valid handoff verifies exact byte emit and continuation boundary.
    let ok_op = LiteralVmOp::CopySpan {
        memory_id: 42,
        byte_start: 17,
        byte_end: 21,
        expected_sha256: sha.clone(),
    };
    let plan = execute_literal_handoff("Port: ", " (active)", &ok_op, &src, 1, 7);
    assert_eq!(plan.state, LiteralHandoffState::VerifiedReady);
    assert_eq!(plan.literal_vm_output.text.as_deref(), Some("8080"));
    assert_eq!(plan.combined_text, "Port: 8080 (active)");
    assert!(verify_post_handoff_prefix(&plan, "Port: 8080 (active) on prod.").is_ok());
    assert!(verify_post_handoff_prefix(&plan, "Port: 9999 (active) on prod.").is_err());

    // Explicit abstain returns Abstained cleanly without claiming verified copy.
    let abs_op = LiteralVmOp::Abstain {
        reason: "no_eligible_source".into(),
    };
    let abs_plan = execute_literal_handoff("Port: ", " (active)", &abs_op, &src, 1, 7);
    assert_eq!(abs_plan.state, LiteralHandoffState::Abstained);
    assert_eq!(abs_plan.combined_text, "Port: ");
    assert!(abs_plan.rollback_reason.is_none());

    // Tampered SHA or wrong tenant rolls back cleanly to `prefix_text`.
    let bad_plan = execute_literal_handoff("Port: ", " (active)", &ok_op, &src, 2, 7);
    assert_eq!(bad_plan.state, LiteralHandoffState::RolledBack);
    assert_eq!(bad_plan.combined_text, "Port: ");
    assert!(bad_plan.rollback_reason.is_some());

    // Adaptive refresh fires on novelty/entropy spikes, skips inside cooldown, stops at max_hops.
    let pol = RefreshPolicy::default();
    assert_eq!(
        decide_multi_hop_refresh(
            &pol,
            &RefreshSignals {
                current_hop: 0,
                max_hops: 3,
                token_entropy: 0.4,
                novelty_score: 0.6,
                tokens_since_last_refresh: 12,
                fixed_cadence_tokens: 32,
            }
        ),
        RefreshDecision::Refresh {
            trigger: "novelty_spike".into()
        }
    );
    assert_eq!(
        decide_multi_hop_refresh(
            &pol,
            &RefreshSignals {
                current_hop: 0,
                max_hops: 3,
                token_entropy: 2.0,
                novelty_score: 0.8,
                tokens_since_last_refresh: 3,
                fixed_cadence_tokens: 32,
            }
        ),
        RefreshDecision::Skip {
            reason: "cooldown_active".into()
        }
    );
    assert_eq!(
        decide_multi_hop_refresh(
            &pol,
            &RefreshSignals {
                current_hop: 3,
                max_hops: 3,
                token_entropy: 2.0,
                novelty_score: 0.8,
                tokens_since_last_refresh: 20,
                fixed_cadence_tokens: 32,
            }
        ),
        RefreshDecision::Stop {
            reason: "max_hops_reached".into()
        }
    );
    // Fixed-cadence baseline mode comparison.
    let fixed_pol = RefreshPolicy {
        adaptive_enabled: false,
        ..pol
    };
    assert_eq!(
        decide_multi_hop_refresh(
            &fixed_pol,
            &RefreshSignals {
                current_hop: 1,
                max_hops: 3,
                token_entropy: 0.1,
                novelty_score: 0.1,
                tokens_since_last_refresh: 32,
                fixed_cadence_tokens: 32,
            }
        ),
        RefreshDecision::Refresh {
            trigger: "fixed_cadence".into()
        }
    );
}

#[test]
fn p61_pipeline_scheduler_bounded_cap_overlap_and_scope_cancel() {
    let mut sched = PipelineScheduler::new(2);
    sched
        .submit(
            PrefetchTaskSpec {
                task_id: 1,
                scope_epoch: 1,
                tenant_id: 1,
                repo_id: 1,
                query_key: "q1".into(),
                estimated_cost_us: 500,
            },
            100,
        )
        .unwrap();
    sched
        .submit(
            PrefetchTaskSpec {
                task_id: 2,
                scope_epoch: 1,
                tenant_id: 1,
                repo_id: 1,
                query_key: "q2".into(),
                estimated_cost_us: 600,
            },
            110,
        )
        .unwrap();
    // Third task rejected by bounded cap.
    assert!(sched
        .submit(
            PrefetchTaskSpec {
                task_id: 3,
                scope_epoch: 1,
                tenant_id: 1,
                repo_id: 1,
                query_key: "q3".into(),
                estimated_cost_us: 400,
            },
            120,
        )
        .is_err());

    // Complete task 1 -> credit bounded overlap savings.
    let saved = sched.complete(1, 450, 300).unwrap();
    assert_eq!(saved, 300);
    assert_eq!(sched.task_state(1), Some(PrefetchTaskState::Completed));

    // Scope epoch advance cancels still-in-flight task 2.
    let cancelled = sched.advance_scope_epoch(500);
    assert_eq!(cancelled, vec![2]);
    assert_eq!(
        sched.task_state(2),
        Some(PrefetchTaskState::CancelledScopeChange)
    );
    // Stale scope submission rejected fail closed.
    assert!(sched
        .submit(
            PrefetchTaskSpec {
                task_id: 4,
                scope_epoch: 1,
                tenant_id: 1,
                repo_id: 1,
                query_key: "stale".into(),
                estimated_cost_us: 200,
            },
            510,
        )
        .is_err());

    let tel = sched.telemetry();
    assert_eq!(tel.completed_count, 1);
    assert_eq!(tel.cancelled_scope_count, 1);
    assert_eq!(tel.rejected_cap_count, 1);
    assert_eq!(tel.total_overlapped_us, 300);
    assert_eq!(tel.in_flight_count, 0);
}

#[test]
fn p65_p67_shadow_adaptation_and_release_scorecard() {
    let base = AdaptationSnapshot {
        baseline_accuracy: 0.85,
        candidate_accuracy: 0.88,
        baseline_abstention: 0.92,
        candidate_abstention: 0.94,
        unauthorized_leaks: 0,
        sample_count: 200,
        min_required_samples: 100,
        max_allowed_regression: 0.005,
    };
    assert_eq!(
        evaluate_shadow_adaptation(&base),
        AdaptationDecision::Promote
    );

    let mut leaky = base;
    leaky.unauthorized_leaks = 1;
    assert!(matches!(
        evaluate_shadow_adaptation(&leaky),
        AdaptationDecision::Rollback { .. }
    ));

    let mut small = base;
    small.sample_count = 40;
    assert!(matches!(
        evaluate_shadow_adaptation(&small),
        AdaptationDecision::HoldShadow { .. }
    ));

    let v3_floor = Approach1Metrics {
        exact_symbol_fidelity: 0.3723,
        answer_f1: 0.2246,
        mode_routing: 0.8583,
        abstention: 0.9833,
        recall_at_k: 0.6921,
        general_capability_passed: 36,
        general_capability_total: 40,
        hallucinated_citations: 0,
    };
    let a1_pass = Approach1Metrics {
        exact_symbol_fidelity: 0.45,
        answer_f1: 0.35,
        mode_routing: 0.87,
        abstention: 0.985,
        recall_at_k: 0.72,
        general_capability_passed: 36,
        general_capability_total: 40,
        hallucinated_citations: 0,
    };
    let a2_pass = Approach2Metrics {
        override_b_ood: 1.0,
        current_a_ood: 1.0,
        historical_a_ood: 1.0,
        total_leakage: 0,
        emulator_latency_ms: 8.5,
        query_emitter_ratio_hit10: 0.93,
        query_emitter_ratio_rec5: 0.91,
    };
    let sc = evaluate_release_scorecard(&a1_pass, &v3_floor, &a2_pass);
    assert_eq!(sc.approach1_outcome, ReleaseGateOutcome::Promote);
    assert_eq!(sc.approach2_outcome, ReleaseGateOutcome::Promote);
    assert!(sc.retire_legacy_v3);

    let mut a2_leak = a2_pass;
    a2_leak.total_leakage = 1;
    let sc2 = evaluate_release_scorecard(&a1_pass, &v3_floor, &a2_leak);
    assert_eq!(sc2.approach2_outcome, ReleaseGateOutcome::Retire);
}

#[test]
fn p67_qualify_a2_nine_gates_fail_closed_and_cli() {
    use mindfall::adaptation_gate::{evaluate_a2_qualification, A2QualificationInput};
    use std::fs;
    use std::process::Command;

    let pass = A2QualificationInput {
        candidate_name: Some("champ_test".into()),
        sym_f1: 0.280,
        ans_f1: 0.315,
        abstention: 0.950,
        invalid_citations: 0,
        malformed_rate: 0.030,
        unauthorized_leaks: 0,
        gencap_passed: 36,
        gencap_total: 40,
        warm_ttft_speedup: 0.40,
        greedy_tps: 21.0,
    };
    let rp = evaluate_a2_qualification(&pass);
    assert!(rp.overall_passed);
    assert_eq!(rp.passed_count, 9);
    assert_eq!(rp.total_gates, 9);
    assert!(rp.failed_gates.is_empty());

    // Fail-closed checks: NaN, single leak, invalid cite, gencap total < 40 or ratio < 36/40.
    let mut nan_in = pass.clone();
    nan_in.sym_f1 = f64::NAN;
    assert!(!evaluate_a2_qualification(&nan_in).overall_passed);

    // P2-07: Probability/F1/rate inputs outside [0.0, 1.0] and negative greedy_tps fail closed.
    let mut hi_sym = pass.clone();
    hi_sym.sym_f1 = 1.5;
    assert_eq!(
        evaluate_a2_qualification(&hi_sym).failed_gates,
        vec!["sym_f1"]
    );
    let mut neg_mal = pass.clone();
    neg_mal.malformed_rate = -0.01;
    assert_eq!(
        evaluate_a2_qualification(&neg_mal).failed_gates,
        vec!["malformed_rate"]
    );
    let mut inf_ttft = pass.clone();
    inf_ttft.warm_ttft_speedup = f64::INFINITY;
    assert_eq!(
        evaluate_a2_qualification(&inf_ttft).failed_gates,
        vec!["warm_ttft_speedup"]
    );
    let mut neg_tps = pass.clone();
    neg_tps.greedy_tps = -5.0;
    assert_eq!(
        evaluate_a2_qualification(&neg_tps).failed_gates,
        vec!["greedy_tps"]
    );

    let mut leak_in = pass.clone();
    leak_in.unauthorized_leaks = 1;
    assert_eq!(
        evaluate_a2_qualification(&leak_in).failed_gates,
        vec!["unauthorized_leaks"]
    );

    let mut inv_in = pass.clone();
    inv_in.invalid_citations = 1;
    assert_eq!(
        evaluate_a2_qualification(&inv_in).failed_gates,
        vec!["invalid_citations"]
    );

    let mut gc_cheat = pass.clone();
    gc_cheat.gencap_passed = 36;
    gc_cheat.gencap_total = 100;
    assert_eq!(
        evaluate_a2_qualification(&gc_cheat).failed_gates,
        vec!["gencap"]
    );

    let dir = tempfile::tempdir().unwrap();
    let pass_path = dir.path().join("pass.json");
    let fail_path = dir.path().join("fail.json");
    fs::write(&pass_path, serde_json::to_vec(&pass).unwrap()).unwrap();
    fs::write(&fail_path, serde_json::to_vec(&leak_in).unwrap()).unwrap();

    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    let ok = Command::new(bin)
        .args(["--qualify-a2", pass_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(ok.status.success());
    let ok_j: serde_json::Value = serde_json::from_slice(&ok.stdout).unwrap();
    assert_eq!(ok_j["overall_passed"], true);
    assert_eq!(ok_j["passed_count"], 9);

    let bad = Command::new(bin)
        .args(["--qualify-a2", fail_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad.status.success());

    let rep = Command::new(bin)
        .args(["--qualify-a2", fail_path.to_str().unwrap(), "--report-only"])
        .output()
        .unwrap();
    assert!(rep.status.success());
    let rep_j: serde_json::Value = serde_json::from_slice(&rep.stdout).unwrap();
    assert_eq!(rep_j["overall_passed"], false);
}

#[test]
fn p66_archive_and_query_media_cli_redaction_auth_and_header_guard() {
    use std::fs;
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("media_db");

    // 1. Standalone --query-media refuses nonexistent DB without creating it.
    let q_miss = Command::new(bin)
        .args([
            "--db",
            db_dir.to_str().unwrap(),
            "--query-media",
            "dashboard",
        ])
        .output()
        .unwrap();
    assert!(!q_miss.status.success());
    assert!(!db_dir.exists());

    // 2. --archive-media redacts secret, hashes media bytes, and persists under tenant=1, repo=1.
    let media_ok = dir.path().join("media_ok.json");
    fs::write(
        &media_ok,
        serde_json::to_vec(&serde_json::json!({
            "tenant_id": 1,
            "repo_id": 1,
            "modality": "ScreenCapture",
            "media_ref": "ui_shot_01.png",
            "media_bytes": [137, 80, 78, 71, 13, 10],
            "transcript_or_ocr": "dashboard api_key=sk-1234567890abcdef1234 healthy",
            "captured_at_ns": 1000,
            "source_revision": "rev-1"
        }))
        .unwrap(),
    )
    .unwrap();
    let ar_ok = Command::new(bin)
        .args([
            "--db",
            db_dir.to_str().unwrap(),
            "--allow-hash-embedder",
            "--tenant",
            "1",
            "--repo",
            "1",
            "--archive-media",
            media_ok.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        ar_ok.status.success(),
        "archive-media failed: {}",
        String::from_utf8_lossy(&ar_ok.stderr)
    );
    let arj: serde_json::Value = serde_json::from_slice(&ar_ok.stdout).unwrap();
    assert!(arj["redactions_applied"].as_u64().unwrap() >= 1);
    assert!(!arj["redacted_text"]
        .as_str()
        .unwrap()
        .contains("sk-1234567890abcdef1234"));

    // 3. Reject tenant mismatch, header-injection media_ref (space/'='), and MCP combo.
    let ar_bad_t = Command::new(bin)
        .args([
            "--db",
            db_dir.to_str().unwrap(),
            "--allow-hash-embedder",
            "--tenant",
            "2",
            "--repo",
            "1",
            "--archive-media",
            media_ok.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!ar_bad_t.status.success());

    let media_spoof = dir.path().join("media_spoof.json");
    fs::write(
        &media_spoof,
        serde_json::to_vec(&serde_json::json!({
            "tenant_id": 1,
            "repo_id": 1,
            "modality": "Image",
            "media_ref": "a.png redactions=99",
            "media_bytes": [1, 2, 3],
            "transcript_or_ocr": "spoof",
            "captured_at_ns": 1500,
            "source_revision": "rev-2"
        }))
        .unwrap(),
    )
    .unwrap();
    let ar_spoof = Command::new(bin)
        .args([
            "--db",
            db_dir.to_str().unwrap(),
            "--allow-hash-embedder",
            "--tenant",
            "1",
            "--repo",
            "1",
            "--archive-media",
            media_spoof.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!ar_spoof.status.success());

    // 4. Read-only --query-media (no embedder required!) filters by modality, text, as_of, and tenant.
    let q_ok = Command::new(bin)
        .args([
            "--db",
            db_dir.to_str().unwrap(),
            "--tenant",
            "1",
            "--repo",
            "1",
            "--modality",
            "screen_capture",
            "--as-of",
            "1000",
            "--query-media",
            "dashboard",
        ])
        .output()
        .unwrap();
    assert!(
        q_ok.status.success(),
        "query-media failed: {}",
        String::from_utf8_lossy(&q_ok.stderr)
    );
    let qj: serde_json::Value = serde_json::from_slice(&q_ok.stdout).unwrap();
    assert_eq!(qj.as_array().unwrap().len(), 1);
    assert_eq!(qj[0]["media_ref"], "ui_shot_01.png");

    let q_t2 = Command::new(bin)
        .args([
            "--db",
            db_dir.to_str().unwrap(),
            "--tenant",
            "2",
            "--repo",
            "1",
            "--query-media",
            "dashboard",
        ])
        .output()
        .unwrap();
    assert!(q_t2.status.success());
    let q2j: serde_json::Value = serde_json::from_slice(&q_t2.stdout).unwrap();
    assert!(q2j.as_array().unwrap().is_empty());

    // Round-13 P1-02: Credentials inside media_ref or source_revision fail closed.
    for (bad_ref, bad_rev) in [
        ("ghp_1234567890abcdef1234567890abcdef1234", "rev-1"),
        ("ok_shot.png", "sk-1234567890abcdef1234"),
    ] {
        let cred_json = dir.path().join("media_cred.json");
        fs::write(
            &cred_json,
            serde_json::to_vec(&serde_json::json!({
                "tenant_id": 1,
                "repo_id": 1,
                "modality": "Image",
                "media_ref": bad_ref,
                "media_bytes": [1, 2, 3],
                "transcript_or_ocr": "clean",
                "captured_at_ns": 1100,
                "source_revision": bad_rev
            }))
            .unwrap(),
        )
        .unwrap();
        let cred_out = Command::new(bin)
            .args([
                "--db",
                db_dir.to_str().unwrap(),
                "--allow-hash-embedder",
                "--tenant",
                "1",
                "--repo",
                "1",
                "--archive-media",
                cred_json.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            !cred_out.status.success(),
            "expected credential rejection for media_ref={bad_ref} source_revision={bad_rev}"
        );
    }

    // Round-13 P2-01: Historical as_of query returns record that was active at 150 even after retirement at 200.
    let hist_store = mindfall::store::MindfallStore::open(&db_dir).unwrap();
    let hist_emb = mindfall::runtime::HashEmbeddingProvider::new(64);
    let hist_rec = mindfall::multimodal_evidence::archive_multimodal_evidence(
        &hist_store,
        &hist_emb,
        &mindfall::multimodal_evidence::MultimodalEvidenceInput {
            tenant_id: 1,
            repo_id: 1,
            modality: mindfall::multimodal_evidence::MediaModality::Audio,
            media_ref: "retired_clip.wav".into(),
            media_bytes: b"RIFF".to_vec(),
            transcript_or_ocr: "historical audio".into(),
            captured_at_ns: 100,
            source_revision: "rev-h".into(),
        },
    )
    .unwrap();
    hist_store.retire_memory(hist_rec.memory_id, 200).unwrap();
    let active_now =
        mindfall::multimodal_evidence::query_multimodal_evidence(&hist_store, 1, 1, None, None)
            .unwrap();
    assert!(!active_now.iter().any(|r| r.memory_id == hist_rec.memory_id));
    let at_150 = mindfall::multimodal_evidence::query_multimodal_evidence(
        &hist_store,
        1,
        1,
        None,
        Some(150),
    )
    .unwrap();
    assert!(at_150.iter().any(|r| r.memory_id == hist_rec.memory_id));

    // Round-13B NEW P2-01: text_query filters BEFORE the 256-result truncation ceiling,
    // so an older needle match at rank 257 is still found.
    let needle_store_dir = dir.path().join("media_needle_db");
    let needle_store = mindfall::store::MindfallStore::create(&needle_store_dir, 16).unwrap();
    let needle_emb = mindfall::runtime::HashEmbeddingProvider::new(16);
    mindfall::multimodal_evidence::archive_multimodal_evidence(
        &needle_store,
        &needle_emb,
        &mindfall::multimodal_evidence::MultimodalEvidenceInput {
            tenant_id: 1,
            repo_id: 1,
            modality: mindfall::multimodal_evidence::MediaModality::Image,
            media_ref: "needle_old.png".into(),
            media_bytes: b"PNG".to_vec(),
            transcript_or_ocr: "unique_needle_beyond_256".into(),
            captured_at_ns: 1,
            source_revision: "rev-0".into(),
        },
    )
    .unwrap();
    for i in 1..=260 {
        let id = needle_store.try_next_memory_id().unwrap();
        let body = format!(
            "modality=image media_ref=newer_{i}.png media_sha256={} media_bytes=1 captured_at_ns={} source_revision=r{i} redactions=0\nfiller {i}",
            "0".repeat(64),
            100 + i
        );
        needle_store
            .insert_memory(&mindfall::store::MemoryInput {
                id,
                tenant_id: 1,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "multimodal_evidence".into(),
                origin_lineage_id: id,
                symbol_path: format!("media/image/newer_{i}.png"),
                content: body,
                dense_vec: None,
                sparse_terms: vec![(1, 1.0)],
                valid_from_ts: 100 + i,
                valid_to_ts: mindfall::schema::VALID_OPEN_END,
                ingested_at: 100 + i,
                superseded_by: None,
                trust_ring: Default::default(),
            })
            .unwrap();
    }
    let found_needle = mindfall::multimodal_evidence::query_multimodal_evidence_filtered(
        &needle_store,
        1,
        1,
        None,
        None,
        Some("unique_needle_beyond_256"),
    )
    .unwrap();
    assert_eq!(found_needle.len(), 1);
    assert_eq!(found_needle[0].media_ref, "needle_old.png");

    // Without filter, total returned rows cap at MAX_MULTIMODAL_RESULTS (256).
    let capped =
        mindfall::multimodal_evidence::query_multimodal_evidence(&needle_store, 1, 1, None, None)
            .unwrap();
    assert_eq!(
        capped.len(),
        mindfall::multimodal_evidence::MAX_MULTIMODAL_RESULTS
    );
}

#[test]
fn tier1_signed_cartridge_and_cli_hmac_fail_closed() {
    use mindfall::{
        pack_hot_cartridge, pack_hot_cartridge_signed, unpack_and_verify_cartridge_with_key,
        CartridgeEntry, MemoryPageManifest, MemoryPageStore, PagePayload,
    };
    use std::process::Command;

    let key = b"0123456789abcdef0123456789abcdef";
    let wrong_key = b"fedcba9876543210fedcba9876543210";
    let entries = vec![CartridgeEntry {
        memory_id: 1,
        revision_ts: 10,
        symbol_path: "p1".into(),
        raw_bytes: b"hello".to_vec(),
        latent_bytes: None,
    }];

    // Unsigned cartridge must fail closed when a key is supplied.
    let unsigned =
        pack_hot_cartridge("c_uns", 1, 2, 5, "bolt", "tok", "emb", entries.clone()).unwrap();
    assert!(unpack_and_verify_cartridge_with_key(
        &unsigned,
        1,
        2,
        5,
        "bolt",
        "tok",
        "emb",
        Some(key)
    )
    .is_err());

    // Signed cartridge passes with exact key, fails with wrong key or tampered header.
    let signed =
        pack_hot_cartridge_signed("c_sig", 1, 2, 5, "bolt", "tok", "emb", entries, Some(key))
            .unwrap();
    let ok =
        unpack_and_verify_cartridge_with_key(&signed, 1, 2, 5, "bolt", "tok", "emb", Some(key))
            .unwrap();
    assert!(ok.header.cartridge_hmac_hex.is_some());
    assert!(unpack_and_verify_cartridge_with_key(
        &signed,
        1,
        2,
        5,
        "bolt",
        "tok",
        "emb",
        Some(wrong_key)
    )
    .is_err());

    let mut tampered: mindfall::HotMemoryCartridge = serde_json::from_slice(&signed).unwrap();
    tampered.header.tenant_id = 99;
    let tampered_bytes = serde_json::to_vec(&tampered).unwrap();
    assert!(unpack_and_verify_cartridge_with_key(
        &tampered_bytes,
        99,
        2,
        5,
        "bolt",
        "tok",
        "emb",
        Some(key)
    )
    .is_err());

    // CLI end-to-end with signed page manifest + signed cartridge.
    let dir = tempfile::tempdir().unwrap();
    let page_dir = dir.path().join("pages");
    let store = MemoryPageStore::open(&page_dir).unwrap();
    let raw = b"signed page payload".to_vec();
    let raw_sha = sha256_bytes_hex(&raw);
    let mut combined_buf = raw.clone();
    combined_buf.push(0x00);
    let combined_checksum = sha256_bytes_hex(&combined_buf);
    let mut man = MemoryPageManifest {
        memory_id: 1,
        revision_id: 1,
        parent_id: None,
        lineage_id: 1,
        principal_scope: (1, 1),
        policy_generation: 2,
        transaction_generation: 1,
        valid_from_ts: 10,
        valid_to_ts: i64::MAX,
        content_hash: raw_sha,
        source_byte_ranges: vec![(0, raw.len())],
        tokenizer_fingerprint: "tok-s".into(),
        token_ids: vec![1],
        byte_token_map: vec![],
        embedder_fingerprint: "emb-s".into(),
        representation_kind: "raw".into(),
        model_fingerprint: "bolt-s".into(),
        adapter_fingerprint: None,
        layer_set: vec![],
        shape: vec![raw.len()],
        dtype: "utf8".into(),
        quantization: "none".into(),
        position_contract: "raw".into(),
        payload_reference: "ps1".into(),
        checksum: combined_checksum,
        manifest_hmac_hex: None,
        ..Default::default()
    };
    man.sign_hmac(key).unwrap();
    store
        .stage_and_publish(
            &man,
            &PagePayload {
                raw_bytes: raw,
                latent_blob: None,
            },
        )
        .unwrap();

    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    let out_cart = dir.path().join("signed.cartridge.json");
    let key_hex = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
    let key_str = std::str::from_utf8(key).unwrap();

    let pack_out = Command::new(bin)
        .args([
            "--pack-cartridge",
            page_dir.to_str().unwrap(),
            out_cart.to_str().unwrap(),
            "--cartridge-hmac-key-env",
            "MF_TEST_CART_KEY",
            "--page-hmac-key-env",
            "MF_TEST_PAGE_KEY",
        ])
        .env("MF_TEST_CART_KEY", key_hex)
        .env("MF_TEST_PAGE_KEY", key_str)
        .output()
        .unwrap();
    assert!(
        pack_out.status.success(),
        "signed pack failed: {}",
        String::from_utf8_lossy(&pack_out.stderr)
    );
    let pj: serde_json::Value = serde_json::from_slice(&pack_out.stdout).unwrap();
    assert_eq!(pj["scope_authenticated"], true);
    assert_eq!(pj["pages_authenticated"], true);

    let ver_ok = Command::new(bin)
        .args([
            "--verify-cartridge",
            out_cart.to_str().unwrap(),
            "--cartridge-hmac-key-env",
            "MF_TEST_CART_KEY",
            "--expected-tenant",
            "1",
            "--expected-repo",
            "1",
            "--expected-min-policy-gen",
            "2",
            "--expected-model-fp",
            "bolt-s",
            "--expected-tokenizer-fp",
            "tok-s",
            "--expected-embedder-fp",
            "emb-s",
        ])
        .env("MF_TEST_CART_KEY", key_hex)
        .output()
        .unwrap();
    assert!(
        ver_ok.status.success(),
        "signed verify failed: {}",
        String::from_utf8_lossy(&ver_ok.stderr)
    );
    let vj: serde_json::Value = serde_json::from_slice(&ver_ok.stdout).unwrap();
    assert_eq!(vj["scope_authenticated"], true);
    assert_eq!(vj["signature_present"], true);
    assert_eq!(
        vj["verification_mode"],
        "authenticated_and_expectations_matched"
    );

    // Wrong key fails closed (exit 1).
    let ver_bad = Command::new(bin)
        .args([
            "--verify-cartridge",
            out_cart.to_str().unwrap(),
            "--cartridge-hmac-key-env",
            "MF_TEST_CART_KEY",
        ])
        .env(
            "MF_TEST_CART_KEY",
            "ffeeddccbbaa99887766554433221100ffeeddccbbaa99887766554433221100",
        )
        .output()
        .unwrap();
    assert_eq!(ver_bad.status.code(), Some(1));

    // Missing env var fails closed (exit 1).
    let ver_missing = Command::new(bin)
        .args([
            "--verify-cartridge",
            out_cart.to_str().unwrap(),
            "--cartridge-hmac-key-env",
            "MF_DEFINITELY_UNSET_KEY_999",
        ])
        .env_remove("MF_DEFINITELY_UNSET_KEY_999")
        .output()
        .unwrap();
    assert_eq!(ver_missing.status.code(), Some(1));

    // Combining HMAC key env flags with --mcp fails closed with exit 2.
    let mcp_reject = Command::new(bin)
        .args([
            "--db",
            dir.path().join("mcp_db").to_str().unwrap(),
            "--allow-hash-embedder",
            "--mcp",
            "--cartridge-hmac-key-env",
            "MF_TEST_CART_KEY",
        ])
        .env("MF_TEST_CART_KEY", key_hex)
        .output()
        .unwrap();
    assert_eq!(mcp_reject.status.code(), Some(2));
}
