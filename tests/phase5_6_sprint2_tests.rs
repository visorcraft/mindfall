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
