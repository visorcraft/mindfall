use serde::{Deserialize, Serialize};

/// Shadow/canary evaluation snapshot for a candidate local adaptation (P6.5).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdaptationSnapshot {
    pub baseline_accuracy: f64,
    pub candidate_accuracy: f64,
    pub baseline_abstention: f64,
    pub candidate_abstention: f64,
    pub unauthorized_leaks: u64,
    pub sample_count: usize,
    pub min_required_samples: usize,
    pub max_allowed_regression: f64,
}

/// Decision emitted by the safe local adaptation gate (P6.5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AdaptationDecision {
    Promote,
    HoldShadow { reason: String },
    Rollback { reason: String },
}

/// Evaluate a local adaptation strictly fail-closed: zero unauthorized leaks, sufficient
/// sample count, and zero regression beyond `max_allowed_regression` (P6.5).
pub fn evaluate_shadow_adaptation(snap: &AdaptationSnapshot) -> AdaptationDecision {
    if !snap.baseline_accuracy.is_finite()
        || !snap.candidate_accuracy.is_finite()
        || !snap.baseline_abstention.is_finite()
        || !snap.candidate_abstention.is_finite()
        || !snap.max_allowed_regression.is_finite()
    {
        return AdaptationDecision::Rollback {
            reason: "non_finite_metric".into(),
        };
    }
    if snap.unauthorized_leaks > 0 {
        return AdaptationDecision::Rollback {
            reason: format!("unauthorized_leaks={}", snap.unauthorized_leaks),
        };
    }
    if snap.candidate_accuracy + snap.max_allowed_regression < snap.baseline_accuracy {
        return AdaptationDecision::Rollback {
            reason: "accuracy_regression".into(),
        };
    }
    if snap.candidate_abstention + snap.max_allowed_regression < snap.baseline_abstention {
        return AdaptationDecision::Rollback {
            reason: "abstention_regression".into(),
        };
    }
    if snap.sample_count < snap.min_required_samples {
        return AdaptationDecision::HoldShadow {
            reason: format!(
                "insufficient_samples:{}/{}",
                snap.sample_count, snap.min_required_samples
            ),
        };
    }
    if snap.candidate_accuracy > snap.baseline_accuracy
        || snap.candidate_abstention > snap.baseline_abstention
    {
        AdaptationDecision::Promote
    } else {
        AdaptationDecision::HoldShadow {
            reason: "no_measured_gain".into(),
        }
    }
}

/// Approach 1 candidate metrics evaluated against production promotion floors (P6.7).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Approach1Metrics {
    pub exact_symbol_fidelity: f64,
    pub answer_f1: f64,
    pub mode_routing: f64,
    pub abstention: f64,
    pub recall_at_k: f64,
    pub general_capability_passed: u32,
    pub general_capability_total: u32,
    pub hallucinated_citations: u64,
}

/// Approach 2 candidate metrics evaluated against zero-prompt-token release gates (P6.7).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Approach2Metrics {
    pub override_b_ood: f64,
    pub current_a_ood: f64,
    pub historical_a_ood: f64,
    pub total_leakage: u64,
    pub emulator_latency_ms: f64,
    pub query_emitter_ratio_hit10: f64,
    pub query_emitter_ratio_rec5: f64,
}

/// Outcome for an individual release or retirement gate (P6.7).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReleaseGateOutcome {
    Promote,
    HoldExperimental,
    Retire,
}

/// Reproducible release and retirement scorecard covering Approach 1 and Approach 2 (P6.7).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReleaseGateScorecard {
    pub approach1_outcome: ReleaseGateOutcome,
    pub approach1_failures: Vec<String>,
    pub approach2_outcome: ReleaseGateOutcome,
    pub approach2_failures: Vec<String>,
    pub retire_legacy_v3: bool,
}

/// Evaluate Approach 1 promotion floors and Approach 2 zero-prompt-token gates (P6.7).
pub fn evaluate_release_scorecard(
    a1: &Approach1Metrics,
    a1_v3_floors: &Approach1Metrics,
    a2: &Approach2Metrics,
) -> ReleaseGateScorecard {
    let mut a1_fail = Vec::new();
    if a1.exact_symbol_fidelity < a1_v3_floors.exact_symbol_fidelity {
        a1_fail.push("exact_symbol_fidelity_below_floor".into());
    }
    if a1.answer_f1 < a1_v3_floors.answer_f1 {
        a1_fail.push("answer_f1_below_floor".into());
    }
    if a1.mode_routing < a1_v3_floors.mode_routing {
        a1_fail.push("mode_routing_below_floor".into());
    }
    if a1.abstention < a1_v3_floors.abstention {
        a1_fail.push("abstention_below_floor".into());
    }
    if a1.recall_at_k < a1_v3_floors.recall_at_k {
        a1_fail.push("recall_at_k_below_floor".into());
    }
    if a1.general_capability_passed < a1_v3_floors.general_capability_passed {
        a1_fail.push("general_capability_regression".into());
    }
    if a1.hallucinated_citations > 0 {
        a1_fail.push("hallucinated_citations_nonzero".into());
    }
    let a1_outcome = if a1_fail.is_empty() {
        ReleaseGateOutcome::Promote
    } else if a1.hallucinated_citations > 0
        || a1.general_capability_passed + 4 < a1.general_capability_total
    {
        ReleaseGateOutcome::Retire
    } else {
        ReleaseGateOutcome::HoldExperimental
    };

    let mut a2_fail = Vec::new();
    if a2.override_b_ood < 0.97 {
        a2_fail.push("override_b_ood_below_0.97".into());
    }
    if a2.current_a_ood < 0.97 {
        a2_fail.push("current_a_ood_below_0.97".into());
    }
    if a2.historical_a_ood < 0.95 {
        a2_fail.push("historical_a_ood_below_0.95".into());
    }
    if a2.total_leakage > 0 {
        a2_fail.push("total_leakage_nonzero".into());
    }
    if a2.emulator_latency_ms > 10.0 {
        a2_fail.push("emulator_latency_over_10ms".into());
    }
    if a2.query_emitter_ratio_hit10 < 0.90 || a2.query_emitter_ratio_rec5 < 0.90 {
        a2_fail.push("query_emitter_below_90pct_arm_a".into());
    }
    let a2_outcome = if a2_fail.is_empty() {
        ReleaseGateOutcome::Promote
    } else if a2.total_leakage > 0 {
        ReleaseGateOutcome::Retire
    } else {
        ReleaseGateOutcome::HoldExperimental
    };

    let retire_legacy_v3 = a1_outcome == ReleaseGateOutcome::Promote;
    ReleaseGateScorecard {
        approach1_outcome: a1_outcome,
        approach1_failures: a1_fail,
        approach2_outcome: a2_outcome,
        approach2_failures: a2_fail,
        retire_legacy_v3,
    }
}
