use serde::{Deserialize, Serialize};

/// Residency tier governing eviction protection in the memory OS (P3.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArtifactTier {
    /// Never evicted regardless of storage pressure.
    AuthoritativeSource,
    DerivedIndex,
    Representation,
    HotCache,
    DisposableSpeculative,
}

/// Artifact tracked by the utility-driven sleep/maintenance scheduler (P3.6).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidencyEntry {
    pub artifact_id: String,
    pub tier: ArtifactTier,
    pub reuse_prob: f64,
    pub rebuild_cost: f64,
    pub bytes: u64,
    pub energy_cost: f64,
    pub staleness_risk: f64,
}

/// Cost weights for residency value estimation (P3.6).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResidencyWeights {
    pub lambda_bytes: f64,
    pub lambda_energy: f64,
    pub lambda_staleness: f64,
}

impl Default for ResidencyWeights {
    fn default() -> Self {
        Self {
            lambda_bytes: 1e-6,
            lambda_energy: 0.25,
            lambda_staleness: 2.0,
        }
    }
}

/// Resource limits enforced by the sleep maintenance planner (P3.6).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SleepBudget {
    pub max_retained_bytes: u64,
    pub max_rebuild_energy: f64,
}

/// Deterministic eviction and background rebuild plan produced during idle sleep (P3.6).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SleepPlan {
    pub kept_ids: Vec<String>,
    pub evicted_ids: Vec<String>,
    pub rebuild_ids: Vec<String>,
    pub retained_bytes: u64,
    pub planned_energy: f64,
}

fn finite_non_neg(v: f64) -> f64 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        0.0
    }
}

/// Estimate residency value (P3.6):
///
/// `Value_i = P_i(reuse) * C_i(rebuild) - lambda_b * Bytes_i - lambda_e * Energy_i - lambda_s * StalenessRisk_i`.
pub fn estimate_residency_value(entry: &ResidencyEntry, w: &ResidencyWeights) -> f64 {
    let reuse = if entry.reuse_prob.is_finite() {
        entry.reuse_prob.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let rebuild = finite_non_neg(entry.rebuild_cost);
    let energy = finite_non_neg(entry.energy_cost);
    let stale = if entry.staleness_risk.is_finite() {
        entry.staleness_risk.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let lb = finite_non_neg(w.lambda_bytes);
    let le = finite_non_neg(w.lambda_energy);
    let ls = finite_non_neg(w.lambda_staleness);

    reuse * rebuild - lb * (entry.bytes as f64) - le * energy - ls * stale
}

/// Compute a deterministic idle sleep maintenance plan (P3.6).
///
/// Hard invariant: `ArtifactTier::AuthoritativeSource` entries are *never* evicted.
/// Non-authoritative entries are kept in descending residency-value order up to
/// `budget.max_retained_bytes`, and stale high-reuse entries (`staleness_risk >= 0.75`,
/// `reuse_prob >= 0.50`) are queued for background rebuild within `budget.max_rebuild_energy`.
pub fn plan_sleep_maintenance(
    entries: &[ResidencyEntry],
    weights: &ResidencyWeights,
    budget: &SleepBudget,
) -> SleepPlan {
    let mut kept_ids = Vec::new();
    let mut evicted_ids = Vec::new();
    let mut rebuild_ids = Vec::new();
    let mut retained_bytes = 0u64;
    let mut planned_energy = 0.0f64;

    let mut non_auth: Vec<(&ResidencyEntry, f64)> = Vec::new();
    for entry in entries {
        if entry.tier == ArtifactTier::AuthoritativeSource {
            kept_ids.push(entry.artifact_id.clone());
            retained_bytes = retained_bytes.saturating_add(entry.bytes);
        } else {
            non_auth.push((entry, estimate_residency_value(entry, weights)));
        }
    }

    non_auth.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.0.artifact_id.cmp(&b.0.artifact_id))
    });

    let max_energy = finite_non_neg(budget.max_rebuild_energy);
    for (entry, _value) in non_auth {
        if entry.staleness_risk.is_finite()
            && entry.staleness_risk >= 0.75
            && entry.reuse_prob.is_finite()
            && entry.reuse_prob >= 0.50
        {
            let e_cost = finite_non_neg(entry.energy_cost);
            if planned_energy + e_cost <= max_energy {
                rebuild_ids.push(entry.artifact_id.clone());
                planned_energy += e_cost;
            }
        }
        if retained_bytes.saturating_add(entry.bytes) <= budget.max_retained_bytes {
            kept_ids.push(entry.artifact_id.clone());
            retained_bytes = retained_bytes.saturating_add(entry.bytes);
        } else {
            evicted_ids.push(entry.artifact_id.clone());
        }
    }

    kept_ids.sort();
    evicted_ids.sort();
    rebuild_ids.sort();

    SleepPlan {
        kept_ids,
        evicted_ids,
        rebuild_ids,
        retained_bytes,
        planned_energy,
    }
}
