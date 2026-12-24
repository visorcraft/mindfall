use serde::{Deserialize, Serialize};

/// Selected execution route combining Approach 1 auditability and Approach 2 speed (P6.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExecutionRoute {
    /// High-confidence read-only literal answered via zero-token latent reader / Literal VM.
    LatentFastPath,
    /// Verified `MongrelKV` v2 latent KV page injected directly into a capable backend.
    LatentKvInjection,
    /// Full Approach 1 XML `<mem_query>` / audit trail / mutation executor.
    ExplicitAuditPath,
    /// Borderline confidence: draft with latent reader and verify via explicit evidence check.
    HybridVerify,
}

/// Turn-level routing signals evaluated before dispatching latent vs explicit execution (P6.2).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RoutingSignals {
    pub has_mutation_intent: bool,
    pub requires_audit_trail: bool,
    pub is_multi_hop_or_temporal: bool,
    pub latent_p_null: f64,
    pub latent_top_span_prob: f64,
    pub literal_slots_detected: usize,
}

/// Threshold policy governing adaptive latent-vs-explicit routing (P6.2).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveRoutingPolicy {
    pub min_latent_span_prob: f64,
    pub max_latent_p_null: f64,
    pub verify_band_low: f64,
}

impl Default for AdaptiveRoutingPolicy {
    fn default() -> Self {
        Self {
            min_latent_span_prob: 0.85,
            max_latent_p_null: 0.10,
            verify_band_low: 0.55,
        }
    }
}

/// Fail-closed adaptive router (P6.2):
/// - Mutations, explicit audit requests, multi-hop/temporal queries, non-finite probs,
///   or high `latent_p_null` ALWAYS route to `ExplicitAuditPath`.
/// - High-confidence read-only literal queries route to `LatentFastPath`.
/// - Borderline read-only literal queries route to `HybridVerify`.
pub fn choose_execution_route(
    signals: &RoutingSignals,
    policy: &AdaptiveRoutingPolicy,
) -> ExecutionRoute {
    if signals.has_mutation_intent
        || signals.requires_audit_trail
        || signals.is_multi_hop_or_temporal
    {
        return ExecutionRoute::ExplicitAuditPath;
    }
    if !signals.latent_p_null.is_finite()
        || !signals.latent_top_span_prob.is_finite()
        || !policy.max_latent_p_null.is_finite()
        || !policy.min_latent_span_prob.is_finite()
        || !policy.verify_band_low.is_finite()
    {
        return ExecutionRoute::ExplicitAuditPath;
    }
    if signals.latent_p_null > policy.max_latent_p_null {
        return ExecutionRoute::ExplicitAuditPath;
    }
    if signals.latent_top_span_prob >= policy.min_latent_span_prob {
        return ExecutionRoute::LatentFastPath;
    }
    if signals.latent_top_span_prob >= policy.verify_band_low {
        return ExecutionRoute::HybridVerify;
    }
    ExecutionRoute::ExplicitAuditPath
}

/// Return `true` when `prompt` asks for explicit temporal/historical reasoning
/// (e.g. `as_of`, prior revision, diff/history) or multi-hop cross-referencing,
/// which must route through `ExplicitAuditPath` (P6.2).
pub fn prompt_is_temporal_or_multi_hop(prompt: &str) -> bool {
    let low = prompt.to_ascii_lowercase();
    const PHRASES: &[&str] = &[
        "as_of",
        "as of",
        "at time",
        "time travel",
        "time-travel",
        "compare revision",
        "revision diff",
        "multi-hop",
        "multi hop",
        "history of",
        "historical",
        "previous version",
        "prior version",
        "before it changed",
        "when did",
        "what changed",
    ];
    PHRASES.iter().any(|p| low.contains(p))
}

/// Return `true` when `prompt` explicitly requests verification, citation audit,
/// or provenance tracing, which must route through `ExplicitAuditPath` (P6.2).
pub fn prompt_requires_audit_trail(prompt: &str) -> bool {
    let words: Vec<String> = prompt
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .collect();
    const AUDIT_WORDS: &[&str] = &[
        "audit",
        "provenance",
        "verify",
        "trace",
        "explain",
        "debug",
        "prove",
        "cite",
        "citations",
    ];
    words.iter().any(|w| AUDIT_WORDS.contains(&w.as_str()))
}
