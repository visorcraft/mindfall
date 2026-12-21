use serde::{Deserialize, Serialize};

use crate::error::{MindfallError, Result};
use crate::literal_vm::{
    execute_literal_vm, AuthorizedLiteralSource, LiteralVmOp, LiteralVmOutput,
};

/// Lifecycle state for an atomic literal-copy continuation handoff (P5.11).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LiteralHandoffState {
    VerifiedReady,
    Abstained,
    RolledBack,
}

/// Verified literal-copy emission paired with its exact continuation boundary (P5.11).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiteralHandoffPlan {
    pub state: LiteralHandoffState,
    pub prefix_text: String,
    pub literal_vm_output: LiteralVmOutput,
    pub combined_text: String,
    pub continuation_byte_offset: usize,
    pub continuation_delimiter: String,
    pub rollback_reason: Option<String>,
}

/// Execute an atomic literal-copy continuation handoff (P5.11).
///
/// Reuses `execute_literal_vm` to validate scope/SHA-256/byte-range/UTF-8 invariants,
/// then computes the exact byte offset where the LLM resumes free generation. On
/// abstention returns `Abstained`; on any verification error returns a rollback-safe
/// plan restoring `prefix_text` cleanly.
pub fn execute_literal_handoff(
    prefix_text: &str,
    continuation_delimiter: &str,
    op: &LiteralVmOp,
    sources: &[AuthorizedLiteralSource],
    req_tenant: i64,
    req_repo: i64,
) -> LiteralHandoffPlan {
    match execute_literal_vm(op, sources, req_tenant, req_repo) {
        Ok(vm_out) => {
            if vm_out.abstained {
                return LiteralHandoffPlan {
                    state: LiteralHandoffState::Abstained,
                    prefix_text: prefix_text.to_string(),
                    literal_vm_output: vm_out,
                    combined_text: prefix_text.to_string(),
                    continuation_byte_offset: prefix_text.len(),
                    continuation_delimiter: continuation_delimiter.to_string(),
                    rollback_reason: None,
                };
            }
            let Some(emitted) = vm_out.text.as_deref() else {
                return LiteralHandoffPlan {
                    state: LiteralHandoffState::Abstained,
                    prefix_text: prefix_text.to_string(),
                    literal_vm_output: vm_out,
                    combined_text: prefix_text.to_string(),
                    continuation_byte_offset: prefix_text.len(),
                    continuation_delimiter: continuation_delimiter.to_string(),
                    rollback_reason: None,
                };
            };
            let mut combined = String::with_capacity(
                prefix_text.len() + emitted.len() + continuation_delimiter.len(),
            );
            combined.push_str(prefix_text);
            combined.push_str(emitted);
            combined.push_str(continuation_delimiter);
            let cont_offset = combined.len();
            LiteralHandoffPlan {
                state: LiteralHandoffState::VerifiedReady,
                prefix_text: prefix_text.to_string(),
                literal_vm_output: vm_out,
                combined_text: combined,
                continuation_byte_offset: cont_offset,
                continuation_delimiter: continuation_delimiter.to_string(),
                rollback_reason: None,
            }
        }
        Err(err) => LiteralHandoffPlan {
            state: LiteralHandoffState::RolledBack,
            prefix_text: prefix_text.to_string(),
            literal_vm_output: LiteralVmOutput {
                text: None,
                source_memory_id: None,
                revision_ts: None,
                abstained: true,
            },
            combined_text: prefix_text.to_string(),
            continuation_byte_offset: prefix_text.len(),
            continuation_delimiter: continuation_delimiter.to_string(),
            rollback_reason: Some(err.to_string()),
        },
    }
}

/// Verify that a continuation suffix does not silently mutate or drop the committed literal span.
pub fn verify_post_handoff_prefix(plan: &LiteralHandoffPlan, full_output: &str) -> Result<()> {
    if plan.state != LiteralHandoffState::VerifiedReady {
        return Err(MindfallError::Protocol(
            "cannot verify post-handoff prefix on a rolled-back literal plan".into(),
        ));
    }
    if full_output.len() < plan.continuation_byte_offset
        || !full_output.is_char_boundary(plan.continuation_byte_offset)
        || &full_output[..plan.continuation_byte_offset] != plan.combined_text.as_str()
    {
        return Err(MindfallError::Protocol(
            "continuation output mutated or truncated verified literal handoff prefix".into(),
        ));
    }
    Ok(())
}

/// Runtime signals evaluated by the adaptive multi-hop refresh policy (P5.12).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RefreshSignals {
    pub current_hop: usize,
    pub max_hops: usize,
    pub token_entropy: f32,
    pub novelty_score: f32,
    pub tokens_since_last_refresh: usize,
    pub fixed_cadence_tokens: usize,
}

/// Decision returned by the adaptive multi-hop refresh controller (P5.12).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RefreshDecision {
    Refresh { trigger: String },
    Skip { reason: String },
    Stop { reason: String },
}

/// Policy thresholds comparing adaptive entropy/novelty refresh vs fixed cadence (P5.12).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RefreshPolicy {
    pub entropy_threshold: f32,
    pub novelty_threshold: f32,
    pub min_cooldown_tokens: usize,
    pub adaptive_enabled: bool,
}

impl Default for RefreshPolicy {
    fn default() -> Self {
        Self {
            entropy_threshold: 1.25,
            novelty_threshold: 0.35,
            min_cooldown_tokens: 8,
            adaptive_enabled: true,
        }
    }
}

/// Decide whether to execute the next retrieval/evidence refresh hop (P5.12).
pub fn decide_multi_hop_refresh(
    policy: &RefreshPolicy,
    signals: &RefreshSignals,
) -> RefreshDecision {
    if signals.current_hop >= signals.max_hops {
        return RefreshDecision::Stop {
            reason: "max_hops_reached".into(),
        };
    }
    if !signals.token_entropy.is_finite() || !signals.novelty_score.is_finite() {
        return RefreshDecision::Stop {
            reason: "non_finite_signal".into(),
        };
    }
    if signals.tokens_since_last_refresh < policy.min_cooldown_tokens {
        return RefreshDecision::Skip {
            reason: "cooldown_active".into(),
        };
    }
    if policy.adaptive_enabled {
        if signals.novelty_score >= policy.novelty_threshold {
            return RefreshDecision::Refresh {
                trigger: "novelty_spike".into(),
            };
        }
        if signals.token_entropy >= policy.entropy_threshold {
            return RefreshDecision::Refresh {
                trigger: "entropy_spike".into(),
            };
        }
        return RefreshDecision::Skip {
            reason: "low_entropy_low_novelty".into(),
        };
    }
    if signals.fixed_cadence_tokens > 0
        && signals.tokens_since_last_refresh >= signals.fixed_cadence_tokens
    {
        RefreshDecision::Refresh {
            trigger: "fixed_cadence".into(),
        }
    } else {
        RefreshDecision::Skip {
            reason: "cadence_not_reached".into(),
        }
    }
}
