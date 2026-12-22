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

/// One step of a recorded multi-hop entropy/novelty trace for P5.12 policy replay.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RefreshTraceStep {
    pub token_entropy: f32,
    pub novelty_score: f32,
    pub tokens_elapsed: usize,
    pub is_true_evidence_need: bool,
}

/// Deterministic summary comparing adaptive vs fixed-cadence refresh under matched hop budget.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RefreshReplaySummary {
    pub total_steps: usize,
    pub hops_used: usize,
    pub true_needs_total: usize,
    pub true_needs_caught: usize,
    pub recall_of_needs: Option<f64>,
    pub precision_of_refreshes: Option<f64>,
}

/// Replay a recorded trajectory through `decide_multi_hop_refresh` under a fixed `max_hops` budget.
pub fn replay_refresh_trace(
    policy: &RefreshPolicy,
    max_hops: usize,
    fixed_cadence_tokens: usize,
    trace: &[RefreshTraceStep],
) -> RefreshReplaySummary {
    let mut hops_used = 0usize;
    let mut tokens_since_last = 0usize;
    let mut true_needs_total = 0usize;
    let mut true_needs_caught = 0usize;

    for step in trace {
        if step.is_true_evidence_need {
            true_needs_total += 1;
        }
        tokens_since_last = tokens_since_last.saturating_add(step.tokens_elapsed.max(1));
        let signals = RefreshSignals {
            current_hop: hops_used,
            max_hops,
            token_entropy: step.token_entropy,
            novelty_score: step.novelty_score,
            tokens_since_last_refresh: tokens_since_last,
            fixed_cadence_tokens,
        };
        if matches!(
            decide_multi_hop_refresh(policy, &signals),
            RefreshDecision::Refresh { .. }
        ) {
            hops_used += 1;
            tokens_since_last = 0;
            if step.is_true_evidence_need {
                true_needs_caught += 1;
            }
        }
    }

    let recall_of_needs =
        (true_needs_total > 0).then(|| true_needs_caught as f64 / true_needs_total as f64);
    let precision_of_refreshes =
        (hops_used > 0).then(|| true_needs_caught as f64 / hops_used as f64);
    RefreshReplaySummary {
        total_steps: trace.len(),
        hops_used,
        true_needs_total,
        true_needs_caught,
        recall_of_needs,
        precision_of_refreshes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_replay_refresh_trace_adaptive_beats_fixed_cadence_on_sparse_spikes() {
        // 30-step trajectory with 3 sparse evidence-need spikes at steps 10, 21, 29.
        let mut trace: Vec<RefreshTraceStep> = (0..30)
            .map(|_| RefreshTraceStep {
                token_entropy: 0.4,
                novelty_score: 0.05,
                tokens_elapsed: 1,
                is_true_evidence_need: false,
            })
            .collect();
        for idx in [9usize, 20, 28] {
            trace[idx] = RefreshTraceStep {
                token_entropy: 1.8,
                novelty_score: 0.72,
                tokens_elapsed: 1,
                is_true_evidence_need: true,
            };
        }

        let adaptive_policy = RefreshPolicy {
            entropy_threshold: 1.25,
            novelty_threshold: 0.35,
            min_cooldown_tokens: 6,
            adaptive_enabled: true,
        };
        let fixed_policy = RefreshPolicy {
            adaptive_enabled: false,
            min_cooldown_tokens: 6,
            ..adaptive_policy
        };

        let adaptive = replay_refresh_trace(&adaptive_policy, 3, 10, &trace);
        let fixed = replay_refresh_trace(&fixed_policy, 3, 10, &trace);

        assert_eq!(adaptive.hops_used, 3);
        assert_eq!(adaptive.true_needs_caught, 3);
        assert_eq!(adaptive.recall_of_needs, Some(1.0));
        assert_eq!(adaptive.precision_of_refreshes, Some(1.0));

        assert_eq!(fixed.hops_used, 3);
        assert!(
            adaptive.true_needs_caught > fixed.true_needs_caught,
            "adaptive={adaptive:?} should catch strictly more sparse spikes than fixed={fixed:?}"
        );
        assert!(adaptive.precision_of_refreshes.unwrap() > fixed.precision_of_refreshes.unwrap());

        let empty = replay_refresh_trace(&adaptive_policy, 3, 10, &[]);
        assert_eq!(empty.recall_of_needs, None);
        assert_eq!(empty.precision_of_refreshes, None);
    }

    #[test]
    fn test_authorized_span_trie_bounded_bias_and_miss() {
        let mut trie = AuthorizedSpanTrie::new();
        trie.insert_span("reconcile_store_kv_cache_invalidations");
        trie.insert_span("COBALT-XR7729");
        trie.insert_span("9473");

        let conts = trie.continuations_for_prefix("COBALT-");
        assert!(conts.iter().any(|s| s.starts_with('X')));
        let biases = trie.bounded_bias(
            "COBALT-",
            SpanTrieConfig {
                gate_strength: 10.0,
                max_bias: 2.0,
            },
        );
        assert!(!biases.is_empty());
        assert!(biases.iter().all(|(_, b)| *b <= 2.0 && *b > 0.0));
        assert!(trie
            .bounded_bias("ordinary_prose_miss", SpanTrieConfig::default())
            .is_empty());

        let sources = vec![AuthorizedLiteralSource {
            memory_id: 7,
            revision_ts: 1,
            tenant_id: 1,
            repo_id: 1,
            content: "pub const PORT_BIND: u16 = 9473; // COBALT-XR7729".into(),
            content_sha256: String::new(),
        }];
        let built = AuthorizedSpanTrie::from_authorized_sources(&sources, 1, 1);
        assert!(!built.continuations_for_prefix("PORT_").is_empty());
        assert!(built.continuations_for_prefix("UNAUTH").is_empty());
        let wrong_tenant = AuthorizedSpanTrie::from_authorized_sources(&sources, 2, 1);
        assert!(wrong_tenant.is_empty());
    }
}

/// Configuration for bounded conditional logit biasing over an `AuthorizedSpanTrie`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpanTrieConfig {
    pub gate_strength: f32,
    pub max_bias: f32,
}

impl Default for SpanTrieConfig {
    fn default() -> Self {
        Self {
            gate_strength: 1.25,
            max_bias: 2.0,
        }
    }
}

/// Character-prefix trie built strictly from authorized source spans (zero prompt text injection).
#[derive(Debug, Clone, Default)]
pub struct AuthorizedSpanTrie {
    spans: Vec<String>,
}

impl AuthorizedSpanTrie {
    pub fn new() -> Self {
        Self { spans: Vec::new() }
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    pub fn insert_span(&mut self, span: &str) {
        let s = span.trim();
        if s.len() < 3 || s.len() > 128 {
            return;
        }
        if !self.spans.iter().any(|existing| existing == s) {
            self.spans.push(s.to_string());
        }
    }

    /// Build strictly from active, tenant- and repo-authorized `AuthorizedLiteralSource` entries.
    pub fn from_authorized_sources(
        sources: &[AuthorizedLiteralSource],
        req_tenant: i64,
        req_repo: i64,
    ) -> Self {
        let mut trie = Self::new();
        for src in sources {
            if src.tenant_id != req_tenant || src.repo_id != req_repo {
                continue;
            }
            for raw_tok in src.content.split(|c: char| {
                c.is_whitespace()
                    || matches!(
                        c,
                        ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '`'
                    )
            }) {
                let tok = raw_tok.trim_matches(|c: char| matches!(c, ':' | '.' | '=' | ','));
                if tok.len() >= 3
                    && (tok.contains('_')
                        || tok.contains('/')
                        || tok.contains('-')
                        || tok.chars().any(|c| c.is_ascii_digit()))
                {
                    trie.insert_span(tok);
                }
            }
        }
        trie
    }

    pub fn continuations_for_prefix(&self, prefix: &str) -> Vec<&str> {
        if prefix.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for sp in &self.spans {
            if let Some(rest) = sp.strip_prefix(prefix) {
                if !rest.is_empty() {
                    out.push(rest);
                }
            }
        }
        out
    }

    pub fn bounded_bias(&self, prefix: &str, cfg: SpanTrieConfig) -> Vec<(String, f32)> {
        let conts = self.continuations_for_prefix(prefix);
        if conts.is_empty() || conts.len() > 8 {
            return Vec::new();
        }
        let cap = cfg.max_bias.clamp(0.0, 2.5);
        let bias = cfg.gate_strength.clamp(0.0, cap);
        if bias <= 0.0 || !bias.is_finite() {
            return Vec::new();
        }
        conts.into_iter().map(|c| (c.to_string(), bias)).collect()
    }
}
