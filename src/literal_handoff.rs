use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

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

        let content_str = "pub const PORT_BIND: u16 = 9473; // COBALT-XR7729";
        let content_sha: String = Sha256::digest(content_str.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let sources = vec![
            AuthorizedLiteralSource {
                memory_id: 7,
                revision_ts: 1,
                tenant_id: 1,
                repo_id: 1,
                content: format!(
                    "{content_str} ContinuousMap posteriorExpectedLoss Hello Config 42"
                ),
                content_sha256: {
                    let full = format!(
                        "{content_str} ContinuousMap posteriorExpectedLoss Hello Config 42"
                    );
                    Sha256::digest(full.as_bytes())
                        .iter()
                        .map(|b| format!("{b:02x}"))
                        .collect()
                },
            },
            AuthorizedLiteralSource {
                memory_id: 8,
                revision_ts: 1,
                tenant_id: 1,
                repo_id: 1,
                content: "TAMPERED_SECRET_999".into(),
                content_sha256: content_sha, // mismatched SHA-256 must fail closed
            },
            AuthorizedLiteralSource {
                memory_id: 9,
                revision_ts: 1,
                tenant_id: 1,
                repo_id: 1,
                content: "MISSING_HASH_888".into(),
                content_sha256: String::new(), // empty SHA-256 must fail closed
            },
        ];
        let built = AuthorizedSpanTrie::from_authorized_sources(&sources, 1, 1);
        assert!(!built.continuations_for_prefix("PORT_").is_empty());
        assert!(!built.continuations_for_prefix("Continuous").is_empty());
        assert!(!built.continuations_for_prefix("posterior").is_empty());
        assert!(built.continuations_for_prefix("Hell").is_empty()); // plain English capitalized word rejected
        assert!(built.continuations_for_prefix("Conf").is_empty()); // plain English capitalized word rejected
        assert!(built.continuations_for_prefix("TAMPER").is_empty()); // bad sha256 rejected
        assert!(built.continuations_for_prefix("MISSING").is_empty()); // empty sha256 rejected
        assert!(built.continuations_for_prefix("UNAUTH").is_empty());
        let wrong_tenant = AuthorizedSpanTrie::from_authorized_sources(&sources, 2, 1);
        assert!(wrong_tenant.is_empty());

        // Deterministically narrow >8 continuations and emit telemetry.
        let mut wide = AuthorizedSpanTrie::new();
        for i in 0..12 {
            wide.insert_span(&format!("sym_val_{i:02}"));
        }
        let res = wide.bounded_bias_with_telemetry("sym_val_", SpanTrieConfig::default());
        assert_eq!(res.telemetry.total_matches, 12);
        assert!(res.telemetry.narrowed);
        assert_eq!(res.biases.len(), 8);
        assert_eq!(res.biases[0].0, "00");
        assert!(res.telemetry.skipped_reason.is_none());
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

/// Telemetry emitted alongside `AuthorizedSpanTrie::bounded_bias_with_telemetry`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanTrieBiasTelemetry {
    pub total_matches: usize,
    pub narrowed: bool,
    pub skipped_reason: Option<String>,
}

/// Result of bounded conditional logit biasing with narrowing/skip telemetry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpanTrieBiasResult {
    pub biases: Vec<(String, f32)>,
    pub telemetry: SpanTrieBiasTelemetry,
}

fn sha256_hex_matches(content: &str, expected_hex: &str) -> bool {
    if expected_hex.len() != 64 || !expected_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    let digest = Sha256::digest(content.as_bytes());
    let computed: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    computed.eq_ignore_ascii_case(expected_hex)
}

fn has_internal_case_transition(tok: &str) -> bool {
    let bytes = tok.as_bytes();
    if bytes.len() < 4 || !bytes.iter().all(|b| b.is_ascii_alphabetic()) {
        return false;
    }
    // Lowercase -> uppercase transition anywhere (e.g. `camelCase`, `congrArg`, `ContinuousMap`).
    if bytes
        .windows(2)
        .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase())
    {
        return true;
    }
    // Acronym-to-word internal transition (e.g. `HTTPServer`).
    bytes.windows(3).any(|w| {
        w[0].is_ascii_uppercase() && w[1].is_ascii_uppercase() && w[2].is_ascii_lowercase()
    })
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
        let valid_len =
            (3..=128).contains(&s.len()) || (s.len() == 2 && s.bytes().all(|b| b.is_ascii_digit()));
        if !valid_len {
            return;
        }
        if !self.spans.iter().any(|existing| existing == s) {
            self.spans.push(s.to_string());
        }
    }

    /// Build strictly from active, tenant-, repo-, and SHA-256-verified
    /// `AuthorizedLiteralSource` entries. Fails closed on missing or mismatched `content_sha256`.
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
            if !sha256_hex_matches(&src.content, &src.content_sha256) {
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
                let is_structured = tok.len() >= 3
                    && (tok.contains('_')
                        || tok.contains('/')
                        || tok.contains('-')
                        || tok.chars().any(|c| c.is_ascii_digit()));
                let is_camel_or_pascal = has_internal_case_transition(tok);
                let is_two_digit_num = tok.len() == 2 && tok.bytes().all(|b| b.is_ascii_digit());
                if is_structured || is_camel_or_pascal || is_two_digit_num {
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

    /// Deterministically narrow continuations to top 8 (shortest-first, then lexicographic)
    /// and emit structured narrowing/skip telemetry.
    pub fn bounded_bias_with_telemetry(
        &self,
        prefix: &str,
        cfg: SpanTrieConfig,
    ) -> SpanTrieBiasResult {
        const MAX_BIAS_CANDIDATES: usize = 8;
        let mut conts = self.continuations_for_prefix(prefix);
        let total_matches = conts.len();
        if total_matches == 0 {
            return SpanTrieBiasResult {
                biases: Vec::new(),
                telemetry: SpanTrieBiasTelemetry {
                    total_matches: 0,
                    narrowed: false,
                    skipped_reason: Some("no_matching_continuations".to_string()),
                },
            };
        }
        let cap = cfg.max_bias.clamp(0.0, 2.5);
        let bias = cfg.gate_strength.clamp(0.0, cap);
        if bias <= 0.0 || !bias.is_finite() {
            return SpanTrieBiasResult {
                biases: Vec::new(),
                telemetry: SpanTrieBiasTelemetry {
                    total_matches,
                    narrowed: false,
                    skipped_reason: Some("non_positive_or_non_finite_bias".to_string()),
                },
            };
        }
        conts.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
        let narrowed = total_matches > MAX_BIAS_CANDIDATES;
        conts.truncate(MAX_BIAS_CANDIDATES);
        SpanTrieBiasResult {
            biases: conts.into_iter().map(|c| (c.to_string(), bias)).collect(),
            telemetry: SpanTrieBiasTelemetry {
                total_matches,
                narrowed,
                skipped_reason: None,
            },
        }
    }

    pub fn bounded_bias(&self, prefix: &str, cfg: SpanTrieConfig) -> Vec<(String, f32)> {
        self.bounded_bias_with_telemetry(prefix, cfg).biases
    }
}

/// Summary of deterministic hygiene repairs applied to a `LatentKvInjection` turn output.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvOutputHygieneReport {
    pub stripped_protocol_echo: bool,
    pub trimmed_tail_loop: bool,
    pub trimmed_semicolon_repeat: bool,
    pub original_bytes: usize,
    pub sanitized_bytes: usize,
}

fn strip_leading_xml_envelope(text: &str) -> (String, bool) {
    let trimmed = text.trim_start();
    let lower = trimmed.to_ascii_lowercase();
    if !lower.starts_with("<mem_result") && !lower.starts_with("<mem_query") {
        return (text.to_string(), false);
    }
    let mut rest = trimmed;
    let mut changed = false;
    loop {
        let rlow = rest.to_ascii_lowercase();
        if rlow.starts_with("<mem_result") || rlow.starts_with("<mem_query") {
            if let Some(gt) = rest.find('>') {
                rest = rest[gt + 1..].trim_start();
                changed = true;
                continue;
            }
            // Unclosed echoed header (e.g. truncated at max_new_tokens).
            return (String::new(), true);
        }
        if rlow.starts_with("</mem_result>") {
            rest = rest["</mem_result>".len()..].trim_start();
            changed = true;
            continue;
        }
        if rlow.starts_with("</mem_query>") {
            rest = rest["</mem_query>".len()..].trim_start();
            changed = true;
            continue;
        }
        break;
    }
    // Strip trailing stray closing envelope tags left behind after header removal.
    let mut out = rest.to_string();
    for tag in ["</mem_result>", "</mem_query>"] {
        if out.trim_end().to_ascii_lowercase().ends_with(tag) {
            let trimmed_len = out.trim_end().len();
            out.truncate(trimmed_len - tag.len());
            out = out.trim_end().to_string();
            changed = true;
        }
    }
    (out, changed)
}

fn collapse_trailing_semicolon_repeats(text: &str) -> (String, bool) {
    if !text.contains(';') {
        return (text.to_string(), false);
    }
    let raw_parts: Vec<&str> = text.split(';').collect();
    if raw_parts.len() < 2 {
        return (text.to_string(), false);
    }
    let last_norm = raw_parts[raw_parts.len() - 1].trim();
    if last_norm.is_empty() {
        return (text.to_string(), false);
    }
    let mut keep_end = raw_parts.len();
    let mut embedded_long_repeat = false;
    while keep_end >= 2 {
        let prev = raw_parts[keep_end - 2].trim();
        let curr = raw_parts[keep_end - 1].trim();
        if prev == curr {
            keep_end -= 1;
        } else if keep_end == raw_parts.len()
            && curr.len() >= 4
            && prev.len() > curr.len()
            && prev
                .to_ascii_lowercase()
                .starts_with(&curr.to_ascii_lowercase())
        {
            // Truncated final repeat (e.g. "1 month; 1 month; 1 mo").
            keep_end -= 1;
        } else if curr.len() >= 6 && prev.len() > curr.len() && prev.ends_with(curr) {
            let prefix = &prev[..prev.len() - curr.len()];
            let boundary_ok = prefix.chars().next_back().is_some_and(|c| {
                c.is_whitespace() || matches!(c, ':' | ',' | '-' | '(' | '[' | '"' | '\'')
            });
            if boundary_ok {
                keep_end -= 1;
                if curr.len() >= 12 {
                    embedded_long_repeat = true;
                }
            }
            break;
        } else {
            break;
        }
    }
    let removed = raw_parts.len() - keep_end;
    // Require >= 2 removed repeats (3 total clauses) for exact repeats so valid
    // duplicated code statements like `x += 1; x += 1` are never collapsed.
    if removed == 0 || (removed < 2 && !embedded_long_repeat) {
        return (text.to_string(), false);
    }
    let kept = raw_parts[..keep_end].join(";").trim_end().to_string();
    (kept, true)
}

fn collapse_periodic_tail_loop(text: &str) -> (String, bool) {
    const MIN_LOOPED_REGION_BYTES: usize = 48;
    let bytes = text.as_bytes();
    let total = bytes.len();
    if total < 12 + MIN_LOOPED_REGION_BYTES {
        return (text.to_string(), false);
    }
    let max_period = 160.min(total / 3);
    // Find the earliest cut point where a period `L` in [4, max_period] repeats >= 3 consecutive
    // times up to the end of `text` (allowing an optional partial prefix of the same period).
    let mut best: Option<(usize, usize, usize)> = None; // (cut_end_exclusive, reps, period)
    for period in 4..=max_period {
        // Test partial tail remainder `rem` in [0, period)
        let max_rem = period.min(total.saturating_sub(3 * period));
        for rem in 0..=max_rem {
            let aligned_end = total - rem;
            if aligned_end < 3 * period {
                break;
            }
            if !text.is_char_boundary(aligned_end) || !text.is_char_boundary(aligned_end - period) {
                continue;
            }
            let unit = &bytes[aligned_end - period..aligned_end];
            // Only collapse multi-token loops: require BOTH an ASCII alphanumeric char AND
            // a separator (whitespace or non-underscore punctuation) so literals like
            // `1000000000000`, `0xFFFFFFFFFFFFFFFF`, `abababababababab`, `----`, or spaces
            // are never corrupted.
            let has_alnum = unit.iter().any(|b| b.is_ascii_alphanumeric());
            let has_sep = unit
                .iter()
                .any(|b| b.is_ascii_whitespace() || (b.is_ascii_punctuation() && *b != b'_'));
            if !has_alnum || !has_sep {
                continue;
            }
            if rem > 0 && bytes[aligned_end..total] != unit[..rem] {
                continue;
            }
            let mut reps = 1usize;
            let mut pos = aligned_end - period;
            while pos >= period && &bytes[pos - period..pos] == unit {
                pos -= period;
                reps += 1;
            }
            if reps >= 3 && text.is_char_boundary(pos + period) {
                let cut_end = pos + period;
                // Real generation loops run for hundreds of bytes; short separated literals
                // (`255.255.255.255`, `ff:ff:ff:ff:ff:ff`, `0x00, 0x00, 0x00, 0x00`) stay intact.
                if total - cut_end < MIN_LOOPED_REGION_BYTES {
                    continue;
                }
                if best.is_none_or(|(b_end, b_reps, _)| {
                    cut_end < b_end || (cut_end == b_end && reps > b_reps)
                }) {
                    best = Some((cut_end, reps, period));
                }
            }
        }
    }
    if let Some((mut cut_end, _, period)) = best {
        // Snap mid-backtick/mid-word cuts to a clean delimiter boundary so we never emit
        // unclosed `` `have `` tails (Wave 6A id=13).
        if text[cut_end..].starts_with('`') {
            cut_end += 1;
        } else if cut_end < total
            && text.as_bytes()[cut_end - 1].is_ascii_alphanumeric()
            && text.as_bytes()[cut_end].is_ascii_alphanumeric()
        {
            while cut_end < total
                && (text.as_bytes()[cut_end].is_ascii_alphanumeric()
                    || text.as_bytes()[cut_end] == b'_')
            {
                cut_end += 1;
            }
            if text[cut_end..].starts_with('`') {
                cut_end += 1;
            }
        }
        // Snap mid-sentence dialogue/line cuts (e.g. Wave 6B id=68 `"Good day, sir."\n"Good day`)
        // forward within <= `period` bytes to the first sentence end or newline.
        let ends_clean_sentence = text[..cut_end].ends_with(['\n', '.', '!', '?', '`'])
            || (text[..cut_end].ends_with(['"', '\''])
                && text[..cut_end - 1].ends_with(['.', '!', '?']));
        if !ends_clean_sentence && cut_end < total {
            let mut scan_limit = total.min(cut_end + period);
            while scan_limit > cut_end && !text.is_char_boundary(scan_limit) {
                scan_limit -= 1;
            }
            let mut offset = cut_end;
            for ch in text[cut_end..scan_limit].chars() {
                offset += ch.len_utf8();
                if matches!(ch, '\n' | '.' | '!' | '?') {
                    if ch != '\n'
                        && offset < total
                        && matches!(text.as_bytes()[offset], b'"' | b'\'')
                    {
                        offset += 1;
                    }
                    cut_end = offset;
                    break;
                }
            }
        }
        let cleaned = text[..cut_end]
            .trim_end_matches(|c: char| c.is_whitespace() || c == ',')
            .to_string();
        (cleaned, true)
    } else {
        (text.to_string(), false)
    }
}

/// Deterministic output hygiene strictly for `ExecutionRoute::LatentKvInjection` turns:
/// strips echoed `<mem_result>` / `<mem_query>` headers, collapses consecutive trailing
/// semicolon-clause repeats, and trims exact periodic tail loops (`>= 3` consecutive repeats).
/// Clean code, Lean proofs, and unified git diffs pass through unchanged.
pub fn sanitize_kv_turn_output(text: &str) -> (String, KvOutputHygieneReport) {
    let original_bytes = text.len();
    let (after_echo, stripped_protocol_echo) = strip_leading_xml_envelope(text);
    let (after_semi, trimmed_semicolon_repeat) = collapse_trailing_semicolon_repeats(&after_echo);
    let (after_loop, trimmed_tail_loop) = collapse_periodic_tail_loop(&after_semi);
    let sanitized_bytes = after_loop.len();
    (
        after_loop,
        KvOutputHygieneReport {
            stripped_protocol_echo,
            trimmed_tail_loop,
            trimmed_semicolon_repeat,
            original_bytes,
            sanitized_bytes,
        },
    )
}

#[cfg(test)]
mod kv_hygiene_tests {
    use super::*;

    #[test]
    fn sanitize_strips_wave6a_echoes_semicolon_repeats_and_tail_loops() {
        // Wave 6A id=107/110: pure echoed `<mem_result>` header
        let (s1, r1) =
            sanitize_kv_turn_output("<mem_result op=\"query\" mode=\"hybrid\" count=\"5\">");
        assert_eq!(s1, "");
        assert!(r1.stripped_protocol_echo);
        assert!(!r1.trimmed_tail_loop);

        // Echoed header followed by real answer preserves the answer.
        let (s1b, r1b) = sanitize_kv_turn_output(
            "<mem_result op=\"query\" mode=\"hybrid\" count=\"5\">\nAccording to [mem:7], the answer is: 42\n</mem_result>",
        );
        assert_eq!(s1b, "According to [mem:7], the answer is: 42");
        assert!(r1b.stripped_protocol_echo);

        // Wave 6A id=58: repeated semicolon answer clauses
        let (s2, r2) = sanitize_kv_turn_output(
            "According to [mem:42439], the answer is: Lucy Rose; Lucy Rose; Lucy Rose",
        );
        assert_eq!(s2, "According to [mem:42439], the answer is: Lucy Rose");
        assert!(r2.trimmed_semicolon_repeat);

        // Wave 6A id=73: embedded trailing repeated clause
        let (s3, r3) = sanitize_kv_turn_output(
            "Resolving conflicting facts from [mem:61203], the latest valid answer is: Conrad Black; the latest valid answer is: Conrad Black",
        );
        assert_eq!(
            s3,
            "Resolving conflicting facts from [mem:61203], the latest valid answer is: Conrad Black"
        );
        assert!(r3.trimmed_semicolon_repeat);

        // Wave 6A id=13: periodic `have`, loop with partial tail cuts cleanly at closing backtick.
        let mut looped = "[mem:62794] By `exact`,".to_string();
        for _ in 0..20 {
            looped.push_str(" `have`,");
        }
        looped.push_str(" `ha");
        let (s4, r4) = sanitize_kv_turn_output(&looped);
        assert!(r4.trimmed_tail_loop);
        assert_eq!(s4, "[mem:62794] By `exact`, `have`");

        // Truncated final semicolon repeat collapses cleanly.
        let (st, rt) = sanitize_kv_turn_output(
            "According to [mem:44606], the answer is: 1 month; 1 month; 1 mo",
        );
        assert_eq!(st, "According to [mem:44606], the answer is: 1 month");
        assert!(rt.trimmed_semicolon_repeat);

        // Wave 6B id=68 dialogue loop snaps cleanly to sentence end rather than mid-clause.
        let dialogue = "He said: \"I shall wait for you.\"\n\"Good day, sir.\"\n\"Good day, Pascal.\"\n\"Good day, sir.\"\n\"Good day, Pascal.\"\n\"Good day, sir.\"\n\"Good day, Pascal.\"";
        let (sd68, rd68) = sanitize_kv_turn_output(dialogue);
        assert!(rd68.trimmed_tail_loop);
        assert!(
            sd68.ends_with("\"Good day, sir.\"") || sd68.ends_with("\"Good day, Pascal.\""),
            "expected clean sentence boundary, got: {sd68:?}"
        );

        // Multibyte UTF-8 chars (`ℕ`, `↦`) near `cut_end + period` must never panic.
        let lean_loop = format!("Intro: {}", "fun x : ℕ ↦ x + 1, ".repeat(10));
        let (s_utf8, r_utf8) = sanitize_kv_turn_output(&lean_loop);
        assert!(r_utf8.trimmed_tail_loop);
        assert!(s_utf8.contains("fun x : ℕ ↦ x + 1"));

        // Whitespace indentation, punctuation separators, and long literals pass through unchanged.
        for literal in [
            "answer is 1000000000000",
            "mask = 0xFFFFFFFFFFFFFFFF",
            "the hash is abababababababab",
            "------------",
            "Section A\n----------------\n            ",
            "x += 1; x += 1",
            "IPv4 broadcast is 255.255.255.255",
            "mac = ff:ff:ff:ff:ff:ff",
            "padding bytes: 0x00, 0x00, 0x00, 0x00",
        ] {
            let (slit, rlit) = sanitize_kv_turn_output(literal);
            assert_eq!(slit, literal, "must not corrupt literal: {literal:?}");
            assert!(!rlit.trimmed_tail_loop && !rlit.trimmed_semicolon_repeat);
        }

        // Clean Lean proof and unified git diff pass through byte-identically.
        let lean =
            "theorem abs_posteriorExpectedLoss_le {x : ℝ} :\n  |x| ≤ |x| := by\n  exact le_rfl";
        let (sl, rl) = sanitize_kv_turn_output(lean);
        assert_eq!(sl, lean);
        assert!(
            !rl.stripped_protocol_echo && !rl.trimmed_semicolon_repeat && !rl.trimmed_tail_loop
        );

        let diff = "Based on [mem:60305]:\n```diff\ndiff --git a/foo.py b/foo.py\n--- a/foo.py\n+++ b/foo.py\n@@ -1,2 +1,2 @@\n-old = 1\n+new = 2\n```";
        let (sd, rd) = sanitize_kv_turn_output(diff);
        assert_eq!(sd, diff);
        assert!(
            !rd.stripped_protocol_echo && !rd.trimmed_semicolon_repeat && !rd.trimmed_tail_loop
        );

        // Identifier-suffix code must pass through unchanged.
        let code_semi = "let x = something_long; long";
        let (sc, rc) = sanitize_kv_turn_output(code_semi);
        assert_eq!(sc, code_semi);
        assert!(
            !rc.stripped_protocol_echo && !rc.trimmed_semicolon_repeat && !rc.trimmed_tail_loop
        );
    }
}
