use std::collections::HashSet;

use serde::{Deserialize, Serialize};

/// Span-level attention/source attribution exported for citations and verification (P5.9).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpanAttribution {
    pub output_span: String,
    pub source_memory_id: i64,
    pub revision_ts: i64,
    pub source_byte_range: (usize, usize),
    pub attention_mass: f64,
    pub principal_id: i64,
}

/// Audit summary over exported span attributions (P5.9).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttributionAuditReport {
    pub total_spans: usize,
    pub grounded_spans: usize,
    pub ungrounded_spans: usize,
    pub unauthorized_spans: usize,
    pub grounding_rate: f64,
    pub passed: bool,
}

/// Tuple `(output_span, source_memory_id, revision_ts, source_byte_range, attention_mass, principal_id)`.
pub type RawAttributionWeight = (String, i64, i64, (usize, usize), f64, i64);

/// Filter finite attention weights `>= min_mass`, clamp mass to `[0.0, 1.0]`,
/// and sort deterministically by descending mass then ascending `source_memory_id` (P5.9).
pub fn export_span_attributions(
    raw_weights: &[RawAttributionWeight],
    min_mass: f64,
) -> Vec<SpanAttribution> {
    let thresh = if min_mass.is_finite() {
        min_mass.max(0.0)
    } else {
        0.0
    };
    let mut out = Vec::new();
    for (span, mem_id, rev_ts, range, mass, principal_id) in raw_weights {
        if !mass.is_finite() {
            continue;
        }
        let clamped = mass.clamp(0.0, 1.0);
        if clamped < thresh {
            continue;
        }
        out.push(SpanAttribution {
            output_span: span.clone(),
            source_memory_id: *mem_id,
            revision_ts: *rev_ts,
            source_byte_range: *range,
            attention_mass: clamped,
            principal_id: *principal_id,
        });
    }
    out.sort_by(|a, b| {
        b.attention_mass
            .total_cmp(&a.attention_mass)
            .then_with(|| a.source_memory_id.cmp(&b.source_memory_id))
    });
    out
}

/// Verify that every exported attribution belongs to `req_principal`, exists in
/// `authorized_memory_ids`, and meets the minimum finite `min_mass` threshold (P5.9).
pub fn verify_attribution_grounding(
    attributions: &[SpanAttribution],
    authorized_memory_ids: &HashSet<i64>,
    req_principal: i64,
    min_mass: f64,
) -> AttributionAuditReport {
    let thresh = if min_mass.is_finite() {
        min_mass.max(0.0)
    } else {
        1.0
    };
    let total_spans = attributions.len();
    let mut grounded_spans = 0usize;
    let mut ungrounded_spans = 0usize;
    let mut unauthorized_spans = 0usize;

    for a in attributions {
        if a.principal_id != req_principal || !authorized_memory_ids.contains(&a.source_memory_id) {
            unauthorized_spans += 1;
            continue;
        }
        if !a.attention_mass.is_finite() || a.attention_mass < thresh || a.output_span.is_empty() {
            ungrounded_spans += 1;
            continue;
        }
        grounded_spans += 1;
    }

    let grounding_rate = if total_spans == 0 {
        1.0
    } else {
        grounded_spans as f64 / total_spans as f64
    };
    let passed = unauthorized_spans == 0 && ungrounded_spans == 0;
    AttributionAuditReport {
        total_spans,
        grounded_spans,
        ungrounded_spans,
        unauthorized_spans,
        grounding_rate,
        passed,
    }
}
