use serde::{Deserialize, Serialize};

use crate::error::{MindfallError, Result};

/// Segment role inside a segmented-attention KV transport layout (P4.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvSegmentKind {
    System,
    Query,
    EvidenceBlock { memory_id: i64, principal_id: i64 },
    Generation,
}

/// Contiguous token slice owned by one `KvSegmentKind` (P4.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvSegmentSpan {
    pub kind: KvSegmentKind,
    pub token_start: usize,
    pub token_len: usize,
}

/// Validate contiguity, non-overlap, non-zero lengths, and strict principal isolation
/// across all `EvidenceBlock` segments (P4.6). Returns total sequence length.
pub fn validate_segmented_layout(segments: &[KvSegmentSpan], req_principal: i64) -> Result<usize> {
    let mut cursor = 0usize;
    for (idx, seg) in segments.iter().enumerate() {
        if seg.token_len == 0 {
            return Err(MindfallError::Validation(format!(
                "segment {idx} has zero token_len"
            )));
        }
        if seg.token_start != cursor {
            return Err(MindfallError::Validation(format!(
                "segment {idx} expected token_start={cursor}, got {}",
                seg.token_start
            )));
        }
        if let KvSegmentKind::EvidenceBlock {
            memory_id,
            principal_id,
        } = seg.kind
        {
            if principal_id != req_principal {
                return Err(MindfallError::Authorization(format!(
                    "evidence block memory_id={memory_id} belongs to principal {principal_id}, expected {req_principal}"
                )));
            }
        }
        cursor = cursor.checked_add(seg.token_len).ok_or_else(|| {
            MindfallError::Validation("segmented KV token length overflow".to_string())
        })?;
    }
    Ok(cursor)
}

/// Causal segmented attention predicate (P4.6):
/// - Always enforces `k_pos <= q_pos`.
/// - `System`/`Query` attend only to `System`/`Query`.
/// - `EvidenceBlock` attends only to `System`, `Query`, and its *own* block (no cross-block bleed).
/// - `Generation` attends to `System`, `Query`, all authorized `EvidenceBlock`s, and prior `Generation`.
///
/// When `sliding_window` is `Some(win)`, tokens strictly older than `win - 1` steps
/// (`q_pos - k_pos >= win`) are masked out.
pub fn can_attend_with_window(
    query_seg: &KvSegmentSpan,
    key_seg: &KvSegmentSpan,
    q_pos: usize,
    k_pos: usize,
    sliding_window: Option<usize>,
) -> bool {
    if k_pos > q_pos {
        return false;
    }
    if let Some(win) = sliding_window {
        if win == 0 || q_pos - k_pos >= win {
            return false;
        }
    }
    match (query_seg.kind, key_seg.kind) {
        (
            KvSegmentKind::System | KvSegmentKind::Query,
            KvSegmentKind::System | KvSegmentKind::Query,
        ) => true,
        (KvSegmentKind::System | KvSegmentKind::Query, _) => false,
        (KvSegmentKind::EvidenceBlock { .. }, KvSegmentKind::System | KvSegmentKind::Query) => true,
        (
            KvSegmentKind::EvidenceBlock { memory_id: m1, .. },
            KvSegmentKind::EvidenceBlock { memory_id: m2, .. },
        ) => m1 == m2,
        (KvSegmentKind::EvidenceBlock { .. }, KvSegmentKind::Generation) => false,
        (KvSegmentKind::Generation, _) => true,
    }
}

pub fn can_attend(
    query_seg: &KvSegmentSpan,
    key_seg: &KvSegmentSpan,
    q_pos: usize,
    k_pos: usize,
) -> bool {
    can_attend_with_window(query_seg, key_seg, q_pos, k_pos, None)
}

/// Materialize the `[total_tokens][total_tokens]` causal segmented attention mask (P4.6).
pub fn build_segmented_attention_mask(
    segments: &[KvSegmentSpan],
    req_principal: i64,
) -> Result<Vec<Vec<bool>>> {
    build_segmented_attention_mask_with_window(segments, req_principal, None)
}

/// Materialize the `[total_tokens][total_tokens]` causal segmented attention mask with an
/// optional sliding-window limit (fails closed when `sliding_window == Some(0)`).
pub fn build_segmented_attention_mask_with_window(
    segments: &[KvSegmentSpan],
    req_principal: i64,
    sliding_window: Option<usize>,
) -> Result<Vec<Vec<bool>>> {
    if sliding_window == Some(0) {
        return Err(MindfallError::Validation(
            "sliding_window must be >= 1 when specified".to_string(),
        ));
    }
    let total = validate_segmented_layout(segments, req_principal)?;
    let mut owner: Vec<&KvSegmentSpan> = Vec::with_capacity(total);
    for seg in segments {
        for _ in 0..seg.token_len {
            owner.push(seg);
        }
    }
    let mut mask = vec![vec![false; total]; total];
    for q in 0..total {
        for k in 0..=q {
            mask[q][k] = can_attend_with_window(owner[q], owner[k], q, k, sliding_window);
        }
    }
    Ok(mask)
}

/// Materialize per-layer causal segmented attention masks so mixed scopes can keep
/// global attention layers unbounded (`None`) while enforcing sliding windows on local
/// layers (`Some(win)`). Rejects empty or duplicate layer specs fail-closed.
pub fn build_segmented_attention_masks_by_layer(
    segments: &[KvSegmentSpan],
    req_principal: i64,
    layer_windows: &[(usize, Option<usize>)],
) -> Result<std::collections::BTreeMap<usize, Vec<Vec<bool>>>> {
    if layer_windows.is_empty() {
        return Err(MindfallError::Validation(
            "layer_windows must not be empty".to_string(),
        ));
    }
    let mut out = std::collections::BTreeMap::new();
    for &(layer_id, window) in layer_windows {
        if out.contains_key(&layer_id) {
            return Err(MindfallError::Validation(format!(
                "duplicate layer_id {layer_id} in layer_windows"
            )));
        }
        let mask = build_segmented_attention_mask_with_window(segments, req_principal, window)?;
        out.insert(layer_id, mask);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_segmented_attention_masks_by_layer_separates_global_and_local_windows() {
        let segments = vec![
            KvSegmentSpan {
                kind: KvSegmentKind::System,
                token_start: 0,
                token_len: 2,
            },
            KvSegmentSpan {
                kind: KvSegmentKind::EvidenceBlock {
                    memory_id: 1,
                    principal_id: 1,
                },
                token_start: 2,
                token_len: 4,
            },
            KvSegmentSpan {
                kind: KvSegmentKind::Generation,
                token_start: 6,
                token_len: 1,
            },
        ];
        let masks =
            build_segmented_attention_masks_by_layer(&segments, 1, &[(5, None), (22, Some(3))])
                .unwrap();
        assert!(masks[&5][6][0]);
        assert!(masks[&5][6][2]);
        assert!(!masks[&22][6][0]);
        assert!(!masks[&22][6][3]);
        assert!(masks[&22][6][4]);
        assert!(masks[&22][6][6]);
        assert!(
            build_segmented_attention_masks_by_layer(&segments, 1, &[(5, None), (5, Some(3))],)
                .is_err()
        );
        assert!(build_segmented_attention_masks_by_layer(&segments, 1, &[]).is_err());
    }
}
