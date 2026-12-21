use mongreldb_core::{Condition, Query};
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::schema::{mem_col, MEMORIES_TABLE};
use crate::store::{MemoryRecord, MindfallStore};

/// Minimal temporal view of one memory revision for time-travel debugging (P5.13).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalCandidateView {
    pub memory_id: i64,
    pub symbol_path: String,
    pub valid_from_ts: i64,
    pub valid_to_ts: i64,
    pub state: String,
    pub content: String,
}

/// Auditable selection trace explaining why each revision was eligible or excluded (P5.13).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeTravelDecision {
    pub selected_memory_id: Option<i64>,
    pub as_of_ts: i64,
    pub eligible_ids: Vec<i64>,
    pub excluded_reasons: Vec<(i64, String)>,
}

/// Side-by-side revision diff between two valid-time timestamps `ts_a` and `ts_b` (P5.13).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevisionDiff {
    pub symbol_path: String,
    pub ts_a: i64,
    pub ts_b: i64,
    pub id_at_a: Option<i64>,
    pub id_at_b: Option<i64>,
    pub changed: bool,
    pub content_at_a: Option<String>,
    pub content_at_b: Option<String>,
}

/// Combined bi-temporal selection trace and optional revision diff audit (P5.13).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeTravelAudit {
    pub symbol_path: String,
    pub tenant_id: i64,
    pub repo_id: i64,
    pub decision: TimeTravelDecision,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision_diff: Option<RevisionDiff>,
}

/// Select the authoritative revision valid at `as_of_ts` (`valid_from_ts <= ts <= valid_to_ts`),
/// picking latest `valid_from_ts` tie-broken by ascending `memory_id`, and recording explicit
/// exclusion reasons for every ineligible revision (P5.13).
pub fn explain_temporal_selection(
    candidates: &[TemporalCandidateView],
    as_of_ts: i64,
) -> TimeTravelDecision {
    let mut eligible: Vec<&TemporalCandidateView> = Vec::new();
    let mut excluded_reasons: Vec<(i64, String)> = Vec::new();

    for c in candidates {
        if as_of_ts < c.valid_from_ts {
            excluded_reasons.push((c.memory_id, "not_yet_valid".to_string()));
        } else if as_of_ts > c.valid_to_ts {
            excluded_reasons.push((c.memory_id, "expired_or_superseded".to_string()));
        } else {
            eligible.push(c);
        }
    }

    eligible.sort_by(|a, b| {
        b.valid_from_ts
            .cmp(&a.valid_from_ts)
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });
    let selected_memory_id = eligible.first().map(|c| c.memory_id);
    let eligible_ids: Vec<i64> = eligible.into_iter().map(|c| c.memory_id).collect();
    excluded_reasons.sort_by_key(|(id, _)| *id);

    TimeTravelDecision {
        selected_memory_id,
        as_of_ts,
        eligible_ids,
        excluded_reasons,
    }
}

/// Query all temporal revision candidates for `(tenant_id, repo_id, symbol_path)`
/// optionally pinned to an explicit MVCC `Snapshot` (P5.13).
pub fn query_temporal_candidates(
    store: &MindfallStore,
    tenant_id: i64,
    repo_id: i64,
    symbol_path: &str,
    snapshot: Option<mongreldb_core::Snapshot>,
) -> Result<Vec<TemporalCandidateView>> {
    let rows = store.query_for_current_principal_at(
        MEMORIES_TABLE,
        &Query {
            conditions: vec![
                Condition::BitmapEq {
                    column_id: mem_col::TENANT_ID,
                    value: tenant_id.to_be_bytes().to_vec(),
                },
                Condition::BitmapEq {
                    column_id: mem_col::REPO_ID,
                    value: repo_id.to_be_bytes().to_vec(),
                },
                Condition::BytesPrefix {
                    column_id: mem_col::SYMBOL_PATH,
                    prefix: symbol_path.as_bytes().to_vec(),
                },
            ],
            limit: None,
            offset: 0,
        },
        None,
        snapshot,
    )?;

    Ok(rows
        .iter()
        .filter_map(MemoryRecord::from_row)
        .filter(|r| r.symbol_path == symbol_path)
        .map(|r| TemporalCandidateView {
            memory_id: r.id,
            symbol_path: r.symbol_path,
            valid_from_ts: r.valid_from_ts,
            valid_to_ts: r.valid_to_ts,
            state: r.state,
            content: r.content,
        })
        .collect())
}

/// Compute a side-by-side revision diff between `ts_a` and `ts_b` from pre-fetched
/// `candidates` (so callers can pin a single MVCC snapshot for both selection and diff).
pub fn compare_revisions_from_candidates(
    symbol_path: &str,
    candidates: &[TemporalCandidateView],
    ts_a: i64,
    ts_b: i64,
) -> RevisionDiff {
    let dec_a = explain_temporal_selection(candidates, ts_a);
    let dec_b = explain_temporal_selection(candidates, ts_b);
    let content_at_a = dec_a
        .selected_memory_id
        .and_then(|id| candidates.iter().find(|c| c.memory_id == id))
        .map(|c| c.content.clone());
    let content_at_b = dec_b
        .selected_memory_id
        .and_then(|id| candidates.iter().find(|c| c.memory_id == id))
        .map(|c| c.content.clone());
    let changed =
        dec_a.selected_memory_id != dec_b.selected_memory_id || content_at_a != content_at_b;

    RevisionDiff {
        symbol_path: symbol_path.to_string(),
        ts_a,
        ts_b,
        id_at_a: dec_a.selected_memory_id,
        id_at_b: dec_b.selected_memory_id,
        changed,
        content_at_a,
        content_at_b,
    }
}

/// Query all revisions of `(tenant_id, repo_id, symbol_path)` and diff the selected
/// revision at `ts_a` against `ts_b` (P5.13).
pub fn compare_revisions_at_timestamps(
    store: &MindfallStore,
    tenant_id: i64,
    repo_id: i64,
    symbol_path: &str,
    ts_a: i64,
    ts_b: i64,
) -> Result<RevisionDiff> {
    let candidates = query_temporal_candidates(store, tenant_id, repo_id, symbol_path, None)?;
    Ok(compare_revisions_from_candidates(
        symbol_path,
        &candidates,
        ts_a,
        ts_b,
    ))
}
