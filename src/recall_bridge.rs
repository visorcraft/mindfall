use std::collections::HashSet;
use std::sync::Arc;

use mongreldb_core::EmbeddingProvider;
use serde::{Deserialize, Serialize};

use crate::error::{MindfallError, Result};
use crate::protocol::{
    EvidenceFormat, ProtocolContext, ProtocolExecutor, ProtocolOutcome, QueryMode,
};
use crate::store::MindfallStore;

/// Freshness watermark for an optional A520-local derived read-only replica (P4.1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DerivedReplicaWatermark {
    pub replica_id: String,
    pub applied_epoch: u64,
    pub required_min_epoch: u64,
}

/// Canonical read-only recall request forwarded from TriPi A520 recall (P4.1).
#[derive(Debug, Clone)]
pub struct RecallBridgeRequest {
    pub request_id: String,
    pub tenant_id: i64,
    pub repo_id: i64,
    pub query: String,
    pub mode: QueryMode,
    pub top_k: usize,
    pub as_of_ts: Option<i64>,
    pub already_injected_ids: Vec<i64>,
    pub replica_watermark: Option<DerivedReplicaWatermark>,
}

/// Versioned, authorized memory hit returned across the TriPi/Mindfall bridge (P4.1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecallBridgeHit {
    pub memory_id: i64,
    pub symbol_path: String,
    pub revision_ts: i64,
    pub score: f64,
    pub snippet: String,
}

/// Canonical response returned to TriPi recall without duplicate injection or stats (P4.1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecallBridgeResponse {
    pub request_id: String,
    pub snapshot_epoch: u64,
    pub hits: Vec<RecallBridgeHit>,
    pub deduplicated_count: usize,
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Execute an authorized, read-only, pinned-snapshot recall request owned strictly
/// by Mindfall's Rust store (P4.1).
///
/// Rejects stale derived replicas fail-closed, disables stat updates to prevent
/// double counting, and deduplicates hits already injected into the prompt.
pub fn execute_recall_bridge(
    store: &MindfallStore,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
    req: &RecallBridgeRequest,
    now_ns: i64,
) -> Result<RecallBridgeResponse> {
    if let Some(ref wm) = req.replica_watermark {
        if wm.applied_epoch < wm.required_min_epoch {
            return Err(MindfallError::Validation(format!(
                "derived replica '{}' is stale (applied_epoch={} < required_min_epoch={})",
                wm.replica_id, wm.applied_epoch, wm.required_min_epoch
            )));
        }
    }

    let mode_str = match req.mode {
        QueryMode::Hybrid => "hybrid",
        QueryMode::Exact => "exact",
        QueryMode::AsOf => "as_of",
    };
    let as_of_attr = match req.as_of_ts {
        Some(ts) => format!(r#" as_of="{ts}""#),
        None => String::new(),
    };
    let limit = req.top_k.max(1);
    let span = format!(
        r#"<mem_query mode="{mode_str}"{as_of_attr} limit="{limit}">{}</mem_query>"#,
        xml_escape(&req.query)
    );

    let turn_snap = store.begin_turn_snapshot();
    let snapshot_epoch = turn_snap.epoch();
    let ctx = ProtocolContext {
        tenant_id: req.tenant_id,
        default_repo_id: req.repo_id,
        now_ns,
        default_limit: limit,
        touch_stats_on_query: false,
        evidence_format: EvidenceFormat::Full,
        allow_mutations: false,
        allow_retire: false,
        read_snapshot: Some(turn_snap.snapshot()),
        ..Default::default()
    };
    let exec = ProtocolExecutor::new(store, embedder, ctx);
    let outcome = exec.execute_span(&span)?;

    let seen: HashSet<i64> = req.already_injected_ids.iter().copied().collect();
    let mut hits = Vec::new();
    let mut deduplicated_count = 0usize;
    if let ProtocolOutcome::Query { hits: raw_hits, .. } = outcome {
        for h in raw_hits {
            if seen.contains(&h.id) {
                deduplicated_count += 1;
                continue;
            }
            hits.push(RecallBridgeHit {
                memory_id: h.id,
                symbol_path: h.symbol_path,
                revision_ts: h.valid_from_ts,
                score: h.score,
                snippet: h.content,
            });
        }
    }

    Ok(RecallBridgeResponse {
        request_id: req.request_id.clone(),
        snapshot_epoch,
        hits,
        deduplicated_count,
    })
}
