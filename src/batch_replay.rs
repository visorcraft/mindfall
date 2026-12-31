use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::sync::Arc;
use std::time::Instant;

use mongreldb_core::EmbeddingProvider;
use serde::{Deserialize, Serialize};

use crate::protocol::{
    parse_control_span, reorder_cited_hits_for_presentation, EvidenceFormat, HitPackOrder,
    HybridSearchOptions, MemoryControlOp, ProtocolContext, ProtocolExecutor, ProtocolOutcome,
    QueryTraceMetrics,
};
use crate::reranker::Reranker;
use crate::store::{ConflictKind, MindfallStore, MutationConflict, TurnSnapshot};

/// Single request line consumed by `mindfall_runtime --batch-exec-jsonl` (P3.1).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchReplayRequest {
    pub request_id: String,
    pub span_xml: String,
    #[serde(default)]
    pub tenant_id: Option<i64>,
    #[serde(default)]
    pub repo_id: Option<i64>,
    #[serde(default)]
    pub now_ns: Option<i64>,
    #[serde(default)]
    pub simulate_only: Option<bool>,
    #[serde(default)]
    pub allow_mutations: Option<bool>,
    #[serde(default)]
    pub allow_retire: Option<bool>,
    #[serde(default)]
    pub pin_snapshot: Option<bool>,
}

/// Non-mutating conflict simulation outcome for write/supersede/retire replay (P3.1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimulatedMutationOutcome {
    pub op_kind: String,
    pub target_id: Option<i64>,
    pub symbol_path: Option<String>,
    pub would_commit: bool,
    pub conflicts: Vec<MutationConflict>,
}

/// Single response line emitted by `mindfall_runtime --batch-exec-jsonl` (P3.1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchReplayResponse {
    pub request_id: String,
    pub ok: bool,
    pub error: Option<String>,
    pub canonical_op: String,
    pub snapshot_epoch: u64,
    pub latency_us: u64,
    pub xml: Option<String>,
    pub cited_ids: Vec<i64>,
    pub candidate_scores: Vec<(i64, f64)>,
    pub evidence_chars: usize,
    pub simulated_mutation: Option<SimulatedMutationOutcome>,
    pub embedder_model_id: String,
}

/// Opt-in serialization envelope emitted by `mindfall_runtime --batch-exec-jsonl --trace-metrics`
/// that flattens `BatchReplayResponse` unchanged while attaching per-stage `query_trace`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TracedBatchReplayResponse {
    #[serde(flatten)]
    pub response: BatchReplayResponse,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_trace: Option<QueryTraceMetrics>,
}

fn op_label(op: &MemoryControlOp) -> &'static str {
    match op {
        MemoryControlOp::Query(_) => "query",
        MemoryControlOp::Load(_) => "load",
        MemoryControlOp::Count(_) => "count",
        MemoryControlOp::Write(_) => "write",
        MemoryControlOp::Supersede(_) => "supersede",
        MemoryControlOp::Retire(_) => "retire",
        MemoryControlOp::Noop => "noop",
    }
}

fn err_response(
    request_id: String,
    canonical_op: &str,
    snapshot_epoch: u64,
    latency_us: u64,
    embedder_model_id: String,
    error: String,
) -> BatchReplayResponse {
    BatchReplayResponse {
        request_id,
        ok: false,
        error: Some(error),
        canonical_op: canonical_op.to_string(),
        snapshot_epoch,
        latency_us,
        xml: None,
        cited_ids: Vec::new(),
        candidate_scores: Vec::new(),
        evidence_chars: 0,
        simulated_mutation: None,
        embedder_model_id,
    }
}

/// Additional retrieval/presentation options forwarded to `execute_batch_replay_request_with_options`.
#[derive(Debug, Clone, Copy, Default)]
pub struct BatchReplayOptions {
    pub use_bm25: bool,
    pub hybrid_search: HybridSearchOptions,
    pub expand_graph_neighbors: bool,
    pub source_first_pack: bool,
    pub source_first_budget_chars: Option<usize>,
    pub pack_order: HitPackOrder,
}

/// Execute one replay request against the single authorized Rust `MindfallStore` owner (P3.1).
///
/// Defaults to `simulate_only = true` and `pin_snapshot = true`, ensuring branch replays
/// never mutate the source snapshot unless the caller explicitly disables simulation *and*
/// enables `allow_mutations`.
#[allow(clippy::too_many_arguments)]
pub fn execute_batch_replay_request(
    store: &MindfallStore,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
    reranker: Option<Arc<dyn Reranker>>,
    default_tenant: i64,
    default_repo: i64,
    default_now_ns: i64,
    evidence_format: EvidenceFormat,
    expand_parent_window: bool,
    req: &BatchReplayRequest,
) -> BatchReplayResponse {
    execute_batch_replay_request_with_options(
        store,
        embedder,
        reranker,
        default_tenant,
        default_repo,
        default_now_ns,
        evidence_format,
        expand_parent_window,
        BatchReplayOptions::default(),
        req,
    )
}

/// Execute one replay request with full retrieval & presentation options (`use_bm25`,
/// `expand_graph_neighbors`, `pack_order`).
#[allow(clippy::too_many_arguments)]
pub fn execute_batch_replay_request_with_options(
    store: &MindfallStore,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
    reranker: Option<Arc<dyn Reranker>>,
    default_tenant: i64,
    default_repo: i64,
    default_now_ns: i64,
    evidence_format: EvidenceFormat,
    expand_parent_window: bool,
    opts: BatchReplayOptions,
    req: &BatchReplayRequest,
) -> BatchReplayResponse {
    execute_batch_replay_request_with_options_at_snapshot(
        store,
        embedder,
        reranker,
        default_tenant,
        default_repo,
        default_now_ns,
        evidence_format,
        expand_parent_window,
        opts,
        None,
        req,
    )
}

/// Execute one replay request against an optional caller-pinned `TurnSnapshot`.
///
/// When `req.pin_snapshot` is `true` (the default), uses `pinned_snapshot` if supplied
/// or captures a fresh turn snapshot otherwise, threading the same snapshot through
/// both query execution and all simulated mutation branches (Codex P1-07).
#[allow(clippy::too_many_arguments)]
pub fn execute_batch_replay_request_with_options_at_snapshot(
    store: &MindfallStore,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
    reranker: Option<Arc<dyn Reranker>>,
    default_tenant: i64,
    default_repo: i64,
    default_now_ns: i64,
    evidence_format: EvidenceFormat,
    expand_parent_window: bool,
    opts: BatchReplayOptions,
    pinned_snapshot: Option<&TurnSnapshot>,
    req: &BatchReplayRequest,
) -> BatchReplayResponse {
    execute_batch_replay_request_inner(
        store,
        embedder,
        reranker,
        default_tenant,
        default_repo,
        default_now_ns,
        evidence_format,
        expand_parent_window,
        opts,
        pinned_snapshot,
        None,
        false,
        req,
    )
    .0
}

/// Traced variant of `execute_batch_replay_request_with_options_at_snapshot` returning
/// both the standard `BatchReplayResponse` and optional per-stage `QueryTraceMetrics`.
#[allow(clippy::too_many_arguments)]
pub fn execute_batch_replay_request_traced(
    store: &MindfallStore,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
    reranker: Option<Arc<dyn Reranker>>,
    default_tenant: i64,
    default_repo: i64,
    default_now_ns: i64,
    evidence_format: EvidenceFormat,
    expand_parent_window: bool,
    opts: BatchReplayOptions,
    pinned_snapshot: Option<&TurnSnapshot>,
    req: &BatchReplayRequest,
) -> TracedBatchReplayResponse {
    let (response, query_trace) = execute_batch_replay_request_inner(
        store,
        embedder,
        reranker,
        default_tenant,
        default_repo,
        default_now_ns,
        evidence_format,
        expand_parent_window,
        opts,
        pinned_snapshot,
        None,
        true,
        req,
    );
    TracedBatchReplayResponse {
        response,
        query_trace,
    }
}

type CachedRepoMap = Option<(i64, u64, BTreeMap<String, i64>)>;

#[allow(clippy::too_many_arguments)]
fn execute_batch_replay_request_inner(
    store: &MindfallStore,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
    reranker: Option<Arc<dyn Reranker>>,
    default_tenant: i64,
    default_repo: i64,
    default_now_ns: i64,
    evidence_format: EvidenceFormat,
    expand_parent_window: bool,
    opts: BatchReplayOptions,
    pinned_snapshot: Option<&TurnSnapshot>,
    cached_repo_map: Option<&mut CachedRepoMap>,
    capture_trace: bool,
    req: &BatchReplayRequest,
) -> (BatchReplayResponse, Option<QueryTraceMetrics>) {
    let start = Instant::now();
    let tenant_id = req.tenant_id.unwrap_or(default_tenant);
    let repo_id = req.repo_id.unwrap_or(default_repo);
    let now_ns = req.now_ns.unwrap_or(default_now_ns);
    let simulate_only = req.simulate_only.unwrap_or(true);
    let allow_mutations = req.allow_mutations.unwrap_or(false);
    let allow_retire = req.allow_retire.unwrap_or(false);
    let pin_snapshot = req.pin_snapshot.unwrap_or(true);
    let embedder_model_id = embedder
        .as_ref()
        .map(|e| e.model_id().to_string())
        .unwrap_or_else(|| "none".to_string());

    let owned_snap = if pinned_snapshot.is_none() {
        Some(store.begin_turn_snapshot())
    } else {
        None
    };
    let effective_snap = pinned_snapshot
        .or(owned_snap.as_ref())
        .expect("turn snapshot captured");
    let snapshot_epoch = effective_snap.epoch();
    let read_snapshot = if pin_snapshot {
        Some(effective_snap.snapshot())
    } else {
        None
    };

    let parsed = match parse_control_span(&req.span_xml) {
        Ok(op) => op,
        Err(e) => {
            return (
                err_response(
                    req.request_id.clone(),
                    "invalid",
                    snapshot_epoch,
                    start.elapsed().as_micros() as u64,
                    embedder_model_id,
                    e.to_string(),
                ),
                None,
            );
        }
    };
    let canonical = op_label(&parsed);

    // Non-mutating branch simulation for write/supersede/retire.
    if simulate_only {
        match &parsed {
            MemoryControlOp::Write(w) => {
                let target_repo = match w.repo.as_deref() {
                    None => repo_id,
                    Some(raw) => {
                        let repo_map = store
                            .repo_slug_map_at(tenant_id, read_snapshot)
                            .unwrap_or_default();
                        let resolved = if let Some(&id) = repo_map.get(raw) {
                            id
                        } else {
                            match raw.parse::<i64>() {
                                Ok(id) => id,
                                Err(_) => {
                                    return (
                                        err_response(
                                            req.request_id.clone(),
                                            canonical,
                                            snapshot_epoch,
                                            start.elapsed().as_micros() as u64,
                                            embedder_model_id,
                                            format!(
                                                "protocol error: unknown repository identifier '{raw}'"
                                            ),
                                        ),
                                        None,
                                    );
                                }
                            }
                        };
                        if resolved != repo_id {
                            return (
                                err_response(
                                    req.request_id.clone(),
                                    canonical,
                                    snapshot_epoch,
                                    start.elapsed().as_micros() as u64,
                                    embedder_model_id,
                                    format!(
                                        "authorization error: repository {resolved} is not authorized in this context"
                                    ),
                                ),
                                None,
                            );
                        }
                        resolved
                    }
                };
                let caller_trust = crate::store::MemoryTrustRing::AssistantDerived;
                let mut conflicts = Vec::new();
                if crate::store::MemoryTrustRing::is_user_rule_kind(&w.kind) {
                    conflicts.push(MutationConflict {
                        kind: ConflictKind::TrustRingViolation,
                        existing_id: 0,
                        symbol_path: w.symbol.clone(),
                        detail: format!(
                            "trust ring '{}' (rank {}) cannot write protected memory_kind '{}'",
                            caller_trust.as_str(),
                            caller_trust.rank(),
                            w.kind
                        ),
                    });
                }
                match store.detect_active_conflicts_at(
                    tenant_id,
                    target_repo,
                    &w.symbol,
                    &w.content,
                    None,
                    read_snapshot,
                ) {
                    Ok(c) => conflicts.extend(c),
                    Err(e) => {
                        return (
                            err_response(
                                req.request_id.clone(),
                                canonical,
                                snapshot_epoch,
                                start.elapsed().as_micros() as u64,
                                embedder_model_id,
                                e.to_string(),
                            ),
                            None,
                        );
                    }
                }
                let would_commit = conflicts.is_empty();
                return (
                    BatchReplayResponse {
                        request_id: req.request_id.clone(),
                        ok: true,
                        error: None,
                        canonical_op: canonical.to_string(),
                        snapshot_epoch,
                        latency_us: start.elapsed().as_micros() as u64,
                        xml: None,
                        cited_ids: Vec::new(),
                        candidate_scores: Vec::new(),
                        evidence_chars: 0,
                        simulated_mutation: Some(SimulatedMutationOutcome {
                            op_kind: "write".to_string(),
                            target_id: None,
                            symbol_path: Some(w.symbol.clone()),
                            would_commit,
                            conflicts,
                        }),
                        embedder_model_id,
                    },
                    None,
                );
            }
            MemoryControlOp::Supersede(s) => {
                let target_rec = match store.get_memory_at(s.target_id, read_snapshot) {
                    Ok(rec) => rec,
                    Err(e) => {
                        return (
                            err_response(
                                req.request_id.clone(),
                                canonical,
                                snapshot_epoch,
                                start.elapsed().as_micros() as u64,
                                embedder_model_id,
                                e.to_string(),
                            ),
                            None,
                        );
                    }
                };
                // Codex P0-04: verify caller scope immediately before reading or exposing
                // symbol_path, state, or trust_ring so out-of-scope targets are
                // indistinguishable from nonexistent IDs.
                let scoped_target =
                    target_rec.filter(|rec| rec.tenant_id == tenant_id && rec.repo_id == repo_id);
                let base_sym = match s.symbol.clone() {
                    Some(sym) => sym,
                    None => scoped_target
                        .as_ref()
                        .map(|r| r.symbol_path.clone())
                        .unwrap_or_default(),
                };
                let mut conflicts = Vec::new();
                let caller_trust = crate::store::MemoryTrustRing::AssistantDerived;
                if let Some(ref rec) = scoped_target {
                    if rec.trust_ring > caller_trust {
                        conflicts.push(MutationConflict {
                            kind: ConflictKind::TrustRingViolation,
                            existing_id: s.target_id,
                            symbol_path: rec.symbol_path.clone(),
                            detail: format!(
                                "trust ring '{}' (rank {}) cannot supersede memory {} with higher trust ring '{}' (rank {})",
                                caller_trust.as_str(),
                                caller_trust.rank(),
                                s.target_id,
                                rec.trust_ring.as_str(),
                                rec.trust_ring.rank()
                            ),
                        });
                    }
                }
                if conflicts.is_empty() {
                    match store.detect_active_conflicts_at(
                        tenant_id,
                        repo_id,
                        &base_sym,
                        &s.content,
                        Some(s.target_id),
                        read_snapshot,
                    ) {
                        Ok(c) => conflicts = c,
                        Err(e) => {
                            return (
                                err_response(
                                    req.request_id.clone(),
                                    canonical,
                                    snapshot_epoch,
                                    start.elapsed().as_micros() as u64,
                                    embedder_model_id,
                                    e.to_string(),
                                ),
                                None,
                            );
                        }
                    }
                }
                let would_commit = conflicts.is_empty();
                return (
                    BatchReplayResponse {
                        request_id: req.request_id.clone(),
                        ok: true,
                        error: None,
                        canonical_op: canonical.to_string(),
                        snapshot_epoch,
                        latency_us: start.elapsed().as_micros() as u64,
                        xml: None,
                        cited_ids: Vec::new(),
                        candidate_scores: Vec::new(),
                        evidence_chars: 0,
                        simulated_mutation: Some(SimulatedMutationOutcome {
                            op_kind: "supersede".to_string(),
                            target_id: Some(s.target_id),
                            symbol_path: if base_sym.is_empty() {
                                None
                            } else {
                                Some(base_sym)
                            },
                            would_commit,
                            conflicts,
                        }),
                        embedder_model_id,
                    },
                    None,
                );
            }
            MemoryControlOp::Retire(r) => {
                let mut conflicts = Vec::new();
                if !allow_retire {
                    conflicts.push(MutationConflict {
                        kind: ConflictKind::StaleBaseRevision,
                        existing_id: r.target_id,
                        symbol_path: String::new(),
                        detail: "allow_retire is false (fail closed)".to_string(),
                    });
                } else {
                    match store.get_memory_at(r.target_id, read_snapshot) {
                        Ok(target_rec) => {
                            // Codex P0-04: verify caller scope immediately before reading or
                            // exposing symbol_path, state, or trust_ring.
                            let scoped_target = target_rec
                                .filter(|rec| rec.tenant_id == tenant_id && rec.repo_id == repo_id);
                            match scoped_target {
                                None => conflicts.push(MutationConflict {
                                    kind: ConflictKind::StaleBaseRevision,
                                    existing_id: r.target_id,
                                    symbol_path: String::new(),
                                    detail: format!(
                                        "target memory {} does not exist or is not accessible in scope",
                                        r.target_id
                                    ),
                                }),
                                Some(rec) if rec.state != "active" => {
                                    conflicts.push(MutationConflict {
                                        kind: ConflictKind::StaleBaseRevision,
                                        existing_id: r.target_id,
                                        symbol_path: rec.symbol_path,
                                        detail: format!(
                                            "target memory {} is not active (state='{}')",
                                            r.target_id, rec.state
                                        ),
                                    });
                                }
                                Some(rec)
                                    if rec.trust_ring
                                        > crate::store::MemoryTrustRing::AssistantDerived =>
                                {
                                    let caller_trust =
                                        crate::store::MemoryTrustRing::AssistantDerived;
                                    conflicts.push(MutationConflict {
                                        kind: ConflictKind::TrustRingViolation,
                                        existing_id: r.target_id,
                                        symbol_path: rec.symbol_path,
                                        detail: format!(
                                            "trust ring '{}' (rank {}) cannot retire memory {} with higher trust ring '{}' (rank {})",
                                            caller_trust.as_str(),
                                            caller_trust.rank(),
                                            r.target_id,
                                            rec.trust_ring.as_str(),
                                            rec.trust_ring.rank()
                                        ),
                                    });
                                }
                                Some(_) => {}
                            }
                        }
                        Err(e) => {
                            return (
                                err_response(
                                    req.request_id.clone(),
                                    canonical,
                                    snapshot_epoch,
                                    start.elapsed().as_micros() as u64,
                                    embedder_model_id,
                                    e.to_string(),
                                ),
                                None,
                            );
                        }
                    }
                }
                let would_commit = conflicts.is_empty();
                return (
                    BatchReplayResponse {
                        request_id: req.request_id.clone(),
                        ok: true,
                        error: None,
                        canonical_op: canonical.to_string(),
                        snapshot_epoch,
                        latency_us: start.elapsed().as_micros() as u64,
                        xml: None,
                        cited_ids: Vec::new(),
                        candidate_scores: Vec::new(),
                        evidence_chars: 0,
                        simulated_mutation: Some(SimulatedMutationOutcome {
                            op_kind: "retire".to_string(),
                            target_id: Some(r.target_id),
                            symbol_path: None,
                            would_commit,
                            conflicts,
                        }),
                        embedder_model_id,
                    },
                    None,
                );
            }
            MemoryControlOp::Query(_)
            | MemoryControlOp::Load(_)
            | MemoryControlOp::Count(_)
            | MemoryControlOp::Noop => {}
        }
    } else if store.is_read_only()
        && matches!(
            parsed,
            MemoryControlOp::Write(_) | MemoryControlOp::Supersede(_) | MemoryControlOp::Retire(_)
        )
    {
        return (
            err_response(
                req.request_id.clone(),
                canonical,
                snapshot_epoch,
                start.elapsed().as_micros() as u64,
                embedder_model_id,
                format!(
                    "validation error: cannot execute live '{canonical}' on a read-only MindfallStore"
                ),
            ),
            None,
        );
    }

    // Cache `repo_slug_map_at` only for unauthenticated read-only snapshot reads
    // and only on `Ok(...)` so transient errors are never pinned as empty maps.
    let repo_map = if simulate_only && pin_snapshot && !store.has_active_principal() {
        if let Some(cache_slot) = cached_repo_map {
            if let Some((cached_tenant, cached_epoch, ref cached_map)) = *cache_slot {
                if cached_tenant == tenant_id && cached_epoch == snapshot_epoch {
                    cached_map.clone()
                } else {
                    match store.repo_slug_map_at(tenant_id, read_snapshot) {
                        Ok(fresh) => {
                            *cache_slot = Some((tenant_id, snapshot_epoch, fresh.clone()));
                            fresh
                        }
                        Err(_) => BTreeMap::new(),
                    }
                }
            } else {
                match store.repo_slug_map_at(tenant_id, read_snapshot) {
                    Ok(fresh) => {
                        *cache_slot = Some((tenant_id, snapshot_epoch, fresh.clone()));
                        fresh
                    }
                    Err(_) => BTreeMap::new(),
                }
            }
        } else {
            store
                .repo_slug_map_at(tenant_id, read_snapshot)
                .unwrap_or_default()
        }
    } else {
        store
            .repo_slug_map_at(tenant_id, read_snapshot)
            .unwrap_or_default()
    };

    let ctx = ProtocolContext {
        tenant_id,
        default_repo_id: repo_id,
        now_ns,
        repo_map,
        // Read-only simulation replays (and read-only store handles) must not mutate `memory_stats`.
        touch_stats_on_query: !simulate_only && !store.is_read_only(),
        expand_parent_window,
        expand_graph_neighbors: opts.expand_graph_neighbors,
        use_bm25: opts.use_bm25,
        hybrid_search: opts.hybrid_search,
        source_first_pack: opts.source_first_pack,
        source_first_budget_chars: opts.source_first_budget_chars,
        evidence_format,
        allow_mutations: !simulate_only && !store.is_read_only() && allow_mutations,
        allow_retire: !simulate_only && !store.is_read_only() && allow_retire,
        read_snapshot,
        ..Default::default()
    };
    let query_text = match &parsed {
        MemoryControlOp::Query(q) => q.query.as_str(),
        _ => "",
    };
    let exec = ProtocolExecutor::new(store, embedder, ctx).with_reranker(reranker);
    let exec_result: crate::Result<(ProtocolOutcome, Option<QueryTraceMetrics>)> = match &parsed {
        MemoryControlOp::Query(q) if capture_trace => exec
            .execute_query_with_prefetched_row_ids_traced(q, &[])
            .map(|(outcome, trace)| (outcome, Some(trace))),
        MemoryControlOp::Query(q) => exec
            .execute_query_with_prefetched_row_ids(q, &[])
            .map(|outcome| (outcome, None)),
        _ => exec.execute(&parsed).map(|outcome| (outcome, None)),
    };
    match exec_result {
        Ok((outcome, query_trace)) => {
            let presentation: Cow<'_, ProtocolOutcome> = match &outcome {
                ProtocolOutcome::Query {
                    mode,
                    hits,
                    low_confidence,
                } if opts.pack_order != HitPackOrder::Forward && hits.len() > 1 => {
                    Cow::Owned(ProtocolOutcome::Query {
                        mode: *mode,
                        hits: reorder_cited_hits_for_presentation(
                            hits,
                            opts.pack_order,
                            query_text,
                        ),
                        low_confidence: *low_confidence,
                    })
                }
                _ => Cow::Borrowed(&outcome),
            };
            let xml = presentation.to_xml();
            let evidence_chars = xml.chars().count();
            let (cited_ids, candidate_scores) = match &outcome {
                ProtocolOutcome::Query { hits, .. } | ProtocolOutcome::Load { hits, .. } => {
                    // Codex P0-02: include all presented constituent/neighbor citation IDs in
                    // deterministic, deduplicated order alongside primary hit IDs.
                    let mut ids: Vec<i64> = Vec::with_capacity(hits.len());
                    let mut seen: std::collections::HashSet<i64> =
                        std::collections::HashSet::with_capacity(hits.len());
                    for h in hits {
                        if seen.insert(h.id) {
                            ids.push(h.id);
                        }
                        for nb in &h.neighbors {
                            if seen.insert(nb.id) {
                                ids.push(nb.id);
                            }
                        }
                    }
                    let scores = hits.iter().map(|h| (h.id, h.score)).collect();
                    (ids, scores)
                }
                _ => (Vec::new(), Vec::new()),
            };
            (
                BatchReplayResponse {
                    request_id: req.request_id.clone(),
                    ok: true,
                    error: None,
                    canonical_op: canonical.to_string(),
                    snapshot_epoch,
                    latency_us: start.elapsed().as_micros() as u64,
                    xml: Some(xml),
                    cited_ids,
                    candidate_scores,
                    evidence_chars,
                    simulated_mutation: None,
                    embedder_model_id,
                },
                query_trace,
            )
        }
        Err(e) => (
            err_response(
                req.request_id.clone(),
                canonical,
                snapshot_epoch,
                start.elapsed().as_micros() as u64,
                embedder_model_id,
                e.to_string(),
            ),
            None,
        ),
    }
}

/// Persistent newline-delimited JSON replay loop over any `BufRead` / `Write` pair (P3.1).
///
/// Malformed lines produce `ok: false` error responses without crashing the worker.
#[allow(clippy::too_many_arguments)]
pub fn run_batch_exec_jsonl<R: BufRead, W: Write>(
    reader: R,
    writer: W,
    store: &MindfallStore,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
    reranker: Option<Arc<dyn Reranker>>,
    default_tenant: i64,
    default_repo: i64,
    default_now_ns: i64,
    evidence_format: EvidenceFormat,
    expand_parent_window: bool,
) -> std::io::Result<usize> {
    run_batch_exec_jsonl_with_options(
        reader,
        writer,
        store,
        embedder,
        reranker,
        default_tenant,
        default_repo,
        default_now_ns,
        evidence_format,
        expand_parent_window,
        BatchReplayOptions::default(),
    )
}

/// Persistent newline-delimited JSON replay loop forwarding full retrieval & presentation options.
#[allow(clippy::too_many_arguments)]
pub fn run_batch_exec_jsonl_with_options<R: BufRead, W: Write>(
    reader: R,
    writer: W,
    store: &MindfallStore,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
    reranker: Option<Arc<dyn Reranker>>,
    default_tenant: i64,
    default_repo: i64,
    default_now_ns: i64,
    evidence_format: EvidenceFormat,
    expand_parent_window: bool,
    opts: BatchReplayOptions,
) -> std::io::Result<usize> {
    run_batch_exec_jsonl_impl(
        reader,
        writer,
        store,
        embedder,
        reranker,
        default_tenant,
        default_repo,
        default_now_ns,
        evidence_format,
        expand_parent_window,
        opts,
        false,
    )
}

/// Opt-in traced JSONL replay loop emitting `TracedBatchReplayResponse` (flattening
/// `BatchReplayResponse` plus per-stage `query_trace` for `<mem_query>` requests).
#[allow(clippy::too_many_arguments)]
pub fn run_batch_exec_jsonl_traced<R: BufRead, W: Write>(
    reader: R,
    writer: W,
    store: &MindfallStore,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
    reranker: Option<Arc<dyn Reranker>>,
    default_tenant: i64,
    default_repo: i64,
    default_now_ns: i64,
    evidence_format: EvidenceFormat,
    expand_parent_window: bool,
    opts: BatchReplayOptions,
) -> std::io::Result<usize> {
    run_batch_exec_jsonl_impl(
        reader,
        writer,
        store,
        embedder,
        reranker,
        default_tenant,
        default_repo,
        default_now_ns,
        evidence_format,
        expand_parent_window,
        opts,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_batch_exec_jsonl_impl<R: BufRead, W: Write>(
    reader: R,
    mut writer: W,
    store: &MindfallStore,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
    reranker: Option<Arc<dyn Reranker>>,
    default_tenant: i64,
    default_repo: i64,
    default_now_ns: i64,
    evidence_format: EvidenceFormat,
    expand_parent_window: bool,
    opts: BatchReplayOptions,
    emit_trace_metrics: bool,
) -> std::io::Result<usize> {
    let model_id = embedder
        .as_ref()
        .map(|e| e.model_id().to_string())
        .unwrap_or_else(|| "none".to_string());
    let mut cached_repo_map: Option<(i64, u64, BTreeMap<String, i64>)> = None;
    let mut processed = 0usize;
    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (resp, query_trace) = match serde_json::from_str::<BatchReplayRequest>(trimmed) {
            Ok(req) => execute_batch_replay_request_inner(
                store,
                embedder.clone(),
                reranker.clone(),
                default_tenant,
                default_repo,
                default_now_ns,
                evidence_format,
                expand_parent_window,
                opts,
                None,
                Some(&mut cached_repo_map),
                emit_trace_metrics,
                &req,
            ),
            Err(e) => (
                err_response(
                    String::new(),
                    "malformed_json",
                    0,
                    0,
                    model_id.clone(),
                    format!("invalid BatchReplayRequest JSON: {e}"),
                ),
                None,
            ),
        };
        let encoded = if emit_trace_metrics {
            serde_json::to_string(&TracedBatchReplayResponse {
                response: resp,
                query_trace,
            })
        } else {
            serde_json::to_string(&resp)
        }
        .unwrap_or_else(|e| format!(r#"{{"ok":false,"error":"serialize error: {e}"}}"#));
        writeln!(writer, "{encoded}")?;
        writer.flush()?;
        processed += 1;
    }
    Ok(processed)
}
