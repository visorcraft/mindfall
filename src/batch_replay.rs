use std::io::{BufRead, Write};
use std::sync::Arc;
use std::time::Instant;

use mongreldb_core::EmbeddingProvider;
use serde::{Deserialize, Serialize};

use crate::protocol::{
    parse_control_span, reorder_cited_hits_for_presentation, EvidenceFormat, HitPackOrder,
    MemoryControlOp, ProtocolContext, ProtocolExecutor, ProtocolOutcome,
};
use crate::reranker::Reranker;
use crate::store::{ConflictKind, MindfallStore, MutationConflict};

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
    pub expand_graph_neighbors: bool,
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

    let turn_snap = store.begin_turn_snapshot();
    let snapshot_epoch = turn_snap.epoch();

    let parsed = match parse_control_span(&req.span_xml) {
        Ok(op) => op,
        Err(e) => {
            return err_response(
                req.request_id.clone(),
                "invalid",
                snapshot_epoch,
                start.elapsed().as_micros() as u64,
                embedder_model_id,
                e.to_string(),
            );
        }
    };
    let canonical = op_label(&parsed);

    // Non-mutating branch simulation for write/supersede/retire.
    if simulate_only {
        match &parsed {
            MemoryControlOp::Write(w) => {
                let target_repo = w
                    .repo
                    .as_deref()
                    .and_then(|r| r.parse::<i64>().ok())
                    .unwrap_or(repo_id);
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
                match store.detect_active_conflicts(
                    tenant_id,
                    target_repo,
                    &w.symbol,
                    &w.content,
                    None,
                ) {
                    Ok(c) => conflicts.extend(c),
                    Err(e) => {
                        return err_response(
                            req.request_id.clone(),
                            canonical,
                            snapshot_epoch,
                            start.elapsed().as_micros() as u64,
                            embedder_model_id,
                            e.to_string(),
                        );
                    }
                }
                let would_commit = conflicts.is_empty();
                return BatchReplayResponse {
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
                };
            }
            MemoryControlOp::Supersede(s) => {
                let target_rec = match store.get_memory(s.target_id) {
                    Ok(rec) => rec,
                    Err(e) => {
                        return err_response(
                            req.request_id.clone(),
                            canonical,
                            snapshot_epoch,
                            start.elapsed().as_micros() as u64,
                            embedder_model_id,
                            e.to_string(),
                        );
                    }
                };
                let base_sym = match s.symbol.clone() {
                    Some(sym) => sym,
                    None => target_rec
                        .as_ref()
                        .map(|r| r.symbol_path.clone())
                        .unwrap_or_default(),
                };
                let mut conflicts = Vec::new();
                let caller_trust = crate::store::MemoryTrustRing::AssistantDerived;
                if let Some(ref rec) = target_rec {
                    if rec.tenant_id == tenant_id
                        && rec.repo_id == repo_id
                        && rec.trust_ring > caller_trust
                    {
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
                    match store.detect_active_conflicts(
                        tenant_id,
                        repo_id,
                        &base_sym,
                        &s.content,
                        Some(s.target_id),
                    ) {
                        Ok(c) => conflicts = c,
                        Err(e) => {
                            return err_response(
                                req.request_id.clone(),
                                canonical,
                                snapshot_epoch,
                                start.elapsed().as_micros() as u64,
                                embedder_model_id,
                                e.to_string(),
                            );
                        }
                    }
                }
                let would_commit = conflicts.is_empty();
                return BatchReplayResponse {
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
                };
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
                    match store.get_memory(r.target_id) {
                        Ok(None) => conflicts.push(MutationConflict {
                            kind: ConflictKind::StaleBaseRevision,
                            existing_id: r.target_id,
                            symbol_path: String::new(),
                            detail: format!("target memory {} does not exist", r.target_id),
                        }),
                        Ok(Some(rec))
                            if rec.state != "active"
                                || rec.tenant_id != tenant_id
                                || rec.repo_id != repo_id =>
                        {
                            conflicts.push(MutationConflict {
                                kind: ConflictKind::StaleBaseRevision,
                                existing_id: r.target_id,
                                symbol_path: rec.symbol_path,
                                detail: format!(
                                    "target memory {} not active in scope (state='{}')",
                                    r.target_id, rec.state
                                ),
                            });
                        }
                        Ok(Some(rec))
                            if rec.trust_ring > crate::store::MemoryTrustRing::AssistantDerived =>
                        {
                            let caller_trust = crate::store::MemoryTrustRing::AssistantDerived;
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
                        Ok(Some(_)) => {}
                        Err(e) => {
                            return err_response(
                                req.request_id.clone(),
                                canonical,
                                snapshot_epoch,
                                start.elapsed().as_micros() as u64,
                                embedder_model_id,
                                e.to_string(),
                            );
                        }
                    }
                }
                let would_commit = conflicts.is_empty();
                return BatchReplayResponse {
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
                };
            }
            MemoryControlOp::Query(_)
            | MemoryControlOp::Load(_)
            | MemoryControlOp::Count(_)
            | MemoryControlOp::Noop => {}
        }
    }

    let ctx = ProtocolContext {
        tenant_id,
        default_repo_id: repo_id,
        now_ns,
        repo_map: store.repo_slug_map(tenant_id).unwrap_or_default(),
        expand_parent_window,
        expand_graph_neighbors: opts.expand_graph_neighbors,
        use_bm25: opts.use_bm25,
        evidence_format,
        allow_mutations: !simulate_only && allow_mutations,
        allow_retire: !simulate_only && allow_retire,
        read_snapshot: if pin_snapshot {
            Some(turn_snap.snapshot())
        } else {
            None
        },
        ..Default::default()
    };
    let query_text = match &parsed {
        MemoryControlOp::Query(q) => q.query.as_str(),
        _ => "",
    };
    let exec = ProtocolExecutor::new(store, embedder, ctx).with_reranker(reranker);
    match exec.execute_span(&req.span_xml) {
        Ok(outcome) => {
            let presentation = match &outcome {
                ProtocolOutcome::Query {
                    mode,
                    hits,
                    low_confidence,
                } if opts.pack_order != HitPackOrder::Forward && hits.len() > 1 => {
                    ProtocolOutcome::Query {
                        mode: *mode,
                        hits: reorder_cited_hits_for_presentation(
                            hits,
                            opts.pack_order,
                            query_text,
                        ),
                        low_confidence: *low_confidence,
                    }
                }
                _ => outcome.clone(),
            };
            let xml = presentation.to_xml();
            let evidence_chars = xml.len();
            let (cited_ids, candidate_scores) = match &outcome {
                ProtocolOutcome::Query { hits, .. } | ProtocolOutcome::Load { hits, .. } => {
                    let ids = hits.iter().map(|h| h.id).collect();
                    let scores = hits.iter().map(|h| (h.id, h.score)).collect();
                    (ids, scores)
                }
                _ => (Vec::new(), Vec::new()),
            };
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
            }
        }
        Err(e) => err_response(
            req.request_id.clone(),
            canonical,
            snapshot_epoch,
            start.elapsed().as_micros() as u64,
            embedder_model_id,
            e.to_string(),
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
) -> std::io::Result<usize> {
    let model_id = embedder
        .as_ref()
        .map(|e| e.model_id().to_string())
        .unwrap_or_else(|| "none".to_string());
    let mut processed = 0usize;
    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<BatchReplayRequest>(trimmed) {
            Ok(req) => execute_batch_replay_request_with_options(
                store,
                embedder.clone(),
                reranker.clone(),
                default_tenant,
                default_repo,
                default_now_ns,
                evidence_format,
                expand_parent_window,
                opts,
                &req,
            ),
            Err(e) => err_response(
                String::new(),
                "malformed_json",
                0,
                0,
                model_id.clone(),
                format!("invalid BatchReplayRequest JSON: {e}"),
            ),
        };
        let encoded = serde_json::to_string(&resp)
            .unwrap_or_else(|e| format!(r#"{{"ok":false,"error":"serialize error: {e}"}}"#));
        writeln!(writer, "{encoded}")?;
        writer.flush()?;
        processed += 1;
    }
    Ok(processed)
}
