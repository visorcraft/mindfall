use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::sync::Arc;

use mongreldb_core::query::{Condition, Query};
use mongreldb_core::{EmbeddingProvider, EmbeddingRequest, Snapshot, Value};
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::memory_page::sha256_bytes_hex;
use crate::protocol::sanitize_evidence_body;
use crate::schema::{edge_col, mem_col, MEMORIES_TABLE, MEMORY_EDGES_TABLE, VALID_OPEN_END};
use crate::store::{MemoryRecord, MindfallSearch, MindfallStore};
use crate::tokenizer::encode_query_sparse_terms;

const DEFAULT_EXPLORE_LIMIT: usize = 5;
const MAX_EXPLORE_LIMIT: usize = 20;
const MAX_DIRECT_REFS: usize = 8;
const MAX_CALL_PATHS: usize = 4;

fn is_caller_callee_kind(kind: &str) -> bool {
    matches!(
        kind,
        "calls" | "references" | "imports" | "scip_imports" | "implements" | "type_of"
    )
}

fn is_call_path_kind(kind: &str) -> bool {
    matches!(kind, "calls" | "implements" | "imports" | "scip_imports")
}

/// Request parameters for one-shot compound codebase exploration.
#[derive(Debug, Clone)]
pub struct ExploreRequest {
    pub query: String,
    pub symbols: Vec<String>,
    pub tenant_id: i64,
    pub allowed_repos: Option<HashSet<i64>>,
    pub repo_id: Option<i64>,
    pub prefix: Option<String>,
    pub as_of_ts: Option<i64>,
    pub now_ns: i64,
    pub limit: usize,
    pub max_call_depth: usize,
    pub max_blast_radius: usize,
    pub read_snapshot: Option<Snapshot>,
    /// Opt-in flag to include MongrelDB 0.71.0's in-engine BM25 retriever (`memories.bm25_text`)
    /// alongside dense + sparse. Defaults to `false` until calibrated.
    pub use_bm25: bool,
}

impl Default for ExploreRequest {
    fn default() -> Self {
        Self {
            query: String::new(),
            symbols: Vec::new(),
            tenant_id: 1,
            allowed_repos: None,
            repo_id: None,
            prefix: None,
            as_of_ts: None,
            now_ns: 1_000,
            limit: DEFAULT_EXPLORE_LIMIT,
            max_call_depth: 2,
            max_blast_radius: 12,
            read_snapshot: None,
            use_bm25: false,
        }
    }
}

/// Lightweight graph reference to an authorized memory node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExploreNodeRef {
    pub memory_id: i64,
    pub repo_id: i64,
    pub symbol_path: String,
    pub memory_kind: String,
    pub edge_kind: String,
    pub hops: usize,
}

/// Ordered shortest forward call path starting at an explored entry node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallPath {
    pub nodes: Vec<ExploreNodeRef>,
}

/// One explored source hit enriched with callers, callees, call paths, and blast radius.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExploreEntry {
    pub memory_id: i64,
    pub repo_id: i64,
    pub repo_slug: Option<String>,
    pub memory_kind: String,
    pub symbol_path: String,
    pub valid_from_ts: i64,
    pub score: f64,
    pub content: String,
    pub callers: Vec<ExploreNodeRef>,
    pub callees: Vec<ExploreNodeRef>,
    pub dependents: Vec<ExploreNodeRef>,
    pub call_paths: Vec<CallPath>,
}

/// Compound result bundle returned by `explore_codebase`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExploreBundle {
    pub query: String,
    pub entries: Vec<ExploreEntry>,
    pub total_blast_radius_nodes: usize,
}

impl ExploreBundle {
    /// Render the bundle as compact agent-friendly text with sanitized source bodies.
    pub fn to_compact_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "<mindfall_explore count=\"{}\" blast_radius_nodes=\"{}\">",
            self.entries.len(),
            self.total_blast_radius_nodes
        );
        for entry in &self.entries {
            let repo_label = entry
                .repo_slug
                .clone()
                .unwrap_or_else(|| entry.repo_id.to_string());
            let _ = writeln!(
                out,
                "[mem:{} kind=\"{}\" symbol=\"{}\" repo=\"{}\" valid_from=\"{}\" score=\"{:.4}\"]",
                entry.memory_id,
                entry.memory_kind,
                entry.symbol_path,
                repo_label,
                entry.valid_from_ts,
                entry.score
            );
            let info = HitGraphInfo {
                callers: entry.callers.clone(),
                callees: entry.callees.clone(),
                dependents: entry.dependents.clone(),
                call_paths: entry.call_paths.clone(),
            };
            if let Some(line) = info.to_compact_line() {
                let _ = writeln!(out, "graph: {}", sanitize_evidence_body(&line));
            }
            if !entry.call_paths.is_empty() {
                let paths_s: Vec<String> = entry
                    .call_paths
                    .iter()
                    .map(|p| {
                        p.nodes
                            .iter()
                            .map(|n| format!("id={}({})", n.memory_id, n.symbol_path))
                            .collect::<Vec<_>>()
                            .join(" -> ")
                    })
                    .collect();
                let _ = writeln!(
                    out,
                    "call_paths: {}",
                    sanitize_evidence_body(&paths_s.join(" ; "))
                );
            }
            let _ = writeln!(out, "{}", sanitize_evidence_body(&entry.content));
            let _ = writeln!(out, "[/mem:{}]", entry.memory_id);
        }
        out.push_str("</mindfall_explore>");
        out
    }
}

#[derive(Debug, Clone)]
struct NodeMeta {
    repo_id: i64,
    symbol_path: String,
    memory_kind: String,
}

#[derive(Debug, Clone)]
struct AdjEdge {
    peer_id: i64,
    edge_kind: String,
    weight: f64,
}

/// Pre-filtered, authorized, snapshot-pinned bidirectional typed adjacency graph.
pub struct AuthorizedTypedGraph {
    nodes: HashMap<i64, NodeMeta>,
    out_adj: HashMap<i64, Vec<AdjEdge>>,
    in_adj: HashMap<i64, Vec<AdjEdge>>,
}

impl AuthorizedTypedGraph {
    /// Load all authorized nodes and typed edges matching tenant, repo scope, temporal window, and snapshot.
    pub fn load(
        store: &MindfallStore,
        tenant_id: i64,
        repo_id: Option<i64>,
        allowed_repos: Option<&HashSet<i64>>,
        cutoff_ts: i64,
        as_of_ts: Option<i64>,
        snapshot: Option<Snapshot>,
    ) -> Result<Self> {
        let probe_ts = as_of_ts.unwrap_or(cutoff_ts);
        let mut node_conds = vec![
            Condition::BitmapEq {
                column_id: mem_col::TENANT_ID,
                value: tenant_id.to_be_bytes().to_vec(),
            },
            Condition::Range {
                column_id: mem_col::VALID_FROM_TS,
                lo: i64::MIN,
                hi: probe_ts,
            },
            Condition::Range {
                column_id: mem_col::VALID_TO_TS,
                lo: probe_ts,
                hi: i64::MAX,
            },
        ];
        if let Some(rid) = repo_id {
            node_conds.push(Condition::BitmapEq {
                column_id: mem_col::REPO_ID,
                value: rid.to_be_bytes().to_vec(),
            });
        }
        if as_of_ts.is_none() {
            node_conds.push(Condition::BitmapEq {
                column_id: mem_col::STATE,
                value: b"active".to_vec(),
            });
        }
        let node_rows = store.query_for_current_principal_at(
            MEMORIES_TABLE,
            &Query {
                conditions: node_conds,
                limit: None,
                offset: 0,
            },
            Some(&[
                mem_col::ID,
                mem_col::REPO_ID,
                mem_col::SYMBOL_PATH,
                mem_col::MEMORY_KIND,
            ]),
            snapshot,
        )?;
        let mut nodes: HashMap<i64, NodeMeta> = HashMap::with_capacity(node_rows.len());
        for row in node_rows {
            let Some(Value::Int64(id)) = row.columns.get(&mem_col::ID) else {
                continue;
            };
            let Some(Value::Int64(rid)) = row.columns.get(&mem_col::REPO_ID) else {
                continue;
            };
            if let Some(allowed) = allowed_repos {
                if !allowed.contains(rid) {
                    continue;
                }
            }
            let symbol_path = match row.columns.get(&mem_col::SYMBOL_PATH) {
                Some(Value::Bytes(b)) => String::from_utf8_lossy(b).into_owned(),
                _ => String::new(),
            };
            let memory_kind = match row.columns.get(&mem_col::MEMORY_KIND) {
                Some(Value::Bytes(b)) => String::from_utf8_lossy(b).into_owned(),
                _ => String::new(),
            };
            nodes.insert(
                *id,
                NodeMeta {
                    repo_id: *rid,
                    symbol_path,
                    memory_kind,
                },
            );
        }

        let mut out_adj: HashMap<i64, Vec<AdjEdge>> = HashMap::new();
        let mut in_adj: HashMap<i64, Vec<AdjEdge>> = HashMap::new();

        if store.has_edges_table() && !nodes.is_empty() {
            let mut edge_conds = vec![
                Condition::BitmapEq {
                    column_id: edge_col::TENANT_ID,
                    value: tenant_id.to_be_bytes().to_vec(),
                },
                Condition::Range {
                    column_id: edge_col::VALID_FROM_TS,
                    lo: i64::MIN,
                    hi: probe_ts,
                },
                Condition::Range {
                    column_id: edge_col::VALID_TO_TS,
                    lo: probe_ts,
                    hi: i64::MAX,
                },
            ];
            if let Some(rid) = repo_id {
                edge_conds.push(Condition::BitmapEq {
                    column_id: edge_col::REPO_ID,
                    value: rid.to_be_bytes().to_vec(),
                });
            }
            let edge_rows = store.query_for_current_principal_at(
                MEMORY_EDGES_TABLE,
                &Query {
                    conditions: edge_conds,
                    limit: None,
                    offset: 0,
                },
                None,
                snapshot,
            )?;
            for row in edge_rows {
                let Some(Value::Int64(edge_repo_id)) = row.columns.get(&edge_col::REPO_ID) else {
                    continue;
                };
                if let Some(allowed) = allowed_repos {
                    if !allowed.contains(edge_repo_id) {
                        continue;
                    }
                }
                let Some(Value::Int64(src)) = row.columns.get(&edge_col::SRC_MEMORY_ID) else {
                    continue;
                };
                let Some(Value::Int64(dst)) = row.columns.get(&edge_col::DST_MEMORY_ID) else {
                    continue;
                };
                let Some(Value::Bytes(kind_b)) = row.columns.get(&edge_col::EDGE_KIND) else {
                    continue;
                };
                let weight = match row.columns.get(&edge_col::WEIGHT) {
                    Some(Value::Float64(v)) if v.is_finite() && *v > 0.0 => *v,
                    _ => continue,
                };
                if !nodes.contains_key(src) || !nodes.contains_key(dst) {
                    continue;
                }
                let kind = String::from_utf8_lossy(kind_b).into_owned();
                out_adj.entry(*src).or_default().push(AdjEdge {
                    peer_id: *dst,
                    edge_kind: kind.clone(),
                    weight,
                });
                in_adj.entry(*dst).or_default().push(AdjEdge {
                    peer_id: *src,
                    edge_kind: kind,
                    weight,
                });
            }
            let sort_edges = |edges: &mut Vec<AdjEdge>| {
                edges.sort_by(|a, b| {
                    b.weight
                        .total_cmp(&a.weight)
                        .then_with(|| a.peer_id.cmp(&b.peer_id))
                        .then_with(|| a.edge_kind.cmp(&b.edge_kind))
                });
            };
            for list in out_adj.values_mut() {
                sort_edges(list);
            }
            for list in in_adj.values_mut() {
                sort_edges(list);
            }
        }

        Ok(Self {
            nodes,
            out_adj,
            in_adj,
        })
    }

    fn make_ref(&self, id: i64, edge_kind: &str, hops: usize) -> Option<ExploreNodeRef> {
        let meta = self.nodes.get(&id)?;
        Some(ExploreNodeRef {
            memory_id: id,
            repo_id: meta.repo_id,
            symbol_path: meta.symbol_path.clone(),
            memory_kind: meta.memory_kind.clone(),
            edge_kind: edge_kind.to_string(),
            hops,
        })
    }
}

/// Compact graph summary computed for a single retrieved memory hit.
#[derive(Debug, Clone, Default)]
pub struct HitGraphInfo {
    pub callers: Vec<ExploreNodeRef>,
    pub callees: Vec<ExploreNodeRef>,
    pub dependents: Vec<ExploreNodeRef>,
    pub call_paths: Vec<CallPath>,
}

impl HitGraphInfo {
    /// Format a compact single-line summary using `id=<N>(<kind>:<symbol>)` notation
    /// (never `[mem:<N>]`, so citation verifiers never confuse graph refs with evidence spans).
    pub fn to_compact_line(&self) -> Option<String> {
        if self.callers.is_empty() && self.callees.is_empty() && self.dependents.is_empty() {
            return None;
        }
        let mut parts: Vec<String> = Vec::new();
        if !self.callers.is_empty() {
            let items: Vec<String> = self
                .callers
                .iter()
                .map(|r| format!("id={}({}:{})", r.memory_id, r.edge_kind, r.symbol_path))
                .collect();
            parts.push(format!("callers={}", items.join(",")));
        }
        if !self.callees.is_empty() {
            let items: Vec<String> = self
                .callees
                .iter()
                .map(|r| format!("id={}({}:{})", r.memory_id, r.edge_kind, r.symbol_path))
                .collect();
            parts.push(format!("callees={}", items.join(",")));
        }
        if !self.dependents.is_empty() {
            let items: Vec<String> = self
                .dependents
                .iter()
                .map(|r| format!("id={}", r.memory_id))
                .collect();
            parts.push(format!(
                "blast_radius={}({})",
                self.dependents.len(),
                items.join(",")
            ));
        }
        Some(parts.join(" | "))
    }
}

/// Compute callers, callees, shortest forward call paths, and bounded reverse blast radius for `seed_id`.
pub fn summarize_hit_graph(
    graph: &AuthorizedTypedGraph,
    seed_id: i64,
    max_depth: usize,
    max_blast_radius: usize,
) -> HitGraphInfo {
    if !graph.nodes.contains_key(&seed_id) {
        return HitGraphInfo::default();
    }

    let mut callers = Vec::new();
    let mut seen_callers = HashSet::new();
    if let Some(edges) = graph.in_adj.get(&seed_id) {
        for e in edges {
            if callers.len() >= MAX_DIRECT_REFS {
                break;
            }
            if is_caller_callee_kind(&e.edge_kind)
                && e.peer_id != seed_id
                && seen_callers.insert(e.peer_id)
            {
                if let Some(r) = graph.make_ref(e.peer_id, &e.edge_kind, 1) {
                    callers.push(r);
                }
            }
        }
    }

    let mut callees = Vec::new();
    let mut seen_callees = HashSet::new();
    if let Some(edges) = graph.out_adj.get(&seed_id) {
        for e in edges {
            if callees.len() >= MAX_DIRECT_REFS {
                break;
            }
            if (is_caller_callee_kind(&e.edge_kind) || e.edge_kind == "defines")
                && e.peer_id != seed_id
                && seen_callees.insert(e.peer_id)
            {
                if let Some(r) = graph.make_ref(e.peer_id, &e.edge_kind, 1) {
                    callees.push(r);
                }
            }
        }
    }

    // Reverse BFS for bounded transitive blast radius (upstream dependents).
    let mut dependents = Vec::new();
    if max_depth > 0 && max_blast_radius > 0 {
        let mut visited: HashSet<i64> = HashSet::new();
        visited.insert(seed_id);
        let mut queue: VecDeque<(i64, usize)> = VecDeque::new();
        queue.push_back((seed_id, 0));
        while let Some((node, depth)) = queue.pop_front() {
            if depth >= max_depth || dependents.len() >= max_blast_radius {
                continue;
            }
            let Some(edges) = graph.in_adj.get(&node) else {
                continue;
            };
            for e in edges {
                if dependents.len() >= max_blast_radius {
                    break;
                }
                if !is_caller_callee_kind(&e.edge_kind) {
                    continue;
                }
                if visited.insert(e.peer_id) {
                    let next_depth = depth + 1;
                    if let Some(r) = graph.make_ref(e.peer_id, &e.edge_kind, next_depth) {
                        dependents.push(r);
                        if next_depth < max_depth {
                            queue.push_back((e.peer_id, next_depth));
                        }
                    }
                }
            }
        }
    }

    // Forward BFS for shortest call paths starting at `seed_id`.
    let mut call_paths = Vec::new();
    if max_depth > 0 {
        let mut visited: HashSet<i64> = HashSet::new();
        visited.insert(seed_id);
        let Some(seed_ref) = graph.make_ref(seed_id, "root", 0) else {
            return HitGraphInfo {
                callers,
                callees,
                dependents,
                call_paths,
            };
        };
        let mut queue: VecDeque<(i64, Vec<ExploreNodeRef>)> = VecDeque::new();
        queue.push_back((seed_id, vec![seed_ref]));
        while let Some((node, path)) = queue.pop_front() {
            let depth = path.len() - 1;
            if depth >= max_depth || call_paths.len() >= MAX_CALL_PATHS {
                continue;
            }
            let Some(edges) = graph.out_adj.get(&node) else {
                continue;
            };
            for e in edges {
                if call_paths.len() >= MAX_CALL_PATHS {
                    break;
                }
                if !is_call_path_kind(&e.edge_kind) {
                    continue;
                }
                if visited.insert(e.peer_id) {
                    if let Some(r) = graph.make_ref(e.peer_id, &e.edge_kind, depth + 1) {
                        let mut next_path = path.clone();
                        next_path.push(r);
                        call_paths.push(CallPath {
                            nodes: next_path.clone(),
                        });
                        if depth + 1 < max_depth {
                            queue.push_back((e.peer_id, next_path));
                        }
                    }
                }
            }
        }
    }

    HitGraphInfo {
        callers,
        callees,
        dependents,
        call_paths,
    }
}

/// Execute one-shot compound codebase exploration (retrieval + callers/callees/call paths/blast radius).
pub fn explore_codebase(
    store: &MindfallStore,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
    req: &ExploreRequest,
) -> Result<ExploreBundle> {
    let limit = req.limit.clamp(1, MAX_EXPLORE_LIMIT);
    let max_depth = req.max_call_depth.min(6);
    let max_blast = req.max_blast_radius.min(64);

    let owned_snap = if req.read_snapshot.is_none() {
        Some(store.begin_turn_snapshot())
    } else {
        None
    };
    let snap = req
        .read_snapshot
        .or_else(|| owned_snap.as_ref().map(|s| s.snapshot()));

    // Enforce fail-closed repo authorization.
    if let (Some(rid), Some(allowed)) = (req.repo_id, req.allowed_repos.as_ref()) {
        if !allowed.contains(&rid) {
            return Ok(ExploreBundle {
                query: req.query.clone(),
                entries: Vec::new(),
                total_blast_radius_nodes: 0,
            });
        }
    }

    let slug_by_repo: HashMap<i64, String> = store
        .list_repos(req.tenant_id)
        .unwrap_or_default()
        .into_iter()
        .map(|r| (r.repo_id, r.slug))
        .collect();

    let combined_text = if req.symbols.is_empty() {
        req.query.clone()
    } else {
        format!("{} {}", req.query, req.symbols.join(" "))
    };
    let sparse_terms = encode_query_sparse_terms(&combined_text, 2.5);
    let sparse_query = if sparse_terms.is_empty() {
        None
    } else {
        Some(sparse_terms)
    };
    let dense_query = if let Some(ref emb) = embedder {
        let control = mongreldb_core::ExecutionControl::new(None);
        let resp = emb.embed(EmbeddingRequest {
            texts: &[combined_text.as_str()],
            control: &control,
            trace_id: "mindfall-explore",
        })?;
        resp.vectors.into_iter().next()
    } else {
        None
    };

    let candidate_limit = limit.saturating_mul(4).max(16);
    let search_req = MindfallSearch {
        tenant_id: req.tenant_id,
        repo_id: req.repo_id,
        as_of_ts: req.as_of_ts,
        symbol_prefix: req.prefix.clone(),
        use_fm_for_symbol_prefix: true,
        content_contains: None,
        dense_query,
        sparse_query,
        bm25_query: (req.use_bm25 && !combined_text.trim().is_empty())
            .then(|| combined_text.clone()),
        minhash_members: None,
        rerank_exact_vector: false,
        rerank_metric: mongreldb_core::query::VectorMetric::Cosine,
        rerank_weight: 0.0,
        fusion_constant: 60,
        limit: candidate_limit,
        candidate_k: candidate_limit.max(64),
    };

    let hits_with_recs = store.search_with_records_at(&search_req, snap)?;
    let mut ranked: Vec<(MemoryRecord, f64)> = Vec::new();
    let mut seen_ids = HashSet::new();
    for (rec, _row_id, score) in hits_with_recs {
        if rec.tenant_id != req.tenant_id {
            continue;
        }
        if let Some(rid) = req.repo_id {
            if rec.repo_id != rid {
                continue;
            }
        } else if let Some(ref allowed) = req.allowed_repos {
            if !allowed.contains(&rec.repo_id) {
                continue;
            }
        }
        if let Some(ts) = req.as_of_ts {
            if rec.valid_from_ts > ts || rec.valid_to_ts < ts {
                continue;
            }
        } else if rec.state != "active"
            || rec.valid_from_ts > req.now_ns
            || rec.valid_to_ts != VALID_OPEN_END
        {
            continue;
        }
        if let Some(ref pfx) = req.prefix {
            if !rec.symbol_path.starts_with(pfx.as_str()) {
                continue;
            }
        }
        if seen_ids.insert(rec.id) {
            ranked.push((rec, score));
        }
        if ranked.len() >= limit {
            break;
        }
    }

    let graph = AuthorizedTypedGraph::load(
        store,
        req.tenant_id,
        req.repo_id,
        req.allowed_repos.as_ref(),
        req.now_ns,
        req.as_of_ts,
        snap,
    )?;

    let mut blast_union: HashSet<i64> = HashSet::new();
    let mut entries = Vec::with_capacity(ranked.len());
    for (rec, score) in ranked {
        let info = summarize_hit_graph(&graph, rec.id, max_depth, max_blast);
        for d in &info.dependents {
            blast_union.insert(d.memory_id);
        }
        entries.push(ExploreEntry {
            memory_id: rec.id,
            repo_id: rec.repo_id,
            repo_slug: slug_by_repo.get(&rec.repo_id).cloned(),
            memory_kind: rec.memory_kind,
            symbol_path: rec.symbol_path,
            valid_from_ts: rec.valid_from_ts,
            score,
            content: rec.content,
            callers: info.callers,
            callees: info.callees,
            dependents: info.dependents,
            call_paths: info.call_paths,
        });
    }

    Ok(ExploreBundle {
        query: req.query.clone(),
        entries,
        total_blast_radius_nodes: blast_union.len(),
    })
}

/// Default token budget for SCIP-guided compact evidence compilation.
pub const DEFAULT_EVIDENCE_TOKEN_BUDGET: usize = 512;
const CHARS_PER_TOKEN_ESTIMATE: usize = 4;

fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        0
    } else {
        text.len().div_ceil(CHARS_PER_TOKEN_ESTIMATE)
    }
}

fn floor_utf8_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut i = max_bytes;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Extract a compact declaration header from a chunk body (UTF-8 safe).
fn extract_declaration(content: &str, max_chars: usize) -> (String, bool) {
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return (String::new(), false);
    }
    // Prefer the first non-comment, non-blank line; fall back to the first non-blank line.
    let mut chosen: Option<&str> = None;
    let mut first_non_empty: Option<&str> = None;
    for line in trimmed.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if first_non_empty.is_none() {
            first_non_empty = Some(l);
        }
        if !l.starts_with("//")
            && !l.starts_with('#')
            && !l.starts_with("/*")
            && !l.starts_with('*')
        {
            chosen = Some(l);
            break;
        }
    }
    let line = chosen.or(first_non_empty).unwrap_or("");
    let cap = max_chars.max(16);
    if line.len() <= cap {
        let truncated = line.len() < trimmed.len();
        (line.to_string(), truncated)
    } else {
        let end = floor_utf8_boundary(line, cap);
        (line[..end].to_string(), true)
    }
}

fn sort_node_refs_deterministic(refs: &mut [ExploreNodeRef]) {
    refs.sort_by(|a, b| {
        a.repo_id
            .cmp(&b.repo_id)
            .then_with(|| a.symbol_path.cmp(&b.symbol_path))
            .then_with(|| a.edge_kind.cmp(&b.edge_kind))
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });
}

fn format_edge_refs(label: &str, refs: &[ExploreNodeRef]) -> String {
    let items: Vec<String> = refs
        .iter()
        .map(|r| format!("id={}({}:{})", r.memory_id, r.edge_kind, r.symbol_path))
        .collect();
    format!("{label}={}", items.join(","))
}

/// Request parameters for SCIP-guided compact evidence compilation.
#[derive(Debug, Clone)]
pub struct EvidenceCompileRequest {
    pub query: String,
    pub symbols: Vec<String>,
    pub tenant_id: i64,
    pub allowed_repos: Option<HashSet<i64>>,
    pub repo_id: Option<i64>,
    pub prefix: Option<String>,
    pub as_of_ts: Option<i64>,
    pub now_ns: i64,
    pub max_entries: usize,
    pub max_call_depth: usize,
    pub max_blast_radius: usize,
    pub token_budget: usize,
    pub read_snapshot: Option<Snapshot>,
    /// Optional allowlist of candidate `memory_id`s; when `Some`, compiled blocks,
    /// `original_tokens`, `retained_ids`, and `prefix_fingerprint` are restricted
    /// strictly to these IDs.
    pub candidate_ids: Option<Vec<i64>>,
    /// Opt-in flag forwarded to `ExploreRequest::use_bm25` (defaults to `false`).
    pub use_bm25: bool,
}

impl Default for EvidenceCompileRequest {
    fn default() -> Self {
        Self {
            query: String::new(),
            symbols: Vec::new(),
            tenant_id: 1,
            allowed_repos: None,
            repo_id: None,
            prefix: None,
            as_of_ts: None,
            now_ns: 1_000,
            max_entries: 8,
            max_call_depth: 2,
            max_blast_radius: 12,
            token_budget: DEFAULT_EVIDENCE_TOKEN_BUDGET,
            read_snapshot: None,
            candidate_ids: None,
            use_bm25: false,
        }
    }
}

/// One deterministically ordered, budget-bounded compiled evidence block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledEvidenceBlock {
    pub memory_id: i64,
    pub repo_id: i64,
    pub repo_slug: Option<String>,
    pub memory_kind: String,
    pub symbol_path: String,
    pub governing_revision_ts: i64,
    pub content_sha256: String,
    pub declaration: String,
    pub callers: Vec<ExploreNodeRef>,
    pub callees: Vec<ExploreNodeRef>,
    pub provenance: String,
    pub estimated_tokens: usize,
    pub truncated: bool,
}

/// Compact, prefix-reusable evidence bundle produced by `compile_evidence_bundle`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledEvidenceBundle {
    pub query: String,
    pub token_budget: usize,
    pub original_tokens: usize,
    pub compiled_tokens: usize,
    pub compression_ratio: f64,
    pub retained_ids: Vec<i64>,
    pub blocks: Vec<CompiledEvidenceBlock>,
    pub prefix_fingerprint: String,
    pub rendered: String,
}

fn render_compiled_block(block: &CompiledEvidenceBlock) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "[ev:{} kind=\"{}\" symbol=\"{}\" prov=\"{}\"]",
        block.memory_id,
        sanitize_evidence_body(&block.memory_kind),
        sanitize_evidence_body(&block.symbol_path),
        sanitize_evidence_body(&block.provenance)
    );
    if !block.declaration.is_empty() {
        let _ = writeln!(out, "decl: {}", sanitize_evidence_body(&block.declaration));
    }
    let mut rels = Vec::new();
    if !block.callers.is_empty() {
        rels.push(format_edge_refs("callers", &block.callers));
    }
    if !block.callees.is_empty() {
        rels.push(format_edge_refs("callees", &block.callees));
    }
    if !rels.is_empty() {
        let _ = writeln!(out, "graph: {}", sanitize_evidence_body(&rels.join(" | ")));
    }
    out.push_str(&format!("[/ev:{}]\n", block.memory_id));
    out
}

fn render_compiled_envelope(blocks: &[CompiledEvidenceBlock], prefix_fp: &str) -> String {
    let mut out = String::new();
    let fp_short = &prefix_fp[..prefix_fp.len().min(16)];
    let _ = writeln!(
        out,
        "<mindfall_compiled_evidence count=\"{}\" prefix=\"{fp_short}\">",
        blocks.len()
    );
    for b in blocks {
        out.push_str(&render_compiled_block(b));
    }
    out.push_str("</mindfall_compiled_evidence>");
    out
}

fn compute_prefix_fingerprint(blocks: &[CompiledEvidenceBlock]) -> String {
    let mut canonical = String::new();
    for b in blocks {
        let _ = writeln!(
            canonical,
            "{}:{}:{}:{}",
            b.repo_id, b.memory_id, b.governing_revision_ts, b.content_sha256
        );
    }
    sha256_bytes_hex(canonical.as_bytes())
}

/// Compile a snapshot-pinned, authorized, SCIP-guided compact evidence bundle
/// in deterministic stable order for exact-prefix KV reuse.
///
/// Each retained block contains the symbol's declaration, sorted callers/callees
/// (rendered as `id=<N>(<edge>:<symbol>)`, never `[mem:<N>]`), governing revision
/// timestamp, and content-hash provenance, bounded to `req.token_budget`.
pub fn compile_evidence_bundle(
    store: &MindfallStore,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
    req: &EvidenceCompileRequest,
) -> Result<CompiledEvidenceBundle> {
    let owned_snap = if req.read_snapshot.is_none() {
        Some(store.begin_turn_snapshot())
    } else {
        None
    };
    let snap = req
        .read_snapshot
        .or_else(|| owned_snap.as_ref().map(|s| s.snapshot()));

    let explore_req = ExploreRequest {
        query: req.query.clone(),
        symbols: req.symbols.clone(),
        tenant_id: req.tenant_id,
        allowed_repos: req.allowed_repos.clone(),
        repo_id: req.repo_id,
        prefix: req.prefix.clone(),
        as_of_ts: req.as_of_ts,
        now_ns: req.now_ns,
        limit: req.max_entries.clamp(1, MAX_EXPLORE_LIMIT),
        max_call_depth: req.max_call_depth,
        max_blast_radius: req.max_blast_radius,
        read_snapshot: snap,
        use_bm25: req.use_bm25,
    };
    let mut bundle = explore_codebase(store, embedder, &explore_req)?;
    if let Some(ref allowed) = req.candidate_ids {
        let allowed_set: HashSet<i64> = allowed.iter().copied().collect();
        bundle
            .entries
            .retain(|e| allowed_set.contains(&e.memory_id));
    }

    let original_tokens: usize = bundle
        .entries
        .iter()
        .map(|e| estimate_tokens(&e.content))
        .sum();

    // Canonical deterministic order for stable prefix caching across repeated queries.
    bundle.entries.sort_by(|a, b| {
        a.repo_id
            .cmp(&b.repo_id)
            .then_with(|| a.symbol_path.cmp(&b.symbol_path))
            .then_with(|| a.valid_from_ts.cmp(&b.valid_from_ts))
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });

    let budget_bytes = req.token_budget.saturating_mul(CHARS_PER_TOKEN_ESTIMATE);
    let envelope_overhead = "<mindfall_compiled_evidence count=\"999\" prefix=\"0000000000000000\">\n</mindfall_compiled_evidence>".len();
    let mut used_bytes = envelope_overhead;
    let mut blocks: Vec<CompiledEvidenceBlock> = Vec::new();
    let mut retained_ids: Vec<i64> = Vec::new();

    for entry in bundle.entries {
        if used_bytes >= budget_bytes {
            break;
        }
        let mut callers = entry.callers;
        let mut callees = entry.callees;
        sort_node_refs_deterministic(&mut callers);
        sort_node_refs_deterministic(&mut callees);
        callers.truncate(4);
        callees.truncate(4);

        let content_sha256 = sha256_bytes_hex(entry.content.as_bytes());
        let repo_label = entry
            .repo_slug
            .clone()
            .unwrap_or_else(|| entry.repo_id.to_string());
        let provenance = format!(
            "repo={repo_label} mem={} rev={} sha256={}",
            entry.memory_id,
            entry.valid_from_ts,
            &content_sha256[..12]
        );
        let (mut declaration, mut truncated) = extract_declaration(&entry.content, 180);

        let mut candidate = CompiledEvidenceBlock {
            memory_id: entry.memory_id,
            repo_id: entry.repo_id,
            repo_slug: entry.repo_slug,
            memory_kind: entry.memory_kind,
            symbol_path: entry.symbol_path,
            governing_revision_ts: entry.valid_from_ts,
            content_sha256,
            declaration: declaration.clone(),
            callers,
            callees,
            provenance,
            estimated_tokens: 0,
            truncated,
        };
        let mut rendered_block = render_compiled_block(&candidate);

        // Shrink declaration or edge lists cleanly if needed to stay within budget.
        if used_bytes + rendered_block.len() > budget_bytes {
            let remaining = budget_bytes.saturating_sub(used_bytes);
            if remaining < 64 {
                break;
            }
            candidate.callers.truncate(2);
            candidate.callees.truncate(2);
            rendered_block = render_compiled_block(&candidate);
        }
        if used_bytes + rendered_block.len() > budget_bytes {
            let overshoot = (used_bytes + rendered_block.len()) - budget_bytes;
            if declaration.len() > overshoot + 16 {
                let target_len = declaration.len() - overshoot;
                let end = floor_utf8_boundary(&declaration, target_len);
                declaration.truncate(end);
                truncated = true;
                candidate.declaration = declaration;
                candidate.truncated = truncated;
                rendered_block = render_compiled_block(&candidate);
            } else {
                candidate.callers.clear();
                candidate.callees.clear();
                rendered_block = render_compiled_block(&candidate);
                if used_bytes + rendered_block.len() > budget_bytes {
                    let overshoot2 = (used_bytes + rendered_block.len()) - budget_bytes;
                    if candidate.declaration.len() > overshoot2 + 16 {
                        let target_len = candidate.declaration.len() - overshoot2;
                        let end = floor_utf8_boundary(&candidate.declaration, target_len);
                        candidate.declaration.truncate(end);
                        candidate.truncated = true;
                        rendered_block = render_compiled_block(&candidate);
                    } else {
                        break;
                    }
                }
            }
        }

        if used_bytes + rendered_block.len() > budget_bytes {
            break;
        }
        candidate.estimated_tokens = estimate_tokens(&rendered_block);
        used_bytes += rendered_block.len();
        retained_ids.push(candidate.memory_id);
        blocks.push(candidate);
    }

    let prefix_fingerprint = compute_prefix_fingerprint(&blocks);
    let rendered = render_compiled_envelope(&blocks, &prefix_fingerprint);
    let compiled_tokens = estimate_tokens(&rendered);
    let compression_ratio = if compiled_tokens > 0 && original_tokens > 0 {
        original_tokens as f64 / compiled_tokens as f64
    } else {
        1.0
    };

    Ok(CompiledEvidenceBundle {
        query: req.query.clone(),
        token_budget: req.token_budget,
        original_tokens,
        compiled_tokens,
        compression_ratio,
        retained_ids,
        blocks,
        prefix_fingerprint,
        rendered,
    })
}
