use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mongreldb_core::query::{Condition, Query, VectorMetric};
use mongreldb_core::{Row, Value};

use crate::error::{MindfallError, Result};
use crate::schema::{edge_col, mem_col, MEMORIES_TABLE, MEMORY_EDGES_TABLE, VALID_OPEN_END};
use crate::store::MindfallStore;

// ============================================================================
// (a) Authorized `memory_edges` table + 1-hop & bounded PPR traversal
// ============================================================================

/// Input payload for inserting a directed edge into `memory_edges`.
#[derive(Debug, Clone)]
pub struct EdgeInput {
    pub edge_id: i64,
    pub tenant_id: i64,
    pub repo_id: i64,
    pub src_memory_id: i64,
    pub dst_memory_id: i64,
    pub edge_kind: String,
    pub weight: f64,
    pub valid_from_ts: i64,
    pub valid_to_ts: i64,
    pub ingested_at: i64,
}

/// Materialized directed edge row read from `memory_edges`.
#[derive(Debug, Clone)]
pub struct EdgeRecord {
    pub edge_id: i64,
    pub tenant_id: i64,
    pub repo_id: i64,
    pub src_memory_id: i64,
    pub dst_memory_id: i64,
    pub edge_kind: String,
    pub weight: f64,
    pub valid_from_ts: i64,
    pub valid_to_ts: i64,
}

impl EdgeRecord {
    fn from_row(row: &Row) -> Option<Self> {
        let edge_id = match row.columns.get(&edge_col::EDGE_ID)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let tenant_id = match row.columns.get(&edge_col::TENANT_ID)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let repo_id = match row.columns.get(&edge_col::REPO_ID)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let src_memory_id = match row.columns.get(&edge_col::SRC_MEMORY_ID)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let dst_memory_id = match row.columns.get(&edge_col::DST_MEMORY_ID)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let edge_kind = match row.columns.get(&edge_col::EDGE_KIND) {
            Some(Value::Bytes(b)) => String::from_utf8_lossy(b).into_owned(),
            _ => String::new(),
        };
        let weight = match row.columns.get(&edge_col::WEIGHT) {
            Some(Value::Float64(v)) if v.is_finite() && *v > 0.0 => *v,
            _ => return None,
        };
        let valid_from_ts = match row.columns.get(&edge_col::VALID_FROM_TS) {
            Some(Value::Int64(v)) => *v,
            _ => 0,
        };
        let valid_to_ts = match row.columns.get(&edge_col::VALID_TO_TS) {
            Some(Value::Int64(v)) => *v,
            _ => VALID_OPEN_END,
        };
        Some(Self {
            edge_id,
            tenant_id,
            repo_id,
            src_memory_id,
            dst_memory_id,
            edge_kind,
            weight,
            valid_from_ts,
            valid_to_ts,
        })
    }

    /// Strict fail-closed decoder used when temporal eligibility is checked on the
    /// returned row (unmasked path): NEVER defaults missing or masked `weight`,
    /// `edge_kind`, `valid_from_ts`, or `valid_to_ts`.
    pub(crate) fn from_row_strict(row: &Row) -> Option<Self> {
        let edge_id = match row.columns.get(&edge_col::EDGE_ID)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let tenant_id = match row.columns.get(&edge_col::TENANT_ID)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let repo_id = match row.columns.get(&edge_col::REPO_ID)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let src_memory_id = match row.columns.get(&edge_col::SRC_MEMORY_ID)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let dst_memory_id = match row.columns.get(&edge_col::DST_MEMORY_ID)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let edge_kind = match row.columns.get(&edge_col::EDGE_KIND)? {
            Value::Bytes(b) => String::from_utf8_lossy(b).into_owned(),
            _ => return None,
        };
        let weight = match row.columns.get(&edge_col::WEIGHT)? {
            Value::Float64(v) if v.is_finite() && *v > 0.0 => *v,
            _ => return None,
        };
        let valid_from_ts = match row.columns.get(&edge_col::VALID_FROM_TS)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let valid_to_ts = match row.columns.get(&edge_col::VALID_TO_TS)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        Some(Self {
            edge_id,
            tenant_id,
            repo_id,
            src_memory_id,
            dst_memory_id,
            edge_kind,
            weight,
            valid_from_ts,
            valid_to_ts,
        })
    }

    /// Strict decoder for rows whose temporal range was already enforced inside MongrelDB
    /// pre-masking (active-principal path). Never defaults masked `weight` or `edge_kind`,
    /// while preserving rows whose `valid_from_ts`/`valid_to_ts` were masked to `Null`
    /// *after* passing the DB temporal predicate.
    pub(crate) fn from_row_db_temporal_filtered(row: &Row) -> Option<Self> {
        let edge_id = match row.columns.get(&edge_col::EDGE_ID)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let tenant_id = match row.columns.get(&edge_col::TENANT_ID)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let repo_id = match row.columns.get(&edge_col::REPO_ID)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let src_memory_id = match row.columns.get(&edge_col::SRC_MEMORY_ID)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let dst_memory_id = match row.columns.get(&edge_col::DST_MEMORY_ID)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let edge_kind = match row.columns.get(&edge_col::EDGE_KIND)? {
            Value::Bytes(b) => String::from_utf8_lossy(b).into_owned(),
            _ => return None,
        };
        let weight = match row.columns.get(&edge_col::WEIGHT)? {
            Value::Float64(v) if v.is_finite() && *v > 0.0 => *v,
            _ => return None,
        };
        let valid_from_ts = match row.columns.get(&edge_col::VALID_FROM_TS) {
            Some(Value::Int64(v)) => *v,
            _ => 0,
        };
        let valid_to_ts = match row.columns.get(&edge_col::VALID_TO_TS) {
            Some(Value::Int64(v)) => *v,
            _ => VALID_OPEN_END,
        };
        Some(Self {
            edge_id,
            tenant_id,
            repo_id,
            src_memory_id,
            dst_memory_id,
            edge_kind,
            weight,
            valid_from_ts,
            valid_to_ts,
        })
    }
}

/// Insert a single edge into `memory_edges` (enabling the table if needed).
pub fn insert_edge(store: &MindfallStore, edge: &EdgeInput) -> Result<()> {
    insert_edge_batch(store, std::slice::from_ref(edge))
}

/// Insert a batch of edges into `memory_edges` atomically.
pub fn insert_edge_batch(store: &MindfallStore, edges: &[EdgeInput]) -> Result<()> {
    if edges.is_empty() {
        return Ok(());
    }
    store.enable_edges_table()?;
    let mut txn = store.db().begin();
    for e in edges {
        if !e.weight.is_finite() || e.weight <= 0.0 {
            return Err(MindfallError::Validation(format!(
                "edge {} weight must be finite and > 0 (got {})",
                e.edge_id, e.weight
            )));
        }
        let cells = vec![
            (edge_col::EDGE_ID, Value::Int64(e.edge_id)),
            (edge_col::TENANT_ID, Value::Int64(e.tenant_id)),
            (edge_col::REPO_ID, Value::Int64(e.repo_id)),
            (edge_col::SRC_MEMORY_ID, Value::Int64(e.src_memory_id)),
            (edge_col::DST_MEMORY_ID, Value::Int64(e.dst_memory_id)),
            (
                edge_col::EDGE_KIND,
                Value::Bytes(e.edge_kind.as_bytes().to_vec()),
            ),
            (edge_col::WEIGHT, Value::Float64(e.weight)),
            (edge_col::VALID_FROM_TS, Value::Int64(e.valid_from_ts)),
            (edge_col::VALID_TO_TS, Value::Int64(e.valid_to_ts)),
            (edge_col::INGESTED_AT, Value::Int64(e.ingested_at)),
        ];
        txn.put(MEMORY_EDGES_TABLE, cells)?;
    }
    txn.commit()?;
    Ok(())
}

/// Pre-traversal authorization & temporal validity filter for graph expansion.
#[derive(Debug, Clone)]
pub struct GraphAuthFilter {
    pub tenant_id: i64,
    pub repo_id: Option<i64>,
    /// When `Some(ts)`, both edges and destination memories must satisfy
    /// `valid_from_ts <= ts && valid_to_ts >= ts`.
    /// When `None`, destination memories must have `state == "active"` and
    /// both edges and memories must be valid at `cutoff_ts`.
    pub as_of_ts: Option<i64>,
    /// Chronological cutoff timestamp (blocks future edges and future nodes).
    pub cutoff_ts: i64,
    /// Optional whitelist of edge kinds to traverse.
    pub allowed_kinds: Option<Vec<String>>,
    /// Optional MVCC snapshot pinning both node and edge scans to one view (P1.2/P2.2).
    pub read_snapshot: Option<mongreldb_core::Snapshot>,
}

impl GraphAuthFilter {
    pub fn new(
        tenant_id: i64,
        repo_id: Option<i64>,
        cutoff_ts: i64,
        as_of_ts: Option<i64>,
    ) -> Self {
        Self {
            tenant_id,
            repo_id,
            as_of_ts,
            cutoff_ts,
            allowed_kinds: None,
            read_snapshot: None,
        }
    }

    pub fn with_read_snapshot(mut self, snapshot: Option<mongreldb_core::Snapshot>) -> Self {
        self.read_snapshot = snapshot;
        self
    }
}

/// Parameters for bounded Personalized PageRank (PPR) traversal.
#[derive(Debug, Clone)]
pub struct PprParams {
    /// Teleport / restart probability in `(0, 1)`.
    pub alpha: f64,
    /// Maximum power iterations.
    pub max_iterations: usize,
    /// Maximum hop distance from the seed set.
    pub max_hops: usize,
    /// Hard upper bound on expanded nodes to keep latency bounded.
    pub max_nodes: usize,
    /// Minimum probability mass to retain in the frontier.
    pub min_mass: f64,
    /// Maximum number of hits returned.
    pub limit: usize,
    /// Whether to include seed nodes in the returned list.
    pub include_seeds: bool,
}

impl Default for PprParams {
    fn default() -> Self {
        Self {
            alpha: 0.15,
            max_iterations: 15,
            max_hops: 2,
            max_nodes: 256,
            min_mass: 1e-4,
            limit: 20,
            include_seeds: false,
        }
    }
}

/// Ranked neighbor produced by authorized graph expansion.
#[derive(Debug, Clone, PartialEq)]
pub struct GraphHit {
    pub memory_id: i64,
    pub score: f64,
    pub min_hops: usize,
}

/// Load the set of memory IDs authorized and temporally eligible for the
/// current database principal *before* any graph traversal takes place.
fn load_authorized_node_set(
    store: &MindfallStore,
    filter: &GraphAuthFilter,
) -> Result<HashSet<i64>> {
    let probe_ts = filter.as_of_ts.unwrap_or(filter.cutoff_ts);
    let mut conditions = vec![
        Condition::BitmapEq {
            column_id: mem_col::TENANT_ID,
            value: filter.tenant_id.to_be_bytes().to_vec(),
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
    if let Some(repo_id) = filter.repo_id {
        conditions.push(Condition::BitmapEq {
            column_id: mem_col::REPO_ID,
            value: repo_id.to_be_bytes().to_vec(),
        });
    }
    if filter.as_of_ts.is_none() {
        conditions.push(Condition::BitmapEq {
            column_id: mem_col::STATE,
            value: b"active".to_vec(),
        });
    }

    let query = Query {
        conditions,
        limit: None,
        offset: 0,
    };
    let rows = store.query_for_current_principal_at(
        MEMORIES_TABLE,
        &query,
        Some(&[mem_col::ID]),
        filter.read_snapshot,
    )?;
    let mut allowed = HashSet::with_capacity(rows.len());
    for row in rows {
        if let Some(Value::Int64(id)) = row.columns.get(&mem_col::ID) {
            allowed.insert(*id);
        }
    }
    Ok(allowed)
}

/// Load authorized outgoing adjacency list from `memory_edges` with
/// pre-traversal tenant, repo, validity, and RLS enforcement.
fn load_authorized_adjacency(
    store: &MindfallStore,
    filter: &GraphAuthFilter,
    allowed_nodes: &HashSet<i64>,
) -> Result<HashMap<i64, Vec<(i64, f64)>>> {
    if !store.has_edges_table() {
        return Ok(HashMap::new());
    }
    let probe_ts = filter.as_of_ts.unwrap_or(filter.cutoff_ts);
    let mut conditions = vec![
        Condition::BitmapEq {
            column_id: edge_col::TENANT_ID,
            value: filter.tenant_id.to_be_bytes().to_vec(),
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
    if let Some(repo_id) = filter.repo_id {
        conditions.push(Condition::BitmapEq {
            column_id: edge_col::REPO_ID,
            value: repo_id.to_be_bytes().to_vec(),
        });
    }

    let query = Query {
        conditions,
        limit: None,
        offset: 0,
    };
    let rows = store.query_for_current_principal_at(
        MEMORY_EDGES_TABLE,
        &query,
        None,
        filter.read_snapshot,
    )?;

    let kind_filter: Option<HashSet<&str>> = filter
        .allowed_kinds
        .as_ref()
        .map(|ks| ks.iter().map(String::as_str).collect());

    let mut adj: HashMap<i64, Vec<(i64, f64)>> = HashMap::new();
    for row in &rows {
        let Some(edge) = EdgeRecord::from_row(row) else {
            continue;
        };
        if let Some(ref kinds) = kind_filter {
            if !kinds.contains(edge.edge_kind.as_str()) {
                continue;
            }
        }
        // Pre-traversal enforcement: both endpoints must be authorized & valid.
        if !allowed_nodes.contains(&edge.src_memory_id)
            || !allowed_nodes.contains(&edge.dst_memory_id)
        {
            continue;
        }
        if edge.weight.is_finite() && edge.weight > 0.0 {
            adj.entry(edge.src_memory_id)
                .or_default()
                .push((edge.dst_memory_id, edge.weight));
        }
    }
    Ok(adj)
}

/// Maximum number of endpoint values per `Condition::BitmapIn` batch (matches
/// `mongreldb_core::query::MAX_SET_MEMBERS`).
const BITMAP_IN_BATCH_LIMIT: usize = 65_536;

/// Query incident edges matching `endpoint_col IN endpoint_ids` using existing
/// `idx_edge_src` / `idx_edge_dst` bitmap indexes instead of scanning the entire
/// `memory_edges` table.
///
/// Security & masking guarantee:
/// - When `store.has_active_principal()` is `true`, temporal predicates (`VALID_FROM_TS`,
///   `VALID_TO_TS`) stay inside the MongrelDB query so they evaluate on unmasked underlying
///   values BEFORE column masking and enforce identical column grants.
/// - When `store.has_active_principal()` is `false`, MongrelDB guarantees no masks apply
///   (secured tables reject unauthenticated reads with `AuthRequired`), so we execute a
///   pure-Bitmap query and apply strict fail-closed `EdgeRecord::from_row_strict` plus
///   inclusive temporal bounds `[valid_from_ts <= probe_ts <= valid_to_ts]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn query_incident_edges_batched(
    store: &MindfallStore,
    endpoint_col: u16,
    endpoint_ids: &[i64],
    tenant_id: i64,
    repo_id: Option<i64>,
    allowed_repos: Option<&HashSet<i64>>,
    probe_ts: i64,
    snapshot: Option<mongreldb_core::Snapshot>,
) -> Result<Vec<EdgeRecord>> {
    if !store.has_edges_table() || endpoint_ids.is_empty() {
        return Ok(Vec::new());
    }
    let mut unique_ids: Vec<i64> = Vec::with_capacity(endpoint_ids.len());
    let mut seen_ids: HashSet<i64> = HashSet::with_capacity(endpoint_ids.len());
    for &id in endpoint_ids {
        if seen_ids.insert(id) {
            unique_ids.push(id);
        }
    }

    let active_principal = store.has_active_principal();
    let unmasked_proj = [
        edge_col::EDGE_ID,
        edge_col::TENANT_ID,
        edge_col::REPO_ID,
        edge_col::SRC_MEMORY_ID,
        edge_col::DST_MEMORY_ID,
        edge_col::EDGE_KIND,
        edge_col::WEIGHT,
        edge_col::VALID_FROM_TS,
        edge_col::VALID_TO_TS,
    ];
    let mut out = Vec::new();
    let mut seen_edge_ids: HashSet<i64> = HashSet::new();

    for chunk in unique_ids.chunks(BITMAP_IN_BATCH_LIMIT) {
        let mut conditions = vec![
            Condition::BitmapIn {
                column_id: endpoint_col,
                values: chunk
                    .iter()
                    .map(|&id| Value::Int64(id).encode_key())
                    .collect(),
            },
            Condition::BitmapEq {
                column_id: edge_col::TENANT_ID,
                value: tenant_id.to_be_bytes().to_vec(),
            },
        ];
        if let Some(rid) = repo_id {
            conditions.push(Condition::BitmapEq {
                column_id: edge_col::REPO_ID,
                value: rid.to_be_bytes().to_vec(),
            });
        }
        if active_principal {
            conditions.push(Condition::Range {
                column_id: edge_col::VALID_FROM_TS,
                lo: i64::MIN,
                hi: probe_ts,
            });
            conditions.push(Condition::Range {
                column_id: edge_col::VALID_TO_TS,
                lo: probe_ts,
                hi: i64::MAX,
            });
        }

        let query = Query {
            conditions,
            limit: None,
            offset: 0,
        };
        let rows = store.query_for_current_principal_at(
            MEMORY_EDGES_TABLE,
            &query,
            if active_principal {
                None
            } else {
                Some(&unmasked_proj)
            },
            snapshot,
        )?;
        for row in &rows {
            let edge = if active_principal {
                let Some(e) = EdgeRecord::from_row_db_temporal_filtered(row) else {
                    continue;
                };
                e
            } else {
                let Some(e) = EdgeRecord::from_row_strict(row) else {
                    continue;
                };
                if e.valid_from_ts > probe_ts || e.valid_to_ts < probe_ts {
                    continue;
                }
                e
            };
            if edge.tenant_id != tenant_id {
                continue;
            }
            if let Some(req_repo) = repo_id {
                if edge.repo_id != req_repo {
                    continue;
                }
            }
            if let Some(allowed) = allowed_repos {
                if !allowed.contains(&edge.repo_id) {
                    continue;
                }
            }
            if seen_edge_ids.insert(edge.edge_id) {
                out.push(edge);
            }
        }
    }
    Ok(out)
}

/// Pure one-hop score computation over already-authorized nodes and outgoing edge lists.
///
/// Preserves exact normalization, duplicate-seed contributions, seed exclusion, and
/// deterministic descending-score / ascending-memory-id ordering.
pub(crate) fn score_one_hop_from_edges(
    seeds: &[(i64, f64)],
    authorized_nodes: &HashSet<i64>,
    outgoing_by_src: &HashMap<i64, Vec<(i64, f64)>>,
    limit: usize,
) -> Vec<GraphHit> {
    if seeds.is_empty() || limit == 0 {
        return Vec::new();
    }
    let seed_set: HashSet<i64> = seeds
        .iter()
        .map(|(id, _)| *id)
        .filter(|id| authorized_nodes.contains(id))
        .collect();

    let mut scores: HashMap<i64, f64> = HashMap::new();
    for &(src, seed_score) in seeds {
        if !authorized_nodes.contains(&src) || !seed_score.is_finite() || seed_score <= 0.0 {
            continue;
        }
        let Some(neighbors) = outgoing_by_src.get(&src) else {
            continue;
        };
        let total_w: f64 = neighbors.iter().map(|(_, w)| *w).sum();
        if total_w <= 0.0 {
            continue;
        }
        for &(dst, w) in neighbors {
            if seed_set.contains(&dst) {
                continue;
            }
            *scores.entry(dst).or_insert(0.0) += seed_score * (w / total_w);
        }
    }

    let mut hits: Vec<GraphHit> = scores
        .into_iter()
        .map(|(memory_id, score)| GraphHit {
            memory_id,
            score,
            min_hops: 1,
        })
        .collect();
    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });
    hits.truncate(limit);
    hits
}

/// Authorized 1-hop graph expansion from `seeds` (`(memory_id, seed_score)`).
///
/// Enforces tenant, repo, temporal validity, and RLS *before* traversing any edge,
/// using indexed `BitmapIn(SRC_MEMORY_ID)` edge lookups and point endpoint authorization
/// rather than full-table scans of `memories` and `memory_edges`.
pub fn expand_one_hop(
    store: &MindfallStore,
    seeds: &[(i64, f64)],
    filter: &GraphAuthFilter,
    limit: usize,
) -> Result<Vec<GraphHit>> {
    if seeds.is_empty() || limit == 0 || !store.has_edges_table() {
        return Ok(Vec::new());
    }
    let probe_ts = filter.as_of_ts.unwrap_or(filter.cutoff_ts);
    let require_active = filter.as_of_ts.is_none();

    let mut seed_ids: Vec<i64> = Vec::with_capacity(seeds.len());
    let mut seen_seed: HashSet<i64> = HashSet::with_capacity(seeds.len());
    for &(src, _) in seeds {
        if seen_seed.insert(src) {
            seed_ids.push(src);
        }
    }

    let raw_edges = query_incident_edges_batched(
        store,
        edge_col::SRC_MEMORY_ID,
        &seed_ids,
        filter.tenant_id,
        filter.repo_id,
        None,
        probe_ts,
        filter.read_snapshot,
    )?;

    let kind_filter: Option<HashSet<&str>> = filter
        .allowed_kinds
        .as_ref()
        .map(|ks| ks.iter().map(String::as_str).collect());

    let mut endpoint_ids: Vec<i64> = Vec::with_capacity(seed_ids.len() + raw_edges.len());
    let mut seen_ep: HashSet<i64> = HashSet::with_capacity(seed_ids.len() + raw_edges.len());
    for &id in &seed_ids {
        if seen_ep.insert(id) {
            endpoint_ids.push(id);
        }
    }
    for e in &raw_edges {
        if let Some(ref kinds) = kind_filter {
            if !kinds.contains(e.edge_kind.as_str()) {
                continue;
            }
        }
        if seen_ep.insert(e.src_memory_id) {
            endpoint_ids.push(e.src_memory_id);
        }
        if seen_ep.insert(e.dst_memory_id) {
            endpoint_ids.push(e.dst_memory_id);
        }
    }

    let authorized_map = store.get_authorized_graph_nodes_at(
        &endpoint_ids,
        filter.tenant_id,
        filter.repo_id,
        None,
        probe_ts,
        require_active,
        false,
        filter.read_snapshot,
    )?;
    let authorized_nodes: HashSet<i64> = authorized_map.keys().copied().collect();

    let mut outgoing: HashMap<i64, Vec<(i64, f64)>> = HashMap::new();
    for e in raw_edges {
        if let Some(ref kinds) = kind_filter {
            if !kinds.contains(e.edge_kind.as_str()) {
                continue;
            }
        }
        if !authorized_nodes.contains(&e.src_memory_id)
            || !authorized_nodes.contains(&e.dst_memory_id)
        {
            continue;
        }
        if e.weight.is_finite() && e.weight > 0.0 {
            outgoing
                .entry(e.src_memory_id)
                .or_default()
                .push((e.dst_memory_id, e.weight));
        }
    }

    Ok(score_one_hop_from_edges(
        seeds,
        &authorized_nodes,
        &outgoing,
        limit,
    ))
}

/// Authorized bounded Personalized PageRank (PPR) expansion from `seeds`.
///
/// Enforces tenant, repo, temporal validity, and RLS *before* traversing any edge,
/// and caps both hop depth (`max_hops`) and active frontier size (`max_nodes`).
pub fn expand_bounded_ppr(
    store: &MindfallStore,
    seeds: &[(i64, f64)],
    filter: &GraphAuthFilter,
    params: &PprParams,
) -> Result<Vec<GraphHit>> {
    if seeds.is_empty() || params.limit == 0 || params.max_hops == 0 {
        return Ok(Vec::new());
    }
    if !(0.0 < params.alpha && params.alpha < 1.0) {
        return Err(MindfallError::Validation(format!(
            "PPR alpha must be in (0, 1), got {}",
            params.alpha
        )));
    }

    let allowed_nodes = load_authorized_node_set(store, filter)?;
    let adj = load_authorized_adjacency(store, filter, &allowed_nodes)?;

    // Normalize authorized seed weights into teleport distribution `personalization`.
    let mut personalization: HashMap<i64, f64> = HashMap::new();
    let mut total_seed = 0.0;
    for &(id, w) in seeds {
        if allowed_nodes.contains(&id) && w.is_finite() && w > 0.0 {
            *personalization.entry(id).or_insert(0.0) += w;
            total_seed += w;
        }
    }
    if total_seed <= 0.0 {
        return Ok(Vec::new());
    }
    for v in personalization.values_mut() {
        *v /= total_seed;
    }

    // Track minimum hop distance from seeds using bounded BFS up to `max_hops`.
    let mut min_hops: HashMap<i64, usize> = HashMap::new();
    let mut frontier: Vec<i64> = personalization.keys().copied().collect();
    frontier.sort_unstable();
    for &id in &frontier {
        min_hops.insert(id, 0);
    }
    for hop in 1..=params.max_hops {
        let mut next_frontier = Vec::new();
        for u in frontier {
            if let Some(neighbors) = adj.get(&u) {
                for &(v, _) in neighbors {
                    if !min_hops.contains_key(&v) && min_hops.len() < params.max_nodes {
                        min_hops.insert(v, hop);
                        next_frontier.push(v);
                    }
                }
            }
        }
        if next_frontier.is_empty() {
            break;
        }
        next_frontier.sort_unstable();
        frontier = next_frontier;
    }

    // Power iteration restricted to the authorized, hop-bounded subgraph.
    let mut rank = personalization.clone();
    let teleport = params.alpha;
    let stay = 1.0 - teleport;

    for _ in 0..params.max_iterations {
        let mut next_rank: HashMap<i64, f64> = HashMap::new();
        let mut dangling_mass = 0.0;

        for (&u, &mass) in &rank {
            if mass < params.min_mass {
                continue;
            }
            let Some(neighbors) = adj.get(&u) else {
                dangling_mass += mass;
                continue;
            };
            let bounded_neighbors: Vec<(i64, f64)> = neighbors
                .iter()
                .copied()
                .filter(|(v, _)| min_hops.contains_key(v))
                .collect();
            let out_w: f64 = bounded_neighbors.iter().map(|(_, w)| *w).sum();
            if out_w <= 0.0 {
                dangling_mass += mass;
                continue;
            }
            for (v, w) in bounded_neighbors {
                *next_rank.entry(v).or_insert(0.0) += stay * mass * (w / out_w);
            }
        }

        for (&s, &p) in &personalization {
            *next_rank.entry(s).or_insert(0.0) += (teleport + stay * dangling_mass) * p;
        }

        // Enforce max_nodes bound deterministically by keeping highest-mass nodes.
        if next_rank.len() > params.max_nodes {
            let mut entries: Vec<(i64, f64)> = next_rank.into_iter().collect();
            entries.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            entries.truncate(params.max_nodes);
            next_rank = entries.into_iter().collect();
        }

        rank = next_rank;
    }

    let mut hits: Vec<GraphHit> = rank
        .into_iter()
        .filter(|(id, _)| params.include_seeds || !personalization.contains_key(id))
        .map(|(memory_id, score)| GraphHit {
            memory_id,
            score,
            min_hops: *min_hops.get(&memory_id).unwrap_or(&params.max_hops),
        })
        .collect();
    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });
    hits.truncate(params.limit);
    Ok(hits)
}

// ============================================================================
// (b) Standalone RaBitQ Prototype + Quantizer Comparison Harness
// ============================================================================

/// Packed 1-bit quantized entry for RaBitQ.
#[derive(Debug, Clone)]
struct RaBitQEntry {
    id: i64,
    /// Packed sign bits of `P^T * o_bar` (bit = 1 for >= 0, 0 for < 0).
    bits: Vec<u64>,
    /// `||x_i - c||_2`
    residual_norm: f32,
    /// `||x_i||_2`
    orig_norm: f32,
    /// `<x_bar, P^T o_bar> = (1/sqrt(d)) * sum(|(P^T o_bar)_j|)`
    o_dot_xbar: f32,
    /// `<c, x_i - c>` for exact cosine reconstruction.
    centroid_dot_residual: f32,
}

/// Standalone clean-room RaBitQ index (random orthogonal rotation + centering +
/// unbiased inner-product / norm correction).
#[derive(Debug, Clone)]
pub struct RaBitQIndex {
    dim: usize,
    centroid: Vec<f32>,
    centroid_norm_sq: f32,
    /// Row-major `dim x dim` orthogonal matrix `P` (`P^T P = I`).
    /// Applying `P^T v` computes dot products with columns of `P` (stored transposed
    /// as `rot_t` so `rot_t[row * dim + col]` is row `row` of `P^T`).
    rot_t: Vec<f32>,
    entries: Vec<RaBitQEntry>,
}

impl RaBitQIndex {
    /// Build a standalone RaBitQ index from `(id, vector)` pairs using a
    /// deterministic random orthogonal rotation derived from `seed`.
    pub fn build(vectors: &[(i64, Vec<f32>)], seed: u64) -> Result<Self> {
        if vectors.is_empty() {
            return Err(MindfallError::Validation(
                "RaBitQIndex::build requires at least one vector".into(),
            ));
        }
        let dim = vectors[0].1.len();
        if dim == 0 {
            return Err(MindfallError::Validation(
                "RaBitQIndex::build requires dim > 0".into(),
            ));
        }
        for (id, v) in vectors {
            if v.len() != dim {
                return Err(MindfallError::Validation(format!(
                    "vector {id} dim {} does not match expected {dim}",
                    v.len()
                )));
            }
        }

        // 1. Compute corpus centroid `c`.
        let mut centroid = vec![0.0f32; dim];
        let inv_n = 1.0 / (vectors.len() as f64);
        let mut accum = vec![0.0f64; dim];
        for (_, v) in vectors {
            for (a, &x) in accum.iter_mut().zip(v.iter()) {
                *a += x as f64;
            }
        }
        for (c, a) in centroid.iter_mut().zip(accum.iter()) {
            *c = (*a * inv_n) as f32;
        }
        let centroid_norm_sq = dot_f32(&centroid, &centroid);

        // 2. Generate random orthogonal matrix `P^T` via seeded Gaussian + MGS.
        let rot_t = random_orthogonal_matrix(dim, seed);
        let inv_sqrt_d = 1.0 / (dim as f32).sqrt();
        let n_words = dim.div_ceil(64);

        // 3. Center, normalize, rotate, quantize, and store correction factors.
        let mut entries = Vec::with_capacity(vectors.len());
        let mut residual = vec![0.0f32; dim];
        let mut rotated = vec![0.0f32; dim];

        for (id, x) in vectors {
            let orig_norm = dot_f32(x, x).sqrt();
            for j in 0..dim {
                residual[j] = x[j] - centroid[j];
            }
            let residual_norm = dot_f32(&residual, &residual).sqrt();
            let centroid_dot_residual = dot_f32(&centroid, &residual);

            let mut bits = vec![0u64; n_words];
            let o_dot_xbar = if residual_norm > 1e-12 {
                let inv_r = 1.0 / residual_norm;
                for val in &mut residual {
                    *val *= inv_r;
                }
                matvec(&rot_t, dim, &residual, &mut rotated);
                let mut abs_sum = 0.0f32;
                for (j, &val) in rotated.iter().enumerate() {
                    if val >= 0.0 {
                        bits[j / 64] |= 1u64 << (j % 64);
                    }
                    abs_sum += val.abs();
                }
                (abs_sum * inv_sqrt_d).max(1e-6)
            } else {
                1.0
            };

            entries.push(RaBitQEntry {
                id: *id,
                bits,
                residual_norm,
                orig_norm,
                o_dot_xbar,
                centroid_dot_residual,
            });
        }

        Ok(Self {
            dim,
            centroid,
            centroid_norm_sq,
            rot_t,
            entries,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Approximate per-vector storage footprint in bytes (packed 1-bit code +
    /// 4 scalar f32 correction terms).
    pub fn bytes_per_vector(&self) -> f64 {
        let code_bytes = self.dim.div_ceil(64) * 8;
        (code_bytes + 4 * std::mem::size_of::<f32>()) as f64
    }

    /// Maximum absolute entry error `max | (P^T P - I)_{ij} |` for verification.
    pub fn orthogonality_error(&self) -> f64 {
        let mut max_err = 0.0f64;
        for i in 0..self.dim {
            let row_i = &self.rot_t[i * self.dim..(i + 1) * self.dim];
            for j in 0..self.dim {
                let row_j = &self.rot_t[j * self.dim..(j + 1) * self.dim];
                let d: f64 = row_i
                    .iter()
                    .zip(row_j.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                let target = if i == j { 1.0 } else { 0.0 };
                max_err = max_err.max((d - target).abs());
            }
        }
        max_err
    }

    /// Search the RaBitQ index using unbiased rotated-binary distance/cosine
    /// estimation. Higher returned score = more similar.
    pub fn search(&self, query: &[f32], k: usize, metric: VectorMetric) -> Result<Vec<(i64, f64)>> {
        if query.len() != self.dim {
            return Err(MindfallError::Validation(format!(
                "query dim {} does not match index dim {}",
                query.len(),
                self.dim
            )));
        }
        if k == 0 {
            return Ok(Vec::new());
        }

        let q_norm = dot_f32(query, query).sqrt();
        let mut q_res = vec![0.0f32; self.dim];
        for j in 0..self.dim {
            q_res[j] = query[j] - self.centroid[j];
        }
        let q_res_norm = dot_f32(&q_res, &q_res).sqrt();
        let centroid_dot_q_res = dot_f32(&self.centroid, &q_res);

        let mut q_rot = vec![0.0f32; self.dim];
        if q_res_norm > 1e-12 {
            let inv_qr = 1.0 / q_res_norm;
            for v in &mut q_res {
                *v *= inv_qr;
            }
            matvec(&self.rot_t, self.dim, &q_res, &mut q_rot);
        }

        let inv_sqrt_d = 1.0 / (self.dim as f32).sqrt();
        let mut scored = Vec::with_capacity(self.entries.len());

        for entry in &self.entries {
            // Compute `<x_bar, q_rot>` where `x_bar_j = (+1 or -1) / sqrt(d)`.
            let mut signed_sum = 0.0f32;
            for (j, &qv) in q_rot.iter().enumerate() {
                let bit = (entry.bits[j / 64] >> (j % 64)) & 1;
                if bit == 1 {
                    signed_sum += qv;
                } else {
                    signed_sum -= qv;
                }
            }
            let xbar_dot_q = signed_sum * inv_sqrt_d;
            // Unbiased estimator of `<o_bar_i, q_bar_c>`.
            let est_unit_dot = (xbar_dot_q / entry.o_dot_xbar).clamp(-1.0, 1.0);
            let est_res_dot = entry.residual_norm * q_res_norm * est_unit_dot;

            let score = match metric {
                VectorMetric::Cosine => {
                    let est_dot = est_res_dot
                        + entry.centroid_dot_residual
                        + centroid_dot_q_res
                        + self.centroid_norm_sq;
                    let denom = (entry.orig_norm * q_norm).max(1e-12);
                    (est_dot / denom) as f64
                }
                VectorMetric::DotProduct => {
                    (est_res_dot
                        + entry.centroid_dot_residual
                        + centroid_dot_q_res
                        + self.centroid_norm_sq) as f64
                }
                VectorMetric::Euclidean => {
                    let dist_sq = (entry.residual_norm * entry.residual_norm
                        + q_res_norm * q_res_norm
                        - 2.0 * est_res_dot)
                        .max(0.0);
                    -(dist_sq.sqrt() as f64)
                }
            };
            scored.push((entry.id, score));
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(k);
        Ok(scored)
    }
}

/// Control 1-bit sign index (either unrotated BinarySign or rotated-binary
/// without centering / norm correction).
#[derive(Debug, Clone)]
pub struct BinarySignControl {
    dim: usize,
    rot_t: Option<Vec<f32>>,
    entries: Vec<(i64, Vec<u64>)>,
}

impl BinarySignControl {
    pub fn build(vectors: &[(i64, Vec<f32>)], rotate_seed: Option<u64>) -> Result<Self> {
        if vectors.is_empty() {
            return Err(MindfallError::Validation(
                "BinarySignControl requires at least one vector".into(),
            ));
        }
        let dim = vectors[0].1.len();
        let rot_t = rotate_seed.map(|s| random_orthogonal_matrix(dim, s));
        let mut buf = vec![0.0f32; dim];
        let mut entries = Vec::with_capacity(vectors.len());
        for (id, v) in vectors {
            let src = if let Some(ref rt) = rot_t {
                matvec(rt, dim, v, &mut buf);
                &buf[..]
            } else {
                &v[..]
            };
            entries.push((*id, pack_sign_bits(src)));
        }
        Ok(Self {
            dim,
            rot_t,
            entries,
        })
    }

    pub fn bytes_per_vector(&self) -> f64 {
        (self.dim.div_ceil(64) * 8) as f64
    }

    pub fn search(&self, query: &[f32], k: usize) -> Vec<(i64, f64)> {
        let mut buf = vec![0.0f32; self.dim];
        let q_bits = if let Some(ref rt) = self.rot_t {
            matvec(rt, self.dim, query, &mut buf);
            pack_sign_bits(&buf)
        } else {
            pack_sign_bits(query)
        };
        let mut scored: Vec<(i64, f64)> = self
            .entries
            .iter()
            .map(|(id, bits)| {
                let hamming: u32 = bits
                    .iter()
                    .zip(q_bits.iter())
                    .map(|(a, b)| (a ^ b).count_ones())
                    .sum();
                let sim = 1.0 - 2.0 * (hamming as f64) / (self.dim as f64);
                (*id, sim)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(k);
        scored
    }
}

/// Summary comparison of quantizers against an exact cosine oracle.
#[derive(Debug, Clone)]
pub struct QuantizerComparison {
    pub k: usize,
    pub num_queries: usize,
    pub binary_sign_recall: f64,
    pub rotated_binary_recall: f64,
    pub rabitq_recall: f64,
    pub dense_bytes_per_vec: f64,
    pub binary_sign_bytes_per_vec: f64,
    pub rabitq_bytes_per_vec: f64,
}

/// Benchmark BinarySign, RotatedBinary (control), and RaBitQ against exact
/// cosine search on a fixed corpus + query set.
pub fn compare_quantizers(
    corpus: &[(i64, Vec<f32>)],
    queries: &[Vec<f32>],
    k: usize,
    seed: u64,
) -> Result<QuantizerComparison> {
    if corpus.is_empty() || queries.is_empty() {
        return Err(MindfallError::Validation(
            "compare_quantizers requires non-empty corpus and queries".into(),
        ));
    }
    let dim = corpus[0].1.len();
    let binary = BinarySignControl::build(corpus, None)?;
    let rotated = BinarySignControl::build(corpus, Some(seed))?;
    let rabitq = RaBitQIndex::build(corpus, seed)?;

    let mut b_rec = 0.0;
    let mut r_rec = 0.0;
    let mut q_rec = 0.0;

    for query in queries {
        let gold: HashSet<i64> = exact_cosine_top_k(corpus, query, k)
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        let denom = gold.len().max(1) as f64;

        let b_hits: usize = binary
            .search(query, k)
            .into_iter()
            .filter(|(id, _)| gold.contains(id))
            .count();
        let r_hits: usize = rotated
            .search(query, k)
            .into_iter()
            .filter(|(id, _)| gold.contains(id))
            .count();
        let q_hits: usize = rabitq
            .search(query, k, VectorMetric::Cosine)?
            .into_iter()
            .filter(|(id, _)| gold.contains(id))
            .count();

        b_rec += b_hits as f64 / denom;
        r_rec += r_hits as f64 / denom;
        q_rec += q_hits as f64 / denom;
    }

    let nq = queries.len() as f64;
    Ok(QuantizerComparison {
        k,
        num_queries: queries.len(),
        binary_sign_recall: b_rec / nq,
        rotated_binary_recall: r_rec / nq,
        rabitq_recall: q_rec / nq,
        dense_bytes_per_vec: (dim * std::mem::size_of::<f32>()) as f64,
        binary_sign_bytes_per_vec: binary.bytes_per_vector(),
        rabitq_bytes_per_vec: rabitq.bytes_per_vector(),
    })
}

pub fn exact_cosine_top_k(corpus: &[(i64, Vec<f32>)], query: &[f32], k: usize) -> Vec<(i64, f64)> {
    let qn = dot_f32(query, query).sqrt().max(1e-12);
    let mut scored: Vec<(i64, f64)> = corpus
        .iter()
        .map(|(id, v)| {
            let vn = dot_f32(v, v).sqrt().max(1e-12);
            let cos = (dot_f32(v, query) / (vn * qn)) as f64;
            (*id, cos)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(k);
    scored
}

fn pack_sign_bits(v: &[f32]) -> Vec<u64> {
    let mut bits = vec![0u64; v.len().div_ceil(64)];
    for (j, &val) in v.iter().enumerate() {
        if val >= 0.0 {
            bits[j / 64] |= 1u64 << (j % 64);
        }
    }
    bits
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn matvec(mat: &[f32], dim: usize, v: &[f32], out: &mut [f32]) {
    for (row_idx, out_val) in out.iter_mut().enumerate().take(dim) {
        let row = &mat[row_idx * dim..(row_idx + 1) * dim];
        *out_val = dot_f32(row, v);
    }
}

/// Deterministic random orthogonal matrix via seeded SplitMix64 + Box-Muller
/// Gaussian + Modified Gram-Schmidt orthonormalization.
fn random_orthogonal_matrix(dim: usize, seed: u64) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    let mut mat = vec![0.0f64; dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            mat[i * dim + j] = rng.next_normal();
        }
    }
    // Modified Gram-Schmidt on rows (two passes for high numerical accuracy).
    for i in 0..dim {
        for _pass in 0..2 {
            for k in 0..i {
                let mut dot = 0.0f64;
                for j in 0..dim {
                    dot += mat[i * dim + j] * mat[k * dim + j];
                }
                for j in 0..dim {
                    mat[i * dim + j] -= dot * mat[k * dim + j];
                }
            }
        }
        let mut norm_sq = 0.0f64;
        for j in 0..dim {
            let v = mat[i * dim + j];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt().max(1e-12);
        for j in 0..dim {
            mat[i * dim + j] /= norm;
        }
    }
    mat.into_iter().map(|v| v as f32).collect()
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64_open01(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        u.clamp(1e-12, 1.0 - 1e-12)
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

// ============================================================================
// (c) Chronological `episodic_utility` EMA Replay Evaluator
// ============================================================================

/// Single chronological replay event with base retrieval candidates and
/// independently observed post-query task outcomes.
#[derive(Debug, Clone)]
pub struct ReplayEvent {
    pub timestamp_ns: i64,
    pub query_id: usize,
    /// `(memory_id, base_retrieval_score)` candidates at `timestamp_ns`.
    pub candidates: Vec<(i64, f64)>,
    /// Ground-truth relevant memory IDs for evaluation (never fed to ranking).
    pub gold_ids: Vec<i64>,
    /// Independently observed task outcomes `(memory_id, reward)` recorded
    /// *after* this event's ranking completes.
    pub outcome_rewards: Vec<(i64, f64)>,
}

/// Ranking adjustment policy compared in chronological utility replay.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UtilityPolicy {
    /// Baseline: pure base retrieval score with zero stateful adjustment.
    NoUpdateControl,
    /// Exponential recency decay from `last_accessed_at`.
    RecencyControl { half_life_ns: f64, weight: f64 },
    /// Log-frequency boost from `access_count`.
    FrequencyControl { weight: f64 },
    /// Exponential moving average episodic utility:
    /// `U_{t+1} = U_t + alpha * (r - U_t)`.
    EpisodicUtilityEma { alpha: f64, weight: f64 },
}

impl UtilityPolicy {
    pub fn name(&self) -> String {
        match self {
            Self::NoUpdateControl => "no_update_control".into(),
            Self::RecencyControl { .. } => "recency_control".into(),
            Self::FrequencyControl { .. } => "frequency_control".into(),
            Self::EpisodicUtilityEma { alpha, .. } => {
                format!("episodic_utility_ema(alpha={alpha:.2})")
            }
        }
    }
}

/// Per-policy chronological replay metrics.
#[derive(Debug, Clone)]
pub struct UtilityReplayReport {
    pub policy_name: String,
    pub events_evaluated: usize,
    pub mrr_at_k: f64,
    pub recall_at_k: f64,
    pub ndcg_at_k: f64,
    pub delta_mrr_vs_control: f64,
    pub delta_ndcg_vs_control: f64,
}

#[derive(Debug, Default, Clone)]
struct ReplayMemoryState {
    access_count: u64,
    last_accessed_at: Option<i64>,
    episodic_utility: f64,
    feedback_count: u64,
}

/// Pure EMA update rule: `U_{t+1} = U_t + alpha * (r - U_t)`.
pub fn ema_update(current: f64, reward: f64, alpha: f64) -> f64 {
    current + alpha * (reward - current)
}

/// Unified bounded EMA update used by both `memory_stats` storage writers
/// and chronological utility replay (`alpha` in `(0, 1]`, observations clamped
/// to `[-1.0, 1.0]`). First observation (`feedback_count == 0`) initializes
/// utility directly to the clamped observation rather than decaying from `0.0`.
pub fn update_utility_ema(current: f64, feedback_count: u64, obs: f64, alpha: f64) -> f64 {
    let clamped = obs.clamp(-1.0, 1.0);
    if feedback_count == 0 {
        clamped
    } else {
        ema_update(current, clamped, alpha).clamp(-1.0, 1.0)
    }
}

/// Evaluate `episodic_utility` EMA against recency, frequency, and no-update
/// controls over a strictly chronological replay stream.
///
/// Anti-leakage invariant: every event at `timestamp_ns` is ranked strictly
/// using state accumulated from events with earlier timestamps; `outcome_rewards`
/// and access statistics from the current event are applied only *after* scoring.
pub fn evaluate_utility_replay(
    events: &[ReplayEvent],
    policies: &[UtilityPolicy],
    k: usize,
) -> Result<Vec<UtilityReplayReport>> {
    if k == 0 {
        return Err(MindfallError::Validation("k must be > 0".into()));
    }
    // Enforce strict chronological ordering (non-decreasing timestamps).
    for win in events.windows(2) {
        if win[1].timestamp_ns < win[0].timestamp_ns {
            return Err(MindfallError::Validation(format!(
                "replay events out of chronological order: {} followed by {}",
                win[0].timestamp_ns, win[1].timestamp_ns
            )));
        }
    }

    let control_metrics = run_single_policy_replay(events, UtilityPolicy::NoUpdateControl, k)?;
    let mut reports = Vec::with_capacity(policies.len());

    for &policy in policies {
        let (mrr, recall, ndcg) = run_single_policy_replay(events, policy, k)?;
        reports.push(UtilityReplayReport {
            policy_name: policy.name(),
            events_evaluated: events.len(),
            mrr_at_k: mrr,
            recall_at_k: recall,
            ndcg_at_k: ndcg,
            delta_mrr_vs_control: mrr - control_metrics.0,
            delta_ndcg_vs_control: ndcg - control_metrics.2,
        });
    }

    Ok(reports)
}

fn run_single_policy_replay(
    events: &[ReplayEvent],
    policy: UtilityPolicy,
    k: usize,
) -> Result<(f64, f64, f64)> {
    if events.is_empty() {
        return Ok((0.0, 0.0, 0.0));
    }
    if let UtilityPolicy::EpisodicUtilityEma { alpha, .. } = policy {
        if !(0.0 < alpha && alpha <= 1.0) {
            return Err(MindfallError::Validation(format!(
                "EMA alpha must be in (0, 1], got {alpha}"
            )));
        }
    }

    let mut state: BTreeMap<i64, ReplayMemoryState> = BTreeMap::new();
    let mut sum_mrr = 0.0;
    let mut sum_recall = 0.0;
    let mut sum_ndcg = 0.0;

    for ev in events {
        // 1. Score candidates strictly using historical state (no future leakage).
        let mut ranked: Vec<(i64, f64)> = ev
            .candidates
            .iter()
            .map(|&(id, base)| {
                let st = state.get(&id);
                let bonus = match policy {
                    UtilityPolicy::NoUpdateControl => 0.0,
                    UtilityPolicy::RecencyControl {
                        half_life_ns,
                        weight,
                    } => st
                        .and_then(|s| s.last_accessed_at)
                        .map(|last| {
                            let age = (ev.timestamp_ns - last).max(0) as f64;
                            weight * (-age * std::f64::consts::LN_2 / half_life_ns.max(1.0)).exp()
                        })
                        .unwrap_or(0.0),
                    UtilityPolicy::FrequencyControl { weight } => st
                        .map(|s| weight * (1.0 + s.access_count as f64).ln())
                        .unwrap_or(0.0),
                    UtilityPolicy::EpisodicUtilityEma { weight, .. } => {
                        st.map(|s| weight * s.episodic_utility).unwrap_or(0.0)
                    }
                };
                (id, base + bonus)
            })
            .collect();

        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(k);

        // 2. Evaluate against gold_ids.
        let gold: HashSet<i64> = ev.gold_ids.iter().copied().collect();
        let mut mrr = 0.0;
        let mut hits = 0usize;
        let mut dcg = 0.0;
        for (idx, (id, _)) in ranked.iter().enumerate() {
            if gold.contains(id) {
                if mrr == 0.0 {
                    mrr = 1.0 / ((idx + 1) as f64);
                }
                hits += 1;
                dcg += 1.0 / ((idx + 2) as f64).log2();
            }
        }
        let ideal_k = gold.len().min(k);
        let idcg: f64 = (0..ideal_k).map(|i| 1.0 / ((i + 2) as f64).log2()).sum();
        let recall = if gold.is_empty() {
            0.0
        } else {
            hits as f64 / gold.len() as f64
        };
        let ndcg = if idcg > 0.0 { dcg / idcg } else { 0.0 };

        sum_mrr += mrr;
        sum_recall += recall;
        sum_ndcg += ndcg;

        // 3. Post-query state updates (applied strictly AFTER scoring).
        for (id, _) in &ranked {
            let entry = state.entry(*id).or_default();
            entry.access_count += 1;
            entry.last_accessed_at = Some(ev.timestamp_ns);
        }
        if let UtilityPolicy::EpisodicUtilityEma { alpha, .. } = policy {
            for &(id, reward) in &ev.outcome_rewards {
                let entry = state.entry(id).or_default();
                entry.episodic_utility =
                    update_utility_ema(entry.episodic_utility, entry.feedback_count, reward, alpha);
                entry.feedback_count += 1;
            }
        }
    }

    let n = events.len() as f64;
    Ok((sum_mrr / n, sum_recall / n, sum_ndcg / n))
}

// ============================================================================
// (d) P1.8 Deterministic code-aware BM25, RRF fusion & budgeted coverage
// ============================================================================

/// Deterministic code-aware BM25 index (`k1 = 1.5`, `b = 0.75`) with
/// query-side IDF and `(desc score, asc id)` tie-breaking (P1.8).
#[derive(Debug, Clone)]
pub struct CodeBm25Index {
    k1: f64,
    b: f64,
    docs: Vec<(i64, HashMap<String, usize>, usize)>,
    df: HashMap<String, usize>,
    avgdl: f64,
}

impl CodeBm25Index {
    pub fn build(records: &[(i64, &str)]) -> Self {
        Self::build_with_params(records, 1.5, 0.75)
    }

    pub fn build_with_params(records: &[(i64, &str)], k1: f64, b: f64) -> Self {
        let mut docs = Vec::with_capacity(records.len());
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut total_len = 0usize;
        for &(id, text) in records {
            let toks = crate::tokenizer::tokenize_code(text);
            let dl = toks.len();
            total_len += dl;
            let mut tf: HashMap<String, usize> = HashMap::new();
            for t in toks {
                *tf.entry(t).or_insert(0) += 1;
            }
            for term in tf.keys() {
                *df.entry(term.clone()).or_insert(0) += 1;
            }
            docs.push((id, tf, dl));
        }
        let avgdl = (total_len as f64) / (records.len().max(1) as f64);
        Self {
            k1,
            b,
            docs,
            df,
            avgdl: avgdl.max(1e-9),
        }
    }

    pub fn search(&self, query: &str, top_k: usize) -> Vec<(i64, f64)> {
        if self.docs.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let q_toks = crate::tokenizer::tokenize_code(query);
        let n_docs = self.docs.len() as f64;
        let mut scored: Vec<(i64, f64)> = Vec::new();
        for (id, tf_map, dl) in &self.docs {
            let mut score = 0.0;
            for qt in &q_toks {
                let Some(&tf) = tf_map.get(qt) else {
                    continue;
                };
                let df_val = self.df.get(qt).copied().unwrap_or(0) as f64;
                let idf = (1.0 + (n_docs - df_val + 0.5) / (df_val + 0.5)).ln();
                let tf_f = tf as f64;
                let denom = tf_f + self.k1 * (1.0 - self.b + self.b * (*dl as f64) / self.avgdl);
                score += idf * (tf_f * (self.k1 + 1.0)) / denom;
            }
            if score > 0.0 {
                scored.push((*id, score));
            }
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);
        scored
    }
}

/// Reciprocal Rank Fusion: `RRF(d) = sum_j w_j / (k + rank_j(d))` with 1-based ranks
/// and deterministic `(desc score, asc id)` tie-breaking (P1.8).
pub fn rrf_fuse(ranked_lists: &[(&[(i64, f64)], f64)], k: f64) -> Vec<(i64, f64)> {
    let mut scores: HashMap<i64, f64> = HashMap::new();
    for &(list, weight) in ranked_lists {
        if weight == 0.0 {
            continue;
        }
        for (idx, &(id, _)) in list.iter().enumerate() {
            let rank = (idx + 1) as f64;
            *scores.entry(id).or_insert(0.0) += weight / (k + rank);
        }
    }
    let mut out: Vec<(i64, f64)> = scores.into_iter().collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

/// Candidate item for budgeted submodular coverage selection (P1.8).
#[derive(Debug, Clone)]
pub struct CoverageCandidate {
    pub id: i64,
    pub lineage_id: i64,
    pub relevance: f64,
    pub covered_atoms: BTreeSet<String>,
    pub token_cost: usize,
    pub content_terms: BTreeSet<String>,
}

/// Parameters controlling coverage, lineage diversity, relevance, redundancy, and token budget.
#[derive(Debug, Clone, Copy)]
pub struct CoverageParams {
    pub lambda_lineage: f64,
    pub mu_relevance: f64,
    pub gamma_redundancy: f64,
    pub token_budget: usize,
}

impl Default for CoverageParams {
    fn default() -> Self {
        Self {
            lambda_lineage: 0.5,
            mu_relevance: 0.25,
            gamma_redundancy: 0.35,
            token_budget: 200,
        }
    }
}

fn jaccard_overlap(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f64;
    let union = a.union(b).count() as f64;
    if union == 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Greedy budgeted submodular selection maximizing marginal gain per formatted token
/// with deterministic ascending-ID tie-breaking (P1.8).
pub fn select_coverage_under_budget(
    candidates: &[CoverageCandidate],
    atom_weights: &HashMap<String, f64>,
    params: &CoverageParams,
) -> Vec<i64> {
    let mut selected_ids: Vec<i64> = Vec::new();
    let mut selected_idxs: HashSet<usize> = HashSet::new();
    let mut covered_atoms: HashSet<&str> = HashSet::new();
    let mut covered_lineages: HashSet<i64> = HashSet::new();
    let mut used_tokens = 0usize;

    loop {
        let mut best: Option<(usize, f64, i64)> = None;
        for (idx, cand) in candidates.iter().enumerate() {
            if selected_idxs.contains(&idx) {
                continue;
            }
            let cost = cand.token_cost.max(1);
            if used_tokens.saturating_add(cost) > params.token_budget {
                continue;
            }
            let atom_gain: f64 = cand
                .covered_atoms
                .iter()
                .filter(|a| !covered_atoms.contains(a.as_str()))
                .map(|a| atom_weights.get(a).copied().unwrap_or(1.0))
                .sum();
            let lineage_gain = if covered_lineages.contains(&cand.lineage_id) {
                0.0
            } else {
                params.lambda_lineage
            };
            let max_redundancy = selected_idxs
                .iter()
                .map(|&sidx| jaccard_overlap(&cand.content_terms, &candidates[sidx].content_terms))
                .fold(0.0f64, f64::max);
            let marginal = atom_gain + lineage_gain + params.mu_relevance * cand.relevance
                - params.gamma_redundancy * max_redundancy;
            let density = marginal / (cost as f64);
            match best {
                None => best = Some((idx, density, cand.id)),
                Some((_, best_d, best_id)) => {
                    if density > best_d + 1e-12
                        || ((density - best_d).abs() <= 1e-12 && cand.id < best_id)
                    {
                        best = Some((idx, density, cand.id));
                    }
                }
            }
        }
        let Some((pick_idx, _pick_d, pick_id)) = best else {
            break;
        };
        let pick = &candidates[pick_idx];
        selected_idxs.insert(pick_idx);
        selected_ids.push(pick_id);
        used_tokens = used_tokens.saturating_add(pick.token_cost.max(1));
        for a in &pick.covered_atoms {
            covered_atoms.insert(a.as_str());
        }
        covered_lineages.insert(pick.lineage_id);
    }
    selected_ids
}
