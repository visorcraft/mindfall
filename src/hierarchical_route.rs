use serde::{Deserialize, Serialize};

/// Coarse shard metadata used for pre-authorized hierarchical routing (P4.4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NamespaceShard {
    pub shard_id: String,
    pub tenant_id: i64,
    pub repo_id: i64,
    pub min_ts: i64,
    pub max_ts: i64,
    pub entity_prefix: Option<String>,
    pub centroid: Vec<f32>,
    pub doc_count: usize,
}

/// Authorized shard routing query (P4.4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardRouteQuery {
    pub tenant_id: i64,
    pub repo_id: Option<i64>,
    pub as_of_ts: Option<i64>,
    pub entity_prefix: Option<String>,
    pub query_vec: Vec<f32>,
    pub max_shards: usize,
    pub uncertainty_margin: f64,
}

/// Selected shards plus explicit fallback signal when routing margin is narrow (P4.4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HierarchicalRoutePlan {
    pub selected_shards: Vec<String>,
    pub fallback_exhaustive_authorized: bool,
    pub authorized_shard_count: usize,
    pub pruned_unauthorized_count: usize,
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..a.len() {
        let x = a[i] as f64;
        let y = b[i] as f64;
        if !x.is_finite() || !y.is_finite() {
            return 0.0;
        }
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        0.0
    } else {
        dot / denom
    }
}

/// Filter strictly by tenant, repo, temporal window, and entity prefix *before*
/// inspecting any centroid similarity, eliminating unauthorized shard disclosure (P4.4).
pub fn route_authorized_shards(
    shards: &[NamespaceShard],
    query: &ShardRouteQuery,
) -> HierarchicalRoutePlan {
    let mut authorized: Vec<(&NamespaceShard, f64)> = Vec::new();
    let mut pruned_unauthorized_count = 0usize;

    for shard in shards {
        let tenant_ok = shard.tenant_id > 0 && shard.tenant_id == query.tenant_id;
        let repo_ok =
            shard.repo_id > 0 && query.repo_id.is_none_or(|r| r > 0 && shard.repo_id == r);
        let time_ok = query
            .as_of_ts
            .is_none_or(|ts| shard.min_ts <= ts && ts <= shard.max_ts);
        let prefix_ok = match (&query.entity_prefix, &shard.entity_prefix) {
            (Some(q_pref), Some(s_pref)) => {
                s_pref.starts_with(q_pref.as_str()) || q_pref.starts_with(s_pref.as_str())
            }
            (Some(_), None) => true,
            (None, _) => true,
        };
        if !tenant_ok || !repo_ok || !time_ok || !prefix_ok {
            pruned_unauthorized_count += 1;
            continue;
        }
        let sim = cosine_sim(&query.query_vec, &shard.centroid);
        authorized.push((shard, sim));
    }

    let authorized_shard_count = authorized.len();
    authorized.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.0.shard_id.cmp(&b.0.shard_id))
    });

    if query.max_shards == 0 || authorized.is_empty() {
        return HierarchicalRoutePlan {
            selected_shards: Vec::new(),
            fallback_exhaustive_authorized: false,
            authorized_shard_count,
            pruned_unauthorized_count,
        };
    }

    let keep = query.max_shards.min(authorized.len());
    let margin_thresh = if query.uncertainty_margin.is_finite() {
        query.uncertainty_margin.max(0.0)
    } else {
        0.0
    };
    let fallback_exhaustive_authorized = if keep < authorized.len() {
        (authorized[keep - 1].1 - authorized[keep].1) < margin_thresh
    } else {
        false
    };

    let selected_shards = authorized
        .into_iter()
        .take(keep)
        .map(|(s, _)| s.shard_id.clone())
        .collect();

    HierarchicalRoutePlan {
        selected_shards,
        fallback_exhaustive_authorized,
        authorized_shard_count,
        pruned_unauthorized_count,
    }
}
