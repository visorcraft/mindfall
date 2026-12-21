use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// Representation role for a view vector inside a multi-vector document (P2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VectorViewKind {
    Signature,
    Body,
    Documentation,
    ParentContext,
    Token,
}

/// Weighted vector belonging to one structural view of a memory revision (P2.4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabeledVector {
    pub kind: VectorViewKind,
    pub weight: f32,
    pub values: Vec<f32>,
}

/// Single-vector baseline plus revision-linked multi-vector views (P2.4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiVectorDoc {
    pub memory_id: i64,
    pub revision_ts: i64,
    pub single_vec: Vec<f32>,
    pub views: Vec<LabeledVector>,
}

/// Weighted multi-vector query for bounded late-interaction MaxSim scoring (P2.4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiVectorQuery {
    pub query_vecs: Vec<(f32, Vec<f32>)>,
}

/// Side-by-side empirical comparison of single-vector vs multi-vector retrieval (P2.4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiVectorEvalSummary {
    pub doc_count: usize,
    pub single_vec_bytes_per_doc: usize,
    pub multi_vec_bytes_per_doc: usize,
    pub single_mrr: f64,
    pub multi_mrr: f64,
}

/// Safe L2 normalization returning a zero vector when norm is zero or non-finite.
pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    if v.is_empty() {
        return Vec::new();
    }
    let mut sum_sq = 0.0f64;
    for &x in v {
        if !x.is_finite() {
            return vec![0.0; v.len()];
        }
        sum_sq += (x as f64) * (x as f64);
    }
    let norm = sum_sq.sqrt();
    if norm <= 0.0 || !norm.is_finite() {
        return vec![0.0; v.len()];
    }
    v.iter().map(|&x| (x as f64 / norm) as f32).collect()
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f64;
    for i in 0..n {
        acc += (a[i] as f64) * (b[i] as f64);
    }
    acc
}

/// Length-calibrated weighted MaxSim score over normalized query and document views (P2.4):
///
/// `sum_i (w_i * max_{j in doc.views} dot(norm(q_i), norm(d_j)) * d_j.weight) / sum_i w_i`.
pub fn maxsim_score(query: &MultiVectorQuery, doc: &MultiVectorDoc) -> f64 {
    if query.query_vecs.is_empty() || doc.views.is_empty() {
        return 0.0;
    }
    let norm_views: Vec<(f64, Vec<f32>)> = doc
        .views
        .iter()
        .filter(|d| d.weight.is_finite() && d.weight > 0.0 && !d.values.is_empty())
        .map(|d| (d.weight as f64, l2_normalize(&d.values)))
        .collect();
    if norm_views.is_empty() {
        return 0.0;
    }

    let mut weighted_sum = 0.0f64;
    let mut weight_total = 0.0f64;
    for (w, qv) in &query.query_vecs {
        if !w.is_finite() || *w <= 0.0 || qv.is_empty() {
            continue;
        }
        let qn = l2_normalize(qv);
        let mut best = f64::NEG_INFINITY;
        for (dw, dn) in &norm_views {
            if qn.len() != dn.len() {
                continue;
            }
            let s = dot_f64(&qn, dn) * (*dw);
            if s.is_finite() && s > best {
                best = s;
            }
        }
        if best.is_finite() {
            weighted_sum += (*w as f64) * best;
            weight_total += *w as f64;
        }
    }
    if weight_total <= 0.0 {
        0.0
    } else {
        weighted_sum / weight_total
    }
}

/// Rank a bounded pool of multi-vector documents using exact MaxSim, deduplicating
/// by parent `memory_id` (keeping the highest-scoring revision) and tie-breaking
/// deterministically by ascending `memory_id` (P2.4).
pub fn rank_multi_vector_pool(
    query: &MultiVectorQuery,
    pool: &[MultiVectorDoc],
    limit: usize,
) -> Vec<(i64, f64)> {
    if limit == 0 || pool.is_empty() {
        return Vec::new();
    }
    let mut best_by_id: BTreeMap<i64, f64> = BTreeMap::new();
    for doc in pool {
        let s = maxsim_score(query, doc);
        match best_by_id.get(&doc.memory_id) {
            Some(&prev) if prev >= s => {}
            _ => {
                best_by_id.insert(doc.memory_id, s);
            }
        }
    }
    let mut ranked: Vec<(i64, f64)> = best_by_id.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(limit);
    ranked
}

/// Compare single-vector cosine MRR against multi-vector MaxSim MRR and report
/// average storage footprint in bytes per document (P2.4).
pub fn compare_single_vs_multi_vector(
    docs: &[MultiVectorDoc],
    queries: &[(Vec<f32>, MultiVectorQuery, Vec<i64>)],
) -> MultiVectorEvalSummary {
    let doc_count = docs.len();
    let single_vec_bytes_per_doc = docs
        .iter()
        .map(|d| d.single_vec.len() * std::mem::size_of::<f32>())
        .sum::<usize>()
        .checked_div(doc_count)
        .unwrap_or(0);
    let multi_vec_bytes_per_doc = docs
        .iter()
        .map(|d| {
            d.views
                .iter()
                .map(|v| v.values.len() * std::mem::size_of::<f32>() + std::mem::size_of::<f32>())
                .sum::<usize>()
        })
        .sum::<usize>()
        .checked_div(doc_count)
        .unwrap_or(0);

    if doc_count == 0 || queries.is_empty() {
        return MultiVectorEvalSummary {
            doc_count,
            single_vec_bytes_per_doc,
            multi_vec_bytes_per_doc,
            single_mrr: 0.0,
            multi_mrr: 0.0,
        };
    }

    let mut single_rr_sum = 0.0f64;
    let mut multi_rr_sum = 0.0f64;
    for (single_q, multi_q, gold_ids) in queries {
        let gold: BTreeSet<i64> = gold_ids.iter().copied().collect();
        let qn = l2_normalize(single_q);

        let mut single_best: BTreeMap<i64, f64> = BTreeMap::new();
        for d in docs {
            let s = if !qn.is_empty() && qn.len() == d.single_vec.len() {
                dot_f64(&qn, &l2_normalize(&d.single_vec))
            } else {
                0.0
            };
            match single_best.get(&d.memory_id) {
                Some(&prev) if prev >= s => {}
                _ => {
                    single_best.insert(d.memory_id, s);
                }
            }
        }
        let mut single_ranked: Vec<(i64, f64)> = single_best.into_iter().collect();
        single_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if let Some((idx, _)) = single_ranked
            .iter()
            .enumerate()
            .find(|(_, (id, _))| gold.contains(id))
        {
            single_rr_sum += 1.0 / ((idx + 1) as f64);
        }

        let multi_ranked = rank_multi_vector_pool(multi_q, docs, docs.len());
        if let Some((idx, _)) = multi_ranked
            .iter()
            .enumerate()
            .find(|(_, (id, _))| gold.contains(id))
        {
            multi_rr_sum += 1.0 / ((idx + 1) as f64);
        }
    }

    let n = queries.len() as f64;
    MultiVectorEvalSummary {
        doc_count,
        single_vec_bytes_per_doc,
        multi_vec_bytes_per_doc,
        single_mrr: single_rr_sum / n,
        multi_mrr: multi_rr_sum / n,
    }
}
