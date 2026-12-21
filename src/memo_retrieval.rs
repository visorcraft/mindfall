use std::collections::{HashMap, VecDeque};

use serde::{Deserialize, Serialize};

/// Canonical key for exact speculative-retrieval memoization (P2.11).
///
/// A cached result is reusable *only* when every authorization, snapshot,
/// temporal, filter, fingerprint, and ranking field matches identically.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CanonicalRetrievalKey {
    pub tenant_id: i64,
    pub repo_id: Option<i64>,
    pub mode: String,
    pub normalized_query: String,
    pub snapshot_epoch: u64,
    pub as_of_ts: Option<i64>,
    pub symbol_prefix: Option<String>,
    pub embedder_fingerprint: String,
    pub ranking_version: u32,
}

/// Cached read-only retrieval payload returned on an exact key hit (P2.11).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoizedRetrievalResult {
    pub memory_ids: Vec<i64>,
    pub scores: Vec<f64>,
    pub xml: String,
}

/// Bounded exact-key memoization cache for overlapped read-only retrieval (P2.11).
#[derive(Debug, Clone)]
pub struct RetrievalMemoCache {
    capacity: usize,
    entries: HashMap<CanonicalRetrievalKey, MemoizedRetrievalResult>,
    order: VecDeque<CanonicalRetrievalKey>,
    hits: u64,
    misses: u64,
}

impl RetrievalMemoCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: HashMap::new(),
            order: VecDeque::new(),
            hits: 0,
            misses: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn hit_count(&self) -> u64 {
        self.hits
    }

    pub fn miss_count(&self) -> u64 {
        self.misses
    }

    pub fn get(&mut self, key: &CanonicalRetrievalKey) -> Option<MemoizedRetrievalResult> {
        if let Some(val) = self.entries.get(key) {
            self.hits += 1;
            Some(val.clone())
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(&mut self, key: CanonicalRetrievalKey, value: MemoizedRetrievalResult) {
        if self.capacity == 0 {
            return;
        }
        let key_for_evict = match self.entries.entry(key) {
            std::collections::hash_map::Entry::Occupied(mut e) => {
                e.insert(value);
                return;
            }
            std::collections::hash_map::Entry::Vacant(v) => v.key().clone(),
        };
        while self.entries.len() >= self.capacity {
            if let Some(evicted) = self.order.pop_front() {
                self.entries.remove(&evicted);
            } else {
                break;
            }
        }
        self.order.push_back(key_for_evict.clone());
        self.entries.insert(key_for_evict, value);
    }

    /// Drop every cached entry pinned below `min_epoch`.
    pub fn invalidate_below_epoch(&mut self, min_epoch: u64) -> usize {
        let before = self.entries.len();
        self.entries.retain(|k, _| k.snapshot_epoch >= min_epoch);
        self.order.retain(|k| k.snapshot_epoch >= min_epoch);
        before.saturating_sub(self.entries.len())
    }
}

/// Cost-benefit parameters for admitting a speculative retrieval branch (P2.11).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BranchAdmissionParams {
    pub match_prob: f64,
    pub expected_saved_ms: f64,
    pub wasted_cost_ms: f64,
    pub contention_cost_ms: f64,
}

/// Admit speculative branch `b` iff all inputs are finite, `0 <= p <= 1`, and
/// `p * T_saved > (1 - p) * C_wasted + C_contention` (P2.11).
pub fn should_admit_speculative_branch(p: &BranchAdmissionParams) -> bool {
    if !p.match_prob.is_finite()
        || !p.expected_saved_ms.is_finite()
        || !p.wasted_cost_ms.is_finite()
        || !p.contention_cost_ms.is_finite()
    {
        return false;
    }
    if !(0.0..=1.0).contains(&p.match_prob)
        || p.expected_saved_ms < 0.0
        || p.wasted_cost_ms < 0.0
        || p.contention_cost_ms < 0.0
    {
        return false;
    }
    p.match_prob * p.expected_saved_ms
        > (1.0 - p.match_prob) * p.wasted_cost_ms + p.contention_cost_ms
}
