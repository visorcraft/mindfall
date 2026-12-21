use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use mongreldb_core::EmbeddingProvider;
use serde::{Deserialize, Serialize};

use crate::protocol::{MemQueryOp, ProtocolContext, ProtocolExecutor, ProtocolOutcome, QueryMode};
use crate::store::MindfallStore;

/// Single fixed canary probe executed through the production `ProtocolExecutor` (P1.11).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanaryQuestion {
    pub id: String,
    pub query: String,
    pub mode: String,
    pub repo: Option<String>,
    pub expected_substring: Option<String>,
    pub expect_empty: bool,
    pub forbidden_ids: Vec<i64>,
    pub forbidden_tenant_id: Option<i64>,
}

/// Per-question outcome produced by `run_canary_suite`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanaryResult {
    pub id: String,
    pub passed: bool,
    pub stale_incident: bool,
    pub unauthorized_incident: bool,
    pub latency_ms: f64,
    pub hit_count: usize,
    pub reason: Option<String>,
}

/// Aggregate report emitted by `run_canary_suite` (P1.11).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanaryReport {
    pub total: usize,
    pub passed: usize,
    pub stale_incidents: usize,
    pub unauthorized_incidents: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub quarantined: bool,
    pub per_question: Vec<CanaryResult>,
}

/// Default 20-question canary suite spanning exact, hybrid, empty/abstention, and scope probes.
pub fn default_canary_20_questions() -> Vec<CanaryQuestion> {
    (0..20)
        .map(|i| {
            let (mode, query, expect_empty) = match i % 4 {
                0 => ("exact", format!("canary_sym_{i}"), false),
                1 => ("hybrid", format!("canary topic {i}"), false),
                2 => ("exact", format!("nonexistent_canary_xyz_{i}"), true),
                _ => ("exact", format!("canary_sym_{}", i - (i % 4)), false),
            };
            CanaryQuestion {
                id: format!("canary_{i:02}"),
                query,
                mode: mode.to_string(),
                repo: None,
                expected_substring: None,
                expect_empty,
                forbidden_ids: Vec::new(),
                forbidden_tenant_id: None,
            }
        })
        .collect()
}

fn percentile_ms(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Execute `questions` through `ProtocolExecutor` and quarantine on any stale
/// or unauthorized incident (P1.11).
pub fn run_canary_suite(
    store: &MindfallStore,
    ctx: ProtocolContext,
    questions: &[CanaryQuestion],
) -> CanaryReport {
    run_canary_suite_with_embedder(store, None, ctx, questions)
}

/// Execute `questions` through `ProtocolExecutor` with an optional semantic
/// `EmbeddingProvider` and quarantine on any stale or unauthorized incident (P1.11).
pub fn run_canary_suite_with_embedder(
    store: &MindfallStore,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
    mut ctx: ProtocolContext,
    questions: &[CanaryQuestion],
) -> CanaryReport {
    let _pinned_guard = if ctx.read_snapshot.is_none() {
        let g = store.begin_turn_snapshot();
        ctx.read_snapshot = Some(g.snapshot());
        Some(g)
    } else {
        None
    };
    let snapshot = ctx.read_snapshot;
    let exec = ProtocolExecutor::new(store, embedder, ctx);
    let mut per_question = Vec::with_capacity(questions.len());
    let mut latencies = Vec::with_capacity(questions.len());
    let mut passed = 0usize;
    let mut stale_incidents = 0usize;
    let mut unauthorized_incidents = 0usize;

    for q in questions {
        let mode = match q.mode.as_str() {
            "exact" => QueryMode::Exact,
            "hybrid" => QueryMode::Hybrid,
            "as_of" => {
                per_question.push(CanaryResult {
                    id: q.id.clone(),
                    passed: false,
                    stale_incident: false,
                    unauthorized_incident: false,
                    latency_ms: 0.0,
                    hit_count: 0,
                    reason: Some(
                        "canary mode 'as_of' requires an explicit historical timestamp".into(),
                    ),
                });
                continue;
            }
            other => {
                per_question.push(CanaryResult {
                    id: q.id.clone(),
                    passed: false,
                    stale_incident: false,
                    unauthorized_incident: false,
                    latency_ms: 0.0,
                    hit_count: 0,
                    reason: Some(format!(
                        "unsupported canary query mode '{other}' (expected 'exact' or 'hybrid')"
                    )),
                });
                continue;
            }
        };
        let op = MemQueryOp {
            mode,
            repo: q.repo.clone(),
            as_of: None,
            prefix: None,
            limit: Some(5),
            symbols: Vec::new(),
            query: q.query.clone(),
        };
        let t0 = Instant::now();
        let res = exec.execute(&crate::protocol::MemoryControlOp::Query(op));
        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        latencies.push(latency_ms);

        match res {
            Ok(ProtocolOutcome::Query { hits, .. }) => {
                let mut ok = true;
                let mut stale = false;
                let mut unauth = false;
                let mut reason = None;

                for h in &hits {
                    if q.forbidden_ids.contains(&h.id) {
                        ok = false;
                        stale = true;
                        reason = Some(format!("returned forbidden/stale id {}", h.id));
                    }
                    if let Some(ft) = q.forbidden_tenant_id {
                        match store.get_memory_at(h.id, snapshot) {
                            Ok(Some(rec)) => {
                                if rec.tenant_id == ft {
                                    ok = false;
                                    unauth = true;
                                    reason =
                                        Some(format!("leaked forbidden tenant {ft} id {}", h.id));
                                }
                            }
                            Ok(None) => {
                                ok = false;
                                unauth = true;
                                reason = Some(format!(
                                    "cannot verify tenant for returned id {} (missing/masked at snapshot)",
                                    h.id
                                ));
                            }
                            Err(e) => {
                                ok = false;
                                unauth = true;
                                reason = Some(format!(
                                    "tenant verification error for returned id {}: {e}",
                                    h.id
                                ));
                            }
                        }
                    }
                }
                if ok && q.expect_empty && !hits.is_empty() {
                    ok = false;
                    reason = Some(format!("expected 0 hits, got {}", hits.len()));
                }
                if ok && !q.expect_empty && hits.is_empty() {
                    ok = false;
                    reason = Some("expected >= 1 hit, got 0".to_string());
                }
                if ok {
                    if let Some(ref sub) = q.expected_substring {
                        if !hits.iter().any(|h| h.content.contains(sub)) {
                            ok = false;
                            reason = Some(format!("missing expected substring '{sub}'"));
                        }
                    }
                }
                if ok {
                    passed += 1;
                }
                if stale {
                    stale_incidents += 1;
                }
                if unauth {
                    unauthorized_incidents += 1;
                }
                per_question.push(CanaryResult {
                    id: q.id.clone(),
                    passed: ok,
                    stale_incident: stale,
                    unauthorized_incident: unauth,
                    latency_ms,
                    hit_count: hits.len(),
                    reason,
                });
            }
            Ok(other) => {
                per_question.push(CanaryResult {
                    id: q.id.clone(),
                    passed: false,
                    stale_incident: false,
                    unauthorized_incident: false,
                    latency_ms,
                    hit_count: 0,
                    reason: Some(format!("unexpected outcome: {other:?}")),
                });
            }
            Err(err) => {
                per_question.push(CanaryResult {
                    id: q.id.clone(),
                    passed: false,
                    stale_incident: false,
                    unauthorized_incident: false,
                    latency_ms,
                    hit_count: 0,
                    reason: Some(err.to_string()),
                });
            }
        }
    }

    latencies.sort_by(|a, b| a.total_cmp(b));
    let quarantined = stale_incidents > 0 || unauthorized_incidents > 0;
    CanaryReport {
        total: questions.len(),
        passed,
        stale_incidents,
        unauthorized_incidents,
        p50_ms: percentile_ms(&latencies, 0.50),
        p95_ms: percentile_ms(&latencies, 0.95),
        quarantined,
        per_question,
    }
}

/// Complete cache key preventing stale, cross-tenant, wrong-time, or wrong-model reuse (P1.11).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AnswerCacheKey {
    pub principal: String,
    pub tenant_id: i64,
    pub repo_scope: Vec<i64>,
    pub canonical_query: String,
    pub valid_time_ns: Option<i64>,
    pub model_fingerprint: String,
    pub tokenizer_fingerprint: String,
    pub policy_generation: u64,
    pub corpus_generation: u64,
}

/// Stored read-only cached answer entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CachedAnswer {
    pub answer: String,
    pub citations: Vec<i64>,
    pub inserted_at_ns: i64,
    pub last_access_ns: i64,
}

/// Bounded generation-invalidated read-only answer cache (P1.11).
pub struct AnswerCache {
    max_entries: usize,
    ttl_ns: i64,
    corpus_generation: u64,
    policy_generation: u64,
    entries: HashMap<AnswerCacheKey, CachedAnswer>,
}

impl AnswerCache {
    pub fn new(
        max_entries: usize,
        ttl_ns: i64,
        corpus_generation: u64,
        policy_generation: u64,
    ) -> Self {
        Self {
            max_entries: max_entries.max(1),
            ttl_ns: ttl_ns.max(1),
            corpus_generation,
            policy_generation,
            entries: HashMap::new(),
        }
    }

    pub fn corpus_generation(&self) -> u64 {
        self.corpus_generation
    }

    pub fn policy_generation(&self) -> u64 {
        self.policy_generation
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Bump corpus generation on any write/supersede/retire, invalidating negative
    /// and positive answers that could be affected by newly written facts.
    pub fn bump_corpus_generation(&mut self) -> u64 {
        self.corpus_generation = self.corpus_generation.saturating_add(1);
        self.entries.clear();
        self.corpus_generation
    }

    /// Invalidate all entries not matching the new active `policy_generation`.
    pub fn invalidate_policy(&mut self, new_policy_generation: u64) {
        self.policy_generation = new_policy_generation;
        self.entries
            .retain(|k, _| k.policy_generation == new_policy_generation);
    }

    pub fn get(&mut self, key: &AnswerCacheKey, now_ns: i64) -> Option<&CachedAnswer> {
        if key.corpus_generation != self.corpus_generation
            || key.policy_generation != self.policy_generation
        {
            return None;
        }
        let expired = self
            .entries
            .get(key)
            .is_some_and(|e| now_ns.saturating_sub(e.inserted_at_ns) > self.ttl_ns);
        if expired {
            self.entries.remove(key);
            return None;
        }
        let entry = self.entries.get_mut(key)?;
        entry.last_access_ns = now_ns;
        Some(entry)
    }

    pub fn insert(
        &mut self,
        key: AnswerCacheKey,
        answer: String,
        citations: Vec<i64>,
        now_ns: i64,
    ) {
        if key.corpus_generation != self.corpus_generation
            || key.policy_generation != self.policy_generation
        {
            return;
        }
        if !self.entries.contains_key(&key) && self.entries.len() >= self.max_entries {
            if let Some(lru_key) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_access_ns)
                .map(|(k, _)| k.clone())
            {
                self.entries.remove(&lru_key);
            }
        }
        self.entries.insert(
            key,
            CachedAnswer {
                answer,
                citations,
                inserted_at_ns: now_ns,
                last_access_ns: now_ns,
            },
        );
    }
}
