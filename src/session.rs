use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Server-side session key isolating state strictly by principal and conversation (P1.4).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SessionKey {
    pub principal: String,
    pub conversation_id: String,
}

/// Prefix checkpoint metadata. `pre_recall_digest` is deliberately kept `""` to
/// match TriPi's pre-recall checkpoint boundary contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixCheckpoint {
    pub pre_recall_digest: String,
    pub post_recall_digest: String,
    pub system_history_sha256: String,
    pub message_digests: Vec<String>,
    pub evidence_revisions: Vec<(i64, i64)>,
    pub model_fingerprint: String,
    pub policy_generation: u64,
    pub kv_tokens: usize,
}

/// Stored session state tracked by `SessionStore`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionEntry {
    pub key: SessionKey,
    pub turn_number: u64,
    pub last_access_ns: i64,
    pub checkpoint: PrefixCheckpoint,
}

/// Reuse decision emitted before executing an incoming HTTP turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReuseDecision {
    WarmHit {
        turn_number: u64,
        matched_prefix_messages: usize,
    },
    ColdMiss {
        reason: &'static str,
    },
}

/// Digest helper for canonicalizing `(role, content)` message histories.
pub fn hash_message_tuple(role: &str, content: &str) -> String {
    let mut h = Sha256::new();
    h.update(role.as_bytes());
    h.update([0u8]);
    h.update(content.as_bytes());
    let d = h.finalize();
    let mut out = String::with_capacity(64);
    for b in d {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

pub fn hash_digests(digests: &[String]) -> String {
    let mut h = Sha256::new();
    for d in digests {
        h.update(d.as_bytes());
        h.update(*b"\n");
    }
    let out_d = h.finalize();
    let mut out = String::with_capacity(64);
    for b in out_d {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Bounded in-process HTTP session store with TTL expiry, LRU eviction,
/// policy-generation invalidation, and strict principal isolation (P1.4).
pub struct SessionStore {
    max_sessions: usize,
    ttl_ns: i64,
    entries: HashMap<SessionKey, SessionEntry>,
}

impl SessionStore {
    pub fn new(max_sessions: usize, ttl_ns: i64) -> Self {
        Self {
            max_sessions: max_sessions.max(1),
            ttl_ns: ttl_ns.max(1),
            entries: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn evict_expired(&mut self, now_ns: i64) {
        let ttl = self.ttl_ns;
        self.entries
            .retain(|_, entry| now_ns.saturating_sub(entry.last_access_ns) <= ttl);
    }

    pub fn invalidate_policy_generation(&mut self, active_policy_generation: u64) {
        self.entries
            .retain(|_, entry| entry.checkpoint.policy_generation == active_policy_generation);
    }

    /// Evaluate whether the incoming turn can safely reuse the backend KV prefix
    /// checkpoint for `key`. Always returns `ColdMiss` on missing, expired,
    /// policy-mismatched, model-mismatched, or diverged-history sessions.
    pub fn prepare_turn(
        &mut self,
        key: &SessionKey,
        messages: &[(String, String)],
        model_fingerprint: &str,
        policy_generation: u64,
        now_ns: i64,
    ) -> ReuseDecision {
        self.evict_expired(now_ns);
        let Some(entry) = self.entries.get_mut(key) else {
            return ReuseDecision::ColdMiss {
                reason: "session_not_found",
            };
        };
        if entry.checkpoint.model_fingerprint != model_fingerprint {
            self.entries.remove(key);
            return ReuseDecision::ColdMiss {
                reason: "model_fingerprint_mismatch",
            };
        }
        if entry.checkpoint.policy_generation != policy_generation {
            self.entries.remove(key);
            return ReuseDecision::ColdMiss {
                reason: "policy_generation_mismatch",
            };
        }
        let prev_digests = &entry.checkpoint.message_digests;
        if messages.len() < prev_digests.len() {
            return ReuseDecision::ColdMiss {
                reason: "history_truncated_or_rewound",
            };
        }
        let mut matched = 0usize;
        for (idx, prev_d) in prev_digests.iter().enumerate() {
            let (role, content) = &messages[idx];
            if hash_message_tuple(role, content) == *prev_d {
                matched += 1;
            } else {
                break;
            }
        }
        if matched < prev_digests.len() {
            return ReuseDecision::ColdMiss {
                reason: "history_prefix_diverged",
            };
        }
        entry.last_access_ns = now_ns;
        ReuseDecision::WarmHit {
            turn_number: entry.turn_number.saturating_add(1),
            matched_prefix_messages: matched,
        }
    }

    /// Record completion of a turn and update/evict LRU session entries.
    #[allow(clippy::too_many_arguments)]
    pub fn record_turn_completion(
        &mut self,
        key: SessionKey,
        messages: &[(String, String)],
        evidence_revisions: Vec<(i64, i64)>,
        model_fingerprint: String,
        policy_generation: u64,
        kv_tokens: usize,
        now_ns: i64,
    ) -> u64 {
        self.evict_expired(now_ns);
        let next_turn = self
            .entries
            .get(&key)
            .map(|e| e.turn_number.saturating_add(1))
            .unwrap_or(1);

        if !self.entries.contains_key(&key) && self.entries.len() >= self.max_sessions {
            if let Some(lru_key) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_access_ns)
                .map(|(k, _)| k.clone())
            {
                self.entries.remove(&lru_key);
            }
        }

        let message_digests: Vec<String> = messages
            .iter()
            .map(|(r, c)| hash_message_tuple(r, c))
            .collect();
        let system_history_sha256 = hash_digests(&message_digests);
        let post_recall_digest = {
            let mut h = Sha256::new();
            h.update(system_history_sha256.as_bytes());
            for (id, rev) in &evidence_revisions {
                h.update(id.to_be_bytes());
                h.update(rev.to_be_bytes());
            }
            let d = h.finalize();
            let mut out = String::with_capacity(64);
            for b in d {
                out.push_str(&format!("{b:02x}"));
            }
            out
        };

        self.entries.insert(
            key.clone(),
            SessionEntry {
                key,
                turn_number: next_turn,
                last_access_ns: now_ns,
                checkpoint: PrefixCheckpoint {
                    // Preserved empty per TriPi pre-recall checkpoint boundary contract.
                    pre_recall_digest: String::new(),
                    post_recall_digest,
                    system_history_sha256,
                    message_digests,
                    evidence_revisions,
                    model_fingerprint,
                    policy_generation,
                    kv_tokens,
                },
            },
        );
        next_turn
    }
}
