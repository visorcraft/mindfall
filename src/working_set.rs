use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{MindfallError, Result};

/// Bounded-session working-set memory budget (P4.8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkingSetBudget {
    pub max_bytes: usize,
    pub max_entries: usize,
}

impl Default for WorkingSetBudget {
    fn default() -> Self {
        Self {
            max_bytes: 64 * 1024 * 1024,
            max_entries: 256,
        }
    }
}

/// Resident page/item tracked by the bounded-session working-set controller (P4.8).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkingSetEntry {
    pub key: String,
    pub size_bytes: usize,
    pub pin_count: u32,
    pub hotness_score: u64,
    pub last_access_seq: u64,
    pub tenant_id: u64,
}

/// Deterministic audit record emitted whenever an entry is evicted (P4.8).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkingSetEvictionEvent {
    pub evicted_key: String,
    pub freed_bytes: usize,
    pub reason: String,
    pub trigger_key: String,
    pub seq: u64,
}

/// Default upper bound on retained entries in `WorkingSetController::eviction_log`
/// so long-lived edge daemons cannot accumulate unbounded eviction audit history.
pub const DEFAULT_MAX_EVICTION_LOG_ENTRIES: usize = 1024;

/// Pin-aware bounded working-set controller with deterministic eviction audit log (P4.8).
#[derive(Debug, Clone)]
pub struct WorkingSetController {
    budget: WorkingSetBudget,
    entries: BTreeMap<String, WorkingSetEntry>,
    used_bytes: usize,
    seq: u64,
    eviction_log: Vec<WorkingSetEvictionEvent>,
    max_eviction_log_entries: usize,
    total_evictions: u64,
}

impl WorkingSetController {
    pub fn new(budget: WorkingSetBudget) -> Self {
        Self {
            budget,
            entries: BTreeMap::new(),
            used_bytes: 0,
            seq: 0,
            eviction_log: Vec::new(),
            max_eviction_log_entries: DEFAULT_MAX_EVICTION_LOG_ENTRIES,
            total_evictions: 0,
        }
    }

    pub fn with_max_eviction_log_entries(mut self, max_entries: usize) -> Self {
        self.max_eviction_log_entries = max_entries;
        if self.eviction_log.len() > max_entries {
            let overflow = self.eviction_log.len() - max_entries;
            self.eviction_log.drain(..overflow);
        }
        self
    }

    pub fn budget(&self) -> WorkingSetBudget {
        self.budget
    }

    pub fn total_evictions(&self) -> u64 {
        self.total_evictions
    }

    fn push_eviction_event(&mut self, ev: WorkingSetEvictionEvent) {
        self.total_evictions = self.total_evictions.saturating_add(1);
        if self.max_eviction_log_entries == 0 {
            return;
        }
        if self.eviction_log.len() >= self.max_eviction_log_entries {
            let overflow = self
                .eviction_log
                .len()
                .saturating_add(1)
                .saturating_sub(self.max_eviction_log_entries);
            self.eviction_log.drain(..overflow);
        }
        self.eviction_log.push(ev);
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&self, key: &str) -> Option<&WorkingSetEntry> {
        self.entries.get(key)
    }

    /// Return `(pinned_bytes, pinned_entries)` across all currently pinned entries
    /// excluding an optional key (used for strict atomic budget pre-checks).
    pub fn pinned_usage_excluding(&self, exclude_key: Option<&str>) -> (usize, usize) {
        let mut bytes = 0usize;
        let mut count = 0usize;
        for (k, e) in &self.entries {
            if e.pin_count > 0 && exclude_key.is_none_or(|ex| k.as_str() != ex) {
                bytes = bytes.saturating_add(e.size_bytes);
                count = count.saturating_add(1);
            }
        }
        (bytes, count)
    }

    pub fn eviction_log(&self) -> &[WorkingSetEvictionEvent] {
        &self.eviction_log
    }

    /// Increment active pin count for a resident entry.
    pub fn pin(&mut self, key: &str) -> Result<u32> {
        let entry = self
            .entries
            .get_mut(key)
            .ok_or_else(|| MindfallError::Protocol(format!("working set key not found: {key}")))?;
        entry.pin_count = entry.pin_count.saturating_add(1);
        self.seq = self.seq.saturating_add(1);
        entry.last_access_seq = self.seq;
        Ok(entry.pin_count)
    }

    /// Decrement active pin count for a resident entry (fails closed on underflow).
    pub fn unpin(&mut self, key: &str) -> Result<u32> {
        let entry = self
            .entries
            .get_mut(key)
            .ok_or_else(|| MindfallError::Protocol(format!("working set key not found: {key}")))?;
        if entry.pin_count == 0 {
            return Err(MindfallError::Protocol(format!(
                "cannot unpin entry with pin_count=0: {key}"
            )));
        }
        entry.pin_count -= 1;
        Ok(entry.pin_count)
    }

    /// Record a read/hit on an existing resident entry.
    pub fn touch(&mut self, key: &str, hotness_boost: u64) -> bool {
        let Some(entry) = self.entries.get_mut(key) else {
            return false;
        };
        self.seq = self.seq.saturating_add(1);
        entry.last_access_seq = self.seq;
        entry.hotness_score = entry.hotness_score.saturating_add(hotness_boost.max(1));
        true
    }

    /// Eagerly demote an unpinned resident entry to cold priority (`hotness_score = 0`,
    /// `last_access_seq = 0`) so it is evicted first under memory pressure (e.g. after a
    /// transactional hybrid-state branch checkpoint's 1-turn post-close hot-pin expires).
    ///
    /// Fails closed if the key is absent or still pinned (`pin_count > 0`).
    pub fn demote_to_cold(&mut self, key: &str) -> Result<()> {
        let entry = self
            .entries
            .get_mut(key)
            .ok_or_else(|| MindfallError::Protocol(format!("working set key not found: {key}")))?;
        if entry.pin_count > 0 {
            return Err(MindfallError::Protocol(format!(
                "cannot demote pinned working-set entry '{key}' (pin_count={})",
                entry.pin_count
            )));
        }
        entry.hotness_score = 0;
        entry.last_access_seq = 0;
        Ok(())
    }

    /// Admit or refresh an entry, deterministically evicting unpinned lowest-hotness /
    /// oldest entries until both byte and entry budgets hold. Fails closed if pinned
    /// entries prevent meeting the budget without mutating state.
    pub fn admit(
        &mut self,
        key: impl Into<String>,
        size_bytes: usize,
        tenant_id: u64,
        initial_hotness: u64,
        pinned: bool,
    ) -> Result<Vec<WorkingSetEvictionEvent>> {
        let key = key.into();
        if size_bytes > self.budget.max_bytes || self.budget.max_entries == 0 {
            return Err(MindfallError::Protocol(format!(
                "entry '{key}' ({size_bytes} B) exceeds working-set budget ({} B, max_entries={})",
                self.budget.max_bytes, self.budget.max_entries
            )));
        }

        let prev_size = self.entries.get(&key).map(|e| e.size_bytes).unwrap_or(0);
        let prev_entries = if self.entries.contains_key(&key) {
            self.entries.len()
        } else {
            self.entries.len() + 1
        };
        let target_bytes = self
            .used_bytes
            .saturating_sub(prev_size)
            .checked_add(size_bytes)
            .ok_or_else(|| {
                MindfallError::Protocol("working-set byte accounting overflow".into())
            })?;

        // Build deterministic eviction candidate order over unpinned, non-target keys:
        // lowest hotness -> oldest access seq -> lexicographic key.
        let mut candidates: Vec<(u64, u64, String, usize)> = self
            .entries
            .values()
            .filter(|e| e.key != key && e.pin_count == 0)
            .map(|e| {
                (
                    e.hotness_score,
                    e.last_access_seq,
                    e.key.clone(),
                    e.size_bytes,
                )
            })
            .collect();
        candidates.sort();

        let mut projected_bytes = target_bytes;
        let mut projected_entries = prev_entries;
        let mut to_evict: Vec<(String, usize, String)> = Vec::new();
        for (_, _, ck, csize) in candidates {
            if projected_bytes <= self.budget.max_bytes
                && projected_entries <= self.budget.max_entries
            {
                break;
            }
            let reason = if projected_bytes > self.budget.max_bytes {
                "byte_budget".to_string()
            } else {
                "entry_budget".to_string()
            };
            projected_bytes = projected_bytes.saturating_sub(csize);
            projected_entries = projected_entries.saturating_sub(1);
            to_evict.push((ck, csize, reason));
        }

        if projected_bytes > self.budget.max_bytes || projected_entries > self.budget.max_entries {
            return Err(MindfallError::Protocol(format!(
                "cannot admit '{key}': pinned entries block budget (need {projected_bytes} B / {projected_entries} entries)"
            )));
        }

        // Apply evictions atomically after feasibility check succeeds.
        self.seq = self.seq.saturating_add(1);
        let op_seq = self.seq;
        let mut emitted = Vec::with_capacity(to_evict.len());
        for (ek, freed, reason) in to_evict {
            self.entries.remove(&ek);
            self.used_bytes = self.used_bytes.saturating_sub(freed);
            let ev = WorkingSetEvictionEvent {
                evicted_key: ek,
                freed_bytes: freed,
                reason,
                trigger_key: key.clone(),
                seq: op_seq,
            };
            self.push_eviction_event(ev.clone());
            emitted.push(ev);
        }

        let prev_pin = self.entries.get(&key).map(|e| e.pin_count).unwrap_or(0);
        let new_pin = if pinned {
            prev_pin.saturating_add(1)
        } else {
            prev_pin
        };
        self.used_bytes = self.used_bytes.saturating_sub(prev_size) + size_bytes;
        self.entries.insert(
            key.clone(),
            WorkingSetEntry {
                key,
                size_bytes,
                pin_count: new_pin,
                hotness_score: initial_hotness,
                last_access_seq: op_seq,
                tenant_id,
            },
        );
        Ok(emitted)
    }

    /// Remove a single unpinned entry by key and record an eviction audit event.
    /// Returns `Ok(None)` if the key is absent; fails closed if the entry is pinned.
    pub fn remove(&mut self, key: &str, reason: &str) -> Result<Option<WorkingSetEvictionEvent>> {
        let Some(entry) = self.entries.get(key) else {
            return Ok(None);
        };
        if entry.pin_count > 0 {
            return Err(MindfallError::Protocol(format!(
                "cannot remove pinned working-set entry '{key}' (pin_count={})",
                entry.pin_count
            )));
        }
        let removed = self.entries.remove(key).ok_or_else(|| {
            MindfallError::Protocol(format!("working set key disappeared: {key}"))
        })?;
        self.used_bytes = self.used_bytes.saturating_sub(removed.size_bytes);
        self.seq = self.seq.saturating_add(1);
        let ev = WorkingSetEvictionEvent {
            evicted_key: removed.key,
            freed_bytes: removed.size_bytes,
            reason: reason.to_string(),
            trigger_key: format!("remove:{key}"),
            seq: self.seq,
        };
        self.push_eviction_event(ev.clone());
        Ok(Some(ev))
    }

    /// Purge all entries owned by a tenant (fails closed if any remain pinned).
    pub fn purge_tenant(&mut self, tenant_id: u64) -> Result<usize> {
        let pinned = self
            .entries
            .values()
            .filter(|e| e.tenant_id == tenant_id && e.pin_count > 0)
            .count();
        if pinned > 0 {
            return Err(MindfallError::Protocol(format!(
                "cannot purge tenant {tenant_id}: {pinned} pinned working-set entries active"
            )));
        }
        let keys: Vec<String> = self
            .entries
            .values()
            .filter(|e| e.tenant_id == tenant_id)
            .map(|e| e.key.clone())
            .collect();
        self.seq = self.seq.saturating_add(1);
        let op_seq = self.seq;
        for k in &keys {
            if let Some(removed) = self.entries.remove(k) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.size_bytes);
                self.push_eviction_event(WorkingSetEvictionEvent {
                    evicted_key: k.clone(),
                    freed_bytes: removed.size_bytes,
                    reason: "tenant_purge".to_string(),
                    trigger_key: format!("tenant:{tenant_id}"),
                    seq: op_seq,
                });
            }
        }
        Ok(keys.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eviction_log_is_bounded_and_retains_latest_events() {
        let mut ws = WorkingSetController::new(WorkingSetBudget {
            max_bytes: 1024,
            max_entries: 2,
        })
        .with_max_eviction_log_entries(16);
        for i in 0..200u64 {
            ws.admit(format!("k{i}"), 16, 1, 1, false).unwrap();
        }
        assert_eq!(ws.len(), 2);
        assert_eq!(ws.total_evictions(), 198);
        assert_eq!(ws.eviction_log().len(), 16);
        assert_eq!(ws.eviction_log().last().unwrap().trigger_key, "k199");
        assert!(ws.eviction_log().first().unwrap().seq < ws.eviction_log().last().unwrap().seq);
    }

    #[test]
    fn demote_to_cold_refuses_pinned_and_evicts_first_when_unpinned() {
        let mut ws = WorkingSetController::new(WorkingSetBudget {
            max_bytes: 64,
            max_entries: 3,
        });
        ws.admit("warm_old", 16, 1, 10, false).unwrap();
        ws.admit("branch_ckpt", 16, 1, 100, true).unwrap();
        ws.admit("warm_new", 16, 1, 20, false).unwrap();

        // Still pinned -> demote must fail closed.
        assert!(ws.demote_to_cold("branch_ckpt").is_err());

        // Unpin then demote to cold -> becomes first eviction victim despite higher prior hotness.
        assert_eq!(ws.unpin("branch_ckpt").unwrap(), 0);
        ws.demote_to_cold("branch_ckpt").unwrap();
        let evs = ws.admit("incoming", 32, 1, 5, false).unwrap();
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].evicted_key, "branch_ckpt");
        assert!(ws.get("branch_ckpt").is_none());
        assert!(ws.get("warm_old").is_some());
        assert!(ws.get("warm_new").is_some());
    }
}
