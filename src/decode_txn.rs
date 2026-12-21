use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::contracts::BoltTopologyContract;
use crate::error::{MindfallError, Result};

/// Distinguishes lossless speculative verification from explicit forced literal insertion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BranchKind {
    LosslessSpeculative,
    ForcedLiteralCopy,
}

/// Logical representation of a single KV ring slot entry for rollback verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RingEntry {
    pub abs_pos: u64,
    pub value_hash: u64,
}

/// Undo entry capturing the exact overwritten slot prior to a ring write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingSlotUndo {
    pub is_global: bool,
    pub slot: usize,
    pub prev: Option<RingEntry>,
}

/// Complete committed decode state including bounded local and global KV rings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeState {
    pub tokens: Vec<u32>,
    pub abs_pos: u64,
    pub local_ring: Vec<Option<RingEntry>>,
    pub global_ring: Vec<Option<RingEntry>>,
    pub global_sink_rows: usize,
    pub global_nonsink_rows: usize,
    pub hidden_checksum: u64,
    pub drafter_cursor: u64,
    pub accepted_tokens: u64,
    pub grammar_state: u64,
    pub evidence_trie_node: u64,
    pub partial_utf8: Vec<u8>,
    pub page_leases: BTreeSet<String>,
    pub pending_citations: Vec<i64>,
    pub pending_mutations: Vec<String>,
    pub output_buffer: String,
}

impl DecodeState {
    pub fn new(
        local_ring_rows: usize,
        global_ring_rows: usize,
        global_sink_rows: usize,
        global_nonsink_rows: usize,
    ) -> Self {
        Self {
            tokens: Vec::new(),
            abs_pos: 0,
            local_ring: vec![None; local_ring_rows],
            global_ring: vec![None; global_ring_rows],
            global_sink_rows,
            global_nonsink_rows,
            hidden_checksum: 0,
            drafter_cursor: 0,
            accepted_tokens: 0,
            grammar_state: 0,
            evidence_trie_node: 0,
            partial_utf8: Vec::new(),
            page_leases: BTreeSet::new(),
            pending_citations: Vec::new(),
            pending_mutations: Vec::new(),
            output_buffer: String::new(),
        }
    }

    pub fn new_bolt_default() -> Self {
        let t = BoltTopologyContract::bolt_e4b_tnpu0004();
        Self::new(
            t.local_ring_rows,
            t.global_ring_rows,
            t.global_sink_rows,
            t.global_nonsink_rows,
        )
    }

    pub fn local_slot(&self, pos: u64) -> usize {
        (pos as usize) % self.local_ring.len()
    }

    pub fn global_slot(&self, pos: u64) -> usize {
        let sinks = self.global_sink_rows;
        let nonsinks = self.global_nonsink_rows;
        let p = pos as usize;
        if p < sinks || nonsinks == 0 {
            p.min(self.global_ring.len().saturating_sub(1))
        } else {
            sinks + ((p - sinks) % nonsinks)
        }
    }
}

/// Snapshot metadata returned by `begin_branch`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeCheckpoint {
    pub branch_id: u64,
    pub kind: BranchKind,
    pub start_abs_pos: u64,
    pub start_tokens_len: usize,
    pub start_hidden_checksum: u64,
    pub start_drafter_cursor: u64,
    pub start_accepted_tokens: u64,
    pub start_grammar_state: u64,
    pub start_evidence_trie_node: u64,
    pub start_output_len: usize,
    pub start_citations_len: usize,
    pub start_mutations_len: usize,
    pub start_partial_utf8: Vec<u8>,
}

/// Published event emitted strictly for committed prefixes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommittedEvent {
    pub branch_id: u64,
    pub kind: BranchKind,
    pub committed_tokens: Vec<u32>,
    pub committed_citations: Vec<i64>,
    pub committed_mutations: Vec<String>,
}

#[derive(Debug, Clone)]
struct StepUndo {
    local_undo: RingSlotUndo,
    global_undo: RingSlotUndo,
    prev_abs_pos: u64,
    prev_hidden_checksum: u64,
    prev_drafter_cursor: u64,
    prev_accepted_tokens: u64,
    prev_grammar_state: u64,
    prev_evidence_trie_node: u64,
    prev_output_len: usize,
    prev_citations_len: usize,
    prev_mutations_len: usize,
    prev_partial_utf8: Vec<u8>,
    added_leases: Vec<String>,
}

#[derive(Debug, Clone)]
struct ActiveBranch {
    checkpoint: DecodeCheckpoint,
    memory_enabled: bool,
    steps: Vec<StepUndo>,
    pre_step_leases: Vec<String>,
    pre_step_citations: Vec<i64>,
    pre_step_mutations: Vec<String>,
    pre_step_partial_utf8: Option<Vec<u8>>,
}

/// Transactional decode manager guaranteeing bit-exact rollback across bounded KV
/// ring wraparound, staged citations, mutations, page leases, and partial UTF-8.
pub struct DecodeTransactionManager {
    state: DecodeState,
    active: Option<ActiveBranch>,
    committed_events: Vec<CommittedEvent>,
}

impl DecodeTransactionManager {
    pub fn new(state: DecodeState) -> Self {
        Self {
            state,
            active: None,
            committed_events: Vec::new(),
        }
    }

    pub fn state(&self) -> &DecodeState {
        &self.state
    }

    pub fn committed_events(&self) -> &[CommittedEvent] {
        &self.committed_events
    }

    pub fn has_active_branch(&self) -> bool {
        self.active.is_some()
    }

    pub fn begin_branch(
        &mut self,
        kind: BranchKind,
        branch_id: u64,
        memory_enabled: bool,
    ) -> Result<DecodeCheckpoint> {
        if self.active.is_some() {
            return Err(MindfallError::Runtime(
                "nested decode branch is not supported; commit or rollback active branch first"
                    .to_string(),
            ));
        }
        let cp = DecodeCheckpoint {
            branch_id,
            kind,
            start_abs_pos: self.state.abs_pos,
            start_tokens_len: self.state.tokens.len(),
            start_hidden_checksum: self.state.hidden_checksum,
            start_drafter_cursor: self.state.drafter_cursor,
            start_accepted_tokens: self.state.accepted_tokens,
            start_grammar_state: self.state.grammar_state,
            start_evidence_trie_node: self.state.evidence_trie_node,
            start_output_len: self.state.output_buffer.len(),
            start_citations_len: self.state.pending_citations.len(),
            start_mutations_len: self.state.pending_mutations.len(),
            start_partial_utf8: self.state.partial_utf8.clone(),
        };
        self.active = Some(ActiveBranch {
            checkpoint: cp.clone(),
            memory_enabled,
            steps: Vec::new(),
            pre_step_leases: Vec::new(),
            pre_step_citations: Vec::new(),
            pre_step_mutations: Vec::new(),
            pre_step_partial_utf8: None,
        });
        Ok(cp)
    }

    pub fn stage_citation(&mut self, memory_id: i64) -> Result<()> {
        let br = self
            .active
            .as_mut()
            .ok_or_else(|| MindfallError::Runtime("no active decode branch".to_string()))?;
        if !br.memory_enabled {
            return Err(MindfallError::Validation(
                "cannot stage citation when memory is disabled".to_string(),
            ));
        }
        self.state.pending_citations.push(memory_id);
        br.pre_step_citations.push(memory_id);
        Ok(())
    }

    pub fn stage_mutation(&mut self, desc: impl Into<String>) -> Result<()> {
        let br = self
            .active
            .as_mut()
            .ok_or_else(|| MindfallError::Runtime("no active decode branch".to_string()))?;
        if !br.memory_enabled {
            return Err(MindfallError::Validation(
                "cannot stage mutation when memory is disabled".to_string(),
            ));
        }
        let d = desc.into();
        self.state.pending_mutations.push(d.clone());
        br.pre_step_mutations.push(d);
        Ok(())
    }

    pub fn stage_page_lease(&mut self, lease_id: impl Into<String>) -> Result<()> {
        let br = self
            .active
            .as_mut()
            .ok_or_else(|| MindfallError::Runtime("no active decode branch".to_string()))?;
        if !br.memory_enabled {
            return Err(MindfallError::Validation(
                "cannot stage page lease when memory is disabled".to_string(),
            ));
        }
        let lid = lease_id.into();
        if self.state.page_leases.insert(lid.clone()) {
            br.pre_step_leases.push(lid);
        }
        Ok(())
    }

    pub fn stage_partial_utf8(&mut self, bytes: &[u8]) -> Result<()> {
        let br = self
            .active
            .as_mut()
            .ok_or_else(|| MindfallError::Runtime("no active decode branch".to_string()))?;
        if br.pre_step_partial_utf8.is_none() {
            br.pre_step_partial_utf8 = Some(self.state.partial_utf8.clone());
        }
        self.state.partial_utf8 = bytes.to_vec();
        Ok(())
    }

    pub fn propose_token(
        &mut self,
        token_id: u32,
        kv_value_hash: u64,
        text_fragment: &str,
        new_hidden_checksum: u64,
        new_grammar_state: u64,
        new_trie_node: u64,
    ) -> Result<()> {
        let br = self
            .active
            .as_mut()
            .ok_or_else(|| MindfallError::Runtime("no active decode branch".to_string()))?;

        let pos = self.state.abs_pos;
        let local_slot = self.state.local_slot(pos);
        let global_slot = self.state.global_slot(pos);
        let entry = RingEntry {
            abs_pos: pos,
            value_hash: kv_value_hash,
        };
        let local_undo = RingSlotUndo {
            is_global: false,
            slot: local_slot,
            prev: self.state.local_ring[local_slot],
        };
        let global_undo = RingSlotUndo {
            is_global: true,
            slot: global_slot,
            prev: self.state.global_ring[global_slot],
        };

        let pending_cites = std::mem::take(&mut br.pre_step_citations);
        let pending_muts = std::mem::take(&mut br.pre_step_mutations);
        let prev_citations_len = self
            .state
            .pending_citations
            .len()
            .saturating_sub(pending_cites.len());
        let prev_mutations_len = self
            .state
            .pending_mutations
            .len()
            .saturating_sub(pending_muts.len());
        let prev_partial = br
            .pre_step_partial_utf8
            .take()
            .unwrap_or_else(|| self.state.partial_utf8.clone());
        let added_leases = std::mem::take(&mut br.pre_step_leases);

        let step = StepUndo {
            local_undo,
            global_undo,
            prev_abs_pos: pos,
            prev_hidden_checksum: self.state.hidden_checksum,
            prev_drafter_cursor: self.state.drafter_cursor,
            prev_accepted_tokens: self.state.accepted_tokens,
            prev_grammar_state: self.state.grammar_state,
            prev_evidence_trie_node: self.state.evidence_trie_node,
            prev_output_len: self.state.output_buffer.len(),
            prev_citations_len,
            prev_mutations_len,
            prev_partial_utf8: prev_partial,
            added_leases,
        };

        self.state.local_ring[local_slot] = Some(entry);
        self.state.global_ring[global_slot] = Some(entry);
        self.state.tokens.push(token_id);
        self.state.abs_pos = pos.saturating_add(1);
        self.state.hidden_checksum = new_hidden_checksum;
        self.state.drafter_cursor = self.state.drafter_cursor.saturating_add(1);
        self.state.accepted_tokens = self.state.accepted_tokens.saturating_add(1);
        self.state.grammar_state = new_grammar_state;
        self.state.evidence_trie_node = new_trie_node;
        self.state.output_buffer.push_str(text_fragment);
        br.steps.push(step);
        Ok(())
    }

    fn undo_step(state: &mut DecodeState, step: StepUndo) {
        state.local_ring[step.local_undo.slot] = step.local_undo.prev;
        state.global_ring[step.global_undo.slot] = step.global_undo.prev;
        state.tokens.pop();
        state.abs_pos = step.prev_abs_pos;
        state.hidden_checksum = step.prev_hidden_checksum;
        state.drafter_cursor = step.prev_drafter_cursor;
        state.accepted_tokens = step.prev_accepted_tokens;
        state.grammar_state = step.prev_grammar_state;
        state.evidence_trie_node = step.prev_evidence_trie_node;
        state.output_buffer.truncate(step.prev_output_len);
        state.pending_citations.truncate(step.prev_citations_len);
        state.pending_mutations.truncate(step.prev_mutations_len);
        state.partial_utf8 = step.prev_partial_utf8;
        for lid in step.added_leases {
            state.page_leases.remove(&lid);
        }
    }

    fn discard_unattached_staging(state: &mut DecodeState, br: &mut ActiveBranch) {
        let trailing_cites = std::mem::take(&mut br.pre_step_citations);
        let new_c = state
            .pending_citations
            .len()
            .saturating_sub(trailing_cites.len());
        state.pending_citations.truncate(new_c);

        let trailing_muts = std::mem::take(&mut br.pre_step_mutations);
        let new_m = state
            .pending_mutations
            .len()
            .saturating_sub(trailing_muts.len());
        state.pending_mutations.truncate(new_m);

        for lid in std::mem::take(&mut br.pre_step_leases) {
            state.page_leases.remove(&lid);
        }
        if let Some(prev_utf8) = br.pre_step_partial_utf8.take() {
            state.partial_utf8 = prev_utf8;
        }
    }

    /// Commit the first `accepted_count` proposed tokens and roll back the rejected suffix
    /// bit-for-bit, publishing events strictly for the accepted prefix.
    pub fn commit_prefix(&mut self, accepted_count: usize) -> Result<usize> {
        let mut br = self
            .active
            .take()
            .ok_or_else(|| MindfallError::Runtime("no active decode branch".to_string()))?;
        if accepted_count > br.steps.len() {
            let max_ok = br.steps.len();
            self.active = Some(br);
            return Err(MindfallError::Validation(format!(
                "accepted_count {accepted_count} exceeds proposed steps {max_ok}"
            )));
        }
        Self::discard_unattached_staging(&mut self.state, &mut br);
        while br.steps.len() > accepted_count {
            if let Some(step) = br.steps.pop() {
                Self::undo_step(&mut self.state, step);
            }
        }
        if accepted_count > 0 {
            let cp = &br.checkpoint;
            let committed_tokens = self.state.tokens[cp.start_tokens_len..].to_vec();
            let committed_citations =
                self.state.pending_citations[cp.start_citations_len..].to_vec();
            let committed_mutations =
                self.state.pending_mutations[cp.start_mutations_len..].to_vec();
            self.committed_events.push(CommittedEvent {
                branch_id: cp.branch_id,
                kind: cp.kind,
                committed_tokens,
                committed_citations,
                committed_mutations,
            });
        }
        Ok(accepted_count)
    }

    /// Roll back the entire active branch, restoring all overwritten ring slots and staged
    /// state bit-for-bit with zero emitted events.
    pub fn rollback(&mut self) -> Result<()> {
        let mut br = self
            .active
            .take()
            .ok_or_else(|| MindfallError::Runtime("no active decode branch".to_string()))?;
        Self::discard_unattached_staging(&mut self.state, &mut br);
        while let Some(step) = br.steps.pop() {
            Self::undo_step(&mut self.state, step);
        }
        let cp = br.checkpoint;
        self.state.abs_pos = cp.start_abs_pos;
        self.state.tokens.truncate(cp.start_tokens_len);
        self.state.hidden_checksum = cp.start_hidden_checksum;
        self.state.drafter_cursor = cp.start_drafter_cursor;
        self.state.accepted_tokens = cp.start_accepted_tokens;
        self.state.grammar_state = cp.start_grammar_state;
        self.state.evidence_trie_node = cp.start_evidence_trie_node;
        self.state.output_buffer.truncate(cp.start_output_len);
        self.state
            .pending_citations
            .truncate(cp.start_citations_len);
        self.state
            .pending_mutations
            .truncate(cp.start_mutations_len);
        self.state.partial_utf8 = cp.start_partial_utf8;
        Ok(())
    }
}
