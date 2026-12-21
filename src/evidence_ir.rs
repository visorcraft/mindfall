use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// Single authorized evidence span with exact byte coordinates and token IDs (P2.6).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceSpan {
    pub memory_id: i64,
    pub revision_ts: i64,
    pub repo_id: i64,
    pub symbol_path: String,
    pub byte_range: (usize, usize),
    pub text: String,
    pub token_ids: Vec<u32>,
}

/// Typed turn-level Evidence Intermediate Representation (P2.6).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceIr {
    pub turn_id: String,
    pub snapshot_epoch: u64,
    pub spans: Vec<EvidenceSpan>,
}

impl EvidenceIr {
    pub fn new(turn_id: impl Into<String>, snapshot_epoch: u64) -> Self {
        Self {
            turn_id: turn_id.into(),
            snapshot_epoch,
            spans: Vec::new(),
        }
    }

    pub fn push_span(&mut self, span: EvidenceSpan) {
        self.spans.push(span);
    }

    pub fn build_trie(&self) -> EvidenceTrie {
        EvidenceTrie::from_spans(&self.spans)
    }
}

#[derive(Debug, Clone, Default)]
struct TrieNode {
    children: BTreeMap<u32, usize>,
    is_terminal: bool,
    /// Memory IDs whose authorized span passes through or terminates at this node.
    memory_ids: Vec<i64>,
    /// Memory IDs that terminate strictly at this node.
    terminal_memory_ids: Vec<i64>,
}

/// Saved cursor state enabling transactional rollback during constrained decoding (P2.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrieCheckpoint {
    node: usize,
}

/// Deterministic token-ID trie built strictly from authorized `EvidenceSpan`s (P2.6).
#[derive(Debug, Clone)]
pub struct EvidenceTrie {
    nodes: Vec<TrieNode>,
}

impl EvidenceTrie {
    pub fn from_spans(spans: &[EvidenceSpan]) -> Self {
        let mut trie = Self {
            nodes: vec![TrieNode::default()],
        };
        for span in spans {
            if span.token_ids.is_empty() {
                continue;
            }
            trie.insert(&span.token_ids, span.memory_id);
        }
        trie
    }

    pub fn insert(&mut self, token_ids: &[u32], memory_id: i64) {
        let mut cur = 0usize;
        if !self.nodes[cur].memory_ids.contains(&memory_id) {
            self.nodes[cur].memory_ids.push(memory_id);
        }
        for &tok in token_ids {
            let next = if let Some(&existing) = self.nodes[cur].children.get(&tok) {
                existing
            } else {
                let idx = self.nodes.len();
                self.nodes.push(TrieNode::default());
                self.nodes[cur].children.insert(tok, idx);
                idx
            };
            if !self.nodes[next].memory_ids.contains(&memory_id) {
                self.nodes[next].memory_ids.push(memory_id);
            }
            cur = next;
        }
        self.nodes[cur].is_terminal = true;
        if !self.nodes[cur].terminal_memory_ids.contains(&memory_id) {
            self.nodes[cur].terminal_memory_ids.push(memory_id);
        }
    }

    pub fn root(&self) -> usize {
        0
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn checkpoint(&self, cursor: usize) -> TrieCheckpoint {
        TrieCheckpoint {
            node: cursor.min(self.nodes.len().saturating_sub(1)),
        }
    }

    pub fn restore(&self, cp: TrieCheckpoint) -> usize {
        cp.node.min(self.nodes.len().saturating_sub(1))
    }

    /// Return the sorted list of authorized next token IDs reachable from `cursor`.
    pub fn allowed_next_tokens(&self, cursor: usize) -> Vec<u32> {
        let Some(node) = self.nodes.get(cursor) else {
            return Vec::new();
        };
        node.children.keys().copied().collect()
    }

    /// Advance `cursor` by `token` iff `token` is permitted by an authorized evidence span.
    pub fn step(&self, cursor: usize, token: u32) -> Option<usize> {
        self.nodes.get(cursor)?.children.get(&token).copied()
    }

    pub fn is_terminal(&self, cursor: usize) -> bool {
        self.nodes.get(cursor).is_some_and(|n| n.is_terminal)
    }

    pub fn matching_memory_ids(&self, cursor: usize) -> &[i64] {
        self.nodes
            .get(cursor)
            .map(|n| n.memory_ids.as_slice())
            .unwrap_or(&[])
    }

    pub fn terminal_memory_ids(&self, cursor: usize) -> &[i64] {
        self.nodes
            .get(cursor)
            .map(|n| n.terminal_memory_ids.as_slice())
            .unwrap_or(&[])
    }

    /// Verify that an entire candidate token sequence exists as a terminal path in the trie
    /// and return its attributed memory IDs.
    pub fn validate_span(&self, token_ids: &[u32]) -> Option<Vec<i64>> {
        if token_ids.is_empty() {
            return None;
        }
        let mut cur = self.root();
        for &tok in token_ids {
            cur = self.step(cur, tok)?;
        }
        if !self.is_terminal(cur) {
            return None;
        }
        let ids: BTreeSet<i64> = self.terminal_memory_ids(cur).iter().copied().collect();
        Some(ids.into_iter().collect())
    }
}
