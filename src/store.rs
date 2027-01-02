use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use mongreldb_core::query::{
    Condition, Fusion, NamedRetriever, Query, Rerank, Retriever, SearchHit, SearchRequest,
    SetMember, VectorMetric,
};
use mongreldb_core::retention::OwnedSnapshotGuard;
use mongreldb_core::schema::{AnnQuantization, ColumnFlags, TypeId};
use mongreldb_core::{
    Database, EmbeddingProvider, GeneratedEmbeddingSpec, OpenOptions as MongrelOpenOptions, Row,
    RowId, Snapshot, UpsertAction, UpsertActionKind, Value,
};
use serde::{Deserialize, Serialize};

use crate::contracts::EmbedderFingerprint;
use crate::error::{MindfallError, Result};

/// Filename inside the store root storing the persisted `EmbedderFingerprint` (P0.5).
pub const EMBEDDER_FP_FILENAME: &str = "_mindfall_embedder_fp.json";

/// Filename inside the store root storing the durable memory ID high-water lease (P1.1).
pub const ID_SEQ_FILENAME: &str = "_mindfall_id_seq.json";

const ID_LEASE_STRIDE: i64 = 64;
const DEFAULT_HISTORY_RETENTION_EPOCHS: u64 = 256;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct IdSequenceState {
    next_id: i64,
    allocated_until: i64,
}

/// Owned MVCC read snapshot pinned for the duration of a turn (P1.2).
pub struct TurnSnapshot {
    snapshot: Snapshot,
    _guard: OwnedSnapshotGuard,
}

impl TurnSnapshot {
    pub fn snapshot(&self) -> Snapshot {
        self.snapshot
    }

    pub fn epoch(&self) -> u64 {
        self.snapshot.epoch.0
    }
}
use crate::schema::{
    edge_col, kv_inv_col, kv_invalidation_outbox_schema, mem_col, memories_schema,
    memories_schema_with_options, memory_edges_schema, memory_stats_schema, outbox_col,
    recall_telemetry_schema, repo_col, repos_schema, stats_col, turn_outbox_schema,
    KV_INVALIDATION_OUTBOX_TABLE, MEMORIES_TABLE, MEMORY_EDGES_TABLE, MEMORY_STATS_TABLE,
    RECALL_TELEMETRY_TABLE, REPOS_TABLE, TURN_OUTBOX_TABLE, VALID_OPEN_END,
};
use crate::tokenizer::shingle_members;

/// Ordered trust ring for stored memories. Lower-ranked writers cannot supersede,
/// retire, consolidate, or forge higher-ranked memories.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[repr(i64)]
pub enum MemoryTrustRing {
    ExternalUntrusted = 10,
    SandboxedTool = 20,
    VerifiedLocalTool = 30,
    #[default]
    AssistantDerived = 40,
    UserAsserted = 50,
}

impl MemoryTrustRing {
    pub fn rank(self) -> i64 {
        self as i64
    }

    pub fn from_rank(rank: i64) -> Option<Self> {
        match rank {
            10 => Some(Self::ExternalUntrusted),
            20 => Some(Self::SandboxedTool),
            30 => Some(Self::VerifiedLocalTool),
            40 => Some(Self::AssistantDerived),
            50 => Some(Self::UserAsserted),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ExternalUntrusted => "external_untrusted",
            Self::SandboxedTool => "sandboxed_tool",
            Self::VerifiedLocalTool => "verified_local_tool",
            Self::AssistantDerived => "assistant_derived",
            Self::UserAsserted => "user_asserted",
        }
    }

    pub fn is_user_rule_kind(kind: &str) -> bool {
        let normalized = kind.trim().to_ascii_lowercase().replace('-', "_");
        matches!(
            normalized.as_str(),
            "user_rule" | "policy" | "user_preference"
        )
    }

    /// Infer trust ring for legacy rows written before `mem_col::TRUST_RING` existed.
    pub fn infer_legacy(memory_kind: &str, content: &str) -> Self {
        if Self::is_user_rule_kind(memory_kind) {
            return Self::UserAsserted;
        }
        if memory_kind == "tool_output" {
            let header = content.lines().next().unwrap_or("");
            for part in header.split_whitespace() {
                if let Some(level) = part.strip_prefix("trust_level=") {
                    return match level {
                        "verified_local" => Self::VerifiedLocalTool,
                        "sandboxed_tool" => Self::SandboxedTool,
                        _ => Self::ExternalUntrusted,
                    };
                }
            }
            return Self::ExternalUntrusted;
        }
        Self::AssistantDerived
    }
}

impl From<crate::tool_archive::ToolTrustLevel> for MemoryTrustRing {
    fn from(level: crate::tool_archive::ToolTrustLevel) -> Self {
        match level {
            crate::tool_archive::ToolTrustLevel::VerifiedLocal => Self::VerifiedLocalTool,
            crate::tool_archive::ToolTrustLevel::SandboxedTool => Self::SandboxedTool,
            crate::tool_archive::ToolTrustLevel::ExternalUntrusted => Self::ExternalUntrusted,
        }
    }
}

/// Materialized memory row read from the `memories` table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryRecord {
    pub id: i64,
    pub tenant_id: i64,
    pub repo_id: i64,
    pub state: String,
    pub memory_kind: String,
    pub origin_lineage_id: i64,
    pub symbol_path: String,
    pub content: String,
    pub valid_from_ts: i64,
    pub valid_to_ts: i64,
    pub ingested_at: i64,
    pub superseded_by: Option<i64>,
    pub trust_ring: MemoryTrustRing,
}

/// Strictly validated lightweight node metadata used by authorized graph traversal
/// and typed graph summaries without fetching full content or dense embeddings.
#[derive(Debug, Clone)]
pub struct GraphNodeMeta {
    pub id: i64,
    pub repo_id: i64,
    pub symbol_path: String,
    pub memory_kind: String,
}

impl MemoryRecord {
    pub fn from_row(row: &Row) -> Option<Self> {
        let id = match row.columns.get(&mem_col::ID)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let tenant_id = match row.columns.get(&mem_col::TENANT_ID)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let repo_id = match row.columns.get(&mem_col::REPO_ID)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let state = match row.columns.get(&mem_col::STATE)? {
            Value::Bytes(b) => String::from_utf8_lossy(b).into_owned(),
            _ => return None,
        };
        let memory_kind = match row.columns.get(&mem_col::MEMORY_KIND) {
            Some(Value::Bytes(b)) => String::from_utf8_lossy(b).into_owned(),
            _ => String::new(),
        };
        let origin_lineage_id = match row.columns.get(&mem_col::ORIGIN_LINEAGE_ID) {
            Some(Value::Int64(v)) => *v,
            _ => id,
        };
        let symbol_path = match row.columns.get(&mem_col::SYMBOL_PATH) {
            Some(Value::Bytes(b)) => String::from_utf8_lossy(b).into_owned(),
            _ => String::new(),
        };
        let content = match row.columns.get(&mem_col::CONTENT) {
            Some(Value::Bytes(b)) => String::from_utf8_lossy(b).into_owned(),
            _ => String::new(),
        };
        let valid_from_ts = match row.columns.get(&mem_col::VALID_FROM_TS)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let valid_to_ts = match row.columns.get(&mem_col::VALID_TO_TS)? {
            Value::Int64(v) => *v,
            _ => return None,
        };
        let ingested_at = match row.columns.get(&mem_col::INGESTED_AT) {
            Some(Value::Int64(v)) => *v,
            _ => 0,
        };
        let superseded_by = match row.columns.get(&mem_col::SUPERSEDED_BY) {
            Some(Value::Int64(v)) => Some(*v),
            _ => None,
        };
        let trust_ring = match row.columns.get(&mem_col::TRUST_RING) {
            Some(Value::Int64(v)) => MemoryTrustRing::from_rank(*v)?,
            None | Some(Value::Null) => MemoryTrustRing::infer_legacy(&memory_kind, &content),
            Some(_) => return None,
        };
        Some(Self {
            id,
            tenant_id,
            repo_id,
            state,
            memory_kind,
            origin_lineage_id,
            symbol_path,
            content,
            valid_from_ts,
            valid_to_ts,
            ingested_at,
            superseded_by,
            trust_ring,
        })
    }

    /// Construct a `MemoryRecord` from a projected cell slice (e.g. `SearchHit.cells`).
    ///
    /// Fails closed (returns `None`) if any authorization or temporal eligibility field
    /// (`id`, `tenant_id`, `repo_id`, `state`, `valid_from_ts`, `valid_to_ts`) is missing
    /// or masked so callers can never accept defaulted scope/validity values.
    pub fn from_cells(cells: &[(u16, Value)]) -> Option<Self> {
        let mut id = None;
        let mut tenant_id = None;
        let mut repo_id = None;
        let mut state = None;
        let mut memory_kind = String::new();
        let mut origin_lineage_id = None;
        let mut symbol_path = String::new();
        let mut content = String::new();
        let mut valid_from_ts = None;
        let mut valid_to_ts = None;
        let mut ingested_at = 0i64;
        let mut superseded_by = None;
        let mut trust_ring_cell: Option<&Value> = None;

        for (cid, val) in cells {
            match (*cid, val) {
                (mem_col::ID, Value::Int64(v)) => id = Some(*v),
                (mem_col::TENANT_ID, Value::Int64(v)) => tenant_id = Some(*v),
                (mem_col::REPO_ID, Value::Int64(v)) => repo_id = Some(*v),
                (mem_col::STATE, Value::Bytes(b)) => {
                    state = Some(String::from_utf8_lossy(b).into_owned());
                }
                (mem_col::MEMORY_KIND, Value::Bytes(b)) => {
                    memory_kind = String::from_utf8_lossy(b).into_owned();
                }
                (mem_col::ORIGIN_LINEAGE_ID, Value::Int64(v)) => origin_lineage_id = Some(*v),
                (mem_col::SYMBOL_PATH, Value::Bytes(b)) => {
                    symbol_path = String::from_utf8_lossy(b).into_owned();
                }
                (mem_col::CONTENT, Value::Bytes(b)) => {
                    content = String::from_utf8_lossy(b).into_owned();
                }
                (mem_col::VALID_FROM_TS, Value::Int64(v)) => valid_from_ts = Some(*v),
                (mem_col::VALID_TO_TS, Value::Int64(v)) => valid_to_ts = Some(*v),
                (mem_col::INGESTED_AT, Value::Int64(v)) => ingested_at = *v,
                (mem_col::SUPERSEDED_BY, Value::Int64(v)) => superseded_by = Some(*v),
                (mem_col::TRUST_RING, val) => trust_ring_cell = Some(val),
                _ => {}
            }
        }

        let trust_ring = match trust_ring_cell {
            Some(Value::Int64(v)) => MemoryTrustRing::from_rank(*v)?,
            None | Some(Value::Null) => MemoryTrustRing::infer_legacy(&memory_kind, &content),
            Some(_) => return None,
        };

        let id = id?;
        Some(Self {
            id,
            tenant_id: tenant_id?,
            repo_id: repo_id?,
            state: state?,
            memory_kind,
            origin_lineage_id: origin_lineage_id.unwrap_or(id),
            symbol_path,
            content,
            valid_from_ts: valid_from_ts?,
            valid_to_ts: valid_to_ts?,
            ingested_at,
            superseded_by,
            trust_ring,
        })
    }
}

/// Input payload for inserting a memory into Mindfall.
#[derive(Debug, Clone)]
pub struct MemoryInput {
    pub id: i64,
    pub tenant_id: i64,
    pub repo_id: i64,
    pub state: String,
    pub memory_kind: String,
    pub origin_lineage_id: i64,
    pub symbol_path: String,
    pub content: String,
    /// `None` for sparse-only rows (or when a `GeneratedColumnSpec` provider
    /// populates `dense_vec` automatically).
    pub dense_vec: Option<Vec<f32>>,
    pub sparse_terms: Vec<(u32, f32)>,
    pub valid_from_ts: i64,
    pub valid_to_ts: i64,
    pub ingested_at: i64,
    pub superseded_by: Option<i64>,
    pub trust_ring: MemoryTrustRing,
}

/// High-level search request translated into fail-closed single-table
/// MongrelDB `SearchRequest` hard filters + weighted retrievers.
#[derive(Debug, Clone)]
pub struct MindfallSearch {
    pub tenant_id: i64,
    pub repo_id: Option<i64>,
    /// When `None`, filters strictly to `state == "active"`.
    /// When `Some(ts)`, filters strictly to `valid_from_ts <= ts AND valid_to_ts >= ts`.
    pub as_of_ts: Option<i64>,
    pub symbol_prefix: Option<String>,
    /// When true, `symbol_prefix` uses `FmContains` on `symbol_path` (avoiding
    /// a high-cardinality Bitmap index on unique symbol paths during benchmarks).
    pub use_fm_for_symbol_prefix: bool,
    pub content_contains: Option<String>,
    pub dense_query: Option<Vec<f32>>,
    pub sparse_query: Option<Vec<(u32, f32)>>,
    /// Raw text query routed to MongrelDB 0.71.0's in-engine BM25 retriever on
    /// `memories.bm25_text` (IDF + length normalization + Porter stemming).
    pub bm25_query: Option<String>,
    pub minhash_members: Option<Vec<String>>,
    pub rerank_exact_vector: bool,
    pub rerank_metric: VectorMetric,
    pub rerank_weight: f64,
    pub fusion_constant: u32,
    pub limit: usize,
    pub candidate_k: usize,
}

impl Default for MindfallSearch {
    fn default() -> Self {
        Self {
            tenant_id: 1,
            repo_id: None,
            as_of_ts: None,
            symbol_prefix: None,
            use_fm_for_symbol_prefix: false,
            content_contains: None,
            dense_query: None,
            sparse_query: None,
            bm25_query: None,
            minhash_members: None,
            rerank_exact_vector: false,
            rerank_metric: VectorMetric::Cosine,
            rerank_weight: 1.0,
            fusion_constant: 60,
            limit: 10,
            candidate_k: 64,
        }
    }
}

/// Per-retriever weights for asymmetric Reciprocal Rank Fusion.
///
/// Defaults to symmetric `(1.0, 1.0, 1.0, 1.0)` matching legacy `build_search_request`.
/// A weight of `0.0` omits that retriever so it does not affect fused rankings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RetrieverWeights {
    pub dense: f64,
    pub sparse: f64,
    pub bm25: f64,
    pub minhash: f64,
}

impl Default for RetrieverWeights {
    fn default() -> Self {
        Self {
            dense: 1.0,
            sparse: 1.0,
            bm25: 1.0,
            minhash: 1.0,
        }
    }
}

impl RetrieverWeights {
    /// Validate that all retriever weights are finite and non-negative.
    pub fn validate(self) -> Result<Self> {
        for (name, w) in [
            ("dense", self.dense),
            ("sparse", self.sparse),
            ("bm25", self.bm25),
            ("minhash", self.minhash),
        ] {
            if !w.is_finite() || w < 0.0 {
                return Err(MindfallError::Validation(format!(
                    "{name} retriever weight must be finite and >= 0.0, got {w}"
                )));
            }
        }
        Ok(self)
    }
}

/// Pending durable receipt committed atomically inside `turn_ledger_outbox`
/// alongside a memory mutation (Codex R7 P1-01).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutboxReceipt {
    pub outbox_id: i64,
    pub principal: String,
    pub turn_id: String,
    pub op_ordinal: u32,
    pub op_kind: String,
    pub payload_sha256: String,
    pub canonical_payload: Vec<u8>,
    pub model_version: String,
    pub policy_generation: u64,
    pub evidence_revisions: Vec<(i64, i64)>,
    pub outcome_json: String,
    pub recorded_at_ns: i64,
}

impl OutboxReceipt {
    pub fn into_ledger_input(self) -> crate::ledger::LedgerRecordInput {
        crate::ledger::LedgerRecordInput {
            identity: crate::ledger::OpIdentity {
                principal: self.principal,
                turn_id: self.turn_id,
                op_ordinal: self.op_ordinal,
            },
            op_kind: self.op_kind,
            canonical_payload: self.canonical_payload,
            model_version: self.model_version,
            policy_generation: self.policy_generation,
            evidence_revisions: self.evidence_revisions,
            outcome_json: self.outcome_json,
            recorded_at_ns: self.recorded_at_ns,
        }
    }
}

static RO_STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII guard for the isolated ephemeral staging directory backing a read-only
/// `MindfallStore`. Dropped AFTER `MindfallStore::db` so all file descriptors
/// and locks are released before removing the staged copy and its sibling lock.
struct ReadOnlyStagingDir {
    parent_dir: PathBuf,
}

impl Drop for ReadOnlyStagingDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.parent_dir);
    }
}

/// Native Rust handle owning the 3-table Mindfall MongrelDB store
/// (plus the gated `memory_edges` table and `turn_ledger_outbox` table).
pub struct MindfallStore {
    root: PathBuf,
    db: Database,
    read_only: bool,
    // Declared AFTER `db` so Rust drops `db` (closing descriptors & locks)
    // before removing the ephemeral read-only staging directory.
    _read_only_staging: Option<ReadOnlyStagingDir>,
    stats_lock: Mutex<()>,
    mutation_lock: Mutex<()>,
    id_lease_lock: Mutex<()>,
    next_id: AtomicI64,
    next_outbox_id: AtomicI64,
    outbox_id_trusted: AtomicBool,
    next_kv_inv_id: AtomicI64,
    allocated_until: AtomicI64,
    id_to_rowid: Mutex<HashMap<i64, RowId>>,
    rowid_cache_hits: AtomicU64,
    rowid_fallback_scans: AtomicU64,
    stats_id_to_rowid: Mutex<HashMap<i64, RowId>>,
    stats_rowid_cache_hits: AtomicU64,
    stats_rowid_fallback_scans: AtomicU64,
    has_generated_embeddings: bool,
    has_trust_ring_column: AtomicBool,
    has_bm25_column: AtomicBool,
    has_bm25_index: AtomicBool,
}

/// Outcome of an atomic active-symbol superseding upsert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpsertSymbolOutcome {
    /// Committed new active memory and superseded/retired every active predecessor atomically.
    Committed {
        memory_id: i64,
        effective_ts_ns: i64,
    },
    /// An active predecessor had `valid_from_ts >= candidate_ts_ns`; retry outside the lock
    /// with at least this timestamp so content/embeddings can be prepared without holding
    /// `mutation_lock`.
    RetryWithTimestamp(i64),
}

/// Outcome of an atomic write-time deduplication check + insert.
#[derive(Debug, Clone)]
pub enum DedupWriteOutcome {
    /// Exact `(memory_kind, symbol_path, content)` already active; returns existing record.
    Duplicate(MemoryRecord),
    /// Inserted new record; `collision_id` is set when another active record shares
    /// `(memory_kind, symbol_path)` with different content.
    Inserted { id: i64, collision_id: Option<i64> },
}

/// Conflict category detected prior to committing a memory mutation (P2.8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConflictKind {
    StaleBaseRevision,
    DuplicateActiveSymbol,
    ContentContradiction,
    TrustRingViolation,
}

/// Structured conflict descriptor returned by `MindfallStore::detect_active_conflicts` (P2.8).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MutationConflict {
    pub kind: ConflictKind,
    pub existing_id: i64,
    pub symbol_path: String,
    pub detail: String,
}

/// Summary report returned by `MindfallStore::consolidate_episodes`.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ConsolidationReport {
    pub active_episodes_scanned: usize,
    pub clusters_consolidated: usize,
    pub episodes_superseded: usize,
    #[serde(default)]
    pub episodes_preserved_for_unique_literals: usize,
    pub canonical_ids: Vec<i64>,
}

fn is_known_posix_errno(tok: &str) -> bool {
    matches!(
        tok,
        "EACCES"
            | "EADDRINUSE"
            | "EADDRNOTAVAIL"
            | "EAGAIN"
            | "EBADF"
            | "EBUSY"
            | "ECONNABORTED"
            | "ECONNREFUSED"
            | "ECONNRESET"
            | "EDEADLK"
            | "EEXIST"
            | "EFAULT"
            | "EHOSTUNREACH"
            | "EINTR"
            | "EINVAL"
            | "EIO"
            | "EISDIR"
            | "ELOOP"
            | "EMFILE"
            | "ENETUNREACH"
            | "ENOENT"
            | "ENOMEM"
            | "ENOSPC"
            | "ENOTDIR"
            | "EPERM"
            | "EPIPE"
            | "ERANGE"
            | "EROFS"
            | "ETIMEDOUT"
            | "EWOULDBLOCK"
    )
}

fn extract_hard_consolidation_literals(text: &str) -> HashSet<String> {
    use crate::literal_vm::{extract_write_side_literals, LiteralSlotKind};

    let mut lits = HashSet::new();
    for lit in extract_write_side_literals(text) {
        match lit.kind {
            LiteralSlotKind::Port => {
                if let Ok(p) = lit.text.trim().parse::<u16>() {
                    if p >= 1 {
                        lits.insert(format!("port:{p}"));
                    }
                } else {
                    lits.insert(format!("port:{}", lit.text));
                }
            }
            LiteralSlotKind::HexHash => {
                let norm = lit.text.to_ascii_lowercase();
                let norm = norm.strip_prefix("0x").unwrap_or(&norm);
                lits.insert(format!("hex:{norm}"));
            }
            LiteralSlotKind::Version => {
                lits.insert(format!("ver:{}", lit.text));
            }
            LiteralSlotKind::Path => {
                lits.insert(format!("path:{}", lit.text));
            }
            LiteralSlotKind::EnvVar => {
                lits.insert(format!("env:{}", lit.text));
            }
            LiteralSlotKind::NumericUnit => {
                lits.insert(format!("num:{}", lit.text));
            }
            // Do not block consolidation on routine dates or URLs.
            LiteralSlotKind::IsoDate | LiteralSlotKind::Url => {}
        }
    }

    let tokens: Vec<&str> = text
        .split(|c: char| {
            c.is_ascii_whitespace()
                || matches!(
                    c,
                    ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\''
                )
        })
        .map(|t| t.trim_end_matches(['.', '?', '!', ':']))
        .filter(|t| !t.is_empty())
        .collect();

    for (i, tok) in tokens.iter().enumerate() {
        let lower = tok.to_ascii_lowercase();
        if let Some(hex) = lower.strip_prefix("0x") {
            if !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                lits.insert(format!("hex:{hex}"));
            }
        }
        // Compiler / diagnostic codes like E0308 or E1042.
        if tok.starts_with('E')
            && (4..=6).contains(&tok.len())
            && tok[1..].bytes().all(|b| b.is_ascii_digit())
        {
            lits.insert(format!("err:{tok}"));
        }
        // Explicit error codes (ERR_*) and known POSIX errno symbols (never plain prose words
        // like ERROR, EVENT, ENABLE, or EMAIL).
        let is_err_code = tok.starts_with("ERR_")
            && tok.len() >= 5
            && tok
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
        if is_err_code || is_known_posix_errno(tok) {
            lits.insert(format!("err:{tok}"));
        }
        // Standalone `port <1..=65535>` and `http|status|code|err|error <3-5 digits>` pairs.
        if i + 1 < tokens.len() {
            let next = tokens[i + 1];
            if lower == "port"
                && !next.is_empty()
                && next.len() <= 5
                && next.bytes().all(|b| b.is_ascii_digit())
            {
                if let Ok(p) = next.parse::<u16>() {
                    if p >= 1 {
                        lits.insert(format!("port:{p}"));
                    }
                }
            } else if matches!(lower.as_str(), "http" | "status" | "code" | "err" | "error")
                && (3..=5).contains(&next.len())
                && next.bytes().all(|b| b.is_ascii_digit())
            {
                lits.insert(format!("code:{next}"));
            }
        }
    }
    lits
}

/// Human-readable repository registry record stored in `repos`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepoRecord {
    pub id: i64,
    pub tenant_id: i64,
    pub repo_id: i64,
    pub slug: String,
    pub display_name: String,
    pub root_path: String,
    pub languages: Vec<String>,
    pub git_commit: String,
    pub registered_at: i64,
    pub updated_at: i64,
}

impl RepoRecord {
    fn from_row(row: &Row) -> Result<Option<Self>> {
        let id = match row.columns.get(&repo_col::ID) {
            Some(Value::Int64(v)) => *v,
            _ => return Ok(None),
        };
        let tenant_id = match row.columns.get(&repo_col::TENANT_ID) {
            Some(Value::Int64(v)) => *v,
            _ => return Ok(None),
        };
        let repo_id = match row.columns.get(&repo_col::REPO_ID) {
            Some(Value::Int64(v)) => *v,
            _ => return Ok(None),
        };
        let read_utf8 = |col: u16, field: &str| -> Result<String> {
            match row.columns.get(&col) {
                Some(Value::Bytes(b)) => String::from_utf8(b.clone()).map_err(|e| {
                    MindfallError::Validation(format!("invalid UTF-8 in repos.{field}: {e}"))
                }),
                None => Ok(String::new()),
                Some(_) => Err(MindfallError::Validation(format!(
                    "unexpected non-bytes value in repos.{field}"
                ))),
            }
        };
        let slug = read_utf8(repo_col::SLUG, "slug")?;
        let display_name = read_utf8(repo_col::DISPLAY_NAME, "display_name")?;
        let root_path = read_utf8(repo_col::ROOT_PATH, "root_path")?;
        let langs_raw = read_utf8(repo_col::LANGUAGES_JSON, "languages_json")?;
        let languages: Vec<String> = if langs_raw.is_empty() {
            Vec::new()
        } else {
            serde_json::from_str(&langs_raw).map_err(|e| {
                MindfallError::Validation(format!("invalid JSON in repos.languages_json: {e}"))
            })?
        };
        let git_commit = read_utf8(repo_col::GIT_COMMIT, "git_commit")?;
        let registered_at = match row.columns.get(&repo_col::REGISTERED_AT) {
            Some(Value::Int64(v)) => *v,
            _ => 0,
        };
        let updated_at = match row.columns.get(&repo_col::UPDATED_AT) {
            Some(Value::Int64(v)) => *v,
            _ => registered_at,
        };
        Ok(Some(Self {
            id,
            tenant_id,
            repo_id,
            slug,
            display_name,
            root_path,
            languages,
            git_commit,
            registered_at,
            updated_at,
        }))
    }
}

/// Input parameters for registering or updating a repository in `repos`.
#[derive(Debug, Clone)]
pub struct RepoRegistration {
    pub tenant_id: i64,
    pub repo_id: Option<i64>,
    pub slug: String,
    pub display_name: Option<String>,
    pub root_path: Option<String>,
    pub languages: Vec<String>,
    pub git_commit: Option<String>,
    pub now_ns: i64,
}

/// Validate a human-readable repository slug (e.g. `visorcraft/mindfall`).
pub fn validate_repo_slug(slug: &str) -> Result<()> {
    if slug.is_empty() || slug.len() > 128 {
        return Err(MindfallError::Validation(format!(
            "repo slug length must be in 1..=128 bytes (got {})",
            slug.len()
        )));
    }
    if slug.starts_with('/') || slug.ends_with('/') {
        return Err(MindfallError::Validation(format!(
            "repo slug '{slug}' must not start or end with '/'"
        )));
    }
    if slug.contains("..") || slug.contains("//") {
        return Err(MindfallError::Validation(format!(
            "repo slug '{slug}' must not contain '..' or '//'"
        )));
    }
    if !slug
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-' || b == b'/')
    {
        return Err(MindfallError::Validation(format!(
            "repo slug '{slug}' contains invalid characters (allowed: A-Z a-z 0-9 . _ - /)"
        )));
    }
    if slug.bytes().all(|b| b.is_ascii_digit()) {
        return Err(MindfallError::Validation(format!(
            "repo slug '{slug}' must not be purely numeric (ambiguous with numeric repo_id)"
        )));
    }
    Ok(())
}

impl MindfallStore {
    /// Create a new Mindfall store with caller-supplied embeddings (nullable).
    pub fn create(root: impl AsRef<Path>, dim: u32) -> Result<Self> {
        Self::create_with_quantization(root, dim, AnnQuantization::Dense)
    }

    fn new_store(root_buf: PathBuf, db: Database, has_generated_embeddings: bool) -> Result<Self> {
        let initial_seq = IdSequenceState {
            next_id: 1,
            allocated_until: ID_LEASE_STRIDE,
        };
        Self::persist_id_seq(&root_buf, &initial_seq)?;
        Ok(Self {
            root: root_buf,
            db,
            read_only: false,
            _read_only_staging: None,
            stats_lock: Mutex::new(()),
            mutation_lock: Mutex::new(()),
            id_lease_lock: Mutex::new(()),
            next_id: AtomicI64::new(initial_seq.next_id),
            next_outbox_id: AtomicI64::new(1),
            outbox_id_trusted: AtomicBool::new(true),
            next_kv_inv_id: AtomicI64::new(0),
            allocated_until: AtomicI64::new(initial_seq.allocated_until),
            id_to_rowid: Mutex::new(HashMap::new()),
            rowid_cache_hits: AtomicU64::new(0),
            rowid_fallback_scans: AtomicU64::new(0),
            stats_id_to_rowid: Mutex::new(HashMap::new()),
            stats_rowid_cache_hits: AtomicU64::new(0),
            stats_rowid_fallback_scans: AtomicU64::new(0),
            has_generated_embeddings,
            has_trust_ring_column: AtomicBool::new(true),
            has_bm25_column: AtomicBool::new(true),
            has_bm25_index: AtomicBool::new(true),
        })
    }

    fn open_store(root_buf: PathBuf, db: Database) -> Result<Self> {
        let _ = db.set_history_retention_epochs(DEFAULT_HISTORY_RETENTION_EPOCHS);
        let (max_outbox_id, outbox_id_trusted) = match Self::scan_max_outbox_id(&db) {
            Ok((m, trusted)) => (m, trusted),
            Err(MindfallError::Storage(mongreldb_core::MongrelError::PermissionDenied {
                ..
            })) => (0, false),
            Err(_) if db.table(TURN_OUTBOX_TABLE).is_err() => {
                // Legacy store without turn_ledger_outbox: create when permitted.
                match db.create_table(TURN_OUTBOX_TABLE, turn_outbox_schema()) {
                    Ok(_) => (0, true),
                    Err(mongreldb_core::MongrelError::PermissionDenied { .. }) => (0, false),
                    Err(e) => return Err(e.into()),
                }
            }
            Err(e) => return Err(e),
        };
        if db.table(REPOS_TABLE).is_err() {
            match db.create_table(REPOS_TABLE, repos_schema()) {
                Ok(_) => {}
                Err(mongreldb_core::MongrelError::PermissionDenied { .. }) => {}
                Err(e) => return Err(e.into()),
            }
        }
        let has_trust_ring_column = {
            let has_col = db
                .table(MEMORIES_TABLE)?
                .lock()
                .schema()
                .columns
                .iter()
                .any(|c| c.id == mem_col::TRUST_RING);
            if has_col {
                true
            } else {
                match db.add_column_with_id(
                    MEMORIES_TABLE,
                    "trust_ring",
                    TypeId::Int64,
                    ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                    None,
                    Some(mem_col::TRUST_RING),
                ) {
                    Ok(_) => true,
                    Err(mongreldb_core::MongrelError::PermissionDenied { .. }) => false,
                    Err(e) => return Err(e.into()),
                }
            }
        };
        let (has_bm25_column, has_bm25_index) = {
            let handle = db.table(MEMORIES_TABLE)?;
            let guard = handle.lock();
            let schema = guard.schema();
            let has_col = schema.columns.iter().any(|c| c.id == mem_col::BM25_TEXT);
            let has_idx = has_col
                && schema.indexes.iter().any(|i| {
                    i.column_id == mem_col::BM25_TEXT
                        && i.kind == mongreldb_core::schema::IndexKind::Bm25
                });
            (has_col, has_idx)
        };
        let next_outbox_id = max_outbox_id.checked_add(1).ok_or_else(|| {
            MindfallError::Validation("turn_ledger_outbox ID sequence overflow on open".to_string())
        })?;
        let seq = Self::load_or_init_id_seq(&root_buf, &db)?;
        let start_id = seq.allocated_until.max(seq.next_id);
        let next_until = start_id.checked_add(ID_LEASE_STRIDE).ok_or_else(|| {
            MindfallError::Validation("memory ID sequence overflow on open".to_string())
        })?;
        let persisted = IdSequenceState {
            next_id: start_id,
            allocated_until: next_until,
        };
        Self::persist_id_seq(&root_buf, &persisted)?;
        Ok(Self {
            root: root_buf,
            db,
            read_only: false,
            _read_only_staging: None,
            stats_lock: Mutex::new(()),
            mutation_lock: Mutex::new(()),
            id_lease_lock: Mutex::new(()),
            next_id: AtomicI64::new(start_id),
            next_outbox_id: AtomicI64::new(next_outbox_id),
            outbox_id_trusted: AtomicBool::new(outbox_id_trusted),
            next_kv_inv_id: AtomicI64::new(0),
            allocated_until: AtomicI64::new(next_until),
            id_to_rowid: Mutex::new(HashMap::new()),
            rowid_cache_hits: AtomicU64::new(0),
            rowid_fallback_scans: AtomicU64::new(0),
            stats_id_to_rowid: Mutex::new(HashMap::new()),
            stats_rowid_cache_hits: AtomicU64::new(0),
            stats_rowid_fallback_scans: AtomicU64::new(0),
            has_generated_embeddings: false,
            has_trust_ring_column: AtomicBool::new(has_trust_ring_column),
            has_bm25_column: AtomicBool::new(has_bm25_column),
            has_bm25_index: AtomicBool::new(has_bm25_index),
        })
    }

    fn validate_existing_store_root(root: &Path) -> Result<()> {
        let md = fs::metadata(root).map_err(|e| {
            MindfallError::Validation(format!(
                "existing MindfallStore root '{}' does not exist or is not accessible: {e}",
                root.display()
            ))
        })?;
        if !md.is_dir() {
            return Err(MindfallError::Validation(format!(
                "existing MindfallStore root '{}' is not a directory",
                root.display()
            )));
        }
        let meta_dir = root.join("_meta");
        let meta_md = fs::symlink_metadata(&meta_dir).map_err(|e| {
            MindfallError::Validation(format!(
                "existing MindfallStore '{}' is missing _meta directory: {e}",
                root.display()
            ))
        })?;
        if !meta_md.is_dir() {
            return Err(MindfallError::Validation(format!(
                "existing MindfallStore '{}' has non-directory _meta",
                root.display()
            )));
        }
        let catalog_path = root.join("CATALOG");
        let catalog_md = fs::symlink_metadata(&catalog_path).map_err(|e| {
            MindfallError::Validation(format!(
                "existing MindfallStore '{}' is missing CATALOG file: {e}",
                root.display()
            ))
        })?;
        if !catalog_md.is_file() {
            return Err(MindfallError::Validation(format!(
                "existing MindfallStore '{}' has non-file CATALOG",
                root.display()
            )));
        }
        Ok(())
    }

    fn create_private_dir(path: &Path) -> Result<()> {
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(path).map_err(|e| {
            MindfallError::Runtime(format!("create directory {}: {e}", path.display()))
        })
    }

    fn copy_file_owner_rw(src: &Path, dst: &Path) -> Result<()> {
        let mut reader = fs::File::open(src)
            .map_err(|e| MindfallError::Runtime(format!("open source {}: {e}", src.display())))?;
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut writer = opts
            .open(dst)
            .map_err(|e| MindfallError::Runtime(format!("create staged {}: {e}", dst.display())))?;
        std::io::copy(&mut reader, &mut writer).map_err(|e| {
            MindfallError::Runtime(format!("copy {} -> {}: {e}", src.display(), dst.display()))
        })?;
        Ok(())
    }

    fn copy_dir_tree_for_read_only(src_root: &Path, src_dir: &Path, dst_dir: &Path) -> Result<()> {
        let entries = fs::read_dir(src_dir)
            .map_err(|e| MindfallError::Runtime(format!("read_dir {}: {e}", src_dir.display())))?;
        for entry_res in entries {
            let entry = entry_res.map_err(|e| {
                MindfallError::Runtime(format!("read_dir entry {}: {e}", src_dir.display()))
            })?;
            let src_path = entry.path();
            let ft = entry.file_type().map_err(|e| {
                MindfallError::Runtime(format!("file_type {}: {e}", src_path.display()))
            })?;
            if ft.is_symlink() {
                return Err(MindfallError::Validation(format!(
                    "refusing to stage symlink '{}' inside read-only MindfallStore",
                    src_path.display()
                )));
            }
            let dst_path = dst_dir.join(entry.file_name());
            if ft.is_dir() {
                Self::create_private_dir(&dst_path)?;
                Self::copy_dir_tree_for_read_only(src_root, &src_path, &dst_path)?;
            } else if ft.is_file() {
                if let Ok(rel) = src_path.strip_prefix(src_root) {
                    if rel == Path::new("_meta").join(".lock") {
                        continue;
                    }
                }
                Self::copy_file_owner_rw(&src_path, &dst_path)?;
            } else {
                return Err(MindfallError::Validation(format!(
                    "refusing to stage non-regular file '{}' inside read-only MindfallStore",
                    src_path.display()
                )));
            }
        }
        Ok(())
    }

    fn stage_existing_store_read_only(source_root: &Path) -> Result<(ReadOnlyStagingDir, PathBuf)> {
        Self::validate_existing_store_root(source_root)?;
        let base = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mut last_err = None;
        for attempt in 0..64u64 {
            let seq = RO_STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
            let parent_dir = base.join(format!("mindfall_ro_{pid}_{nanos}_{seq}_{attempt}"));
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&parent_dir) {
                Ok(()) => {
                    let guard = ReadOnlyStagingDir {
                        parent_dir: parent_dir.clone(),
                    };
                    let staged_db = parent_dir.join("db");
                    Self::create_private_dir(&staged_db)?;
                    Self::copy_dir_tree_for_read_only(source_root, source_root, &staged_db)?;
                    return Ok((guard, staged_db));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    last_err = Some(e);
                }
                Err(e) => {
                    return Err(MindfallError::Runtime(format!(
                        "create read-only staging dir {}: {e}",
                        parent_dir.display()
                    )));
                }
            }
        }
        Err(MindfallError::Runtime(format!(
            "exhausted retries creating unique read-only staging directory: {:?}",
            last_err
        )))
    }

    fn open_store_read_only(
        root_buf: PathBuf,
        db: Database,
        staging: ReadOnlyStagingDir,
    ) -> Result<Self> {
        // Verify core tables exist without creating tables, adding columns,
        // touching history retention, or advancing _mindfall_id_seq.json.
        let _ = db.table(MEMORY_STATS_TABLE)?;
        let (has_trust_ring_column, has_bm25_column, has_bm25_index) = {
            let handle = db.table(MEMORIES_TABLE)?;
            let guard = handle.lock();
            let schema = guard.schema();
            let has_trust_ring = schema.columns.iter().any(|c| c.id == mem_col::TRUST_RING);
            let has_bm25_col = schema.columns.iter().any(|c| c.id == mem_col::BM25_TEXT);
            let has_bm25_idx = has_bm25_col
                && schema.indexes.iter().any(|i| {
                    i.column_id == mem_col::BM25_TEXT
                        && i.kind == mongreldb_core::schema::IndexKind::Bm25
                });
            (has_trust_ring, has_bm25_col, has_bm25_idx)
        };
        Ok(Self {
            root: root_buf,
            db,
            read_only: true,
            _read_only_staging: Some(staging),
            stats_lock: Mutex::new(()),
            mutation_lock: Mutex::new(()),
            id_lease_lock: Mutex::new(()),
            next_id: AtomicI64::new(0),
            next_outbox_id: AtomicI64::new(0),
            outbox_id_trusted: AtomicBool::new(false),
            next_kv_inv_id: AtomicI64::new(0),
            allocated_until: AtomicI64::new(0),
            id_to_rowid: Mutex::new(HashMap::new()),
            rowid_cache_hits: AtomicU64::new(0),
            rowid_fallback_scans: AtomicU64::new(0),
            stats_id_to_rowid: Mutex::new(HashMap::new()),
            stats_rowid_cache_hits: AtomicU64::new(0),
            stats_rowid_fallback_scans: AtomicU64::new(0),
            has_generated_embeddings: false,
            has_trust_ring_column: AtomicBool::new(has_trust_ring_column),
            has_bm25_column: AtomicBool::new(has_bm25_column),
            has_bm25_index: AtomicBool::new(has_bm25_index),
        })
    }

    fn ensure_writable(&self, op: &str) -> Result<()> {
        if self.read_only {
            return Err(MindfallError::Validation(format!(
                "cannot execute '{op}' on a read-only MindfallStore"
            )));
        }
        Ok(())
    }

    fn persist_id_seq(root: &Path, seq: &IdSequenceState) -> Result<()> {
        let path = root.join(ID_SEQ_FILENAME);
        let tmp = root.join(format!("{ID_SEQ_FILENAME}.tmp"));
        let body = serde_json::to_string_pretty(seq)?;
        fs::write(&tmp, format!("{body}\n"))
            .map_err(|e| MindfallError::Runtime(format!("write {}: {e}", tmp.display())))?;
        fs::rename(&tmp, &path)
            .map_err(|e| MindfallError::Runtime(format!("rename {}: {e}", path.display())))?;
        Ok(())
    }

    fn load_or_init_id_seq(root: &Path, db: &Database) -> Result<IdSequenceState> {
        let path = root.join(ID_SEQ_FILENAME);
        if path.exists() {
            let raw = fs::read_to_string(&path)
                .map_err(|e| MindfallError::Runtime(format!("read {}: {e}", path.display())))?;
            let seq: IdSequenceState = serde_json::from_str(&raw)?;
            if seq.next_id <= 0 || seq.allocated_until < seq.next_id {
                return Err(MindfallError::Validation(format!(
                    "invalid id sequence state in {}: next_id={}, allocated_until={}",
                    path.display(),
                    seq.next_id,
                    seq.allocated_until
                )));
            }
            return Ok(seq);
        }
        // Legacy store without sequence sidecar: fallible scan + fail-closed overflow check.
        let max_id = Self::scan_max_id(db)?;
        let next_id = max_id.checked_add(1).ok_or_else(|| {
            MindfallError::Validation("memory ID sequence overflow during legacy open".to_string())
        })?;
        let allocated_until = next_id.saturating_add(ID_LEASE_STRIDE);
        let seq = IdSequenceState {
            next_id,
            allocated_until,
        };
        Self::persist_id_seq(root, &seq)?;
        Ok(seq)
    }

    pub fn create_with_quantization(
        root: impl AsRef<Path>,
        dim: u32,
        quantization: AnnQuantization,
    ) -> Result<Self> {
        let root_buf = root.as_ref().to_path_buf();
        let db = Database::create(&root_buf)?;
        Self::init_tables(&db, dim, None, quantization, true)?;
        Self::new_store(root_buf, db, false)
    }

    /// Create a benchmark store omitting the high-cardinality `Bitmap` index on
    /// `symbol_path` (retaining `FmIndex` on `symbol_path` and `content`).
    pub fn create_for_bench(
        root: impl AsRef<Path>,
        dim: u32,
        quantization: AnnQuantization,
    ) -> Result<Self> {
        let root_buf = root.as_ref().to_path_buf();
        let db = Database::create(&root_buf)?;
        Self::init_tables(&db, dim, None, quantization, false)?;
        Self::new_store(root_buf, db, false)
    }

    /// Create a new Mindfall store backed by an `EmbeddingProvider` +
    /// `GeneratedColumnSpec` on `memories.dense_vec`.
    pub fn create_with_generated_provider(
        root: impl AsRef<Path>,
        provider: Arc<dyn EmbeddingProvider>,
        spec: GeneratedEmbeddingSpec,
    ) -> Result<Self> {
        let dim = spec.dimension;
        let root_buf = root.as_ref().to_path_buf();
        let db = Database::create(&root_buf)?;
        db.embedding_providers().register_new(provider)?;
        Self::init_tables(&db, dim, Some(spec), AnnQuantization::Dense, true)?;
        Self::new_store(root_buf, db, true)
    }

    /// Create a new Mindfall store with credentials enabled (for RLS/auth tests).
    pub fn create_with_credentials(
        root: impl AsRef<Path>,
        dim: u32,
        username: &str,
        password: &str,
    ) -> Result<Self> {
        let root_buf = root.as_ref().to_path_buf();
        let db = Database::create_with_credentials(&root_buf, username, password)?;
        Self::init_tables(&db, dim, None, AnnQuantization::Dense, true)?;
        Self::new_store(root_buf, db, false)
    }

    /// Open an existing Mindfall store.
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let root_buf = root.as_ref().to_path_buf();
        let db = Database::open(&root_buf)?;
        Self::open_store(root_buf, db)
    }

    /// Open an existing Mindfall store in genuine read-only mode (Codex P1-06).
    ///
    /// Fails closed if `root`, `_meta`, or `CATALOG` does not already exist (never creates
    /// a new database). Because `mongreldb-core 0.71.0` performs open-generation bookkeeping
    /// (`_meta/generation`, `_wal/HEAD`, `_meta/replica_epoch`) even under
    /// `OpenOptions::offline_validation`, this stages an isolated ephemeral copy under the
    /// system temp directory and opens the staged copy with `offline_validation = true`,
    /// guaranteeing the source directory remains 100% byte-for-byte untouched while also
    /// skipping ID lease advancement, schema migrations, and embedder fingerprint writes.
    pub fn open_existing_read_only(root: impl AsRef<Path>) -> Result<Self> {
        let root_buf = root.as_ref().to_path_buf();
        let (staging, staged_db) = Self::stage_existing_store_read_only(&root_buf)?;
        let opts = MongrelOpenOptions::default().with_offline_validation(true);
        let db = Database::open_with_options(&staged_db, opts)?;
        Self::open_store_read_only(root_buf, db, staging)
    }

    /// Open an existing credentialed Mindfall store in genuine read-only mode (Codex P1-06).
    pub fn open_existing_read_only_with_credentials(
        root: impl AsRef<Path>,
        username: &str,
        password: &str,
    ) -> Result<Self> {
        let root_buf = root.as_ref().to_path_buf();
        let (staging, staged_db) = Self::stage_existing_store_read_only(&root_buf)?;
        let opts = MongrelOpenOptions::default().with_offline_validation(true);
        let db = Database::open_with_credentials_and_options(&staged_db, username, password, opts)?;
        Self::open_store_read_only(root_buf, db, staging)
    }

    /// Open an existing Mindfall store in genuine read-only mode and verify embedder
    /// compatibility without ever persisting or modifying `_mindfall_embedder_fp.json`.
    pub fn open_existing_read_only_with_embedder(
        root: impl AsRef<Path>,
        fp: &EmbedderFingerprint,
        allow_unfingerprinted: bool,
    ) -> Result<Self> {
        let store = Self::open_existing_read_only(root)?;
        store.verify_embedder_fingerprint_read_only(fp, allow_unfingerprinted)?;
        Ok(store)
    }

    /// Returns `true` when this handle was opened via `open_existing_read_only*`.
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    /// Open an existing Mindfall store authenticated as a specific principal.
    pub fn open_with_credentials(
        root: impl AsRef<Path>,
        username: &str,
        password: &str,
    ) -> Result<Self> {
        let root_buf = root.as_ref().to_path_buf();
        let db = Database::open_with_credentials(&root_buf, username, password)?;
        Self::open_store(root_buf, db)
    }

    /// Create a fresh AES-256-GCM encrypted Mindfall store using a passphrase (P2.12).
    pub fn create_encrypted(root: impl AsRef<Path>, dim: u32, passphrase: &str) -> Result<Self> {
        let root_buf = root.as_ref().to_path_buf();
        let db = Database::create_encrypted(&root_buf, passphrase)?;
        Self::init_tables(&db, dim, None, AnnQuantization::Dense, true)?;
        Self::new_store(root_buf, db, false)
    }

    /// Open an existing AES-256-GCM encrypted Mindfall store using a passphrase (P2.12).
    pub fn open_encrypted(root: impl AsRef<Path>, passphrase: &str) -> Result<Self> {
        let root_buf = root.as_ref().to_path_buf();
        let db = Database::open_encrypted(&root_buf, passphrase)?;
        Self::open_store(root_buf, db)
    }

    /// Create a fresh AES-256-GCM encrypted Mindfall store using a raw 32-byte key (P2.12).
    pub fn create_with_key(root: impl AsRef<Path>, dim: u32, key: &[u8]) -> Result<Self> {
        let root_buf = root.as_ref().to_path_buf();
        let db = Database::create_with_key(&root_buf, key)?;
        Self::init_tables(&db, dim, None, AnnQuantization::Dense, true)?;
        Self::new_store(root_buf, db, false)
    }

    /// Open an existing AES-256-GCM encrypted Mindfall store using a raw 32-byte key (P2.12).
    pub fn open_with_key(root: impl AsRef<Path>, key: &[u8]) -> Result<Self> {
        let root_buf = root.as_ref().to_path_buf();
        let db = Database::open_with_key(&root_buf, key)?;
        Self::open_store(root_buf, db)
    }

    /// Create a consistent hot backup of the database plus Mindfall sidecar files (P2.12).
    pub fn hot_backup(
        &self,
        destination: impl AsRef<Path>,
    ) -> Result<mongreldb_core::BackupReport> {
        let dest = destination.as_ref();
        let report = self.db.hot_backup(dest)?;
        for sidecar in [
            ID_SEQ_FILENAME,
            EMBEDDER_FP_FILENAME,
            crate::ledger::TURN_LEDGER_FILENAME,
            crate::ledger::TURN_LEDGER_HEAD_FILENAME,
        ] {
            let src = self.root.join(sidecar);
            if src.exists() {
                fs::copy(&src, dest.join(sidecar)).map_err(|e| {
                    MindfallError::Runtime(format!("copy backup sidecar {sidecar}: {e}"))
                })?;
            }
        }
        Ok(report)
    }

    /// Return the persisted dense embedding dimension from the `memories` table schema (R10B P1-03).
    pub fn stored_embedding_dim(&self) -> Result<u32> {
        let tbl = self.db.table(MEMORIES_TABLE)?;
        let guard = tbl.lock();
        guard
            .schema()
            .columns
            .iter()
            .find(|c| c.id == mem_col::DENSE_VEC)
            .and_then(|c| match c.ty {
                TypeId::Embedding { dim } => Some(dim),
                _ => None,
            })
            .ok_or_else(|| {
                MindfallError::Validation(
                    "memories table schema missing dense_vec Embedding column".into(),
                )
            })
    }

    /// Return true if the `memories` table contains at least one row (R10B P1-03).
    pub fn has_any_memory(&self) -> Result<bool> {
        let rows = self.db.query_for_current_principal(
            MEMORIES_TABLE,
            &Query {
                conditions: vec![],
                limit: Some(1),
                offset: 0,
            },
            Some(&[mem_col::ID]),
        )?;
        Ok(!rows.is_empty())
    }

    /// Verify embedder fingerprint compatibility without ever writing
    /// `_mindfall_embedder_fp.json` (Codex P1-06).
    pub fn verify_embedder_fingerprint_read_only(
        &self,
        fp: &EmbedderFingerprint,
        allow_unfingerprinted: bool,
    ) -> Result<()> {
        let persisted_dim = self.stored_embedding_dim()?;
        if persisted_dim != fp.dimension {
            return Err(MindfallError::Validation(format!(
                "embedder fingerprint dimension {} does not match persisted memories schema dimension {persisted_dim}; create a fresh store and re-index",
                fp.dimension
            )));
        }
        let path = self.root.join(EMBEDDER_FP_FILENAME);
        if path.exists() {
            let raw = fs::read_to_string(&path)
                .map_err(|e| MindfallError::Runtime(format!("read {}: {e}", path.display())))?;
            let existing: EmbedderFingerprint = serde_json::from_str(&raw)?;
            if existing.dimension != fp.dimension {
                return Err(MindfallError::Validation(format!(
                    "embedder fingerprint dimension {} cannot be migrated to {} in place; create a fresh store and re-index",
                    existing.dimension, fp.dimension
                )));
            }
            existing.validate_compatible(fp)?;
            Ok(())
        } else if !allow_unfingerprinted && self.has_any_memory()? {
            Err(MindfallError::Validation(
                "legacy populated store is missing _mindfall_embedder_fp.json; pass --allow-embedder-migrate to explicitly adopt this embedder fingerprint"
                    .into(),
            ))
        } else {
            Ok(())
        }
    }

    /// Verify or persist `_mindfall_embedder_fp.json` inside the store root (P0.5, R10B P1-03).
    ///
    /// Always checks `stored_embedding_dim() == fp.dimension`. Refuses silently adopting
    /// a fingerprint onto a populated legacy store missing `_mindfall_embedder_fp.json`
    /// unless `allow_migrate = true`. Refuses cross-dimension migration even with `allow_migrate`.
    /// On a read-only handle (`is_read_only()`), verifies compatibility strictly without writing.
    pub fn check_or_persist_embedder_fingerprint(
        &self,
        fp: &EmbedderFingerprint,
        allow_migrate: bool,
    ) -> Result<bool> {
        if self.read_only {
            self.verify_embedder_fingerprint_read_only(fp, allow_migrate)?;
            return Ok(false);
        }
        let persisted_dim = self.stored_embedding_dim()?;
        if persisted_dim != fp.dimension {
            return Err(MindfallError::Validation(format!(
                "embedder fingerprint dimension {} does not match persisted memories schema dimension {persisted_dim}; create a fresh store and re-index",
                fp.dimension
            )));
        }
        let path = self.root.join(EMBEDDER_FP_FILENAME);
        if path.exists() {
            let raw = fs::read_to_string(&path)
                .map_err(|e| MindfallError::Runtime(format!("read {}: {e}", path.display())))?;
            let existing: EmbedderFingerprint = serde_json::from_str(&raw)?;
            if existing.dimension != fp.dimension {
                return Err(MindfallError::Validation(format!(
                    "embedder fingerprint dimension {} cannot be migrated to {} in place; create a fresh store and re-index",
                    existing.dimension, fp.dimension
                )));
            }
            match existing.validate_compatible(fp) {
                Ok(()) => return Ok(false),
                Err(err) if !allow_migrate => return Err(err),
                Err(err) => {
                    // Codex R11 P1-04: never silently relabel existing vectors in a populated store.
                    if self.has_any_memory()? {
                        return Err(MindfallError::Validation(format!(
                            "cannot relabel vectors in a populated store with an incompatible embedder fingerprint ({err}); create a fresh store and re-index"
                        )));
                    }
                }
            }
        } else if !allow_migrate && self.has_any_memory()? {
            return Err(MindfallError::Validation(
                "legacy populated store is missing _mindfall_embedder_fp.json; pass --allow-embedder-migrate to explicitly adopt this embedder fingerprint"
                    .into(),
            ));
        }
        let body = serde_json::to_string_pretty(fp)?;
        let tmp = self.root.join(format!("{EMBEDDER_FP_FILENAME}.tmp"));
        fs::write(&tmp, format!("{body}\n"))
            .map_err(|e| MindfallError::Runtime(format!("write {}: {e}", tmp.display())))?;
        fs::rename(&tmp, &path)
            .map_err(|e| MindfallError::Runtime(format!("rename {}: {e}", path.display())))?;
        Ok(true)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Pin an owned MVCC read snapshot for the duration of a turn (P1.2).
    pub fn begin_turn_snapshot(&self) -> TurnSnapshot {
        let (snapshot, guard) = self.db.snapshot_owned();
        TurnSnapshot {
            snapshot,
            _guard: guard,
        }
    }

    /// Return `(cache_hits, fallback_scans)` for the in-process `memory_id -> RowId` map (P1.1).
    pub fn row_id_cache_stats(&self) -> (u64, u64) {
        (
            self.rowid_cache_hits.load(Ordering::Relaxed),
            self.rowid_fallback_scans.load(Ordering::Relaxed),
        )
    }

    /// Return `(cache_hits, fallback_scans)` for the in-process `memory_stats`
    /// `memory_id -> RowId` cache.
    pub fn stats_rowid_cache_stats(&self) -> (u64, u64) {
        (
            self.stats_rowid_cache_hits.load(Ordering::Relaxed),
            self.stats_rowid_fallback_scans.load(Ordering::Relaxed),
        )
    }

    fn invalidate_stats_row_id(&self, memory_id: i64) {
        if let Ok(mut cache) = self.stats_id_to_rowid.lock() {
            cache.remove(&memory_id);
        }
    }

    fn parse_stats_row(row: &mongreldb_core::Row) -> Option<(i64, i64, i64, f64, i64)> {
        let memory_id = match row.columns.get(&stats_col::MEMORY_ID) {
            Some(Value::Int64(v)) => *v,
            _ => return None,
        };
        let count = match row.columns.get(&stats_col::ACCESS_COUNT) {
            Some(Value::Int64(v)) => *v,
            _ => 0,
        };
        let last = match row.columns.get(&stats_col::LAST_ACCESSED_AT) {
            Some(Value::Int64(v)) => *v,
            _ => 0,
        };
        let util = match row.columns.get(&stats_col::EPISODIC_UTILITY) {
            Some(Value::Float64(v)) => *v,
            _ => 0.0,
        };
        let fb = match row.columns.get(&stats_col::FEEDBACK_COUNT) {
            Some(Value::Int64(v)) => *v,
            _ => 0,
        };
        Some((memory_id, count, last, util, fb))
    }

    fn record_row_id_mapping(&self, id: i64, row_id: RowId) {
        if let Ok(mut cache) = self.id_to_rowid.lock() {
            cache.insert(id, row_id);
        }
    }

    /// Populate a RowId hint without overwriting an existing current-state mapping.
    /// Safe on snapshot-pinned reads because every hint lookup strictly validates
    /// `row.id == expected_id` at the requested snapshot and falls back to `Query::pk`.
    fn record_row_id_hint_if_absent(&self, id: i64, row_id: RowId) {
        if let Ok(mut cache) = self.id_to_rowid.lock() {
            cache.entry(id).or_insert(row_id);
        }
    }

    pub(crate) fn cache_row_id_mapping(&self, id: i64, row_id: RowId) {
        self.record_row_id_mapping(id, row_id);
    }

    fn invalidate_row_id_mapping(&self, id: i64) {
        if let Ok(mut cache) = self.id_to_rowid.lock() {
            cache.remove(&id);
        }
    }

    fn scan_max_id(db: &Database) -> Result<i64> {
        let query = Query {
            conditions: vec![],
            limit: None,
            offset: 0,
        };
        let rows = db.query_for_current_principal(MEMORIES_TABLE, &query, Some(&[mem_col::ID]))?;
        Ok(rows
            .into_iter()
            .filter_map(|r| match r.columns.get(&mem_col::ID) {
                Some(Value::Int64(v)) => Some(*v),
                _ => None,
            })
            .max()
            .unwrap_or(0))
    }

    /// Fallible durable memory ID allocator extending the persisted high-water lease
    /// in strides of 64 (P1.1). Fails closed on `i64::MAX` overflow or I/O error.
    pub fn try_next_memory_id(&self) -> Result<i64> {
        self.ensure_writable("try_next_memory_id")?;
        loop {
            let cur = self.next_id.load(Ordering::SeqCst);
            let next = cur.checked_add(1).ok_or_else(|| {
                MindfallError::Validation("memory ID sequence exhausted (i64::MAX)".to_string())
            })?;
            let until = self.allocated_until.load(Ordering::SeqCst);
            if cur >= until {
                let _lease = self.id_lease_lock.lock().expect("id lease lock poisoned");
                let cur_locked = self.next_id.load(Ordering::SeqCst);
                let until_locked = self.allocated_until.load(Ordering::SeqCst);
                if cur_locked >= until_locked {
                    let new_until = cur_locked.checked_add(ID_LEASE_STRIDE).ok_or_else(|| {
                        MindfallError::Validation("memory ID lease overflow".to_string())
                    })?;
                    Self::persist_id_seq(
                        &self.root,
                        &IdSequenceState {
                            next_id: cur_locked,
                            allocated_until: new_until,
                        },
                    )?;
                    self.allocated_until.store(new_until, Ordering::SeqCst);
                }
                continue;
            }
            if self
                .next_id
                .compare_exchange(cur, next, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                return Ok(cur);
            }
        }
    }

    /// Allocate the next monotonic memory ID.
    pub fn next_memory_id(&self) -> i64 {
        self.try_next_memory_id()
            .expect("memory ID allocation failed")
    }

    /// Idempotently create the gated P2 `memory_edges` table.
    pub fn enable_edges_table(&self) -> Result<()> {
        self.ensure_writable("enable_edges_table")?;
        if self.db.table(MEMORY_EDGES_TABLE).is_err() {
            self.db
                .create_table(MEMORY_EDGES_TABLE, memory_edges_schema())?;
        }
        Ok(())
    }

    /// Returns `true` if the gated P2 `memory_edges` table has been created.
    pub fn has_edges_table(&self) -> bool {
        self.db.table(MEMORY_EDGES_TABLE).is_ok()
    }

    /// Idempotently create the multi-repo registry table (`repos`).
    pub fn enable_repos_table(&self) -> Result<()> {
        self.ensure_writable("enable_repos_table")?;
        if self.db.table(REPOS_TABLE).is_err() {
            self.db.create_table(REPOS_TABLE, repos_schema())?;
        }
        Ok(())
    }

    /// Register or update a human-readable repository entry in `repos`.
    ///
    /// Existing slugs keep their bound `repo_id` and `registered_at` (rebinding
    /// an existing slug to a different `repo_id` fails closed). New slugs either
    /// claim an unused explicit `repo_id` or receive the next tenant-scoped ID.
    pub fn register_repo(&self, reg: &RepoRegistration) -> Result<RepoRecord> {
        self.ensure_writable("register_repo")?;
        if reg.tenant_id <= 0 {
            return Err(MindfallError::Validation(format!(
                "repo registration tenant_id must be > 0 (got {})",
                reg.tenant_id
            )));
        }
        validate_repo_slug(&reg.slug)?;

        let _guard = self.mutation_lock.lock().expect("mutation lock poisoned");
        self.enable_repos_table()?;

        let all_rows = self.db.query_for_current_principal(
            REPOS_TABLE,
            &Query {
                conditions: vec![Condition::BitmapEq {
                    column_id: repo_col::TENANT_ID,
                    value: reg.tenant_id.to_be_bytes().to_vec(),
                }],
                limit: None,
                offset: 0,
            },
            None,
        )?;
        let mut tenant_repos: Vec<RepoRecord> = Vec::new();
        let mut reserved_repo_ids: HashSet<i64> = HashSet::new();
        for row in &all_rows {
            if let Some(rec) = RepoRecord::from_row(row)? {
                if rec.tenant_id == reg.tenant_id {
                    reserved_repo_ids.insert(rec.repo_id);
                    tenant_repos.push(rec);
                }
            }
        }
        // Reserve ALL existing tenant repo_ids across memories (all states) and edges
        // so automatic slug registration can never collide with legacy unregistered data (P0-03).
        let mem_repo_rows = self.db.query_for_current_principal(
            MEMORIES_TABLE,
            &Query {
                conditions: vec![Condition::BitmapEq {
                    column_id: mem_col::TENANT_ID,
                    value: reg.tenant_id.to_be_bytes().to_vec(),
                }],
                limit: None,
                offset: 0,
            },
            Some(&[mem_col::REPO_ID]),
        )?;
        for row in &mem_repo_rows {
            if let Some(Value::Int64(rid)) = row.columns.get(&mem_col::REPO_ID) {
                reserved_repo_ids.insert(*rid);
            }
        }
        if self.has_edges_table() {
            let edge_repo_rows = self.db.query_for_current_principal(
                MEMORY_EDGES_TABLE,
                &Query {
                    conditions: vec![Condition::BitmapEq {
                        column_id: edge_col::TENANT_ID,
                        value: reg.tenant_id.to_be_bytes().to_vec(),
                    }],
                    limit: None,
                    offset: 0,
                },
                Some(&[edge_col::REPO_ID]),
            )?;
            for row in &edge_repo_rows {
                if let Some(Value::Int64(rid)) = row.columns.get(&edge_col::REPO_ID) {
                    reserved_repo_ids.insert(*rid);
                }
            }
        }

        let normalize_langs = |langs: &[String]| -> Vec<String> {
            let mut out: Vec<String> = langs
                .iter()
                .map(|l| l.trim().to_ascii_lowercase())
                .filter(|l| !l.is_empty())
                .collect();
            out.sort();
            out.dedup();
            out
        };

        let record = if let Some(existing) = tenant_repos.iter().find(|r| r.slug == reg.slug) {
            if let Some(req_id) = reg.repo_id {
                if req_id != existing.repo_id {
                    return Err(MindfallError::Validation(format!(
                        "repo slug '{}' is already bound to repo_id {}; refusing to rebind to {}",
                        reg.slug, existing.repo_id, req_id
                    )));
                }
            }
            let langs = if reg.languages.is_empty() {
                existing.languages.clone()
            } else {
                normalize_langs(&reg.languages)
            };
            RepoRecord {
                id: existing.id,
                tenant_id: existing.tenant_id,
                repo_id: existing.repo_id,
                slug: existing.slug.clone(),
                display_name: reg
                    .display_name
                    .clone()
                    .unwrap_or_else(|| existing.display_name.clone()),
                root_path: reg
                    .root_path
                    .clone()
                    .unwrap_or_else(|| existing.root_path.clone()),
                languages: langs,
                git_commit: reg
                    .git_commit
                    .clone()
                    .unwrap_or_else(|| existing.git_commit.clone()),
                registered_at: existing.registered_at,
                updated_at: reg.now_ns,
            }
        } else {
            let repo_id = match reg.repo_id {
                Some(rid) => {
                    if rid <= 0 {
                        return Err(MindfallError::Validation(format!(
                            "repo_id must be > 0 (got {rid})"
                        )));
                    }
                    if let Some(owner) = tenant_repos.iter().find(|r| r.repo_id == rid) {
                        return Err(MindfallError::Validation(format!(
                            "repo_id {rid} is already registered to slug '{}' in tenant {}",
                            owner.slug, reg.tenant_id
                        )));
                    }
                    rid
                }
                None => reserved_repo_ids
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0)
                    .checked_add(1)
                    .ok_or_else(|| {
                        MindfallError::Validation("repo_id overflow for tenant".to_string())
                    })?,
            };
            // Allocate global primary key from durable sequence, independent of RLS visibility (P1-03).
            let row_id = self.try_next_memory_id()?;
            RepoRecord {
                id: row_id,
                tenant_id: reg.tenant_id,
                repo_id,
                slug: reg.slug.clone(),
                display_name: reg.display_name.clone().unwrap_or_else(|| reg.slug.clone()),
                root_path: reg.root_path.clone().unwrap_or_default(),
                languages: normalize_langs(&reg.languages),
                git_commit: reg.git_commit.clone().unwrap_or_default(),
                registered_at: reg.now_ns,
                updated_at: reg.now_ns,
            }
        };

        let langs_json = serde_json::to_vec(&record.languages)?;
        let cells = vec![
            (repo_col::ID, Value::Int64(record.id)),
            (repo_col::TENANT_ID, Value::Int64(record.tenant_id)),
            (repo_col::REPO_ID, Value::Int64(record.repo_id)),
            (
                repo_col::SLUG,
                Value::Bytes(record.slug.as_bytes().to_vec()),
            ),
            (
                repo_col::DISPLAY_NAME,
                Value::Bytes(record.display_name.as_bytes().to_vec()),
            ),
            (
                repo_col::ROOT_PATH,
                Value::Bytes(record.root_path.as_bytes().to_vec()),
            ),
            (repo_col::LANGUAGES_JSON, Value::Bytes(langs_json)),
            (
                repo_col::GIT_COMMIT,
                Value::Bytes(record.git_commit.as_bytes().to_vec()),
            ),
            (repo_col::REGISTERED_AT, Value::Int64(record.registered_at)),
            (repo_col::UPDATED_AT, Value::Int64(record.updated_at)),
        ];
        let mut txn = self.db.begin();
        txn.put(REPOS_TABLE, cells)?;
        txn.commit()?;
        Ok(record)
    }

    /// List all registered repositories visible to `tenant_id`, ordered by `(repo_id, slug)`.
    pub fn list_repos(&self, tenant_id: i64) -> Result<Vec<RepoRecord>> {
        self.list_repos_at(tenant_id, None)
    }

    /// Snapshot-pinned variant of `list_repos` (Codex P1-07).
    pub fn list_repos_at(
        &self,
        tenant_id: i64,
        snapshot: Option<Snapshot>,
    ) -> Result<Vec<RepoRecord>> {
        if self.db.table(REPOS_TABLE).is_err() {
            return Ok(Vec::new());
        }
        let rows = self.query_for_current_principal_at(
            REPOS_TABLE,
            &Query {
                conditions: vec![Condition::BitmapEq {
                    column_id: repo_col::TENANT_ID,
                    value: tenant_id.to_be_bytes().to_vec(),
                }],
                limit: None,
                offset: 0,
            },
            None,
            snapshot,
        )?;
        let mut out = Vec::with_capacity(rows.len());
        for row in &rows {
            if let Some(rec) = RepoRecord::from_row(row)? {
                if rec.tenant_id == tenant_id {
                    out.push(rec);
                }
            }
        }
        out.sort_by(|a, b| a.repo_id.cmp(&b.repo_id).then_with(|| a.slug.cmp(&b.slug)));
        Ok(out)
    }

    /// Resolve a repository by exact slug or numeric `repo_id` string within `tenant_id`.
    pub fn resolve_repo_slug(
        &self,
        tenant_id: i64,
        slug_or_id: &str,
    ) -> Result<Option<RepoRecord>> {
        let repos = self.list_repos(tenant_id)?;
        if let Some(exact) = repos.iter().find(|r| r.slug == slug_or_id) {
            return Ok(Some(exact.clone()));
        }
        if let Ok(parsed) = slug_or_id.parse::<i64>() {
            return Ok(repos.into_iter().find(|r| r.repo_id == parsed));
        }
        Ok(None)
    }

    /// Build a `slug -> repo_id` map for all repositories registered in `tenant_id`.
    pub fn repo_slug_map(&self, tenant_id: i64) -> Result<BTreeMap<String, i64>> {
        self.repo_slug_map_at(tenant_id, None)
    }

    /// Snapshot-pinned variant of `repo_slug_map` (Codex P1-07).
    pub fn repo_slug_map_at(
        &self,
        tenant_id: i64,
        snapshot: Option<Snapshot>,
    ) -> Result<BTreeMap<String, i64>> {
        let mut map = BTreeMap::new();
        for repo in self.list_repos_at(tenant_id, snapshot)? {
            map.insert(repo.slug, repo.repo_id);
        }
        Ok(map)
    }

    /// Count active memories per `repo_id` for `tenant_id` on the optional snapshot.
    pub fn count_active_memories_by_repo(
        &self,
        tenant_id: i64,
        snapshot: Option<Snapshot>,
    ) -> Result<HashMap<i64, usize>> {
        let rows = self.query_for_current_principal_at(
            MEMORIES_TABLE,
            &Query {
                conditions: vec![
                    Condition::BitmapEq {
                        column_id: mem_col::TENANT_ID,
                        value: tenant_id.to_be_bytes().to_vec(),
                    },
                    Condition::BitmapEq {
                        column_id: mem_col::STATE,
                        value: b"active".to_vec(),
                    },
                ],
                limit: None,
                offset: 0,
            },
            Some(&[mem_col::REPO_ID]),
            snapshot,
        )?;
        let mut counts = HashMap::new();
        for row in &rows {
            if let Some(Value::Int64(rid)) = row.columns.get(&mem_col::REPO_ID) {
                *counts.entry(*rid).or_insert(0) += 1;
            }
        }
        Ok(counts)
    }

    /// Execute a principal-authorized query optionally pinned to an explicit MVCC `Snapshot` (P1.2).
    pub fn query_for_current_principal_at(
        &self,
        table_name: &str,
        query: &Query,
        projection: Option<&[u16]>,
        snapshot: Option<Snapshot>,
    ) -> Result<Vec<Row>> {
        let Some(snap) = snapshot else {
            return Ok(self
                .db
                .query_for_current_principal(table_name, query, projection)?);
        };
        Ok(self
            .db
            .query_for_current_principal_at_snapshot(table_name, query, projection, snap)?)
    }

    /// Returns `true` when an authenticated/bound principal is active on the underlying
    /// `Database` handle (meaning RBAC column grants, RLS policies, or column masks may apply).
    pub fn has_active_principal(&self) -> bool {
        self.db.principal_snapshot().is_some()
    }

    /// Columns needed to construct a full `MemoryRecord` without decoding heavy
    /// `DENSE_VEC`, `SPARSE_TERMS`, `SHINGLES`, or `BM25_TEXT` columns.
    fn memory_record_projection(&self) -> &'static [u16] {
        const FULL: &[u16] = &[
            mem_col::ID,
            mem_col::TENANT_ID,
            mem_col::REPO_ID,
            mem_col::STATE,
            mem_col::MEMORY_KIND,
            mem_col::ORIGIN_LINEAGE_ID,
            mem_col::SYMBOL_PATH,
            mem_col::CONTENT,
            mem_col::VALID_FROM_TS,
            mem_col::VALID_TO_TS,
            mem_col::INGESTED_AT,
            mem_col::SUPERSEDED_BY,
            mem_col::TRUST_RING,
        ];
        const LEGACY: &[u16] = &[
            mem_col::ID,
            mem_col::TENANT_ID,
            mem_col::REPO_ID,
            mem_col::STATE,
            mem_col::MEMORY_KIND,
            mem_col::ORIGIN_LINEAGE_ID,
            mem_col::SYMBOL_PATH,
            mem_col::CONTENT,
            mem_col::VALID_FROM_TS,
            mem_col::VALID_TO_TS,
            mem_col::INGESTED_AT,
            mem_col::SUPERSEDED_BY,
        ];
        if self.has_trust_ring_column.load(Ordering::Acquire) {
            FULL
        } else {
            LEGACY
        }
    }

    fn get_memory_pk_at(
        &self,
        id: i64,
        snapshot: Option<Snapshot>,
    ) -> Result<Option<MemoryRecord>> {
        self.rowid_fallback_scans.fetch_add(1, Ordering::Relaxed);
        let query = Query::pk(Value::Int64(id).encode_key());
        let projection = if self.has_active_principal() {
            None
        } else {
            Some(self.memory_record_projection())
        };
        let rows =
            self.query_for_current_principal_at(MEMORIES_TABLE, &query, projection, snapshot)?;
        if let Some(row) = rows.first() {
            if let Some(rec) = MemoryRecord::from_row(row) {
                if rec.id == id {
                    if snapshot.is_none() {
                        self.record_row_id_mapping(rec.id, row.row_id);
                    } else {
                        self.record_row_id_hint_if_absent(rec.id, row.row_id);
                    }
                    return Ok(Some(rec));
                }
            }
        }
        Ok(None)
    }

    /// Fetch a single memory row visible to the current principal.
    pub fn get_memory(&self, id: i64) -> Result<Option<MemoryRecord>> {
        self.get_memory_at(id, None)
    }

    /// Fetch a single memory row visible to the current principal, optionally pinned to `snapshot`.
    pub fn get_memory_at(
        &self,
        id: i64,
        snapshot: Option<Snapshot>,
    ) -> Result<Option<MemoryRecord>> {
        if snapshot.is_none() {
            let cached_rid = self
                .id_to_rowid
                .lock()
                .ok()
                .and_then(|m| m.get(&id).copied());
            if let Some(rid) = cached_rid {
                if let Some(row) = self.db.get_for_current_principal(MEMORIES_TABLE, rid)? {
                    if let Some(rec) = MemoryRecord::from_row(&row) {
                        if rec.id == id {
                            self.rowid_cache_hits.fetch_add(1, Ordering::Relaxed);
                            return Ok(Some(rec));
                        }
                    }
                }
                self.invalidate_row_id_mapping(id);
            }
        }
        self.get_memory_pk_at(id, snapshot)
    }

    /// Fetch a batch of memory rows visible to the current principal.
    pub fn get_memories(&self, ids: &[i64]) -> Result<HashMap<i64, MemoryRecord>> {
        self.get_memories_at(ids, None)
    }

    /// Fetch a batch of memory rows visible to the current principal, optionally pinned to `snapshot`.
    pub fn get_memories_at(
        &self,
        ids: &[i64],
        snapshot: Option<Snapshot>,
    ) -> Result<HashMap<i64, MemoryRecord>> {
        if ids.is_empty() {
            return Ok(HashMap::new());
        }
        let mut unique_ids: Vec<i64> = Vec::with_capacity(ids.len());
        let mut seen: HashSet<i64> = HashSet::with_capacity(ids.len());
        for &id in ids {
            if seen.insert(id) {
                unique_ids.push(id);
            }
        }

        let mut out: HashMap<i64, MemoryRecord> = HashMap::with_capacity(unique_ids.len());
        if snapshot.is_none() {
            let cached_pairs: Vec<(i64, RowId)> = self
                .id_to_rowid
                .lock()
                .ok()
                .map(|m| {
                    unique_ids
                        .iter()
                        .filter_map(|&id| m.get(&id).copied().map(|rid| (id, rid)))
                        .collect()
                })
                .unwrap_or_default();
            if !cached_pairs.is_empty() {
                let cached_rids: Vec<RowId> = cached_pairs.iter().map(|&(_, rid)| rid).collect();
                let fetched = self.get_memories_by_row_ids_at(&cached_rids, None)?;
                for (id, _rid) in cached_pairs {
                    if let Some(rec) = fetched.get(&id) {
                        self.rowid_cache_hits.fetch_add(1, Ordering::Relaxed);
                        out.insert(id, rec.clone());
                    } else {
                        self.invalidate_row_id_mapping(id);
                    }
                }
            }
        }

        let mut missing: Vec<i64> = unique_ids
            .into_iter()
            .filter(|id| !out.contains_key(id))
            .collect();
        if missing.is_empty() {
            return Ok(out);
        }
        // Dense multi-ID batch: one projected range query avoids N per-ID
        // authorization/HOT roundtrips; sparse lookups use O(1) projected Query::pk.
        let min_id = missing.iter().copied().min().unwrap_or(0);
        let max_id = missing.iter().copied().max().unwrap_or(0);
        let dense_span = max_id.checked_sub(min_id).map(|d| d as u128);
        if missing.len() >= 16 && dense_span.is_some_and(|s| s <= (missing.len() as u128) * 2) {
            let want: HashSet<i64> = missing.iter().copied().collect();
            let proj = (!self.has_active_principal()).then(|| self.memory_record_projection());
            let rows = self.query_for_current_principal_at(
                MEMORIES_TABLE,
                &Query {
                    conditions: vec![Condition::Range {
                        column_id: mem_col::ID,
                        lo: min_id,
                        hi: max_id,
                    }],
                    limit: None,
                    offset: 0,
                },
                proj,
                snapshot,
            )?;
            for row in &rows {
                if let Some(rec) = MemoryRecord::from_row(row) {
                    if want.contains(&rec.id) {
                        if snapshot.is_none() {
                            self.record_row_id_mapping(rec.id, row.row_id);
                        } else {
                            self.record_row_id_hint_if_absent(rec.id, row.row_id);
                        }
                        out.insert(rec.id, rec);
                    }
                }
            }
            missing.retain(|id| !out.contains_key(id));
        }
        for id in missing {
            if let Some(rec) = self.get_memory_pk_at(id, snapshot)? {
                out.insert(rec.id, rec);
            }
        }
        Ok(out)
    }

    /// Fetch and strictly authorize lightweight graph node metadata for a specific set of
    /// semantic memory IDs at `snapshot` without scanning the `memories` table.
    ///
    /// Security & masking guarantee:
    /// - When an active DB principal is present (`has_active_principal()`), scope and temporal
    ///   predicates (`TENANT_ID`, `REPO_ID`, `STATE`, `VALID_FROM_TS`, `VALID_TO_TS`) are
    ///   pushed into MongrelDB alongside `Condition::Pk(id)` so they evaluate against underlying
    ///   stored values BEFORE any column masking and enforce identical SELECT column grants.
    /// - When no DB principal is active (`principal_snapshot().is_none()`), MongrelDB guarantees
    ///   no column masks apply (tables with security fail closed with `AuthRequired`), so we
    ///   use projected `Query::pk` lookups (never decoding `CONTENT` or `DENSE_VEC`) and strictly
    ///   validate every required scope/temporal column fail-closed.
    #[allow(clippy::too_many_arguments)]
    pub fn get_authorized_graph_nodes_at(
        &self,
        ids: &[i64],
        tenant_id: i64,
        repo_id: Option<i64>,
        allowed_repos: Option<&HashSet<i64>>,
        probe_ts: i64,
        require_active: bool,
        include_display_meta: bool,
        snapshot: Option<Snapshot>,
    ) -> Result<HashMap<i64, GraphNodeMeta>> {
        if ids.is_empty() {
            return Ok(HashMap::new());
        }
        let mut unique_ids: Vec<i64> = Vec::with_capacity(ids.len());
        let mut seen: HashSet<i64> = HashSet::with_capacity(ids.len());
        for &id in ids {
            if seen.insert(id) {
                unique_ids.push(id);
            }
        }

        let mut out: HashMap<i64, GraphNodeMeta> = HashMap::with_capacity(unique_ids.len());

        if self.has_active_principal() {
            let proj_display = [
                mem_col::ID,
                mem_col::REPO_ID,
                mem_col::SYMBOL_PATH,
                mem_col::MEMORY_KIND,
            ];
            let proj_repo = [mem_col::ID, mem_col::REPO_ID];
            let proj_id_only = [mem_col::ID];
            let projection: &[u16] = if include_display_meta {
                &proj_display
            } else if allowed_repos.is_some() {
                &proj_repo
            } else {
                &proj_id_only
            };
            let tenant_key = tenant_id.to_be_bytes().to_vec();
            let repo_key = repo_id.map(|r| r.to_be_bytes().to_vec());

            for id in unique_ids {
                let mut conditions = vec![
                    Condition::Pk(Value::Int64(id).encode_key()),
                    Condition::BitmapEq {
                        column_id: mem_col::TENANT_ID,
                        value: tenant_key.clone(),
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
                if let Some(ref rk) = repo_key {
                    conditions.push(Condition::BitmapEq {
                        column_id: mem_col::REPO_ID,
                        value: rk.clone(),
                    });
                }
                if require_active {
                    conditions.push(Condition::BitmapEq {
                        column_id: mem_col::STATE,
                        value: b"active".to_vec(),
                    });
                }
                let query = Query {
                    conditions,
                    limit: Some(1),
                    offset: 0,
                };
                let rows = self.query_for_current_principal_at(
                    MEMORIES_TABLE,
                    &query,
                    Some(projection),
                    snapshot,
                )?;
                let Some(row) = rows.first() else {
                    continue;
                };
                let Some(Value::Int64(row_id_val)) = row.columns.get(&mem_col::ID) else {
                    continue;
                };
                if *row_id_val != id {
                    continue;
                }
                let row_repo = if include_display_meta || allowed_repos.is_some() {
                    let Some(Value::Int64(rid)) = row.columns.get(&mem_col::REPO_ID) else {
                        continue;
                    };
                    if let Some(allowed) = allowed_repos {
                        if !allowed.contains(rid) {
                            continue;
                        }
                    }
                    *rid
                } else {
                    repo_id.unwrap_or(0)
                };
                let symbol_path = if include_display_meta {
                    match row.columns.get(&mem_col::SYMBOL_PATH) {
                        Some(Value::Bytes(b)) => String::from_utf8_lossy(b).into_owned(),
                        _ => String::new(),
                    }
                } else {
                    String::new()
                };
                let memory_kind = if include_display_meta {
                    match row.columns.get(&mem_col::MEMORY_KIND) {
                        Some(Value::Bytes(b)) => String::from_utf8_lossy(b).into_owned(),
                        _ => String::new(),
                    }
                } else {
                    String::new()
                };
                out.insert(
                    id,
                    GraphNodeMeta {
                        id,
                        repo_id: row_repo,
                        symbol_path,
                        memory_kind,
                    },
                );
            }
            return Ok(out);
        }

        // Unmasked fast path (no active principal; tables with security policies fail closed
        // inside `query_for_current_principal_at` / `with_authorized_read_context`).
        let decode_unmasked = |row: &mongreldb_core::Row,
                               expected_id: i64|
         -> Option<GraphNodeMeta> {
            let Some(Value::Int64(row_id_val)) = row.columns.get(&mem_col::ID) else {
                return None;
            };
            if *row_id_val != expected_id {
                return None;
            }
            let Some(Value::Int64(row_tenant)) = row.columns.get(&mem_col::TENANT_ID) else {
                return None;
            };
            if *row_tenant != tenant_id {
                return None;
            }
            let Some(Value::Int64(row_repo)) = row.columns.get(&mem_col::REPO_ID) else {
                return None;
            };
            if let Some(req_repo) = repo_id {
                if *row_repo != req_repo {
                    return None;
                }
            }
            if let Some(allowed) = allowed_repos {
                if !allowed.contains(row_repo) {
                    return None;
                }
            }
            let Some(Value::Bytes(state_bytes)) = row.columns.get(&mem_col::STATE) else {
                return None;
            };
            if require_active && state_bytes.as_slice() != b"active" {
                return None;
            }
            let Some(Value::Int64(valid_from)) = row.columns.get(&mem_col::VALID_FROM_TS) else {
                return None;
            };
            let Some(Value::Int64(valid_to)) = row.columns.get(&mem_col::VALID_TO_TS) else {
                return None;
            };
            if *valid_from > probe_ts || *valid_to < probe_ts {
                return None;
            }
            let symbol_path = if include_display_meta {
                match row.columns.get(&mem_col::SYMBOL_PATH) {
                    Some(Value::Bytes(b)) => String::from_utf8_lossy(b).into_owned(),
                    _ => String::new(),
                }
            } else {
                String::new()
            };
            let memory_kind = if include_display_meta {
                match row.columns.get(&mem_col::MEMORY_KIND) {
                    Some(Value::Bytes(b)) => String::from_utf8_lossy(b).into_owned(),
                    _ => String::new(),
                }
            } else {
                String::new()
            };
            Some(GraphNodeMeta {
                id: expected_id,
                repo_id: *row_repo,
                symbol_path,
                memory_kind,
            })
        };

        // Use strictly projected `Query::pk` lookups so sorted runs NEVER decode heavy
        // `DENSE_VEC`, `CONTENT`, `SPARSE_TERMS`, `SHINGLES`, or `BM25_TEXT` pages for
        // graph endpoint authorization.
        let proj_display = [
            mem_col::ID,
            mem_col::TENANT_ID,
            mem_col::REPO_ID,
            mem_col::STATE,
            mem_col::VALID_FROM_TS,
            mem_col::VALID_TO_TS,
            mem_col::SYMBOL_PATH,
            mem_col::MEMORY_KIND,
        ];
        let proj_base = [
            mem_col::ID,
            mem_col::TENANT_ID,
            mem_col::REPO_ID,
            mem_col::STATE,
            mem_col::VALID_FROM_TS,
            mem_col::VALID_TO_TS,
        ];
        let projection: &[u16] = if include_display_meta {
            &proj_display
        } else {
            &proj_base
        };

        for id in unique_ids {
            self.rowid_fallback_scans.fetch_add(1, Ordering::Relaxed);
            let query = Query::pk(Value::Int64(id).encode_key());
            let rows = self.query_for_current_principal_at(
                MEMORIES_TABLE,
                &query,
                Some(projection),
                snapshot,
            )?;
            let Some(row) = rows.first() else {
                continue;
            };
            if row.columns.get(&mem_col::ID) == Some(&Value::Int64(id)) {
                if snapshot.is_none() {
                    self.record_row_id_mapping(id, row.row_id);
                } else {
                    self.record_row_id_hint_if_absent(id, row.row_id);
                }
                if let Some(meta) = decode_unmasked(row, id) {
                    out.insert(id, meta);
                }
            }
        }

        Ok(out)
    }

    /// Fetch a batch of memory rows by storage `RowId` visible to the current principal.
    pub fn get_memories_by_row_ids(&self, row_ids: &[RowId]) -> Result<HashMap<i64, MemoryRecord>> {
        self.get_memories_by_row_ids_at(row_ids, None)
    }

    /// Snapshot-pinned variant of `get_memories_by_row_ids` (P1.2).
    pub fn get_memories_by_row_ids_at(
        &self,
        row_ids: &[RowId],
        snapshot: Option<Snapshot>,
    ) -> Result<HashMap<i64, MemoryRecord>> {
        if row_ids.is_empty() {
            return Ok(HashMap::new());
        }
        if let Some(snap) = snapshot {
            let principal = self.db.principal_snapshot();
            let catalog_bound = principal.as_ref().is_some_and(|p| p.user_id != 0);
            let rows = self.db.with_authorized_read_context(
                MEMORIES_TABLE,
                principal.as_ref(),
                catalog_bound,
                None,
                None,
                Some(snap),
                |table, s, allowed, eff_p| {
                    let allowed_cols = self.db.select_column_ids_for(MEMORIES_TABLE, eff_p)?;
                    let mut seen: HashSet<RowId> = HashSet::with_capacity(row_ids.len());
                    let mut rows = Vec::with_capacity(row_ids.len());
                    for &row_id in row_ids {
                        if !seen.insert(row_id) {
                            continue;
                        }
                        if let Some(allowed_set) = allowed {
                            if !allowed_set.contains(&row_id) {
                                continue;
                            }
                        }
                        if let Some(mut row) = table.get(row_id, s) {
                            if allowed_cols.len() < table.schema().columns.len() {
                                row.columns.retain(|cid, _| allowed_cols.contains(cid));
                            }
                            rows.push(row);
                        }
                    }
                    self.db.mask_rows_for(MEMORIES_TABLE, &mut rows, eff_p)?;
                    Ok(rows)
                },
            )?;
            let mut out = HashMap::with_capacity(rows.len());
            for row in &rows {
                if let Some(rec) = MemoryRecord::from_row(row) {
                    out.insert(rec.id, rec);
                }
            }
            return Ok(out);
        }
        let mut seen: HashSet<RowId> = HashSet::with_capacity(row_ids.len());
        let mut out = HashMap::with_capacity(row_ids.len());
        for &row_id in row_ids {
            if !seen.insert(row_id) {
                continue;
            }
            if let Some(row) = self.db.get_for_current_principal(MEMORIES_TABLE, row_id)? {
                if let Some(rec) = MemoryRecord::from_row(&row) {
                    self.record_row_id_mapping(rec.id, row.row_id);
                    out.insert(rec.id, rec);
                }
            }
        }
        Ok(out)
    }

    /// Resolve semantic memory IDs to cached storage `RowId`s from the in-memory `id_to_rowid`
    /// index without ever casting semantic memory IDs into `RowId`s. Returns `(cached_pairs, missing_ids)`
    /// preserving input order (deduplicated).
    pub fn lookup_cached_row_ids(&self, ids: &[i64]) -> (Vec<(i64, RowId)>, Vec<i64>) {
        let mut cached = Vec::new();
        let mut missing = Vec::new();
        let mut seen = HashSet::with_capacity(ids.len());
        let guard = self.id_to_rowid.lock().ok();
        for &id in ids {
            if !seen.insert(id) {
                continue;
            }
            if let Some(rid) = guard.as_ref().and_then(|m| m.get(&id).copied()) {
                cached.push((id, rid));
            } else {
                missing.push(id);
            }
        }
        (cached, missing)
    }

    /// Resolve the current active revision head for `(tenant_id, origin_lineage_id)` valid at
    /// `now_ns` (`valid_from_ts <= now_ns <= valid_to_ts`), optionally pinned to an MVCC
    /// `snapshot`. Returns `None` when the lineage has no currently-valid active revision
    /// (e.g. retired, expired, future-dated, or unauthorized).
    pub fn get_active_head_for_lineage_at(
        &self,
        tenant_id: i64,
        origin_lineage_id: i64,
        now_ns: i64,
        snapshot: Option<Snapshot>,
    ) -> Result<Option<MemoryRecord>> {
        let query = Query {
            conditions: vec![
                Condition::BitmapEq {
                    column_id: mem_col::TENANT_ID,
                    value: tenant_id.to_be_bytes().to_vec(),
                },
                Condition::BitmapEq {
                    column_id: mem_col::STATE,
                    value: b"active".to_vec(),
                },
            ],
            limit: None,
            offset: 0,
        };
        let rows = self.query_for_current_principal_at(MEMORIES_TABLE, &query, None, snapshot)?;
        let mut best: Option<(RowId, MemoryRecord)> = None;
        for row in &rows {
            let Some(rec) = MemoryRecord::from_row(row) else {
                continue;
            };
            if rec.tenant_id != tenant_id
                || rec.origin_lineage_id != origin_lineage_id
                || rec.state != "active"
                || rec.valid_from_ts > now_ns
                || rec.valid_to_ts < now_ns
            {
                continue;
            }
            let replace = match &best {
                None => true,
                Some((_, cur)) => (rec.valid_from_ts, rec.id) > (cur.valid_from_ts, cur.id),
            };
            if replace {
                best = Some((row.row_id, rec));
            }
        }
        if let Some((rid, rec)) = best {
            if snapshot.is_none() {
                self.record_row_id_mapping(rec.id, rid);
            }
            return Ok(Some(rec));
        }
        Ok(None)
    }

    pub fn db(&self) -> &Database {
        &self.db
    }

    /// Exact scoped lookup of memories matching `(tenant_id, repo_id, symbol_path)`
    /// respecting either active state (`as_of_ts == None`) or inclusive historical validity.
    pub fn find_by_symbol_path(
        &self,
        tenant_id: i64,
        repo_id: i64,
        symbol_path: &str,
        as_of_ts: Option<i64>,
    ) -> Result<Vec<MemoryRecord>> {
        self.find_by_symbol_path_at(tenant_id, repo_id, symbol_path, as_of_ts, None)
    }

    fn has_symbol_bitmap_index(&self) -> bool {
        self.db.table(MEMORIES_TABLE).ok().is_some_and(|tbl| {
            let guard = tbl.lock();
            guard.schema().indexes.iter().any(|ix| {
                ix.column_id == mem_col::SYMBOL_PATH
                    && ix.kind == mongreldb_core::schema::IndexKind::Bitmap
            })
        })
    }

    /// Snapshot-pinned variant of `find_by_symbol_path` (P1.2).
    pub fn find_by_symbol_path_at(
        &self,
        tenant_id: i64,
        repo_id: i64,
        symbol_path: &str,
        as_of_ts: Option<i64>,
        snapshot: Option<Snapshot>,
    ) -> Result<Vec<MemoryRecord>> {
        self.find_by_symbol_path_internal(tenant_id, repo_id, symbol_path, as_of_ts, snapshot, None)
    }

    /// Bounded exact-symbol lookup (Codex P1-05): uses exact `BitmapEq` on `symbol_path` when
    /// indexed (preventing `foo#part1` from scanning `foo#part10`/`foo#part100`) and enforces a
    /// hard DB-side row limit before materializing records. Fails closed on empty symbol or 0 limit.
    pub fn find_by_symbol_path_bounded_at(
        &self,
        tenant_id: i64,
        repo_id: i64,
        symbol_path: &str,
        as_of_ts: Option<i64>,
        snapshot: Option<Snapshot>,
        max_rows: usize,
    ) -> Result<Vec<MemoryRecord>> {
        if symbol_path.is_empty() || max_rows == 0 {
            return Ok(Vec::new());
        }
        self.find_by_symbol_path_internal(
            tenant_id,
            repo_id,
            symbol_path,
            as_of_ts,
            snapshot,
            Some(max_rows),
        )
    }

    fn find_by_symbol_path_internal(
        &self,
        tenant_id: i64,
        repo_id: i64,
        symbol_path: &str,
        as_of_ts: Option<i64>,
        snapshot: Option<Snapshot>,
        limit: Option<usize>,
    ) -> Result<Vec<MemoryRecord>> {
        let mut conditions = vec![
            Condition::BitmapEq {
                column_id: mem_col::TENANT_ID,
                value: tenant_id.to_be_bytes().to_vec(),
            },
            Condition::BitmapEq {
                column_id: mem_col::REPO_ID,
                value: repo_id.to_be_bytes().to_vec(),
            },
        ];
        match as_of_ts {
            Some(ts) => {
                conditions.push(Condition::Range {
                    column_id: mem_col::VALID_FROM_TS,
                    lo: i64::MIN,
                    hi: ts,
                });
                conditions.push(Condition::Range {
                    column_id: mem_col::VALID_TO_TS,
                    lo: ts,
                    hi: i64::MAX,
                });
            }
            None => {
                conditions.push(Condition::BitmapEq {
                    column_id: mem_col::STATE,
                    value: b"active".to_vec(),
                });
            }
        }
        let exact_index_filter = if !symbol_path.is_empty() {
            if self.has_symbol_bitmap_index() {
                conditions.push(Condition::BitmapEq {
                    column_id: mem_col::SYMBOL_PATH,
                    value: symbol_path.as_bytes().to_vec(),
                });
                true
            } else {
                conditions.push(Condition::FmContains {
                    column_id: mem_col::SYMBOL_PATH,
                    pattern: symbol_path.as_bytes().to_vec(),
                });
                false
            }
        } else {
            false
        };
        let projection = (!self.has_active_principal()).then(|| self.memory_record_projection());
        if exact_index_filter {
            let query = Query {
                conditions,
                limit,
                offset: 0,
            };
            let rows =
                self.query_for_current_principal_at(MEMORIES_TABLE, &query, projection, snapshot)?;
            let mut out = Vec::new();
            for row in &rows {
                if let Some(rec) = MemoryRecord::from_row(row) {
                    if rec.symbol_path == symbol_path {
                        out.push(rec);
                    }
                }
            }
            out.sort_by_key(|r| r.id);
            Ok(out)
        } else {
            // FmContains (when the symbol bitmap index is absent) or empty symbol_path can
            // match substring/prefix collisions before exact equality filtering. Always page in
            // bounded batches on a pinned snapshot until `limit` exact matches are collected or
            // the scan is exhausted so collisions can neither suppress exact matches nor
            // materialize unbounded rows in a single DB query.
            const PAGE_SIZE: usize = 64;
            const UNBOUNDED_PAGE_SIZE: usize = 256;
            let owned_snap = if snapshot.is_none() {
                Some(self.begin_turn_snapshot())
            } else {
                None
            };
            let page_snapshot = snapshot.or_else(|| owned_snap.as_ref().map(|s| s.snapshot()));
            let mut out = Vec::new();
            let mut offset = 0usize;
            loop {
                let batch_size = match limit {
                    Some(max_rows) => {
                        if out.len() >= max_rows {
                            break;
                        }
                        PAGE_SIZE.max(max_rows)
                    }
                    None => UNBOUNDED_PAGE_SIZE,
                };
                let query = Query {
                    conditions: conditions.clone(),
                    limit: Some(batch_size),
                    offset,
                };
                let rows = self.query_for_current_principal_at(
                    MEMORIES_TABLE,
                    &query,
                    projection,
                    page_snapshot,
                )?;
                let fetched = rows.len();
                for row in &rows {
                    if let Some(rec) = MemoryRecord::from_row(row) {
                        if rec.symbol_path == symbol_path {
                            out.push(rec);
                            if limit.is_some_and(|max_rows| out.len() >= max_rows) {
                                break;
                            }
                        }
                    }
                }
                if fetched < batch_size || limit.is_some_and(|max_rows| out.len() >= max_rows) {
                    break;
                }
                offset = offset.saturating_add(fetched);
            }
            out.sort_by_key(|r| r.id);
            if let Some(max_rows) = limit {
                out.truncate(max_rows);
            }
            Ok(out)
        }
    }

    /// Atomically check active scoped duplicates/collisions under `mutation_lock` and
    /// insert `input` if no exact duplicate exists. Propagates lookup errors fail-closed.
    pub fn insert_memory_dedup(&self, input: &MemoryInput) -> Result<DedupWriteOutcome> {
        self.insert_memory_dedup_with_outbox(input, |_| Ok(None))
    }

    /// Atomically deduplicate/check collisions and insert a memory together with an
    /// optional pending `turn_ledger_outbox` receipt inside one transaction (Codex R7 P1-01).
    ///
    /// `make_outbox` is invoked only on the `Inserted` branch with the detected
    /// `collision_id`, so duplicate hits never allocate `outbox_id`/`op_ordinal` and
    /// colliding inserts persist the exact `collision_hint`.
    pub fn insert_memory_dedup_with_outbox(
        &self,
        input: &MemoryInput,
        make_outbox: impl FnOnce(Option<i64>) -> Result<Option<OutboxReceipt>>,
    ) -> Result<DedupWriteOutcome> {
        self.ensure_writable("insert_memory_dedup_with_outbox")?;
        let _guard = self
            .mutation_lock
            .lock()
            .map_err(|_| MindfallError::Runtime("mutation_lock poisoned".into()))?;

        let existing =
            self.find_by_symbol_path(input.tenant_id, input.repo_id, &input.symbol_path, None)?;
        let mut collision_id: Option<i64> = None;
        for rec in existing {
            if rec.memory_kind == input.memory_kind
                && rec.symbol_path == input.symbol_path
                && rec.content == input.content
            {
                return Ok(DedupWriteOutcome::Duplicate(rec));
            }
            if collision_id.is_none()
                && !input.symbol_path.is_empty()
                && rec.memory_kind == input.memory_kind
                && rec.symbol_path == input.symbol_path
            {
                collision_id = Some(rec.id);
            }
        }
        let outbox = make_outbox(collision_id)?;
        self.insert_memory_batch_locked_with_outbox(std::slice::from_ref(input), outbox.as_ref())?;
        Ok(DedupWriteOutcome::Inserted {
            id: input.id,
            collision_id,
        })
    }

    /// Idle pure-Rust episodic consolidation: scans active episodic (`note`, `bug`)
    /// records in `(tenant_id, repo_id)`, clusters near-duplicates with token Jaccard
    /// similarity >= `similarity_threshold` (size >= `min_group_size`), writes a canonical
    /// `summary` record retaining `source_episode_ids` provenance, and bi-temporally
    /// retires/supersedes the redundant raw episodes. Idempotent on re-run.
    pub fn consolidate_episodes(
        &self,
        tenant_id: i64,
        repo_id: i64,
        similarity_threshold: f64,
        min_group_size: usize,
        now_ns: i64,
    ) -> Result<ConsolidationReport> {
        self.ensure_writable("consolidate_episodes")?;
        use crate::tokenizer::{encode_boosted_sparse_terms, tokenize_code};

        let min_group = min_group_size.max(2);
        let thresh = similarity_threshold.clamp(0.1, 1.0);
        let query = Query {
            conditions: vec![
                Condition::BitmapEq {
                    column_id: mem_col::TENANT_ID,
                    value: tenant_id.to_be_bytes().to_vec(),
                },
                Condition::BitmapEq {
                    column_id: mem_col::REPO_ID,
                    value: repo_id.to_be_bytes().to_vec(),
                },
                Condition::BitmapEq {
                    column_id: mem_col::STATE,
                    value: b"active".to_vec(),
                },
            ],
            limit: None,
            offset: 0,
        };
        let rows = self
            .db
            .query_for_current_principal(MEMORIES_TABLE, &query, None)?;
        let mut episodes: Vec<(MemoryRecord, Option<Vec<f32>>)> = rows
            .iter()
            .filter_map(|row| {
                let rec = MemoryRecord::from_row(row)?;
                if (rec.memory_kind == "note" || rec.memory_kind == "bug")
                    && rec.trust_ring <= MemoryTrustRing::AssistantDerived
                    && !rec.content.starts_with("[consolidated_from:")
                    && !is_ingested_corpus_chunk_path(&rec.symbol_path)
                {
                    let dense = match row.columns.get(&mem_col::DENSE_VEC) {
                        Some(Value::Embedding(v)) => Some(v.clone()),
                        _ => None,
                    };
                    Some((rec, dense))
                } else {
                    None
                }
            })
            .collect();
        episodes.sort_by_key(|(r, _)| r.id);

        let mut report = ConsolidationReport {
            active_episodes_scanned: episodes.len(),
            ..Default::default()
        };
        if episodes.len() < min_group {
            return Ok(report);
        }

        // Partition deterministically by (memory_kind, symbol_path, trust_ring) before
        // tokenizing or running pairwise Jaccard so unique-path buckets skip in O(1).
        let mut buckets: BTreeMap<(String, String, i64), Vec<usize>> = BTreeMap::new();
        for (idx, (rec, _)) in episodes.iter().enumerate() {
            buckets
                .entry((
                    rec.memory_kind.clone(),
                    rec.symbol_path.clone(),
                    rec.trust_ring.rank(),
                ))
                .or_default()
                .push(idx);
        }
        let mut assigned = vec![false; episodes.len()];
        let mut preserved_indices: HashSet<usize> = HashSet::new();

        for bucket_indices in buckets.into_values() {
            if bucket_indices.len() < min_group {
                continue;
            }
            let bucket_tokens: Vec<HashSet<String>> = bucket_indices
                .iter()
                .map(|&idx| {
                    let r = &episodes[idx].0;
                    tokenize_code(&format!("{} {}", r.symbol_path, r.content))
                        .into_iter()
                        .collect()
                })
                .collect();

            for pos_i in 0..bucket_indices.len() {
                let i = bucket_indices[pos_i];
                if assigned[i] {
                    continue;
                }
                let mut cluster_indices = vec![i];
                for pos_j in (pos_i + 1)..bucket_indices.len() {
                    let j = bucket_indices[pos_j];
                    if assigned[j] {
                        continue;
                    }
                    let a = &bucket_tokens[pos_i];
                    let b = &bucket_tokens[pos_j];
                    let inter = a.intersection(b).count() as f64;
                    let union = a.union(b).count() as f64;
                    let jaccard = if union > 0.0 { inter / union } else { 0.0 };
                    if jaccard >= thresh {
                        cluster_indices.push(j);
                    }
                }
                if cluster_indices.len() < min_group {
                    continue;
                }
                // Keep the newest/most detailed episode as the canonical body, retaining all IDs.
                // Guard against silent information loss: leave any non-selected episode carrying
                // unique hard technical literals active and out of the retired cluster.
                let best_idx = *cluster_indices
                    .iter()
                    .max_by_key(|&&idx| (episodes[idx].0.content.len(), episodes[idx].0.id))
                    .unwrap();
                let canonical_lits =
                    extract_hard_consolidation_literals(&episodes[best_idx].0.content);
                let mut safe_cluster = Vec::with_capacity(cluster_indices.len());
                for &idx in &cluster_indices {
                    if idx == best_idx
                        || extract_hard_consolidation_literals(&episodes[idx].0.content)
                            .is_subset(&canonical_lits)
                    {
                        safe_cluster.push(idx);
                    } else {
                        preserved_indices.insert(idx);
                    }
                }
                if safe_cluster.len() < min_group {
                    continue;
                }
                for &idx in &safe_cluster {
                    assigned[idx] = true;
                }
                let cluster_indices = safe_cluster;

                let source_ids: Vec<i64> = cluster_indices
                    .iter()
                    .map(|&idx| episodes[idx].0.id)
                    .collect();
                let max_source_valid_from = cluster_indices
                    .iter()
                    .map(|&idx| episodes[idx].0.valid_from_ts)
                    .max()
                    .unwrap_or(now_ns);
                let effective_ts = now_ns.max(
                    max_source_valid_from
                        .checked_add(1)
                        .ok_or_else(|| MindfallError::Runtime("timestamp overflow".into()))?,
                );
                let old_valid_to = effective_ts
                    .checked_sub(1)
                    .ok_or_else(|| MindfallError::Runtime("timestamp underflow".into()))?;

                let source_ids_str = source_ids
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                let canonical_symbol = episodes[best_idx].0.symbol_path.clone();
                let canonical_content = format!(
                    "[consolidated_from:{}] {}",
                    source_ids_str, episodes[best_idx].0.content
                );
                let canonical_id = self.next_memory_id();
                let sparse_terms = encode_boosted_sparse_terms(
                    &format!("{} {}", canonical_symbol, canonical_content),
                    2.5,
                );
                let canonical_input = MemoryInput {
                    id: canonical_id,
                    tenant_id,
                    repo_id,
                    state: "active".into(),
                    memory_kind: "summary".into(),
                    origin_lineage_id: episodes[cluster_indices[0]].0.origin_lineage_id,
                    symbol_path: canonical_symbol,
                    content: canonical_content,
                    dense_vec: episodes[best_idx].1.clone(),
                    sparse_terms,
                    valid_from_ts: effective_ts,
                    valid_to_ts: VALID_OPEN_END,
                    ingested_at: effective_ts,
                    superseded_by: None,
                    trust_ring: episodes[best_idx].0.trust_ring,
                };

                // Atomically revalidate all source episodes and commit retirements + canonical summary in ONE txn
                let _guard = self
                    .mutation_lock
                    .lock()
                    .map_err(|_| MindfallError::Runtime("mutation_lock poisoned".into()))?;
                let fresh = self.get_memories(&source_ids)?;
                if source_ids
                    .iter()
                    .any(|sid| fresh.get(sid).is_none_or(|r| r.state != "active"))
                {
                    continue;
                }
                let mut retire_updates: Vec<(RowId, Vec<(u16, Value)>)> =
                    Vec::with_capacity(source_ids.len());
                self.ensure_kv_inv_outbox_table_locked()?;
                let (first_kv_inv_id, next_kv_inv_id) =
                    self.peek_kv_inv_id_range_locked(source_ids.len())?;
                let mut kv_inv_rows: Vec<Vec<(u16, Value)>> = Vec::with_capacity(source_ids.len());
                for (idx, &sid) in source_ids.iter().enumerate() {
                    let row_id = self.find_memory_row_id(sid)?;
                    retire_updates.push((
                        row_id,
                        vec![
                            (mem_col::STATE, Value::Bytes(b"superseded".to_vec())),
                            (mem_col::VALID_TO_TS, Value::Int64(old_valid_to)),
                            (mem_col::SUPERSEDED_BY, Value::Int64(canonical_id)),
                        ],
                    ));
                    // Codex R16 P1: Emit transactional KV invalidation receipt for every retired episode.
                    kv_inv_rows.push(vec![
                        (
                            kv_inv_col::OUTBOX_ID,
                            Value::Int64(first_kv_inv_id + idx as i64),
                        ),
                        (kv_inv_col::TENANT_ID, Value::Int64(tenant_id)),
                        (kv_inv_col::REPO_ID, Value::Int64(repo_id)),
                        (kv_inv_col::MEMORY_ID, Value::Int64(sid)),
                        (kv_inv_col::RECORDED_AT_NS, Value::Int64(effective_ts)),
                        (kv_inv_col::FLUSHED, Value::Int64(0)),
                    ]);
                }
                let mut txn = self.db.begin();
                let canonical_cells = self.build_memory_cells(&canonical_input)?;
                txn.update_many(MEMORIES_TABLE, retire_updates)?;
                txn.put_batch(KV_INVALIDATION_OUTBOX_TABLE, kv_inv_rows)?;
                txn.put(MEMORIES_TABLE, canonical_cells)?;
                txn.put(
                    MEMORY_STATS_TABLE,
                    vec![
                        (stats_col::MEMORY_ID, Value::Int64(canonical_id)),
                        (stats_col::ACCESS_COUNT, Value::Int64(0)),
                        (stats_col::LAST_ACCESSED_AT, Value::Int64(effective_ts)),
                        (stats_col::EPISODIC_UTILITY, Value::Float64(0.0)),
                        (stats_col::FEEDBACK_COUNT, Value::Int64(0)),
                    ],
                )?;
                // Reserve durable ID lease BEFORE committing so post-commit cleanup can never fail.
                self.reserve_next_id_lease_for(canonical_id)?;
                txn.commit()?;
                self.next_kv_inv_id.store(next_kv_inv_id, Ordering::SeqCst);
                for &sid in &source_ids {
                    self.invalidate_row_id_mapping(sid);
                }
                self.advance_next_id_in_memory(canonical_id);

                report.clusters_consolidated += 1;
                report.episodes_superseded += source_ids.len();
                report.canonical_ids.push(canonical_id);
            }
        }
        report.episodes_preserved_for_unique_literals = preserved_indices.len();
        Ok(report)
    }

    fn init_tables(
        db: &Database,
        dim: u32,
        generated_spec: Option<GeneratedEmbeddingSpec>,
        quantization: AnnQuantization,
        index_symbol_bitmap: bool,
    ) -> Result<()> {
        let mem_schema = if index_symbol_bitmap {
            memories_schema(dim, generated_spec, quantization)
        } else {
            memories_schema_with_options(dim, generated_spec, quantization, false)
        };
        db.create_table(MEMORIES_TABLE, mem_schema)?;
        db.create_table(MEMORY_STATS_TABLE, memory_stats_schema())?;
        db.create_table(RECALL_TELEMETRY_TABLE, recall_telemetry_schema())?;
        db.create_table(TURN_OUTBOX_TABLE, turn_outbox_schema())?;
        db.create_table(REPOS_TABLE, repos_schema())?;
        db.set_history_retention_epochs(DEFAULT_HISTORY_RETENTION_EPOCHS)?;
        Ok(())
    }

    /// Scan `turn_ledger_outbox` and report `(max_id, complete_visibility)`.
    ///
    /// Returns `complete_visibility = false` if RLS filters out any physical row
    /// or hides/masks `outbox_id` so restricted principals never initialize the
    /// allocator below the true global maximum (Codex R9 P1-01).
    fn scan_max_outbox_id(db: &Database) -> Result<(i64, bool)> {
        let physical_count = db.table(TURN_OUTBOX_TABLE)?.lock().count();
        let rows = db.rows_for(TURN_OUTBOX_TABLE, None)?;
        if (rows.len() as u64) != physical_count {
            return Ok((0, false));
        }
        let mut max_id: i64 = 0;
        for r in &rows {
            match r.columns.get(&outbox_col::OUTBOX_ID) {
                Some(Value::Int64(v)) if *v > 0 => {
                    if *v > max_id {
                        max_id = *v;
                    }
                }
                None => return Ok((0, false)),
                Some(other) => {
                    return Err(MindfallError::Validation(format!(
                        "malformed turn_ledger_outbox.outbox_id value: {other:?}"
                    )));
                }
            }
        }
        Ok((max_id, true))
    }

    fn ensure_outbox_table(&self) -> Result<()> {
        if self.db.table(TURN_OUTBOX_TABLE).is_err() {
            self.ensure_writable("ensure_outbox_table")?;
            self.db
                .create_table(TURN_OUTBOX_TABLE, turn_outbox_schema())?;
        }
        Ok(())
    }

    fn kv_inv_table_exists(&self) -> Result<bool> {
        match self.db.table(KV_INVALIDATION_OUTBOX_TABLE) {
            Ok(_) => Ok(true),
            Err(e) => {
                let msg = e.to_string().to_ascii_lowercase();
                if msg.contains("not found")
                    || msg.contains("unknown table")
                    || msg.contains("does not exist")
                {
                    Ok(false)
                } else {
                    Err(e.into())
                }
            }
        }
    }

    fn ensure_kv_inv_outbox_table_locked(&self) -> Result<()> {
        if !self.kv_inv_table_exists()? {
            self.db.create_table(
                KV_INVALIDATION_OUTBOX_TABLE,
                kv_invalidation_outbox_schema(),
            )?;
            self.next_kv_inv_id.store(1, Ordering::SeqCst);
            return Ok(());
        }
        if self.next_kv_inv_id.load(Ordering::SeqCst) == 0 {
            let rows = self.db.query_for_current_principal(
                KV_INVALIDATION_OUTBOX_TABLE,
                &Query {
                    conditions: vec![],
                    limit: None,
                    offset: 0,
                },
                Some(&[kv_inv_col::OUTBOX_ID]),
            )?;
            let mut max_id = 0i64;
            for r in &rows {
                if let Some(Value::Int64(id)) = r.columns.get(&kv_inv_col::OUTBOX_ID) {
                    max_id = max_id.max(*id);
                }
            }
            self.next_kv_inv_id
                .store(max_id.saturating_add(1), Ordering::SeqCst);
        }
        Ok(())
    }

    /// Compute a non-mutating `[first_id, next_id)` range of monotonic `kv_invalidation_outbox`
    /// IDs under `mutation_lock`. Callers must store `next_id` into `self.next_kv_inv_id` ONLY
    /// after `txn.commit()?` succeeds so commit-time rejections never burn or wrap outbox IDs.
    fn peek_kv_inv_id_range_locked(&self, count: usize) -> Result<(i64, i64)> {
        let start = self.next_kv_inv_id.load(Ordering::SeqCst);
        if count == 0 {
            return Ok((start, start));
        }
        let count_i64 = i64::try_from(count).map_err(|_| {
            MindfallError::Validation("kv_invalidation_outbox batch size overflow".into())
        })?;
        let next = start.checked_add(count_i64).ok_or_else(|| {
            MindfallError::Validation("kv_invalidation_outbox ID sequence overflow".into())
        })?;
        if start <= 0 || next <= 0 || next == i64::MAX {
            return Err(MindfallError::Validation(
                "kv_invalidation_outbox ID sequence overflow".into(),
            ));
        }
        Ok((start, next))
    }

    /// Fail closed if ANY ID in `ids` already exists globally in `MEMORIES_TABLE` (including
    /// active, historical superseded, higher-trust, or other-tenant rows hidden by RLS).
    /// Prevents `txn.put` / `txn.put_batch` primary-key upserts from silently overwriting
    /// existing memory records. Caller must hold `mutation_lock`.
    fn ensure_memory_ids_absent_locked(&self, ids: &[i64]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let handle = self.db.table(MEMORIES_TABLE)?;
        let mut table = handle.lock();
        table.ensure_indexes_complete()?;
        for &id in ids {
            let pk_bytes = Value::Int64(id).encode_key();
            if table
                .lookup_pk(&pk_bytes)
                .is_some_and(|rid| table.get(rid, Snapshot::unbounded()).is_some())
            {
                return Err(MindfallError::Validation(format!(
                    "replacement id={id} already exists in memories"
                )));
            }
        }
        Ok(())
    }

    /// Return `(outbox_id, memory_id)` pairs for all unacknowledged `kv_invalidation_outbox`
    /// receipts belonging to `tenant_id`, ordered by `outbox_id`.
    pub fn pending_kv_invalidation_receipts(&self, tenant_id: i64) -> Result<Vec<(i64, i64)>> {
        if tenant_id <= 0 {
            return Err(MindfallError::Validation(format!(
                "invalid tenant_id={tenant_id}: must be positive"
            )));
        }
        if !self.kv_inv_table_exists()? {
            return Ok(Vec::new());
        }
        let rows = self.db.query_for_current_principal(
            KV_INVALIDATION_OUTBOX_TABLE,
            &Query {
                conditions: vec![
                    Condition::BitmapEq {
                        column_id: kv_inv_col::TENANT_ID,
                        value: tenant_id.to_be_bytes().to_vec(),
                    },
                    Condition::BitmapEq {
                        column_id: kv_inv_col::FLUSHED,
                        value: 0i64.to_be_bytes().to_vec(),
                    },
                ],
                limit: None,
                offset: 0,
            },
            Some(&[
                kv_inv_col::OUTBOX_ID,
                kv_inv_col::TENANT_ID,
                kv_inv_col::MEMORY_ID,
            ]),
        )?;
        let mut out = Vec::with_capacity(rows.len());
        for r in &rows {
            match (
                r.columns.get(&kv_inv_col::OUTBOX_ID),
                r.columns.get(&kv_inv_col::TENANT_ID),
                r.columns.get(&kv_inv_col::MEMORY_ID),
            ) {
                (Some(Value::Int64(oid)), Some(Value::Int64(tid)), Some(Value::Int64(mid)))
                    if *oid > 0 && *tid == tenant_id && *mid > 0 =>
                {
                    out.push((*oid, *mid));
                }
                other => {
                    return Err(MindfallError::Validation(format!(
                        "malformed kv_invalidation_outbox pending row: {other:?}"
                    )));
                }
            }
        }
        out.sort_unstable_by_key(|&(oid, _)| oid);
        Ok(out)
    }

    /// Mark the specified `kv_invalidation_outbox` receipts flushed in one transaction
    /// after durable `PrefixKvCacheIndex` invalidation succeeds.
    pub fn ack_kv_invalidation_receipts(&self, outbox_ids: &[i64]) -> Result<()> {
        self.ensure_writable("ack_kv_invalidation_receipts")?;
        if outbox_ids.is_empty() {
            return Ok(());
        }
        for &oid in outbox_ids {
            if oid <= 0 {
                return Err(MindfallError::Validation(format!(
                    "invalid outbox_id={oid}: must be positive"
                )));
            }
        }
        if !self.kv_inv_table_exists()? {
            return Err(MindfallError::Validation(
                "cannot acknowledge kv_invalidation_outbox receipts: table does not exist".into(),
            ));
        }
        let _guard = self.mutation_lock.lock().expect("mutation lock poisoned");
        let id_set: HashSet<i64> = outbox_ids.iter().copied().collect();
        let rows = self.db.query_for_current_principal(
            KV_INVALIDATION_OUTBOX_TABLE,
            &Query {
                conditions: vec![Condition::BitmapEq {
                    column_id: kv_inv_col::FLUSHED,
                    value: 0i64.to_be_bytes().to_vec(),
                }],
                limit: None,
                offset: 0,
            },
            Some(&[kv_inv_col::OUTBOX_ID]),
        )?;
        let mut matched: HashSet<i64> = HashSet::new();
        let updates: Vec<(RowId, Vec<(u16, Value)>)> = rows
            .into_iter()
            .filter_map(|r| match r.columns.get(&kv_inv_col::OUTBOX_ID) {
                Some(Value::Int64(oid)) if id_set.contains(oid) => {
                    matched.insert(*oid);
                    Some((r.row_id, vec![(kv_inv_col::FLUSHED, Value::Int64(1))]))
                }
                _ => None,
            })
            .collect();
        if matched.len() != id_set.len() {
            let missing: Vec<i64> = id_set.difference(&matched).copied().collect();
            return Err(MindfallError::Validation(format!(
                "missing or already-flushed kv_invalidation_outbox receipt(s): {missing:?}"
            )));
        }
        let mut txn = self.db.begin();
        txn.update_many(KV_INVALIDATION_OUTBOX_TABLE, updates)?;
        txn.commit()?;
        Ok(())
    }

    /// Allocate the next monotonic outbox receipt ID (must be called under `mutation_lock`
    /// with a trusted outbox ID allocator).
    pub fn try_next_outbox_id(&self) -> Result<i64> {
        self.ensure_writable("try_next_outbox_id")?;
        if !self.outbox_id_trusted.load(Ordering::SeqCst) {
            return Err(MindfallError::Authorization(
                "turn_ledger_outbox ID allocator is untrusted for this principal".to_string(),
            ));
        }
        let id = self.next_outbox_id.fetch_add(1, Ordering::SeqCst);
        if id <= 0 || id == i64::MAX {
            return Err(MindfallError::Validation(
                "turn_ledger_outbox ID sequence overflow".to_string(),
            ));
        }
        Ok(id)
    }

    /// Resolve an outbox receipt strictly inside `mutation_lock` so commit order
    /// matches monotonic `outbox_id` order (`P2-01` / R9 `P1-02`) and untrusted
    /// principals fail closed (`P2-02` / R9 `P1-01`).
    ///
    /// Ordinary public mutation methods require deferred allocation (`outbox_id == 0`).
    fn resolve_outbox_receipt_locked(&self, receipt: &OutboxReceipt) -> Result<OutboxReceipt> {
        if receipt.outbox_id != 0 {
            return Err(MindfallError::Validation(format!(
                "outbox_id must be 0 for atomic in-lock allocation (got {})",
                receipt.outbox_id
            )));
        }
        if !self.outbox_id_trusted.load(Ordering::SeqCst) {
            return Err(MindfallError::Authorization(
                "turn_ledger_outbox ID allocator is untrusted for this principal".to_string(),
            ));
        }
        let mut resolved = receipt.clone();
        resolved.outbox_id = self.try_next_outbox_id()?;
        Ok(resolved)
    }

    /// Atomically reconcile owned directed edges for `(tenant_id, repo_id)` under `mutation_lock`.
    ///
    /// Commits ALL bi-temporal closures (obsolete, duplicate, or weight-changed) and
    /// ALL new insertions in ONE single transaction (Codex R9 P1-06 / P2-01).
    /// Returns `(edges_added, edges_unchanged, edges_closed)`.
    pub fn reconcile_edges_atomic(
        &self,
        tenant_id: i64,
        repo_id: i64,
        owned_kinds: &[&str],
        desired: &BTreeMap<(i64, i64, String), f64>,
        now_ns: i64,
    ) -> Result<(usize, usize, usize)> {
        self.reconcile_edges_atomic_checked(tenant_id, repo_id, owned_kinds, desired, now_ns, true)
    }

    /// Atomic edge reconciliation with an in-lock destructive-clear guard (Codex R10B P1-04).
    ///
    /// When `allow_clear == false` and `filtered_desired` is empty while at least one
    /// open edge in `owned_kinds` exists, fails closed without mutating the store.
    pub fn reconcile_edges_atomic_checked(
        &self,
        tenant_id: i64,
        repo_id: i64,
        owned_kinds: &[&str],
        desired: &BTreeMap<(i64, i64, String), f64>,
        now_ns: i64,
        allow_clear: bool,
    ) -> Result<(usize, usize, usize)> {
        self.ensure_writable("reconcile_edges_atomic_checked")?;
        let _guard = self.mutation_lock.lock().expect("mutation lock poisoned");
        self.enable_edges_table()?;

        let owned_set: HashSet<&str> = owned_kinds.iter().copied().collect();

        // Validate endpoints are still active memories in (tenant_id, repo_id).
        let active_rows = self.db.query_for_current_principal(
            MEMORIES_TABLE,
            &Query {
                conditions: vec![
                    Condition::BitmapEq {
                        column_id: mem_col::TENANT_ID,
                        value: tenant_id.to_be_bytes().to_vec(),
                    },
                    Condition::BitmapEq {
                        column_id: mem_col::REPO_ID,
                        value: repo_id.to_be_bytes().to_vec(),
                    },
                    Condition::BitmapEq {
                        column_id: mem_col::STATE,
                        value: b"active".to_vec(),
                    },
                ],
                limit: None,
                offset: 0,
            },
            Some(&[mem_col::ID]),
        )?;
        let active_ids: HashSet<i64> = active_rows
            .into_iter()
            .filter_map(|r| match r.columns.get(&mem_col::ID) {
                Some(Value::Int64(id)) => Some(*id),
                _ => None,
            })
            .collect();
        let filtered_desired: BTreeMap<(i64, i64, String), f64> = desired
            .iter()
            .filter(|((src, dst, kind), w)| {
                owned_set.contains(kind.as_str())
                    && src != dst
                    && active_ids.contains(src)
                    && active_ids.contains(dst)
                    && w.is_finite()
                    && **w > 0.0
            })
            .map(|(k, v)| (k.clone(), *v))
            .collect();

        let existing_rows = self.db.query_for_current_principal(
            MEMORY_EDGES_TABLE,
            &Query {
                conditions: vec![
                    Condition::BitmapEq {
                        column_id: edge_col::TENANT_ID,
                        value: tenant_id.to_be_bytes().to_vec(),
                    },
                    Condition::BitmapEq {
                        column_id: edge_col::REPO_ID,
                        value: repo_id.to_be_bytes().to_vec(),
                    },
                    Condition::Range {
                        column_id: edge_col::VALID_TO_TS,
                        lo: VALID_OPEN_END,
                        hi: VALID_OPEN_END,
                    },
                ],
                limit: None,
                offset: 0,
            },
            None,
        )?;

        let mut unchanged_keys: HashSet<(i64, i64, String)> = HashSet::new();
        let mut to_close: Vec<Vec<(u16, Value)>> = Vec::new();
        let mut edges_unchanged = 0usize;
        let mut edges_closed = 0usize;

        if !allow_clear && filtered_desired.is_empty() {
            let has_open_owned = existing_rows.iter().any(|row| {
                matches!(
                    row.columns.get(&edge_col::EDGE_KIND),
                    Some(Value::Bytes(kind_b))
                        if owned_set.contains(String::from_utf8_lossy(kind_b).as_ref())
                )
            });
            if has_open_owned {
                return Err(MindfallError::Validation(
                    "reconciliation resolved zero valid edges while open owned edges already exist; refusing destructive clear (pass allow_clear=true to clear)"
                        .into(),
                ));
            }
        }

        for row in &existing_rows {
            let Some(Value::Int64(eid)) = row.columns.get(&edge_col::EDGE_ID) else {
                continue;
            };
            let Some(Value::Int64(src)) = row.columns.get(&edge_col::SRC_MEMORY_ID) else {
                continue;
            };
            let Some(Value::Int64(dst)) = row.columns.get(&edge_col::DST_MEMORY_ID) else {
                continue;
            };
            let Some(Value::Bytes(kind_b)) = row.columns.get(&edge_col::EDGE_KIND) else {
                continue;
            };
            let kind = String::from_utf8_lossy(kind_b).into_owned();
            if !owned_set.contains(kind.as_str()) {
                continue;
            }
            let Some(Value::Int64(vf)) = row.columns.get(&edge_col::VALID_FROM_TS) else {
                return Err(MindfallError::Validation(format!(
                    "open edge {eid} missing valid_from_ts"
                )));
            };
            let Some(Value::Float64(old_w)) = row.columns.get(&edge_col::WEIGHT) else {
                return Err(MindfallError::Validation(format!(
                    "open edge {eid} missing weight"
                )));
            };
            let ing = match row.columns.get(&edge_col::INGESTED_AT) {
                Some(Value::Int64(v)) => *v,
                _ => *vf,
            };
            let key = (*src, *dst, kind.clone());
            let desired_w = filtered_desired.get(&key).copied();
            let weight_matches = desired_w
                .map(|nw| (nw - *old_w).abs() <= 1e-9)
                .unwrap_or(false);
            let is_duplicate = unchanged_keys.contains(&key);
            if weight_matches && !is_duplicate {
                unchanged_keys.insert(key);
                edges_unchanged += 1;
            } else {
                // Reject non-monotonic timestamps so intervals never overlap at valid_from_ts (P2-01).
                if now_ns <= *vf {
                    return Err(MindfallError::Validation(format!(
                        "cannot reconcile edge {eid} at non-monotonic timestamp {now_ns} <= valid_from_ts {vf}"
                    )));
                }
                let closed_to = now_ns - 1;
                to_close.push(vec![
                    (edge_col::EDGE_ID, Value::Int64(*eid)),
                    (edge_col::TENANT_ID, Value::Int64(tenant_id)),
                    (edge_col::REPO_ID, Value::Int64(repo_id)),
                    (edge_col::SRC_MEMORY_ID, Value::Int64(*src)),
                    (edge_col::DST_MEMORY_ID, Value::Int64(*dst)),
                    (edge_col::EDGE_KIND, Value::Bytes(kind.into_bytes())),
                    (edge_col::WEIGHT, Value::Float64(*old_w)),
                    (edge_col::VALID_FROM_TS, Value::Int64(*vf)),
                    (edge_col::VALID_TO_TS, Value::Int64(closed_to)),
                    (edge_col::INGESTED_AT, Value::Int64(ing)),
                ]);
                edges_closed += 1;
            }
        }

        // Pre-allocate all new edge IDs before opening the single atomic transaction.
        let mut to_insert: Vec<Vec<(u16, Value)>> = Vec::new();
        for ((src, dst, kind), weight) in filtered_desired {
            if unchanged_keys.contains(&(src, dst, kind.clone())) {
                continue;
            }
            let edge_id = self.try_next_memory_id()?;
            to_insert.push(vec![
                (edge_col::EDGE_ID, Value::Int64(edge_id)),
                (edge_col::TENANT_ID, Value::Int64(tenant_id)),
                (edge_col::REPO_ID, Value::Int64(repo_id)),
                (edge_col::SRC_MEMORY_ID, Value::Int64(src)),
                (edge_col::DST_MEMORY_ID, Value::Int64(dst)),
                (edge_col::EDGE_KIND, Value::Bytes(kind.into_bytes())),
                (edge_col::WEIGHT, Value::Float64(weight)),
                (edge_col::VALID_FROM_TS, Value::Int64(now_ns)),
                (edge_col::VALID_TO_TS, Value::Int64(VALID_OPEN_END)),
                (edge_col::INGESTED_AT, Value::Int64(now_ns)),
            ]);
        }

        let edges_added = to_insert.len();
        if !to_close.is_empty() || !to_insert.is_empty() {
            let mut txn = self.db.begin();
            for cells in to_close {
                txn.put(MEMORY_EDGES_TABLE, cells)?;
            }
            for cells in to_insert {
                txn.put(MEMORY_EDGES_TABLE, cells)?;
            }
            txn.commit()?;
        }

        Ok((edges_added, edges_unchanged, edges_closed))
    }

    fn build_outbox_cells(receipt: &OutboxReceipt) -> Result<Vec<(u16, Value)>> {
        let rev_json = serde_json::to_vec(&receipt.evidence_revisions)?;
        let policy_gen_i64 = i64::try_from(receipt.policy_generation).map_err(|_| {
            MindfallError::Validation(format!(
                "outbox {} policy_generation {} overflows i64",
                receipt.outbox_id, receipt.policy_generation
            ))
        })?;
        Ok(vec![
            (outbox_col::OUTBOX_ID, Value::Int64(receipt.outbox_id)),
            (
                outbox_col::PRINCIPAL,
                Value::Bytes(receipt.principal.as_bytes().to_vec()),
            ),
            (
                outbox_col::TURN_ID,
                Value::Bytes(receipt.turn_id.as_bytes().to_vec()),
            ),
            (
                outbox_col::OP_ORDINAL,
                Value::Int64(receipt.op_ordinal as i64),
            ),
            (
                outbox_col::OP_KIND,
                Value::Bytes(receipt.op_kind.as_bytes().to_vec()),
            ),
            (
                outbox_col::PAYLOAD_SHA256,
                Value::Bytes(receipt.payload_sha256.as_bytes().to_vec()),
            ),
            (
                outbox_col::CANONICAL_PAYLOAD,
                Value::Bytes(receipt.canonical_payload.clone()),
            ),
            (
                outbox_col::MODEL_VERSION,
                Value::Bytes(receipt.model_version.as_bytes().to_vec()),
            ),
            (outbox_col::POLICY_GENERATION, Value::Int64(policy_gen_i64)),
            (outbox_col::EVIDENCE_REVISIONS_JSON, Value::Bytes(rev_json)),
            (
                outbox_col::OUTCOME_JSON,
                Value::Bytes(receipt.outcome_json.as_bytes().to_vec()),
            ),
            (
                outbox_col::RECORDED_AT_NS,
                Value::Int64(receipt.recorded_at_ns),
            ),
            (outbox_col::FLUSHED, Value::Int64(0)),
        ])
    }

    fn parse_outbox_row(row: &Row) -> Result<(RowId, OutboxReceipt)> {
        let rid = row.row_id;
        let get_i64 = |col: u16, name: &str| -> Result<i64> {
            match row.columns.get(&col) {
                Some(Value::Int64(v)) => Ok(*v),
                other => Err(MindfallError::Validation(format!(
                    "malformed turn_ledger_outbox row {rid:?}: missing/invalid {name} ({other:?})"
                ))),
            }
        };
        let get_bytes = |col: u16, name: &str| -> Result<Vec<u8>> {
            match row.columns.get(&col) {
                Some(Value::Bytes(b)) => Ok(b.clone()),
                other => Err(MindfallError::Validation(format!(
                    "malformed turn_ledger_outbox row {rid:?}: missing/invalid {name} ({other:?})"
                ))),
            }
        };
        let get_str = |col: u16, name: &str| -> Result<String> {
            String::from_utf8(get_bytes(col, name)?).map_err(|e| {
                MindfallError::Validation(format!(
                    "malformed turn_ledger_outbox row {rid:?}: invalid UTF-8 in {name}: {e}"
                ))
            })
        };
        let outbox_id = get_i64(outbox_col::OUTBOX_ID, "outbox_id")?;
        let rev_bytes = get_bytes(
            outbox_col::EVIDENCE_REVISIONS_JSON,
            "evidence_revisions_json",
        )?;
        let evidence_revisions: Vec<(i64, i64)> =
            serde_json::from_slice(&rev_bytes).map_err(|e| {
                MindfallError::Validation(format!(
                    "malformed turn_ledger_outbox id={outbox_id}: invalid evidence_revisions_json: {e}"
                ))
            })?;
        let op_ord_i64 = get_i64(outbox_col::OP_ORDINAL, "op_ordinal")?;
        let op_ordinal = u32::try_from(op_ord_i64).map_err(|_| {
            MindfallError::Validation(format!(
                "malformed turn_ledger_outbox id={outbox_id}: op_ordinal {op_ord_i64} out of range"
            ))
        })?;
        let policy_i64 = get_i64(outbox_col::POLICY_GENERATION, "policy_generation")?;
        let policy_generation = u64::try_from(policy_i64).map_err(|_| {
            MindfallError::Validation(format!(
                "malformed turn_ledger_outbox id={outbox_id}: policy_generation {policy_i64} negative"
            ))
        })?;
        let receipt = OutboxReceipt {
            outbox_id,
            principal: get_str(outbox_col::PRINCIPAL, "principal")?,
            turn_id: get_str(outbox_col::TURN_ID, "turn_id")?,
            op_ordinal,
            op_kind: get_str(outbox_col::OP_KIND, "op_kind")?,
            payload_sha256: get_str(outbox_col::PAYLOAD_SHA256, "payload_sha256")?,
            canonical_payload: get_bytes(outbox_col::CANONICAL_PAYLOAD, "canonical_payload")?,
            model_version: get_str(outbox_col::MODEL_VERSION, "model_version")?,
            policy_generation,
            evidence_revisions,
            outcome_json: get_str(outbox_col::OUTCOME_JSON, "outcome_json")?,
            recorded_at_ns: get_i64(outbox_col::RECORDED_AT_NS, "recorded_at_ns")?,
        };
        Ok((rid, receipt))
    }

    /// Return all uncommitted-to-ledger outbox receipts (`flushed == 0`), ordered ascending by `outbox_id`.
    /// Fails closed on any malformed pending row (Codex R8 P1-02).
    pub fn pending_outbox_receipts(&self) -> Result<Vec<OutboxReceipt>> {
        if self.read_only && self.db.table(TURN_OUTBOX_TABLE).is_err() {
            return Ok(Vec::new());
        }
        self.ensure_outbox_table()?;
        let query = Query {
            conditions: vec![Condition::BitmapEq {
                column_id: outbox_col::FLUSHED,
                value: 0i64.to_be_bytes().to_vec(),
            }],
            limit: None,
            offset: 0,
        };
        let rows = self
            .db
            .query_for_current_principal(TURN_OUTBOX_TABLE, &query, None)?;
        let mut out = Vec::with_capacity(rows.len());
        for row in &rows {
            let (_rid, r) = Self::parse_outbox_row(row)?;
            out.push(r);
        }
        out.sort_by_key(|r| r.outbox_id);
        Ok(out)
    }

    /// Mark an outbox receipt flushed (`flushed = 1`) after `TurnLedger` durably synced it.
    pub fn mark_outbox_flushed(&self, outbox_id: i64) -> Result<()> {
        self.ensure_writable("mark_outbox_flushed")?;
        let _guard = self.mutation_lock.lock().expect("mutation lock poisoned");
        self.ensure_outbox_table()?;
        let query = Query {
            conditions: vec![Condition::Range {
                column_id: outbox_col::OUTBOX_ID,
                lo: outbox_id,
                hi: outbox_id,
            }],
            limit: Some(1),
            offset: 0,
        };
        let rows = self
            .db
            .query_for_current_principal(TURN_OUTBOX_TABLE, &query, None)?;
        let Some(row) = rows.first() else {
            return Err(MindfallError::NotFound(outbox_id));
        };
        let mut txn = self.db.begin();
        txn.update_many(
            TURN_OUTBOX_TABLE,
            vec![(row.row_id, vec![(outbox_col::FLUSHED, Value::Int64(1))])],
        )?;
        txn.commit()?;
        Ok(())
    }

    /// Replay every pending (`flushed == 0`) outbox receipt in ascending `outbox_id` order
    /// into `ledger` and mark each flushed only after durable JSONL+head sync succeeds.
    /// Verifies each receipt's persisted `payload_sha256` fail-closed before replay (Codex R8 P1-02).
    pub fn reconcile_turn_ledger_outbox(
        &self,
        ledger: &mut crate::ledger::TurnLedger,
    ) -> Result<usize> {
        self.ensure_writable("reconcile_turn_ledger_outbox")?;
        let pending = self.pending_outbox_receipts()?;
        let mut flushed = 0usize;
        for receipt in pending {
            let computed = crate::memory_page::sha256_bytes_hex(&receipt.canonical_payload);
            if computed != receipt.payload_sha256 {
                return Err(MindfallError::Validation(format!(
                    "outbox receipt id={} payload_sha256 mismatch: computed {computed}, stored {}",
                    receipt.outbox_id, receipt.payload_sha256
                )));
            }
            let oid = receipt.outbox_id;
            ledger.record_or_replay(receipt.into_ledger_input())?;
            self.mark_outbox_flushed(oid)?;
            flushed += 1;
        }
        Ok(flushed)
    }

    /// Insert a new memory and its companion `memory_stats` row atomically.
    pub fn insert_memory(&self, input: &MemoryInput) -> Result<()> {
        self.insert_memory_with_outbox(input, None)
    }

    /// Insert a new memory, its `memory_stats` row, and an optional pending
    /// `turn_ledger_outbox` receipt inside a single atomic transaction (Codex R7 P1-01).
    pub fn insert_memory_with_outbox(
        &self,
        input: &MemoryInput,
        outbox: Option<&OutboxReceipt>,
    ) -> Result<()> {
        self.ensure_writable("insert_memory_with_outbox")?;
        let _guard = self.mutation_lock.lock().expect("mutation lock poisoned");
        self.insert_memory_batch_locked_with_outbox(std::slice::from_ref(input), outbox)
    }

    /// Insert a batch of memories and their companion `memory_stats` rows in a
    /// single transaction for high-throughput bulk ingest.
    pub fn insert_memory_batch(&self, inputs: &[MemoryInput]) -> Result<()> {
        self.ensure_writable("insert_memory_batch")?;
        if inputs.is_empty() {
            return Ok(());
        }
        let _guard = self.mutation_lock.lock().expect("mutation lock poisoned");
        self.insert_memory_batch_locked(inputs)
    }

    fn insert_memory_batch_locked(&self, inputs: &[MemoryInput]) -> Result<()> {
        self.insert_memory_batch_locked_with_outbox(inputs, None)
    }

    fn insert_memory_batch_locked_with_outbox(
        &self,
        inputs: &[MemoryInput],
        outbox: Option<&OutboxReceipt>,
    ) -> Result<()> {
        if inputs.is_empty() {
            return Ok(());
        }
        for input in inputs {
            if input.id <= 0 {
                return Err(MindfallError::Validation(format!(
                    "memory id must be positive, got {}",
                    input.id
                )));
            }
        }
        let resolved_outbox = if let Some(receipt) = outbox {
            self.ensure_outbox_table()?;
            Some(self.resolve_outbox_receipt_locked(receipt)?)
        } else {
            None
        };
        let mut mem_rows = Vec::with_capacity(inputs.len());
        let mut stats_rows = Vec::with_capacity(inputs.len());
        for input in inputs {
            mem_rows.push(self.build_memory_cells(input)?);
            stats_rows.push(vec![
                (stats_col::MEMORY_ID, Value::Int64(input.id)),
                (stats_col::ACCESS_COUNT, Value::Int64(0)),
                (stats_col::LAST_ACCESSED_AT, Value::Int64(input.ingested_at)),
                (stats_col::EPISODIC_UTILITY, Value::Float64(0.0)),
                (stats_col::FEEDBACK_COUNT, Value::Int64(0)),
            ]);
        }
        let mut txn = self.db.begin();
        txn.put_batch(MEMORIES_TABLE, mem_rows)?;
        txn.put_batch(MEMORY_STATS_TABLE, stats_rows)?;
        if let Some(ref receipt) = resolved_outbox {
            txn.put(TURN_OUTBOX_TABLE, Self::build_outbox_cells(receipt)?)?;
        }
        // Reserve durable ID lease BEFORE committing so no post-commit I/O or overflow error
        // can abort post-commit state updates.
        if let Some(max_id) = inputs.iter().map(|i| i.id).max() {
            self.reserve_next_id_lease_for(max_id)?;
        }
        txn.commit()?;
        for input in inputs {
            self.advance_next_id_in_memory(input.id);
        }
        Ok(())
    }

    /// Persist a durable ID lease covering `seen_id + 1` BEFORE committing a DB transaction
    /// (P1-1: prevents post-commit lease I/O or overflow errors from suppressing same-turn
    /// invalidation and revocation propagation).
    fn reserve_next_id_lease_for(&self, seen_id: i64) -> Result<()> {
        let target = seen_id.checked_add(1).ok_or_else(|| {
            MindfallError::Validation(format!("memory ID overflow after id={seen_id}"))
        })?;
        if target >= self.allocated_until.load(Ordering::SeqCst) {
            let _lease = self.id_lease_lock.lock().expect("id lease lock poisoned");
            let cur_next = self.next_id.load(Ordering::SeqCst).max(target);
            let cur_until = self.allocated_until.load(Ordering::SeqCst);
            if cur_next >= cur_until {
                let new_until = cur_next.checked_add(ID_LEASE_STRIDE).ok_or_else(|| {
                    MindfallError::Validation("memory ID lease overflow".to_string())
                })?;
                Self::persist_id_seq(
                    &self.root,
                    &IdSequenceState {
                        next_id: cur_next,
                        allocated_until: new_until,
                    },
                )?;
                self.allocated_until.store(new_until, Ordering::SeqCst);
            }
        }
        Ok(())
    }

    /// Infallibly advance the in-memory `next_id` atomic after a transaction commits
    /// (lease durability was already ensured by `reserve_next_id_lease_for`).
    fn advance_next_id_in_memory(&self, seen_id: i64) {
        let target = seen_id.saturating_add(1);
        let mut cur = self.next_id.load(Ordering::SeqCst);
        while cur < target {
            match self
                .next_id
                .compare_exchange(cur, target, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Inspect active scoped memories to detect stale base revisions, duplicate active
    /// symbols, or content contradictions before committing a mutation (P2.8).
    pub fn detect_active_conflicts(
        &self,
        tenant_id: i64,
        repo_id: i64,
        symbol_path: &str,
        proposed_content: &str,
        expected_base_id: Option<i64>,
    ) -> Result<Vec<MutationConflict>> {
        self.detect_active_conflicts_at(
            tenant_id,
            repo_id,
            symbol_path,
            proposed_content,
            expected_base_id,
            None,
        )
    }

    /// Snapshot-pinned variant of `detect_active_conflicts` (Codex P0-04 / P1-07).
    ///
    /// Enforces application scope `(tenant_id, repo_id)` BEFORE checking active state so
    /// out-of-scope IDs produce an indistinguishable missing-or-unauthorized conflict
    /// without disclosing foreign `symbol_path`, `state`, or `superseded_by`.
    pub fn detect_active_conflicts_at(
        &self,
        tenant_id: i64,
        repo_id: i64,
        symbol_path: &str,
        proposed_content: &str,
        expected_base_id: Option<i64>,
        snapshot: Option<Snapshot>,
    ) -> Result<Vec<MutationConflict>> {
        let mut conflicts = Vec::new();
        if let Some(base_id) = expected_base_id {
            let scoped = self
                .get_memory_at(base_id, snapshot)?
                .filter(|rec| rec.tenant_id == tenant_id && rec.repo_id == repo_id);
            match scoped {
                None => conflicts.push(MutationConflict {
                    kind: ConflictKind::StaleBaseRevision,
                    existing_id: base_id,
                    symbol_path: symbol_path.to_string(),
                    detail: format!(
                        "expected base memory {base_id} does not exist or is not accessible in scope"
                    ),
                }),
                Some(rec) if rec.state != "active" => conflicts.push(MutationConflict {
                    kind: ConflictKind::StaleBaseRevision,
                    existing_id: base_id,
                    symbol_path: rec.symbol_path,
                    detail: format!(
                        "expected base memory {base_id} is no longer active (state='{}', superseded_by={:?})",
                        rec.state, rec.superseded_by
                    ),
                }),
                Some(_) => {}
            }
        }
        if !symbol_path.trim().is_empty() {
            let active =
                self.find_by_symbol_path_at(tenant_id, repo_id, symbol_path, None, snapshot)?;
            let prop_trimmed = proposed_content.trim();
            for rec in active {
                if expected_base_id == Some(rec.id) {
                    continue;
                }
                if rec.content.trim() == prop_trimmed {
                    conflicts.push(MutationConflict {
                        kind: ConflictKind::DuplicateActiveSymbol,
                        existing_id: rec.id,
                        symbol_path: rec.symbol_path,
                        detail: "identical active memory already exists for this symbol_path"
                            .to_string(),
                    });
                } else {
                    conflicts.push(MutationConflict {
                        kind: ConflictKind::ContentContradiction,
                        existing_id: rec.id,
                        symbol_path: rec.symbol_path,
                        detail: "another active memory shares symbol_path with different content"
                            .to_string(),
                    });
                }
            }
        }
        Ok(conflicts)
    }

    /// Execute a guarded supersede that verifies `expected_base_id` is still the active
    /// head with matching tenant/repo/lineage and zero competing active conflicts under
    /// `mutation_lock` (P2.8). Fails closed on any conflict.
    pub fn commit_guarded_supersede(
        &self,
        expected_base_id: i64,
        new_input: &MemoryInput,
        ts_ns: i64,
    ) -> Result<()> {
        self.commit_guarded_supersede_with_outbox(expected_base_id, new_input, ts_ns, None)
    }

    /// Guarded supersede variant that commits an optional pending `turn_ledger_outbox`
    /// receipt inside the exact same transaction (Codex R7 P1-01).
    pub fn commit_guarded_supersede_with_outbox(
        &self,
        expected_base_id: i64,
        new_input: &MemoryInput,
        ts_ns: i64,
        outbox: Option<&OutboxReceipt>,
    ) -> Result<()> {
        self.ensure_writable("commit_guarded_supersede_with_outbox")?;
        let _guard = self.mutation_lock.lock().expect("mutation lock poisoned");
        Self::validate_trust_ring_on_write(new_input)?;
        let existing = self
            .get_memory(expected_base_id)?
            .filter(|rec| rec.tenant_id == new_input.tenant_id && rec.repo_id == new_input.repo_id)
            .ok_or(MindfallError::NotFound(expected_base_id))?;
        if new_input.trust_ring < existing.trust_ring {
            return Err(MindfallError::Authorization(format!(
                "trust ring '{}' (rank {}) cannot supersede memory {} with higher trust ring '{}' (rank {})",
                new_input.trust_ring.as_str(),
                new_input.trust_ring.rank(),
                expected_base_id,
                existing.trust_ring.as_str(),
                existing.trust_ring.rank(),
            )));
        }
        let existing_sym = existing.symbol_path;
        let mut conflicts = self.detect_active_conflicts(
            new_input.tenant_id,
            new_input.repo_id,
            &new_input.symbol_path,
            &new_input.content,
            Some(expected_base_id),
        )?;
        // Also check the base revision's original symbol_path so renaming or
        // clearing symbol_path cannot bypass competing-head detection.
        if !existing_sym.trim().is_empty() && existing_sym != new_input.symbol_path {
            conflicts.extend(self.detect_active_conflicts(
                new_input.tenant_id,
                new_input.repo_id,
                &existing_sym,
                &new_input.content,
                Some(expected_base_id),
            )?);
        }
        if let Some(first) = conflicts.first() {
            return Err(MindfallError::Validation(format!(
                "guarded supersede conflict ({:?}) on id={}: {}",
                first.kind, first.existing_id, first.detail
            )));
        }
        self.supersede_memory_locked_with_outbox(expected_base_id, new_input, ts_ns, outbox)
    }

    /// Atomically mark `old_id` as `superseded` (`valid_to_ts = effective_ts - 1`,
    /// `superseded_by = new_input.id`) and insert `new_input` as the new
    /// active revision (`valid_from_ts = effective_ts`, `valid_to_ts = i64::MAX`).
    ///
    /// Enforces two hard invariants:
    /// 1. `old_id` MUST currently have `state == "active"` (rejects superseding an obsolete head).
    /// 2. Non-overlapping inclusive intervals: `old.valid_to_ts == effective_ts - 1` and
    ///    `new.valid_from_ts == effective_ts` so at every nanosecond boundary exactly one
    ///    revision is valid.
    pub fn supersede_memory(&self, old_id: i64, new_input: &MemoryInput, ts_ns: i64) -> Result<()> {
        self.supersede_memory_with_outbox(old_id, new_input, ts_ns, None)
    }

    /// Supersede variant that commits an optional pending `turn_ledger_outbox` receipt
    /// inside the exact same transaction (Codex R7 P1-01).
    pub fn supersede_memory_with_outbox(
        &self,
        old_id: i64,
        new_input: &MemoryInput,
        ts_ns: i64,
        outbox: Option<&OutboxReceipt>,
    ) -> Result<()> {
        self.ensure_writable("supersede_memory_with_outbox")?;
        let _guard = self.mutation_lock.lock().expect("mutation lock poisoned");
        self.supersede_memory_locked_with_outbox(old_id, new_input, ts_ns, outbox)
    }

    fn supersede_memory_locked_with_outbox(
        &self,
        old_id: i64,
        new_input: &MemoryInput,
        ts_ns: i64,
        outbox: Option<&OutboxReceipt>,
    ) -> Result<()> {
        if new_input.id <= 0 {
            return Err(MindfallError::Validation(format!(
                "memory id must be positive, got {}",
                new_input.id
            )));
        }
        if new_input.id == old_id {
            return Err(MindfallError::Validation(format!(
                "replacement id={} collides with superseded old_id={old_id}",
                new_input.id
            )));
        }
        Self::validate_trust_ring_on_write(new_input)?;
        self.ensure_memory_ids_absent_locked(&[new_input.id])?;
        let existing = self
            .get_memory(old_id)?
            .ok_or(MindfallError::NotFound(old_id))?;
        if new_input.trust_ring < existing.trust_ring {
            return Err(MindfallError::Authorization(format!(
                "trust ring '{}' (rank {}) cannot supersede memory {old_id} with higher trust ring '{}' (rank {})",
                new_input.trust_ring.as_str(),
                new_input.trust_ring.rank(),
                existing.trust_ring.as_str(),
                existing.trust_ring.rank(),
            )));
        }
        if existing.state != "active" {
            return Err(MindfallError::Validation(format!(
                "cannot supersede non-active memory {old_id} (state='{}')",
                existing.state
            )));
        }
        if new_input.tenant_id != existing.tenant_id
            || new_input.repo_id != existing.repo_id
            || new_input.origin_lineage_id != existing.origin_lineage_id
        {
            return Err(MindfallError::Validation(format!(
                "supersede_memory scope/lineage mismatch for old_id={old_id} (tenant {}!={}, repo {}!={}, lineage {}!={})",
                new_input.tenant_id,
                existing.tenant_id,
                new_input.repo_id,
                existing.repo_id,
                new_input.origin_lineage_id,
                existing.origin_lineage_id
            )));
        }
        let min_next_ts = existing.valid_from_ts.checked_add(1).ok_or_else(|| {
            MindfallError::Validation(format!("timestamp overflow superseding memory {old_id}"))
        })?;
        let effective_ts = ts_ns.max(min_next_ts);
        let old_valid_to = effective_ts.checked_sub(1).ok_or_else(|| {
            MindfallError::Validation(format!("timestamp underflow superseding memory {old_id}"))
        })?;

        let old_row_id = self.find_memory_row_id(old_id)?;
        let mut active_new = new_input.clone();
        active_new.state = "active".into();
        active_new.valid_from_ts = effective_ts;
        active_new.valid_to_ts = VALID_OPEN_END;
        active_new.superseded_by = None;

        let new_mem_cells = self.build_memory_cells(&active_new)?;
        let new_stats_cells = vec![
            (stats_col::MEMORY_ID, Value::Int64(active_new.id)),
            (stats_col::ACCESS_COUNT, Value::Int64(0)),
            (
                stats_col::LAST_ACCESSED_AT,
                Value::Int64(active_new.ingested_at),
            ),
            (stats_col::EPISODIC_UTILITY, Value::Float64(0.0)),
            (stats_col::FEEDBACK_COUNT, Value::Int64(0)),
        ];
        let resolved_outbox = if let Some(receipt) = outbox {
            self.ensure_outbox_table()?;
            Some(self.resolve_outbox_receipt_locked(receipt)?)
        } else {
            None
        };
        self.ensure_kv_inv_outbox_table_locked()?;
        let (kv_inv_id, next_kv_inv_id) = self.peek_kv_inv_id_range_locked(1)?;
        let kv_inv_cells = vec![
            (kv_inv_col::OUTBOX_ID, Value::Int64(kv_inv_id)),
            (kv_inv_col::TENANT_ID, Value::Int64(existing.tenant_id)),
            (kv_inv_col::REPO_ID, Value::Int64(existing.repo_id)),
            (kv_inv_col::MEMORY_ID, Value::Int64(old_id)),
            (kv_inv_col::RECORDED_AT_NS, Value::Int64(effective_ts)),
            (kv_inv_col::FLUSHED, Value::Int64(0)),
        ];

        let mut txn = self.db.begin();
        txn.update_many(
            MEMORIES_TABLE,
            vec![(
                old_row_id,
                vec![
                    (mem_col::STATE, Value::Bytes(b"superseded".to_vec())),
                    (mem_col::VALID_TO_TS, Value::Int64(old_valid_to)),
                    (mem_col::SUPERSEDED_BY, Value::Int64(active_new.id)),
                ],
            )],
        )?;
        txn.put(MEMORIES_TABLE, new_mem_cells)?;
        txn.put(MEMORY_STATS_TABLE, new_stats_cells)?;
        if let Some(ref receipt) = resolved_outbox {
            txn.put(TURN_OUTBOX_TABLE, Self::build_outbox_cells(receipt)?)?;
        }
        txn.put(KV_INVALIDATION_OUTBOX_TABLE, kv_inv_cells)?;
        // P1-1: Reserve durable ID lease BEFORE committing so lease persistence / overflow
        // failure can never occur post-commit and suppress same-turn KV revocation.
        self.reserve_next_id_lease_for(active_new.id)?;
        txn.commit()?;
        self.next_kv_inv_id.store(next_kv_inv_id, Ordering::SeqCst);
        self.invalidate_row_id_mapping(old_id);
        self.advance_next_id_in_memory(active_new.id);
        Ok(())
    }

    /// Outcome of [`Self::try_upsert_active_symbol_superseding`].
    ///
    /// Returns `RetryWithTimestamp(min_ts)` when an active predecessor has `valid_from_ts >= candidate_ts_ns`,
    /// allowing the caller to rebuild any timestamp-dependent content/embedding strictly OUTSIDE
    /// `mutation_lock` before retrying.
    pub fn try_upsert_active_symbol_superseding<F>(
        &self,
        tenant_id: i64,
        repo_id: i64,
        memory_kind: &str,
        symbol_path: &str,
        candidate_ts_ns: i64,
        build_input: F,
    ) -> Result<UpsertSymbolOutcome>
    where
        F: FnOnce(i64, i64) -> Result<MemoryInput>,
    {
        self.ensure_writable("try_upsert_active_symbol_superseding")?;
        let _guard = self
            .mutation_lock
            .lock()
            .map_err(|_| MindfallError::Runtime("mutation_lock poisoned".into()))?;

        let mut prior_active: Vec<MemoryRecord> = self
            .find_by_symbol_path(tenant_id, repo_id, symbol_path, None)?
            .into_iter()
            .filter(|r| {
                r.tenant_id == tenant_id
                    && r.repo_id == repo_id
                    && r.state == "active"
                    && r.memory_kind == memory_kind
                    && r.symbol_path == symbol_path
            })
            .collect();
        prior_active.sort_by(|a, b| {
            b.valid_from_ts
                .cmp(&a.valid_from_ts)
                .then_with(|| b.id.cmp(&a.id))
        });

        let mut required_min_ts = candidate_ts_ns;
        for prev in &prior_active {
            let min_next_ts = prev.valid_from_ts.checked_add(1).ok_or_else(|| {
                MindfallError::Validation(format!(
                    "timestamp overflow superseding memory {}",
                    prev.id
                ))
            })?;
            required_min_ts = required_min_ts.max(min_next_ts);
        }
        if required_min_ts > candidate_ts_ns {
            return Ok(UpsertSymbolOutcome::RetryWithTimestamp(required_min_ts));
        }
        let effective_ts = candidate_ts_ns;

        let new_id = self.try_next_memory_id()?;
        let origin_lineage_id = prior_active
            .first()
            .map(|prev| prev.origin_lineage_id)
            .unwrap_or(new_id);
        let new_input = build_input(new_id, origin_lineage_id)?;

        if new_input.id != new_id || new_input.id <= 0 {
            return Err(MindfallError::Validation(format!(
                "replacement memory id {} must match allocated positive id {new_id}",
                new_input.id
            )));
        }
        if new_input.tenant_id != tenant_id
            || new_input.repo_id != repo_id
            || new_input.memory_kind != memory_kind
            || new_input.symbol_path != symbol_path
        {
            return Err(MindfallError::Validation(
                "replacement memory scope, kind, or symbol_path does not match atomic upsert target"
                    .into(),
            ));
        }
        Self::validate_trust_ring_on_write(&new_input)?;
        self.ensure_memory_ids_absent_locked(&[new_input.id])?;

        let mut active_new = new_input;
        active_new.state = "active".into();
        active_new.valid_from_ts = effective_ts;
        active_new.valid_to_ts = VALID_OPEN_END;
        active_new.superseded_by = None;

        if prior_active.is_empty() {
            self.insert_memory_batch_locked_with_outbox(std::slice::from_ref(&active_new), None)?;
            return Ok(UpsertSymbolOutcome::Committed {
                memory_id: new_id,
                effective_ts_ns: effective_ts,
            });
        }

        let old_valid_to = effective_ts.checked_sub(1).ok_or_else(|| {
            MindfallError::Validation(format!("timestamp underflow superseding memory {new_id}"))
        })?;
        let prior_ids: Vec<i64> = prior_active.iter().map(|r| r.id).collect();
        let resolved_map = self.get_memories_with_row_ids_locked(&prior_ids)?;

        let primary_old_id = prior_active[0].id;
        let mut updates: Vec<(RowId, Vec<(u16, Value)>)> = Vec::with_capacity(prior_active.len());
        for prev in &prior_active {
            if active_new.id == prev.id {
                return Err(MindfallError::Validation(format!(
                    "replacement id={} collides with superseded old_id={}",
                    active_new.id, prev.id
                )));
            }
            let (existing, old_row_id) = resolved_map
                .get(&prev.id)
                .ok_or(MindfallError::NotFound(prev.id))?;
            if active_new.trust_ring < existing.trust_ring {
                return Err(MindfallError::Authorization(format!(
                    "trust ring '{}' (rank {}) cannot supersede memory {} with higher trust ring '{}' (rank {})",
                    active_new.trust_ring.as_str(),
                    active_new.trust_ring.rank(),
                    prev.id,
                    existing.trust_ring.as_str(),
                    existing.trust_ring.rank(),
                )));
            }
            if existing.state != "active" {
                return Err(MindfallError::Validation(format!(
                    "cannot supersede non-active memory {} (state='{}')",
                    prev.id, existing.state
                )));
            }
            if existing.tenant_id != tenant_id || existing.repo_id != repo_id {
                return Err(MindfallError::Validation(format!(
                    "atomic upsert scope mismatch for old_id={}",
                    prev.id
                )));
            }
            let mut cols = vec![
                (
                    mem_col::STATE,
                    Value::Bytes(if prev.id == primary_old_id {
                        b"superseded".to_vec()
                    } else {
                        b"retired".to_vec()
                    }),
                ),
                (mem_col::VALID_TO_TS, Value::Int64(old_valid_to)),
            ];
            if prev.id == primary_old_id {
                cols.push((mem_col::SUPERSEDED_BY, Value::Int64(active_new.id)));
            }
            updates.push((*old_row_id, cols));
        }

        let new_mem_cells = self.build_memory_cells(&active_new)?;
        let new_stats_cells = vec![
            (stats_col::MEMORY_ID, Value::Int64(active_new.id)),
            (stats_col::ACCESS_COUNT, Value::Int64(0)),
            (
                stats_col::LAST_ACCESSED_AT,
                Value::Int64(active_new.ingested_at),
            ),
            (stats_col::EPISODIC_UTILITY, Value::Float64(0.0)),
            (stats_col::FEEDBACK_COUNT, Value::Int64(0)),
        ];

        self.ensure_kv_inv_outbox_table_locked()?;
        let (first_kv_inv_id, next_kv_inv_id) =
            self.peek_kv_inv_id_range_locked(prior_active.len())?;
        let mut kv_inv_rows = Vec::with_capacity(prior_active.len());
        for (idx, prev) in prior_active.iter().enumerate() {
            kv_inv_rows.push(vec![
                (
                    kv_inv_col::OUTBOX_ID,
                    Value::Int64(first_kv_inv_id + idx as i64),
                ),
                (kv_inv_col::TENANT_ID, Value::Int64(tenant_id)),
                (kv_inv_col::REPO_ID, Value::Int64(repo_id)),
                (kv_inv_col::MEMORY_ID, Value::Int64(prev.id)),
                (kv_inv_col::RECORDED_AT_NS, Value::Int64(effective_ts)),
                (kv_inv_col::FLUSHED, Value::Int64(0)),
            ]);
        }

        let mut txn = self.db.begin();
        txn.update_many(MEMORIES_TABLE, updates)?;
        txn.put(MEMORIES_TABLE, new_mem_cells)?;
        txn.put(MEMORY_STATS_TABLE, new_stats_cells)?;
        txn.put_batch(KV_INVALIDATION_OUTBOX_TABLE, kv_inv_rows)?;
        self.reserve_next_id_lease_for(active_new.id)?;
        txn.commit()?;
        self.next_kv_inv_id.store(next_kv_inv_id, Ordering::SeqCst);
        for prev in &prior_active {
            self.invalidate_row_id_mapping(prev.id);
        }
        self.advance_next_id_in_memory(active_new.id);
        Ok(UpsertSymbolOutcome::Committed {
            memory_id: new_id,
            effective_ts_ns: effective_ts,
        })
    }

    /// Resolve a batch of memory IDs to `(MemoryRecord, RowId)` using the in-memory `id_to_rowid`
    /// point-lookup cache first and falling back to `O(1)` primary-key index lookups
    /// (`Query::pk`) through `query_for_current_principal_at` (preserving full RLS, column
    /// grants, and masking enforcement with zero full-table scans). Caller must hold
    /// `mutation_lock`.
    fn get_memories_with_row_ids_locked(
        &self,
        ids: &[i64],
    ) -> Result<HashMap<i64, (MemoryRecord, RowId)>> {
        if ids.is_empty() {
            return Ok(HashMap::new());
        }
        let cached_pairs: Vec<(i64, Option<RowId>)> = {
            let cache = self.id_to_rowid.lock().ok();
            ids.iter()
                .map(|&id| (id, cache.as_ref().and_then(|m| m.get(&id).copied())))
                .collect()
        };

        let mut out: HashMap<i64, (MemoryRecord, RowId)> = HashMap::with_capacity(ids.len());
        let mut missing: Vec<i64> = Vec::new();
        let mut seen_missing: HashSet<i64> = HashSet::new();
        for (id, cached_rid) in cached_pairs {
            if out.contains_key(&id) {
                continue;
            }
            if let Some(rid) = cached_rid {
                if let Some(row) = self.db.get_for_current_principal(MEMORIES_TABLE, rid)? {
                    if let Some(rec) = MemoryRecord::from_row(&row) {
                        if rec.id == id {
                            self.rowid_cache_hits.fetch_add(1, Ordering::Relaxed);
                            out.insert(id, (rec, rid));
                            continue;
                        }
                    }
                }
                self.invalidate_row_id_mapping(id);
            }
            if seen_missing.insert(id) {
                missing.push(id);
            }
        }

        for id in missing {
            self.rowid_fallback_scans.fetch_add(1, Ordering::Relaxed);
            let query = Query::pk(Value::Int64(id).encode_key());
            let rows = self.query_for_current_principal_at(MEMORIES_TABLE, &query, None, None)?;
            if let Some(row) = rows.first() {
                if let Some(rec) = MemoryRecord::from_row(row) {
                    if rec.id == id {
                        self.record_row_id_mapping(rec.id, row.row_id);
                        out.insert(id, (rec, row.row_id));
                    }
                }
            }
        }
        Ok(out)
    }

    /// Atomically supersede a batch of `(old_id, new_input)` pairs in a single MongrelDB
    /// transaction (`update_many` + `put_batch` for `memories`, `memory_stats`, and
    /// `kv_invalidation_outbox`).
    ///
    /// Fails closed before beginning the transaction if ANY entry fails validation
    /// (duplicate IDs, replacement ID colliding with an existing DB row, missing/non-active
    /// head, trust-ring violation, scope/lineage mismatch, or timestamp overflow),
    /// guaranteeing zero partial mutations.
    pub fn supersede_memory_batch(&self, items: &[(i64, MemoryInput)], ts_ns: i64) -> Result<()> {
        self.ensure_writable("supersede_memory_batch")?;
        if items.is_empty() {
            return Ok(());
        }
        let _guard = self.mutation_lock.lock().expect("mutation lock poisoned");

        let mut seen_old: HashSet<i64> = HashSet::with_capacity(items.len());
        let mut seen_new: HashSet<i64> = HashSet::with_capacity(items.len());
        let mut old_ids: Vec<i64> = Vec::with_capacity(items.len());
        let mut new_ids: Vec<i64> = Vec::with_capacity(items.len());
        let mut max_new_id = 0i64;
        for (old_id, new_input) in items {
            if new_input.id <= 0 {
                return Err(MindfallError::Validation(format!(
                    "memory id must be positive, got {}",
                    new_input.id
                )));
            }
            if !seen_old.insert(*old_id) {
                return Err(MindfallError::Validation(format!(
                    "duplicate old_id={old_id} in supersede_memory_batch"
                )));
            }
            if !seen_new.insert(new_input.id) {
                return Err(MindfallError::Validation(format!(
                    "duplicate replacement id={} in supersede_memory_batch",
                    new_input.id
                )));
            }
            Self::validate_trust_ring_on_write(new_input)?;
            old_ids.push(*old_id);
            new_ids.push(new_input.id);
            max_new_id = max_new_id.max(new_input.id);
        }
        for &new_id in &new_ids {
            if seen_old.contains(&new_id) {
                return Err(MindfallError::Validation(format!(
                    "replacement id={new_id} collides with superseded old_id in supersede_memory_batch"
                )));
            }
        }
        // Reject any replacement ID that already exists globally in `memories` so PK upserts
        // can never silently overwrite active, historical, higher-trust, or other-tenant rows.
        self.ensure_memory_ids_absent_locked(&new_ids)?;

        let existing_map = self.get_memories_with_row_ids_locked(&old_ids)?;

        let mut old_updates: Vec<(RowId, Vec<(u16, Value)>)> = Vec::with_capacity(items.len());
        let mut new_mem_rows: Vec<Vec<(u16, Value)>> = Vec::with_capacity(items.len());
        let mut new_stats_rows: Vec<Vec<(u16, Value)>> = Vec::with_capacity(items.len());
        let mut kv_inv_meta: Vec<(i64, i64, i64, i64)> = Vec::with_capacity(items.len());

        for (old_id, new_input) in items {
            let (existing, old_row_id) = existing_map
                .get(old_id)
                .ok_or(MindfallError::NotFound(*old_id))?;
            if new_input.trust_ring < existing.trust_ring {
                return Err(MindfallError::Authorization(format!(
                    "trust ring '{}' (rank {}) cannot supersede memory {old_id} with higher trust ring '{}' (rank {})",
                    new_input.trust_ring.as_str(),
                    new_input.trust_ring.rank(),
                    existing.trust_ring.as_str(),
                    existing.trust_ring.rank(),
                )));
            }
            if existing.state != "active" {
                return Err(MindfallError::Validation(format!(
                    "cannot supersede non-active memory {old_id} (state='{}')",
                    existing.state
                )));
            }
            if new_input.tenant_id != existing.tenant_id
                || new_input.repo_id != existing.repo_id
                || new_input.origin_lineage_id != existing.origin_lineage_id
            {
                return Err(MindfallError::Validation(format!(
                    "supersede_memory scope/lineage mismatch for old_id={old_id} (tenant {}!={}, repo {}!={}, lineage {}!={})",
                    new_input.tenant_id,
                    existing.tenant_id,
                    new_input.repo_id,
                    existing.repo_id,
                    new_input.origin_lineage_id,
                    existing.origin_lineage_id
                )));
            }
            let min_next_ts = existing.valid_from_ts.checked_add(1).ok_or_else(|| {
                MindfallError::Validation(format!("timestamp overflow superseding memory {old_id}"))
            })?;
            let effective_ts = ts_ns.max(min_next_ts);
            let old_valid_to = effective_ts.checked_sub(1).ok_or_else(|| {
                MindfallError::Validation(format!(
                    "timestamp underflow superseding memory {old_id}"
                ))
            })?;

            let mut active_new = new_input.clone();
            active_new.state = "active".into();
            active_new.valid_from_ts = effective_ts;
            active_new.valid_to_ts = VALID_OPEN_END;
            active_new.superseded_by = None;

            new_mem_rows.push(self.build_memory_cells(&active_new)?);
            new_stats_rows.push(vec![
                (stats_col::MEMORY_ID, Value::Int64(active_new.id)),
                (stats_col::ACCESS_COUNT, Value::Int64(0)),
                (
                    stats_col::LAST_ACCESSED_AT,
                    Value::Int64(active_new.ingested_at),
                ),
                (stats_col::EPISODIC_UTILITY, Value::Float64(0.0)),
                (stats_col::FEEDBACK_COUNT, Value::Int64(0)),
            ]);
            old_updates.push((
                *old_row_id,
                vec![
                    (mem_col::STATE, Value::Bytes(b"superseded".to_vec())),
                    (mem_col::VALID_TO_TS, Value::Int64(old_valid_to)),
                    (mem_col::SUPERSEDED_BY, Value::Int64(active_new.id)),
                ],
            ));
            kv_inv_meta.push((existing.tenant_id, existing.repo_id, *old_id, effective_ts));
        }

        self.ensure_kv_inv_outbox_table_locked()?;
        let (first_kv_inv_id, next_kv_inv_id) =
            self.peek_kv_inv_id_range_locked(kv_inv_meta.len())?;
        let mut kv_inv_rows: Vec<Vec<(u16, Value)>> = Vec::with_capacity(kv_inv_meta.len());
        for (idx, (tenant_id, repo_id, old_id, effective_ts)) in kv_inv_meta.into_iter().enumerate()
        {
            kv_inv_rows.push(vec![
                (
                    kv_inv_col::OUTBOX_ID,
                    Value::Int64(first_kv_inv_id + idx as i64),
                ),
                (kv_inv_col::TENANT_ID, Value::Int64(tenant_id)),
                (kv_inv_col::REPO_ID, Value::Int64(repo_id)),
                (kv_inv_col::MEMORY_ID, Value::Int64(old_id)),
                (kv_inv_col::RECORDED_AT_NS, Value::Int64(effective_ts)),
                (kv_inv_col::FLUSHED, Value::Int64(0)),
            ]);
        }

        let mut txn = self.db.begin();
        txn.update_many(MEMORIES_TABLE, old_updates)?;
        txn.put_batch(MEMORIES_TABLE, new_mem_rows)?;
        txn.put_batch(MEMORY_STATS_TABLE, new_stats_rows)?;
        txn.put_batch(KV_INVALIDATION_OUTBOX_TABLE, kv_inv_rows)?;
        // P1-1: Reserve durable ID lease AFTER all validation and outbox range checks pass,
        // and BEFORE committing so post-commit lease I/O cannot fail.
        self.reserve_next_id_lease_for(max_new_id)?;
        txn.commit()?;

        self.next_kv_inv_id.store(next_kv_inv_id, Ordering::SeqCst);
        for (old_id, _) in items {
            self.invalidate_row_id_mapping(*old_id);
        }
        self.advance_next_id_in_memory(max_new_id);
        Ok(())
    }

    /// Atomically retire an active memory (`state = "superseded"`, `valid_to_ts = effective_ts - 1`)
    /// without inserting any active replacement or open-ended tombstone row.
    pub fn retire_memory(&self, old_id: i64, ts_ns: i64) -> Result<()> {
        self.retire_memory_with_trust_and_outbox(
            old_id,
            MemoryTrustRing::AssistantDerived,
            ts_ns,
            None,
        )
    }

    /// Retire variant that commits an optional pending `turn_ledger_outbox` receipt
    /// inside the exact same transaction (Codex R7 P1-01).
    pub fn retire_memory_with_outbox(
        &self,
        old_id: i64,
        ts_ns: i64,
        outbox: Option<&OutboxReceipt>,
    ) -> Result<()> {
        self.retire_memory_with_trust_and_outbox(
            old_id,
            MemoryTrustRing::AssistantDerived,
            ts_ns,
            outbox,
        )
    }

    /// Retire an active memory while enforcing that `caller_trust >= existing.trust_ring`.
    pub fn retire_memory_with_trust(
        &self,
        old_id: i64,
        caller_trust: MemoryTrustRing,
        ts_ns: i64,
    ) -> Result<()> {
        self.retire_memory_with_trust_and_outbox(old_id, caller_trust, ts_ns, None)
    }

    /// Retire an active memory with explicit `caller_trust` and optional `turn_ledger_outbox`
    /// receipt committed in the same transaction.
    pub fn retire_memory_with_trust_and_outbox(
        &self,
        old_id: i64,
        caller_trust: MemoryTrustRing,
        ts_ns: i64,
        outbox: Option<&OutboxReceipt>,
    ) -> Result<()> {
        self.ensure_writable("retire_memory_with_trust_and_outbox")?;
        let _guard = self.mutation_lock.lock().expect("mutation lock poisoned");
        let existing = self
            .get_memory(old_id)?
            .ok_or(MindfallError::NotFound(old_id))?;
        if caller_trust < existing.trust_ring {
            return Err(MindfallError::Authorization(format!(
                "trust ring '{}' (rank {}) cannot retire memory {old_id} with higher trust ring '{}' (rank {})",
                caller_trust.as_str(),
                caller_trust.rank(),
                existing.trust_ring.as_str(),
                existing.trust_ring.rank(),
            )));
        }
        if existing.state != "active" {
            return Err(MindfallError::Validation(format!(
                "cannot retire non-active memory {old_id} (state='{}')",
                existing.state
            )));
        }
        let min_next_ts = existing.valid_from_ts.checked_add(1).ok_or_else(|| {
            MindfallError::Validation(format!("timestamp overflow retiring memory {old_id}"))
        })?;
        let effective_ts = ts_ns.max(min_next_ts);
        let old_valid_to = effective_ts.checked_sub(1).ok_or_else(|| {
            MindfallError::Validation(format!("timestamp underflow retiring memory {old_id}"))
        })?;

        let old_row_id = self.find_memory_row_id(old_id)?;
        let resolved_outbox = if let Some(receipt) = outbox {
            self.ensure_outbox_table()?;
            Some(self.resolve_outbox_receipt_locked(receipt)?)
        } else {
            None
        };
        self.ensure_kv_inv_outbox_table_locked()?;
        let (kv_inv_id, next_kv_inv_id) = self.peek_kv_inv_id_range_locked(1)?;
        let kv_inv_cells = vec![
            (kv_inv_col::OUTBOX_ID, Value::Int64(kv_inv_id)),
            (kv_inv_col::TENANT_ID, Value::Int64(existing.tenant_id)),
            (kv_inv_col::REPO_ID, Value::Int64(existing.repo_id)),
            (kv_inv_col::MEMORY_ID, Value::Int64(old_id)),
            (kv_inv_col::RECORDED_AT_NS, Value::Int64(effective_ts)),
            (kv_inv_col::FLUSHED, Value::Int64(0)),
        ];
        let mut txn = self.db.begin();
        txn.update_many(
            MEMORIES_TABLE,
            vec![(
                old_row_id,
                vec![
                    (mem_col::STATE, Value::Bytes(b"superseded".to_vec())),
                    (mem_col::VALID_TO_TS, Value::Int64(old_valid_to)),
                    (mem_col::SUPERSEDED_BY, Value::Null),
                ],
            )],
        )?;
        if let Some(ref receipt) = resolved_outbox {
            txn.put(TURN_OUTBOX_TABLE, Self::build_outbox_cells(receipt)?)?;
        }
        txn.put(KV_INVALIDATION_OUTBOX_TABLE, kv_inv_cells)?;
        txn.commit()?;
        self.next_kv_inv_id.store(next_kv_inv_id, Ordering::SeqCst);
        self.invalidate_row_id_mapping(old_id);
        Ok(())
    }

    /// Atomically retire a batch of active memories (`state = "superseded"`,
    /// `valid_to_ts = effective_ts - 1`, `superseded_by = NULL`) in a single transaction.
    pub fn retire_memory_batch(&self, old_ids: &[i64], ts_ns: i64) -> Result<()> {
        self.retire_memory_batch_with_trust(old_ids, MemoryTrustRing::AssistantDerived, ts_ns)
    }

    /// Atomically retire a batch of active memories while enforcing
    /// `caller_trust >= existing.trust_ring` for every item. Fails closed before beginning
    /// the transaction if ANY ID is duplicated, missing, non-active, or violates trust-ring
    /// dominance, guaranteeing zero partial retirements.
    pub fn retire_memory_batch_with_trust(
        &self,
        old_ids: &[i64],
        caller_trust: MemoryTrustRing,
        ts_ns: i64,
    ) -> Result<()> {
        self.ensure_writable("retire_memory_batch_with_trust")?;
        if old_ids.is_empty() {
            return Ok(());
        }
        let _guard = self.mutation_lock.lock().expect("mutation lock poisoned");

        let mut seen_old: HashSet<i64> = HashSet::with_capacity(old_ids.len());
        for &old_id in old_ids {
            if !seen_old.insert(old_id) {
                return Err(MindfallError::Validation(format!(
                    "duplicate old_id={old_id} in retire_memory_batch_with_trust"
                )));
            }
        }

        let existing_map = self.get_memories_with_row_ids_locked(old_ids)?;

        let mut old_updates: Vec<(RowId, Vec<(u16, Value)>)> = Vec::with_capacity(old_ids.len());
        let mut kv_inv_meta: Vec<(i64, i64, i64, i64)> = Vec::with_capacity(old_ids.len());
        for &old_id in old_ids {
            let (existing, old_row_id) = existing_map
                .get(&old_id)
                .ok_or(MindfallError::NotFound(old_id))?;
            if caller_trust < existing.trust_ring {
                return Err(MindfallError::Authorization(format!(
                    "trust ring '{}' (rank {}) cannot retire memory {old_id} with higher trust ring '{}' (rank {})",
                    caller_trust.as_str(),
                    caller_trust.rank(),
                    existing.trust_ring.as_str(),
                    existing.trust_ring.rank(),
                )));
            }
            if existing.state != "active" {
                return Err(MindfallError::Validation(format!(
                    "cannot retire non-active memory {old_id} (state='{}')",
                    existing.state
                )));
            }
            let min_next_ts = existing.valid_from_ts.checked_add(1).ok_or_else(|| {
                MindfallError::Validation(format!("timestamp overflow retiring memory {old_id}"))
            })?;
            let effective_ts = ts_ns.max(min_next_ts);
            let old_valid_to = effective_ts.checked_sub(1).ok_or_else(|| {
                MindfallError::Validation(format!("timestamp underflow retiring memory {old_id}"))
            })?;

            old_updates.push((
                *old_row_id,
                vec![
                    (mem_col::STATE, Value::Bytes(b"superseded".to_vec())),
                    (mem_col::VALID_TO_TS, Value::Int64(old_valid_to)),
                    (mem_col::SUPERSEDED_BY, Value::Null),
                ],
            ));
            kv_inv_meta.push((existing.tenant_id, existing.repo_id, old_id, effective_ts));
        }

        self.ensure_kv_inv_outbox_table_locked()?;
        let (first_kv_inv_id, next_kv_inv_id) =
            self.peek_kv_inv_id_range_locked(kv_inv_meta.len())?;
        let mut kv_inv_rows: Vec<Vec<(u16, Value)>> = Vec::with_capacity(kv_inv_meta.len());
        for (idx, (tenant_id, repo_id, old_id, effective_ts)) in kv_inv_meta.into_iter().enumerate()
        {
            kv_inv_rows.push(vec![
                (
                    kv_inv_col::OUTBOX_ID,
                    Value::Int64(first_kv_inv_id + idx as i64),
                ),
                (kv_inv_col::TENANT_ID, Value::Int64(tenant_id)),
                (kv_inv_col::REPO_ID, Value::Int64(repo_id)),
                (kv_inv_col::MEMORY_ID, Value::Int64(old_id)),
                (kv_inv_col::RECORDED_AT_NS, Value::Int64(effective_ts)),
                (kv_inv_col::FLUSHED, Value::Int64(0)),
            ]);
        }

        let mut txn = self.db.begin();
        txn.update_many(MEMORIES_TABLE, old_updates)?;
        txn.put_batch(KV_INVALIDATION_OUTBOX_TABLE, kv_inv_rows)?;
        txn.commit()?;

        self.next_kv_inv_id.store(next_kv_inv_id, Ordering::SeqCst);
        for &old_id in old_ids {
            self.invalidate_row_id_mapping(old_id);
        }
        Ok(())
    }

    /// Increment `memory_stats` ONLY (never touches `memories` — zero re-embedding).
    /// Serialized via `stats_lock` so concurrent callers never lose RMW increments.
    /// Enforces monotonic `last_accessed_at` and unified bounded EMA semantics.
    pub fn touch_memory_stats(
        &self,
        memory_id: i64,
        now_ns: i64,
        utility_observation: Option<f64>,
    ) -> Result<()> {
        self.ensure_writable("touch_memory_stats")?;
        let _guard = self.stats_lock.lock().expect("stats lock poisoned");
        let existing = self.read_stats(memory_id)?;
        let (next_count, next_last, next_utility, next_feedback) = match existing {
            Some((count, last, utility, feedback)) => {
                let next_last = last.max(now_ns);
                if let Some(obs) = utility_observation {
                    let next_u = crate::retrieval::update_utility_ema(
                        utility,
                        feedback.max(0) as u64,
                        obs,
                        0.2,
                    );
                    (count + 1, next_last, next_u, feedback + 1)
                } else {
                    (count + 1, next_last, utility, feedback)
                }
            }
            None => {
                if let Some(obs) = utility_observation {
                    let next_u = crate::retrieval::update_utility_ema(0.0, 0, obs, 0.2);
                    (1, now_ns, next_u, 1)
                } else {
                    (1, now_ns, 0.0, 0)
                }
            }
        };

        let insert_cells = vec![
            (stats_col::MEMORY_ID, Value::Int64(memory_id)),
            (stats_col::ACCESS_COUNT, Value::Int64(next_count)),
            (stats_col::LAST_ACCESSED_AT, Value::Int64(next_last)),
            (stats_col::EPISODIC_UTILITY, Value::Float64(next_utility)),
            (stats_col::FEEDBACK_COUNT, Value::Int64(next_feedback)),
        ];
        let update_cells = vec![
            (stats_col::ACCESS_COUNT, Value::Int64(next_count)),
            (stats_col::LAST_ACCESSED_AT, Value::Int64(next_last)),
            (stats_col::EPISODIC_UTILITY, Value::Float64(next_utility)),
            (stats_col::FEEDBACK_COUNT, Value::Int64(next_feedback)),
        ];

        let mut txn = self.db.begin();
        let res = txn.upsert(
            MEMORY_STATS_TABLE,
            insert_cells,
            UpsertAction::DoUpdate(update_cells),
        )?;
        let staged_ids = if res.action != UpsertActionKind::Unchanged {
            vec![memory_id]
        } else {
            Vec::new()
        };
        let (_epoch, committed_rids) = txn.commit_with_row_ids()?;
        self.apply_stats_rowid_updates(&staged_ids, &committed_rids);
        Ok(())
    }

    /// Increment `memory_stats.access_count` for a deduplicated batch of IDs in a single
    /// `stats_lock` acquisition and single database transaction (zero re-embedding).
    pub fn touch_memory_stats_batch(&self, memory_ids: &[i64], now_ns: i64) -> Result<()> {
        self.ensure_writable("touch_memory_stats_batch")?;
        if memory_ids.is_empty() {
            return Ok(());
        }
        let mut seen: HashSet<i64> = HashSet::with_capacity(memory_ids.len());
        let unique_ids: Vec<i64> = memory_ids
            .iter()
            .copied()
            .filter(|id| seen.insert(*id))
            .collect();
        if unique_ids.is_empty() {
            return Ok(());
        }

        let _guard = self.stats_lock.lock().expect("stats lock poisoned");
        let existing_map = self.read_stats_batch(&unique_ids)?;
        let mut txn = self.db.begin();
        let mut staged_ids = Vec::with_capacity(unique_ids.len());
        for memory_id in unique_ids {
            let (next_count, next_last, next_utility, next_feedback) =
                match existing_map.get(&memory_id).copied() {
                    Some((count, last, utility, feedback)) => {
                        (count + 1, last.max(now_ns), utility, feedback)
                    }
                    None => (1, now_ns, 0.0, 0),
                };
            let insert_cells = vec![
                (stats_col::MEMORY_ID, Value::Int64(memory_id)),
                (stats_col::ACCESS_COUNT, Value::Int64(next_count)),
                (stats_col::LAST_ACCESSED_AT, Value::Int64(next_last)),
                (stats_col::EPISODIC_UTILITY, Value::Float64(next_utility)),
                (stats_col::FEEDBACK_COUNT, Value::Int64(next_feedback)),
            ];
            let update_cells = vec![
                (stats_col::ACCESS_COUNT, Value::Int64(next_count)),
                (stats_col::LAST_ACCESSED_AT, Value::Int64(next_last)),
                (stats_col::EPISODIC_UTILITY, Value::Float64(next_utility)),
                (stats_col::FEEDBACK_COUNT, Value::Int64(next_feedback)),
            ];
            let res = txn.upsert(
                MEMORY_STATS_TABLE,
                insert_cells,
                UpsertAction::DoUpdate(update_cells),
            )?;
            if res.action != UpsertActionKind::Unchanged {
                staged_ids.push(memory_id);
            }
        }
        let (_epoch, committed_rids) = txn.commit_with_row_ids()?;
        self.apply_stats_rowid_updates(&staged_ids, &committed_rids);
        Ok(())
    }

    /// Record citation/verification utility feedback via bounded EMA (`alpha = 0.2`)
    /// WITHOUT incrementing `access_count` (P1.10). Updates `memory_stats` only
    /// (zero re-embedding) and enforces monotonic `last_accessed_at`.
    pub fn record_citation_feedback(
        &self,
        memory_id: i64,
        now_ns: i64,
        utility_observation: f64,
    ) -> Result<()> {
        self.ensure_writable("record_citation_feedback")?;
        let _guard = self.stats_lock.lock().expect("stats lock poisoned");
        let existing = self.read_stats(memory_id)?;
        let (access_count, next_last, next_utility, next_feedback) = match existing {
            Some((count, last, utility, feedback)) => {
                let next_u = crate::retrieval::update_utility_ema(
                    utility,
                    feedback.max(0) as u64,
                    utility_observation,
                    0.2,
                );
                (count, last.max(now_ns), next_u, feedback + 1)
            }
            None => {
                let next_u = crate::retrieval::update_utility_ema(0.0, 0, utility_observation, 0.2);
                (0, now_ns, next_u, 1)
            }
        };
        let insert_cells = vec![
            (stats_col::MEMORY_ID, Value::Int64(memory_id)),
            (stats_col::ACCESS_COUNT, Value::Int64(access_count)),
            (stats_col::LAST_ACCESSED_AT, Value::Int64(next_last)),
            (stats_col::EPISODIC_UTILITY, Value::Float64(next_utility)),
            (stats_col::FEEDBACK_COUNT, Value::Int64(next_feedback)),
        ];
        let update_cells = vec![
            (stats_col::ACCESS_COUNT, Value::Int64(access_count)),
            (stats_col::LAST_ACCESSED_AT, Value::Int64(next_last)),
            (stats_col::EPISODIC_UTILITY, Value::Float64(next_utility)),
            (stats_col::FEEDBACK_COUNT, Value::Int64(next_feedback)),
        ];
        let mut txn = self.db.begin();
        let res = txn.upsert(
            MEMORY_STATS_TABLE,
            insert_cells,
            UpsertAction::DoUpdate(update_cells),
        )?;
        let staged_ids = if res.action != UpsertActionKind::Unchanged {
            vec![memory_id]
        } else {
            Vec::new()
        };
        let (_epoch, committed_rids) = txn.commit_with_row_ids()?;
        self.apply_stats_rowid_updates(&staged_ids, &committed_rids);
        Ok(())
    }

    fn apply_stats_rowid_updates(&self, staged_ids: &[i64], committed_rids: &[RowId]) {
        if staged_ids.is_empty() {
            return;
        }
        if let Ok(mut cache) = self.stats_id_to_rowid.lock() {
            if committed_rids.len() == staged_ids.len() {
                for (&mid, &rid) in staged_ids.iter().zip(committed_rids.iter()) {
                    cache.insert(mid, rid);
                }
            } else {
                for mid in staged_ids {
                    cache.remove(mid);
                }
            }
        }
    }

    pub fn read_stats(&self, memory_id: i64) -> Result<Option<(i64, i64, f64, i64)>> {
        let cached_rid = self
            .stats_id_to_rowid
            .lock()
            .ok()
            .and_then(|m| m.get(&memory_id).copied());
        if let Some(rid) = cached_rid {
            if let Some(row) = self.db.get_for_current_principal(MEMORY_STATS_TABLE, rid)? {
                if let Some((mid, count, last, util, fb)) = Self::parse_stats_row(&row) {
                    if mid == memory_id {
                        self.stats_rowid_cache_hits.fetch_add(1, Ordering::Relaxed);
                        return Ok(Some((count, last, util, fb)));
                    }
                }
            }
            self.invalidate_stats_row_id(memory_id);
        }
        self.stats_rowid_fallback_scans
            .fetch_add(1, Ordering::Relaxed);
        let query = Query::pk(Value::Int64(memory_id).encode_key());
        let rows = self.query_for_current_principal_at(MEMORY_STATS_TABLE, &query, None, None)?;
        if let Some(row) = rows.first() {
            if let Some((mid, count, last, util, fb)) = Self::parse_stats_row(row) {
                if mid == memory_id {
                    if let Ok(mut map) = self.stats_id_to_rowid.lock() {
                        map.insert(mid, row.row_id);
                    }
                    return Ok(Some((count, last, util, fb)));
                }
            }
        }
        Ok(None)
    }

    fn read_stats_batch(&self, memory_ids: &[i64]) -> Result<HashMap<i64, (i64, i64, f64, i64)>> {
        let mut out = HashMap::with_capacity(memory_ids.len());
        let mut missing: HashSet<i64> = HashSet::new();
        for &memory_id in memory_ids {
            let cached_rid = self
                .stats_id_to_rowid
                .lock()
                .ok()
                .and_then(|m| m.get(&memory_id).copied());
            if let Some(rid) = cached_rid {
                if let Some(row) = self.db.get_for_current_principal(MEMORY_STATS_TABLE, rid)? {
                    if let Some((mid, count, last, util, fb)) = Self::parse_stats_row(&row) {
                        if mid == memory_id {
                            self.stats_rowid_cache_hits.fetch_add(1, Ordering::Relaxed);
                            out.insert(mid, (count, last, util, fb));
                            continue;
                        }
                    }
                }
                self.invalidate_stats_row_id(memory_id);
            }
            missing.insert(memory_id);
        }
        if !missing.is_empty() {
            self.stats_rowid_fallback_scans
                .fetch_add(1, Ordering::Relaxed);
            for &mid in &missing {
                let query = Query::pk(Value::Int64(mid).encode_key());
                let rows =
                    self.query_for_current_principal_at(MEMORY_STATS_TABLE, &query, None, None)?;
                if let Some(row) = rows.first() {
                    if let Some((got_mid, count, last, util, fb)) = Self::parse_stats_row(row) {
                        if got_mid == mid {
                            if let Ok(mut map) = self.stats_id_to_rowid.lock() {
                                map.insert(got_mid, row.row_id);
                            }
                            out.insert(got_mid, (count, last, util, fb));
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Returns `true` when this store has MongrelDB 0.71.0's in-engine BM25
    /// index on `memories.bm25_text`. Legacy pre-0.71.0 stores return `false`.
    pub fn has_bm25_index(&self) -> bool {
        self.has_bm25_index.load(Ordering::Acquire)
    }

    fn effective_search_for_store<'a>(
        &self,
        req: &'a MindfallSearch,
        weights: RetrieverWeights,
    ) -> Result<std::borrow::Cow<'a, MindfallSearch>> {
        let has_bm25_query = req
            .bm25_query
            .as_deref()
            .is_some_and(|q| !q.trim().is_empty())
            && weights.bm25 > 0.0;
        if !has_bm25_query || self.has_bm25_index() {
            return Ok(std::borrow::Cow::Borrowed(req));
        }
        let has_other_retriever = (req.dense_query.is_some() && weights.dense > 0.0)
            || (req.sparse_query.as_ref().is_some_and(|q| !q.is_empty()) && weights.sparse > 0.0)
            || (req.minhash_members.as_ref().is_some_and(|m| !m.is_empty())
                && weights.minhash > 0.0);
        if has_other_retriever {
            let mut stripped = req.clone();
            stripped.bm25_query = None;
            Ok(std::borrow::Cow::Owned(stripped))
        } else {
            Err(MindfallError::Validation(
                "legacy Mindfall store lacks in-engine BM25 index (memories.bm25_text)".into(),
            ))
        }
    }

    /// Execute an authorized hybrid search against `memories` with symmetric weights.
    pub fn search(&self, req: &MindfallSearch) -> Result<Vec<SearchHit>> {
        self.search_weighted_at(req, RetrieverWeights::default(), None)
    }

    /// Execute an authorized hybrid search with explicit per-retriever RRF weights.
    pub fn search_weighted(
        &self,
        req: &MindfallSearch,
        weights: RetrieverWeights,
    ) -> Result<Vec<SearchHit>> {
        self.search_weighted_at(req, weights, None)
    }

    /// Execute an authorized hybrid search optionally pinned to an explicit MVCC `Snapshot` (P1.2).
    pub fn search_at(
        &self,
        req: &MindfallSearch,
        snapshot: Option<Snapshot>,
    ) -> Result<Vec<SearchHit>> {
        self.search_weighted_at(req, RetrieverWeights::default(), snapshot)
    }

    /// Execute an authorized hybrid search with explicit per-retriever RRF weights,
    /// optionally pinned to an explicit MVCC `Snapshot`.
    pub fn search_weighted_at(
        &self,
        req: &MindfallSearch,
        weights: RetrieverWeights,
        snapshot: Option<Snapshot>,
    ) -> Result<Vec<SearchHit>> {
        let effective = self.effective_search_for_store(req, weights)?;
        let search_req = build_search_request_weighted(&effective, weights)?;
        match snapshot {
            None => Ok(self
                .db
                .search_for_current_principal(MEMORIES_TABLE, &search_req)?),
            Some(snap) => Ok(self.db.search_for_current_principal_at_snapshot(
                MEMORIES_TABLE,
                &search_req,
                snap,
            )?),
        }
    }

    /// Discover authorized exact-match candidates using `FmContains` on `CONTENT`
    /// and `SYMBOL_PATH` without requiring a dense/sparse retriever or merging
    /// prefetched rows. Callers must still verify full atom conjunction and boundaries.
    pub fn find_exact_fm_candidates(
        &self,
        tenant_id: i64,
        repo_id: Option<i64>,
        as_of_ts: Option<i64>,
        symbol_prefix: Option<&str>,
        primary_atom: &str,
    ) -> Result<Vec<MemoryRecord>> {
        self.find_exact_fm_candidates_at(
            tenant_id,
            repo_id,
            as_of_ts,
            symbol_prefix,
            primary_atom,
            None,
        )
    }

    /// Snapshot-pinned variant of `find_exact_fm_candidates` (P1.2).
    pub fn find_exact_fm_candidates_at(
        &self,
        tenant_id: i64,
        repo_id: Option<i64>,
        as_of_ts: Option<i64>,
        symbol_prefix: Option<&str>,
        primary_atom: &str,
        snapshot: Option<Snapshot>,
    ) -> Result<Vec<MemoryRecord>> {
        if primary_atom.is_empty() {
            return Ok(Vec::new());
        }
        let mut base_conditions = vec![Condition::BitmapEq {
            column_id: mem_col::TENANT_ID,
            value: tenant_id.to_be_bytes().to_vec(),
        }];
        if let Some(rid) = repo_id {
            base_conditions.push(Condition::BitmapEq {
                column_id: mem_col::REPO_ID,
                value: rid.to_be_bytes().to_vec(),
            });
        }
        match as_of_ts {
            Some(ts) => {
                base_conditions.push(Condition::Range {
                    column_id: mem_col::VALID_FROM_TS,
                    lo: i64::MIN,
                    hi: ts,
                });
                base_conditions.push(Condition::Range {
                    column_id: mem_col::VALID_TO_TS,
                    lo: ts,
                    hi: i64::MAX,
                });
            }
            None => {
                base_conditions.push(Condition::BitmapEq {
                    column_id: mem_col::STATE,
                    value: b"active".to_vec(),
                });
            }
        }

        let mut seen = HashSet::new();
        let mut out = Vec::new();

        // Pass 1: FmContains on CONTENT (preserving optional symbol_prefix BytesPrefix filter).
        let mut content_conds = base_conditions.clone();
        if let Some(pfx) = symbol_prefix {
            content_conds.push(Condition::BytesPrefix {
                column_id: mem_col::SYMBOL_PATH,
                prefix: pfx.as_bytes().to_vec(),
            });
        }
        content_conds.push(Condition::FmContains {
            column_id: mem_col::CONTENT,
            pattern: primary_atom.as_bytes().to_vec(),
        });
        let content_rows = self.query_for_current_principal_at(
            MEMORIES_TABLE,
            &Query {
                conditions: content_conds,
                limit: None,
                offset: 0,
            },
            None,
            snapshot,
        )?;
        for row in &content_rows {
            if let Some(rec) = MemoryRecord::from_row(row) {
                if snapshot.is_none() {
                    self.record_row_id_mapping(rec.id, row.row_id);
                }
                if seen.insert(rec.id) {
                    out.push(rec);
                }
            }
        }

        // Pass 2: FmContains on SYMBOL_PATH (still enforcing optional symbol_prefix).
        let mut sym_conds = base_conditions;
        sym_conds.push(Condition::FmContains {
            column_id: mem_col::SYMBOL_PATH,
            pattern: primary_atom.as_bytes().to_vec(),
        });
        let sym_rows = self.query_for_current_principal_at(
            MEMORIES_TABLE,
            &Query {
                conditions: sym_conds,
                limit: None,
                offset: 0,
            },
            None,
            snapshot,
        )?;
        for row in &sym_rows {
            if let Some(rec) = MemoryRecord::from_row(row) {
                if let Some(pfx) = symbol_prefix {
                    if !rec.symbol_path.starts_with(pfx) {
                        continue;
                    }
                }
                if snapshot.is_none() {
                    self.record_row_id_mapping(rec.id, row.row_id);
                }
                if seen.insert(rec.id) {
                    out.push(rec);
                }
            }
        }

        out.sort_by_key(|r| r.id);
        Ok(out)
    }

    /// Execute an authorized hybrid search against `memories`, projecting all
    /// `MemoryRecord` fields (excluding heavy vector/sparse/shingle blobs) directly
    /// on the same principal-scoped read snapshot with zero extra DB round-trips.
    pub fn search_with_records(
        &self,
        req: &MindfallSearch,
    ) -> Result<Vec<(MemoryRecord, RowId, f64)>> {
        self.search_with_records_weighted_at(req, RetrieverWeights::default(), None)
    }

    /// Execute an authorized hybrid search with explicit per-retriever RRF weights,
    /// projecting all `MemoryRecord` fields directly on the read snapshot.
    pub fn search_with_records_weighted(
        &self,
        req: &MindfallSearch,
        weights: RetrieverWeights,
    ) -> Result<Vec<(MemoryRecord, RowId, f64)>> {
        self.search_with_records_weighted_at(req, weights, None)
    }

    /// Snapshot-pinned variant of `search_with_records` (P1.2).
    pub fn search_with_records_at(
        &self,
        req: &MindfallSearch,
        snapshot: Option<Snapshot>,
    ) -> Result<Vec<(MemoryRecord, RowId, f64)>> {
        self.search_with_records_weighted_at(req, RetrieverWeights::default(), snapshot)
    }

    /// Snapshot-pinned weighted variant of `search_with_records` (Sprint 1C).
    /// Validates `weights` fail-closed before issuing any query.
    pub fn search_with_records_weighted_at(
        &self,
        req: &MindfallSearch,
        weights: RetrieverWeights,
        snapshot: Option<Snapshot>,
    ) -> Result<Vec<(MemoryRecord, RowId, f64)>> {
        self.search_with_records_weighted_at_kind(req, weights, snapshot, None)
    }

    /// Snapshot-pinned weighted search with an optional DB-side `memory_kind` hard filter
    /// applied BEFORE top-k ranking so non-matching memory kinds cannot evict matching hits
    /// from the bounded result window.
    pub fn search_with_records_weighted_at_kind(
        &self,
        req: &MindfallSearch,
        weights: RetrieverWeights,
        snapshot: Option<Snapshot>,
        memory_kind: Option<&str>,
    ) -> Result<Vec<(MemoryRecord, RowId, f64)>> {
        let weights = weights.validate()?;
        let effective = self.effective_search_for_store(req, weights)?;
        let mut search_req = build_search_request_with_content_weighted(&effective, weights)?;
        if let Some(kind) = memory_kind {
            search_req.must.push(Condition::BitmapEq {
                column_id: mem_col::MEMORY_KIND,
                value: kind.as_bytes().to_vec(),
            });
        }
        if !self.has_trust_ring_column.load(Ordering::Acquire) {
            if let Some(proj) = search_req.projection.as_mut() {
                proj.retain(|&cid| cid != mem_col::TRUST_RING);
            }
        }
        let hits = match snapshot {
            None => self
                .db
                .search_for_current_principal(MEMORIES_TABLE, &search_req)?,
            Some(snap) => self.db.search_for_current_principal_at_snapshot(
                MEMORIES_TABLE,
                &search_req,
                snap,
            )?,
        };
        let mut out = Vec::with_capacity(hits.len());
        for hit in hits {
            if let Some(rec) = MemoryRecord::from_cells(&hit.cells) {
                if snapshot.is_none() {
                    self.record_row_id_mapping(rec.id, hit.row_id);
                } else {
                    self.record_row_id_hint_if_absent(rec.id, hit.row_id);
                }
                out.push((rec, hit.row_id, hit.final_score));
            }
        }
        Ok(out)
    }

    pub fn flush_all(&self) -> Result<()> {
        self.ensure_writable("flush_all")?;
        self.db.table(MEMORIES_TABLE)?.lock().flush()?;
        self.db.table(MEMORY_STATS_TABLE)?.lock().flush()?;
        self.db.table(RECALL_TELEMETRY_TABLE)?.lock().flush()?;
        if let Ok(edges) = self.db.table(MEMORY_EDGES_TABLE) {
            edges.lock().flush()?;
        }
        if let Ok(outbox) = self.db.table(TURN_OUTBOX_TABLE) {
            outbox.lock().flush()?;
        }
        Ok(())
    }

    /// Perform a full durable database checkpoint (flushing all tables to immutable sorted
    /// runs, persisting endorsed secondary-index checkpoints, and resetting the shared WAL).
    pub fn checkpoint(&self) -> Result<()> {
        self.ensure_writable("checkpoint")?;
        self.db.checkpoint()?;
        Ok(())
    }

    fn find_memory_row_id(&self, id: i64) -> Result<RowId> {
        let cached_rid = self
            .id_to_rowid
            .lock()
            .ok()
            .and_then(|m| m.get(&id).copied());
        if let Some(rid) = cached_rid {
            if let Some(row) = self.db.get_for_current_principal(MEMORIES_TABLE, rid)? {
                if row.columns.get(&mem_col::ID) == Some(&Value::Int64(id)) {
                    self.rowid_cache_hits.fetch_add(1, Ordering::Relaxed);
                    return Ok(row.row_id);
                }
            }
            self.invalidate_row_id_mapping(id);
        }
        self.rowid_fallback_scans.fetch_add(1, Ordering::Relaxed);
        let query = Query::pk(Value::Int64(id).encode_key());
        let rows = self.query_for_current_principal_at(
            MEMORIES_TABLE,
            &query,
            Some(&[mem_col::ID]),
            None,
        )?;
        if let Some(row) = rows.first() {
            if row.columns.get(&mem_col::ID) == Some(&Value::Int64(id)) {
                self.record_row_id_mapping(id, row.row_id);
                return Ok(row.row_id);
            }
        }
        Err(MindfallError::NotFound(id))
    }

    pub fn validate_trust_ring_on_write(input: &MemoryInput) -> Result<()> {
        if MemoryTrustRing::is_user_rule_kind(&input.memory_kind)
            && input.trust_ring < MemoryTrustRing::UserAsserted
        {
            return Err(MindfallError::Authorization(format!(
                "trust ring '{}' (rank {}) cannot write protected memory_kind '{}'",
                input.trust_ring.as_str(),
                input.trust_ring.rank(),
                input.memory_kind,
            )));
        }
        Ok(())
    }

    fn build_memory_cells(&self, input: &MemoryInput) -> Result<Vec<(u16, Value)>> {
        Self::validate_trust_ring_on_write(input)?;
        let sparse_bytes = bincode::serialize(&input.sparse_terms)?;
        let shingles = shingle_members(&input.content);
        let shingles_bytes = serde_json::to_vec(&shingles)?;

        let mut cells = vec![
            (mem_col::ID, Value::Int64(input.id)),
            (mem_col::TENANT_ID, Value::Int64(input.tenant_id)),
            (mem_col::REPO_ID, Value::Int64(input.repo_id)),
            (
                mem_col::STATE,
                Value::Bytes(input.state.as_bytes().to_vec()),
            ),
            (
                mem_col::MEMORY_KIND,
                Value::Bytes(input.memory_kind.as_bytes().to_vec()),
            ),
            (
                mem_col::ORIGIN_LINEAGE_ID,
                Value::Int64(input.origin_lineage_id),
            ),
            (
                mem_col::SYMBOL_PATH,
                Value::Bytes(input.symbol_path.as_bytes().to_vec()),
            ),
            (
                mem_col::CONTENT,
                Value::Bytes(input.content.as_bytes().to_vec()),
            ),
            (mem_col::SPARSE_TERMS, Value::Bytes(sparse_bytes)),
            (mem_col::SHINGLES, Value::Bytes(shingles_bytes)),
            (mem_col::VALID_FROM_TS, Value::Int64(input.valid_from_ts)),
            (mem_col::VALID_TO_TS, Value::Int64(input.valid_to_ts)),
            (mem_col::INGESTED_AT, Value::Int64(input.ingested_at)),
            (
                mem_col::SUPERSEDED_BY,
                match input.superseded_by {
                    Some(v) => Value::Int64(v),
                    None => Value::Null,
                },
            ),
        ];

        if !self.has_generated_embeddings {
            let dense_val = match &input.dense_vec {
                Some(v) => Value::Embedding(v.clone()),
                None => Value::Null,
            };
            cells.push((mem_col::DENSE_VEC, dense_val));
        }

        if self.has_trust_ring_column.load(Ordering::Acquire) {
            cells.push((mem_col::TRUST_RING, Value::Int64(input.trust_ring.rank())));
        } else if input.trust_ring
            != MemoryTrustRing::infer_legacy(&input.memory_kind, &input.content)
        {
            return Err(MindfallError::Authorization(format!(
                "legacy store without trust_ring column cannot persist non-inferred trust ring '{}' on '{}'",
                input.trust_ring.as_str(),
                input.memory_kind,
            )));
        }

        if self.has_bm25_column.load(Ordering::Acquire) {
            let bm25_text = if input.symbol_path.is_empty() {
                input.content.clone()
            } else {
                format!("{}\n{}", input.symbol_path, input.content)
            };
            cells.push((mem_col::BM25_TEXT, Value::Bytes(bm25_text.into_bytes())));
        }

        Ok(cells)
    }
}

/// Build the raw `mongreldb_core::query::SearchRequest` for a `MindfallSearch`
/// using symmetric `(1.0, 1.0, 1.0)` retriever weights.
pub fn build_search_request(req: &MindfallSearch) -> Result<SearchRequest> {
    build_search_request_weighted(req, RetrieverWeights::default())
}

/// Build the raw `mongreldb_core::query::SearchRequest` for a `MindfallSearch`
/// with explicit per-retriever RRF weights.
pub fn build_search_request_weighted(
    req: &MindfallSearch,
    weights: RetrieverWeights,
) -> Result<SearchRequest> {
    let weights = weights.validate()?;
    let mut must = vec![Condition::BitmapEq {
        column_id: mem_col::TENANT_ID,
        value: req.tenant_id.to_be_bytes().to_vec(),
    }];

    if let Some(repo_id) = req.repo_id {
        must.push(Condition::BitmapEq {
            column_id: mem_col::REPO_ID,
            value: repo_id.to_be_bytes().to_vec(),
        });
    }

    match req.as_of_ts {
        Some(ts) => {
            must.push(Condition::Range {
                column_id: mem_col::VALID_FROM_TS,
                lo: i64::MIN,
                hi: ts,
            });
            must.push(Condition::Range {
                column_id: mem_col::VALID_TO_TS,
                lo: ts,
                hi: i64::MAX,
            });
        }
        None => {
            must.push(Condition::BitmapEq {
                column_id: mem_col::STATE,
                value: b"active".to_vec(),
            });
        }
    }

    if let Some(prefix) = &req.symbol_prefix {
        if req.use_fm_for_symbol_prefix {
            must.push(Condition::FmContains {
                column_id: mem_col::SYMBOL_PATH,
                pattern: prefix.as_bytes().to_vec(),
            });
        } else {
            must.push(Condition::BytesPrefix {
                column_id: mem_col::SYMBOL_PATH,
                prefix: prefix.as_bytes().to_vec(),
            });
        }
    }

    if let Some(needle) = &req.content_contains {
        must.push(Condition::FmContains {
            column_id: mem_col::CONTENT,
            pattern: needle.as_bytes().to_vec(),
        });
    }

    let mut retrievers = Vec::new();
    if let Some(query) = &req.dense_query {
        if weights.dense > 0.0 {
            retrievers.push(NamedRetriever {
                name: "dense".into(),
                weight: weights.dense,
                retriever: Retriever::Ann {
                    column_id: mem_col::DENSE_VEC,
                    query: query.clone(),
                    k: req.candidate_k,
                },
            });
        }
    }
    if let Some(query) = &req.sparse_query {
        if !query.is_empty() && weights.sparse > 0.0 {
            retrievers.push(NamedRetriever {
                name: "sparse".into(),
                weight: weights.sparse,
                retriever: Retriever::Sparse {
                    column_id: mem_col::SPARSE_TERMS,
                    query: query.clone(),
                    k: req.candidate_k,
                },
            });
        }
    }
    if let Some(query) = &req.bm25_query {
        if !query.trim().is_empty() && weights.bm25 > 0.0 {
            retrievers.push(NamedRetriever {
                name: "bm25".into(),
                weight: weights.bm25,
                retriever: Retriever::Bm25 {
                    column_id: mem_col::BM25_TEXT,
                    query: query.clone(),
                    k: req.candidate_k,
                },
            });
        }
    }
    if let Some(members) = &req.minhash_members {
        if !members.is_empty() && weights.minhash > 0.0 {
            retrievers.push(NamedRetriever {
                name: "minhash".into(),
                weight: weights.minhash,
                retriever: Retriever::MinHash {
                    column_id: mem_col::SHINGLES,
                    members: members
                        .iter()
                        .map(|m| SetMember::String(m.clone()))
                        .collect(),
                    k: req.candidate_k,
                },
            });
        }
    }

    if retrievers.is_empty() {
        return Err(MindfallError::Validation(
            "at least one retriever (dense, sparse, bm25, or minhash) is required".into(),
        ));
    }

    let rerank = if req.rerank_exact_vector {
        let query = req.dense_query.clone().ok_or_else(|| {
            MindfallError::Validation("rerank_exact_vector requires dense_query".into())
        })?;
        Some(Rerank::ExactVector {
            embedding_column: mem_col::DENSE_VEC,
            query,
            metric: req.rerank_metric,
            candidate_limit: req.candidate_k,
            weight: req.rerank_weight,
        })
    } else {
        None
    };

    Ok(SearchRequest {
        must,
        retrievers,
        fusion: Fusion::ReciprocalRank {
            constant: req.fusion_constant,
        },
        rerank,
        limit: req.limit,
        projection: Some(vec![
            mem_col::ID,
            mem_col::TENANT_ID,
            mem_col::REPO_ID,
            mem_col::STATE,
            mem_col::SYMBOL_PATH,
            mem_col::VALID_FROM_TS,
            mem_col::VALID_TO_TS,
        ]),
    })
}

/// Build a `SearchRequest` projecting all `MemoryRecord` columns (including `CONTENT`
/// and metadata, omitting heavy `DENSE_VEC`, `SPARSE_TERMS`, and `SHINGLES`) so
/// authorized callers avoid follow-up `get_memories` round-trips.
pub fn build_search_request_with_content(req: &MindfallSearch) -> Result<SearchRequest> {
    build_search_request_with_content_weighted(req, RetrieverWeights::default())
}

/// Weighted variant of `build_search_request_with_content` (Sprint 1C).
pub fn build_search_request_with_content_weighted(
    req: &MindfallSearch,
    weights: RetrieverWeights,
) -> Result<SearchRequest> {
    let mut search_req = build_search_request_weighted(req, weights)?;
    search_req.projection = Some(vec![
        mem_col::ID,
        mem_col::TENANT_ID,
        mem_col::REPO_ID,
        mem_col::STATE,
        mem_col::MEMORY_KIND,
        mem_col::ORIGIN_LINEAGE_ID,
        mem_col::SYMBOL_PATH,
        mem_col::CONTENT,
        mem_col::VALID_FROM_TS,
        mem_col::VALID_TO_TS,
        mem_col::INGESTED_AT,
        mem_col::SUPERSEDED_BY,
        mem_col::TRUST_RING,
    ]);
    Ok(search_req)
}

fn is_ingested_corpus_chunk_path(symbol_path: &str) -> bool {
    if let Some((_, tail)) = symbol_path.rsplit_once("#chunk") {
        if tail.bytes().next().is_some_and(|b| b.is_ascii_digit()) {
            return true;
        }
    }
    if let Some((_, tail)) = symbol_path.rsplit_once(":L") {
        if let Some((start, end)) = tail.split_once('-') {
            if !start.is_empty()
                && !end.is_empty()
                && start.bytes().all(|b| b.is_ascii_digit())
                && end.bytes().all(|b| b.is_ascii_digit())
            {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod weight_tests {
    use super::*;

    #[test]
    fn default_weights_match_symmetric_request() {
        let req = MindfallSearch {
            dense_query: Some(vec![1.0, 0.0]),
            sparse_query: Some(vec![(7, 1.5)]),
            bm25_query: Some("portfolio earnings".into()),
            minhash_members: Some(vec!["tok".into()]),
            ..Default::default()
        };
        let built = build_search_request(&req).unwrap();
        assert_eq!(built.retrievers.len(), 4);
        for r in &built.retrievers {
            assert_eq!(r.weight, 1.0);
        }
    }

    #[test]
    fn asymmetric_weights_and_zero_omission() {
        let req = MindfallSearch {
            dense_query: Some(vec![1.0, 0.0]),
            sparse_query: Some(vec![(7, 1.5)]),
            bm25_query: Some("portfolio earnings".into()),
            minhash_members: Some(vec!["tok".into()]),
            ..Default::default()
        };
        let built = build_search_request_weighted(
            &req,
            RetrieverWeights {
                dense: 1.75,
                sparse: 0.65,
                bm25: 1.25,
                minhash: 0.0,
            },
        )
        .unwrap();
        assert_eq!(built.retrievers.len(), 3);
        assert_eq!(built.retrievers[0].name, "dense");
        assert_eq!(built.retrievers[0].weight, 1.75);
        assert_eq!(built.retrievers[1].name, "sparse");
        assert_eq!(built.retrievers[1].weight, 0.65);
        assert_eq!(built.retrievers[2].name, "bm25");
        assert_eq!(built.retrievers[2].weight, 1.25);

        let bm25_only = build_search_request_weighted(
            &MindfallSearch {
                bm25_query: Some("portfolio earnings".into()),
                ..Default::default()
            },
            RetrieverWeights::default(),
        )
        .unwrap();
        assert_eq!(bm25_only.retrievers.len(), 1);
        assert_eq!(bm25_only.retrievers[0].name, "bm25");

        let err = build_search_request_weighted(
            &req,
            RetrieverWeights {
                dense: 0.0,
                sparse: 0.0,
                bm25: 0.0,
                minhash: 0.0,
            },
        );
        assert!(err.is_err());
    }

    #[test]
    fn rejects_invalid_weights() {
        let req = MindfallSearch {
            dense_query: Some(vec![1.0, 0.0]),
            ..Default::default()
        };
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1] {
            assert!(build_search_request_weighted(
                &req,
                RetrieverWeights {
                    dense: bad,
                    sparse: 1.0,
                    bm25: 1.0,
                    minhash: 1.0,
                }
            )
            .is_err());
            assert!(build_search_request_weighted(
                &req,
                RetrieverWeights {
                    dense: 1.0,
                    sparse: 1.0,
                    bm25: bad,
                    minhash: 1.0,
                }
            )
            .is_err());
        }
    }
}
