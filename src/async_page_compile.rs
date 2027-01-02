//! Opt-in non-critical-path post-turn asynchronous KV/MHSP page compilation (Fix #5 / A1a).
//!
//! Implements the Suite 7C winning `A1a` pattern (`N*_ttft = 0`, `N*_gpu = 2`):
//! - When a turn retrieves novel evidence with no compiled page yet, Mindfall serves the
//!   turn immediately over normal text prefill + decode with **zero critical-path blocking**.
//! - Only **after** the turn completes (when `active_turns == 0` on the backend), a single
//!   bounded background worker (`max_inflight = 1` per backend) compiles deduplicated novel
//!   evidence bundles into immutable `MemoryPageStore` + `PrefixKvCacheIndex` entries so
//!   Turn 1+ immediately hits the warm hydrated fast path.
//! - **Fail-closed safety:** carries `(tenant_id, repo_id, scope_epoch)` and verifies both
//!   `scope_epoch` and live `MindfallStore` revision/invalidation state before publishing or
//!   registering any compiled page. Any mutation or retire during compilation bumps the scope
//!   epoch and discards the stale artifact without polluting the index.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::error::{MindfallError, Result};
use crate::hybrid_state_page::{
    detect_hybrid_family, HybridEnvelope, HybridFamily, MAX_HYBRID_PAGE_BYTES,
};
use crate::memory_page::{
    compute_combined_checksum, decode_mongrel_kv_blob, hybrid_manifest_geometry,
    resolve_max_mongrel_kv_blob_bytes, sha256_bytes_hex, verify_manifest_and_hybrid_blob,
    verify_manifest_and_mongrel_kv_blob, CompletedPageProbe, MemoryPageManifest, MemoryPageStore,
    MongrelKvPageSession, MongrelKvPrefixKeyInput, OrderedRevision, PageArtifactStatSnapshot,
    PagePayload, PageTransport, PrefixKvCacheIndex, PrefixKvCachePersistSnapshot,
    PrefixObservationClass, COMPOSITE_MANIFEST_SCHEMA, MAX_MANIFEST_BYTES, MONGREL_KV_VERSION_V2,
};
use crate::runtime::PageHmacKey;
use crate::store::{MemoryRecord, MindfallStore};

/// Default bounded pending compile queue capacity.
pub const DEFAULT_ASYNC_COMPILE_QUEUE_CAP: usize = 16;

/// Default HTTP compile request timeout.
pub const DEFAULT_ASYNC_COMPILE_HTTP_TIMEOUT_SECS: u64 = 30;

/// Configuration for [`AsyncPageCompileScheduler`].
#[derive(Debug, Clone)]
pub struct AsyncPageCompileConfig {
    /// Strictly opt-in; defaults to `false` so existing behavior is 100% unchanged.
    pub enabled: bool,
    /// Bounded queue capacity for pending post-turn compile requests.
    pub max_queue_len: usize,
    /// Maximum concurrent compile jobs per backend. Must be `1` to prevent GPU contention.
    pub max_inflight: usize,
    /// When `true`, enqueueing into a full queue evicts the oldest queued item before inserting;
    /// when `false` (default, fail-closed), new items are rejected with `DroppedQueueFull`.
    pub drop_oldest_on_full: bool,
    /// When `true` (default, `A1a` pattern), the background worker waits until no active
    /// inference turn is running (`active_turns == 0`) before launching the next compile job.
    pub wait_for_idle_turn: bool,
    /// Persist `PrefixKvCacheIndex` atomically to `MemoryPageStore` after each registration.
    pub persist_prefix_index: bool,
    /// Optional HTTP compile endpoint URL (e.g. `http://127.0.0.1:8000/v1/mongrelkv/compile`).
    pub compile_endpoint_url: Option<String>,
    /// HTTP timeout for [`HttpPageCompiler`].
    pub http_timeout: Duration,
    /// Optional HMAC key used to sign compiled page manifests before publication.
    pub page_hmac_key: Option<PageHmacKey>,
    /// Optional idle-grace delay (ms) after the last active turn ends before launching a
    /// background compile (`0` = immediate, backwards-compatible default). Interruptible
    /// immediately when a new turn enters `enter_turn()` or on `shutdown()`.
    pub idle_grace_ms: u64,
    /// Optional N-hit selective admission threshold (`1` = compile on first miss, backwards-
    /// compatible default; `2` = compile only once an identical bundle is requested a 2nd time).
    pub min_evidence_hits: u32,
}

impl Default for AsyncPageCompileConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_queue_len: DEFAULT_ASYNC_COMPILE_QUEUE_CAP,
            max_inflight: 1,
            drop_oldest_on_full: false,
            wait_for_idle_turn: true,
            persist_prefix_index: true,
            compile_endpoint_url: None,
            http_timeout: Duration::from_secs(DEFAULT_ASYNC_COMPILE_HTTP_TIMEOUT_SECS),
            page_hmac_key: None,
            idle_grace_ms: 0,
            min_evidence_hits: 1,
        }
    }
}

impl AsyncPageCompileConfig {
    pub fn validate(&self) -> Result<()> {
        if self.max_queue_len == 0 {
            return Err(MindfallError::Validation(
                "async_compile_pages max_queue_len must be >= 1".into(),
            ));
        }
        if self.max_inflight != 1 {
            return Err(MindfallError::Validation(format!(
                "async_compile_pages max_inflight must be 1 to prevent single-GPU contention (got {})",
                self.max_inflight
            )));
        }
        if self.min_evidence_hits == 0 {
            return Err(MindfallError::Validation(
                "async_compile_pages min_evidence_hits must be >= 1".into(),
            ));
        }
        Ok(())
    }
}

/// Authorized, snapshot-verified memory item included in an async compile request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncCompileEvidenceItem {
    pub memory_id: i64,
    pub repo_id: i64,
    pub revision_ts: i64,
    pub valid_to_ts: i64,
    #[serde(default)]
    pub lineage_id: i64,
    pub symbol_path: String,
    pub memory_kind: String,
    pub content: String,
    pub content_hash: String,
}

/// Canonical deduplicated request enqueued after a cache-miss turn completes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncPageCompileRequest {
    pub tenant_id: i64,
    pub repo_id: i64,
    pub scope_epoch: u64,
    pub policy_generation: u64,
    pub prefix_key: String,
    pub evidence_sha256: String,
    pub evidence_text: String,
    pub evidence_items: Vec<AsyncCompileEvidenceItem>,
    pub model_fingerprint: Option<String>,
    pub tokenizer_fingerprint: Option<String>,
    pub adapter_fingerprint: Option<String>,
    /// Optional hybrid-state family (`"qwen4"` or `"cascade"`) when compiling an MHSP/CHSP page.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_family: Option<String>,
    /// Optional system prompt text for hybrid-state compilation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_system_prompt: Option<String>,
    /// Optional SHA-256 of the system prompt (or empty string) bound in schema-2 hybrid manifests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_system_prompt_sha256: Option<String>,
    /// Optional evidence/question separator bound in schema-2 hybrid manifests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_separator: Option<String>,
    /// Optional question text for hybrid-state capture endpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_question: Option<String>,
    /// Optional audit-only SHA-256 of the continuation question.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_question_sha256: Option<String>,
    /// Optional ordered `<mem_result mode="hybrid_prefix">` block for hybrid capture endpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_packed_evidence: Option<String>,
    /// Optional served `tmax` ceiling forwarded to hybrid capture endpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_tmax: Option<u32>,
    /// Optional effective prefix token ceiling enforced on compiled hybrid-state pages
    /// (`n_pos <= ceiling`) so async compilation respects the same cap as synchronous capture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_max_prefix_tokens: Option<u32>,
    /// Optional effective hybrid page byte ceiling (`wire <= cap && expanded_fp32 <= cap`)
    /// enforced on compiled hybrid-state pages so async compilation respects `eff_cap`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_max_page_bytes: Option<u64>,
    /// Optional exact expected `HybridEnvelope::prefix_token_sha256` hex digest when known
    /// upfront by the caller (e.g. from local tokenizer pre-check or contract).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_expected_prefix_sha256: Option<String>,
    /// Optional 64-hex SHA-256 fingerprint of the active multimodal projector (`mmproj`)
    /// propagated into schema-2 `MHSP v3` manifests when compiling multimodal pages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_mmproj_fingerprint: Option<String>,
}

impl AsyncPageCompileRequest {
    /// Build a canonical, deterministic compile request from authorized snapshot-verified
    /// `MemoryRecord`s. Fails closed if `tenant_id <= 0`, `repo_id <= 0`, `records` is empty,
    /// or any record belongs to a different tenant.
    #[allow(clippy::too_many_arguments)]
    pub fn from_evidence_records(
        tenant_id: i64,
        repo_id: i64,
        scope_epoch: u64,
        policy_generation: u64,
        records: &[MemoryRecord],
        model_fingerprint: Option<String>,
        tokenizer_fingerprint: Option<String>,
        adapter_fingerprint: Option<String>,
    ) -> Result<Self> {
        if tenant_id <= 0 {
            return Err(MindfallError::Authorization(format!(
                "async page compile requires positive tenant_id (got {tenant_id})"
            )));
        }
        if repo_id <= 0 {
            return Err(MindfallError::Authorization(format!(
                "async page compile requires positive repo_id (got {repo_id})"
            )));
        }
        if records.is_empty() {
            return Err(MindfallError::Validation(
                "async page compile requires at least one evidence record".into(),
            ));
        }

        let mut seen = HashSet::with_capacity(records.len());
        let mut evidence_items = Vec::with_capacity(records.len());
        let mut evidence_text = String::new();

        for rec in records {
            if rec.tenant_id != tenant_id {
                return Err(MindfallError::Authorization(format!(
                    "cross-tenant memory {} (tenant={}) refused for async page compile (expected tenant={tenant_id})",
                    rec.id, rec.tenant_id
                )));
            }
            if rec.state != "active" {
                return Err(MindfallError::Authorization(format!(
                    "inactive memory {} (state={}) refused for async page compile",
                    rec.id, rec.state
                )));
            }
            if !seen.insert(rec.id) {
                continue;
            }
            let content_hash = sha256_bytes_hex(rec.content.as_bytes());
            if !evidence_text.is_empty() {
                evidence_text.push('\n');
            }
            evidence_text.push_str(&format!(
                "[mem:{} kind=\"{}\" symbol=\"{}\"]\n{}\n[/mem:{}]",
                rec.id, rec.memory_kind, rec.symbol_path, rec.content, rec.id
            ));
            evidence_items.push(AsyncCompileEvidenceItem {
                memory_id: rec.id,
                repo_id: rec.repo_id,
                revision_ts: rec.valid_from_ts,
                valid_to_ts: rec.valid_to_ts,
                lineage_id: rec.origin_lineage_id,
                symbol_path: rec.symbol_path.clone(),
                memory_kind: rec.memory_kind.clone(),
                content: rec.content.clone(),
                content_hash,
            });
        }

        if evidence_items.is_empty() {
            return Err(MindfallError::Validation(
                "async page compile produced zero unique evidence items".into(),
            ));
        }

        let evidence_sha256 = sha256_bytes_hex(evidence_text.as_bytes());
        let key_payload = serde_json::json!({
            "v": 1u32,
            "tenant_id": tenant_id,
            "repo_id": repo_id,
            "policy_generation": policy_generation,
            "evidence_sha256": &evidence_sha256,
            "revisions": evidence_items
                .iter()
                .map(|i| (i.memory_id, i.repo_id, i.revision_ts, &i.content_hash))
                .collect::<Vec<_>>(),
            "model_fingerprint": &model_fingerprint,
            "tokenizer_fingerprint": &tokenizer_fingerprint,
            "adapter_fingerprint": &adapter_fingerprint,
        });
        let prefix_key = sha256_bytes_hex(&serde_json::to_vec(&key_payload)?);

        Ok(Self {
            tenant_id,
            repo_id,
            scope_epoch,
            policy_generation,
            prefix_key,
            evidence_sha256,
            evidence_text,
            evidence_items,
            model_fingerprint,
            tokenizer_fingerprint,
            adapter_fingerprint,
            hybrid_family: None,
            hybrid_system_prompt: None,
            hybrid_system_prompt_sha256: None,
            hybrid_separator: None,
            hybrid_question: None,
            hybrid_question_sha256: None,
            hybrid_packed_evidence: None,
            hybrid_tmax: None,
            hybrid_max_prefix_tokens: None,
            hybrid_max_page_bytes: None,
            hybrid_expected_prefix_sha256: None,
            hybrid_mmproj_fingerprint: None,
        })
    }

    /// Bind an optional 64-char non-zero hex SHA-256 multimodal projector (`mmproj`) fingerprint
    /// propagated into schema-2 `MHSP v3` manifests on `from_hybrid_state`, recomputing
    /// `prefix_key` so different projectors never collide on async dedup or default `page_ref`.
    pub fn with_hybrid_mmproj_fingerprint(
        mut self,
        mmproj_fingerprint: Option<String>,
    ) -> Result<Self> {
        if let Some(ref raw) = mmproj_fingerprint {
            let trimmed = raw.trim();
            let valid = trimmed.len() == 64
                && trimmed.bytes().all(|b| b.is_ascii_hexdigit())
                && !trimmed.bytes().all(|b| b == b'0');
            if !valid {
                return Err(MindfallError::Validation(format!(
                    "hybrid_mmproj_fingerprint must be a non-zero 64-character hex digest (got '{raw}')"
                )));
            }
            self.hybrid_mmproj_fingerprint = Some(trimmed.to_ascii_lowercase());
        } else {
            self.hybrid_mmproj_fingerprint = None;
        }
        if self.hybrid_family.is_some() {
            self.recompute_hybrid_prefix_key()?;
        } else {
            self.recompute_generic_prefix_key()?;
        }
        Ok(self)
    }

    /// Bind an explicit expected `HybridEnvelope::prefix_token_sha256` (64-char hex) to this
    /// compile request; `CompiledPageArtifact::from_hybrid_state` fails closed if the returned
    /// hybrid envelope carries a different prefix digest.
    pub fn with_expected_hybrid_prefix_sha256(
        mut self,
        expected_prefix_sha256: Option<String>,
    ) -> Result<Self> {
        if let Some(ref s) = expected_prefix_sha256 {
            if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(MindfallError::Validation(format!(
                    "hybrid_expected_prefix_sha256 must be a 64-character hex digest (got '{s}')"
                )));
            }
        }
        self.hybrid_expected_prefix_sha256 = expected_prefix_sha256;
        Ok(self)
    }

    /// Canonical SHA-256 commitment for the question-independent reusable document prefix
    /// (`family`, `system_prompt_sha256`, `separator`, packed evidence body, ordered
    /// revisions, and optional `hybrid_mmproj_fingerprint`) used to bind HTTP hybrid compiler
    /// responses to the requested prefix.
    pub fn reusable_hybrid_prefix_sha256(&self) -> String {
        let mut payload = serde_json::json!({
            "v": 1u32,
            "hybrid_family": self.hybrid_family.as_deref().unwrap_or(""),
            "system_prompt_sha256": self.hybrid_system_prompt_sha256.as_deref().unwrap_or(""),
            "separator": self.hybrid_separator.as_deref().unwrap_or(""),
            "evidence_sha256": self
                .hybrid_packed_evidence
                .as_deref()
                .map(|s| sha256_bytes_hex(s.as_bytes()))
                .unwrap_or_else(|| self.evidence_sha256.clone()),
            "revisions": self
                .evidence_items
                .iter()
                .map(|i| (i.memory_id, i.repo_id, i.revision_ts, i.valid_to_ts, &i.content_hash))
                .collect::<Vec<_>>(),
        });
        if let Some(ref mmproj_fp) = self.hybrid_mmproj_fingerprint {
            if let Some(obj) = payload.as_object_mut() {
                obj.insert(
                    "hybrid_mmproj_fingerprint".to_string(),
                    serde_json::json!(mmproj_fp),
                );
            }
        }
        sha256_bytes_hex(&serde_json::to_vec(&payload).unwrap_or_default())
    }

    fn recompute_hybrid_prefix_key(&mut self) -> Result<()> {
        let reusable_prefix_sha256 = self.reusable_hybrid_prefix_sha256();
        let mut key_payload = serde_json::json!({
            "v": 2u32,
            "tenant_id": self.tenant_id,
            "repo_id": self.repo_id,
            "policy_generation": self.policy_generation,
            "evidence_sha256": &self.evidence_sha256,
            "reusable_prefix_sha256": &reusable_prefix_sha256,
            "revisions": self.evidence_items
                .iter()
                .map(|i| (i.memory_id, i.repo_id, i.revision_ts, i.valid_to_ts, &i.content_hash))
                .collect::<Vec<_>>(),
            "model_fingerprint": &self.model_fingerprint,
            "tokenizer_fingerprint": &self.tokenizer_fingerprint,
            "adapter_fingerprint": &self.adapter_fingerprint,
            "hybrid_family": &self.hybrid_family,
            "hybrid_system_prompt_sha256": &self.hybrid_system_prompt_sha256,
            "hybrid_separator": &self.hybrid_separator,
            "hybrid_tmax": self.hybrid_tmax,
        });
        if let Some(max_tok) = self.hybrid_max_prefix_tokens {
            if let Some(obj) = key_payload.as_object_mut() {
                obj.insert(
                    "hybrid_max_prefix_tokens".to_string(),
                    serde_json::json!(max_tok),
                );
            }
        }
        if let Some(max_bytes) = self.hybrid_max_page_bytes {
            if let Some(obj) = key_payload.as_object_mut() {
                obj.insert(
                    "hybrid_max_page_bytes".to_string(),
                    serde_json::json!(max_bytes),
                );
            }
        }
        if let Some(ref mmproj_fp) = self.hybrid_mmproj_fingerprint {
            if let Some(obj) = key_payload.as_object_mut() {
                obj.insert(
                    "hybrid_mmproj_fingerprint".to_string(),
                    serde_json::json!(mmproj_fp),
                );
            }
        }
        self.prefix_key = sha256_bytes_hex(&serde_json::to_vec(&key_payload)?);
        Ok(())
    }

    fn recompute_generic_prefix_key(&mut self) -> Result<()> {
        let mut key_payload = serde_json::json!({
            "v": 1u32,
            "tenant_id": self.tenant_id,
            "repo_id": self.repo_id,
            "policy_generation": self.policy_generation,
            "evidence_sha256": &self.evidence_sha256,
            "revisions": self.evidence_items
                .iter()
                .map(|i| (i.memory_id, i.repo_id, i.revision_ts, &i.content_hash))
                .collect::<Vec<_>>(),
            "model_fingerprint": &self.model_fingerprint,
            "tokenizer_fingerprint": &self.tokenizer_fingerprint,
            "adapter_fingerprint": &self.adapter_fingerprint,
        });
        if let Some(ref mmproj_fp) = self.hybrid_mmproj_fingerprint {
            if let Some(obj) = key_payload.as_object_mut() {
                obj.insert(
                    "hybrid_mmproj_fingerprint".to_string(),
                    serde_json::json!(mmproj_fp),
                );
            }
        }
        if let Some(max_tok) = self.hybrid_max_prefix_tokens {
            if let Some(obj) = key_payload.as_object_mut() {
                obj.insert(
                    "hybrid_max_prefix_tokens".to_string(),
                    serde_json::json!(max_tok),
                );
            }
        }
        if let Some(max_bytes) = self.hybrid_max_page_bytes {
            if let Some(obj) = key_payload.as_object_mut() {
                obj.insert(
                    "hybrid_max_page_bytes".to_string(),
                    serde_json::json!(max_bytes),
                );
            }
        }
        self.prefix_key = sha256_bytes_hex(&serde_json::to_vec(&key_payload)?);
        Ok(())
    }

    fn recompute_prefix_key(&mut self) -> Result<()> {
        if self.hybrid_family.is_some() {
            self.recompute_hybrid_prefix_key()
        } else {
            self.recompute_generic_prefix_key()
        }
    }

    /// Bind an optional effective prefix token ceiling (`n_pos <= max_prefix_tokens`) to a
    /// compile request and fold it into `prefix_key` when set.
    pub fn with_hybrid_max_prefix_tokens(mut self, max_prefix_tokens: Option<u32>) -> Result<Self> {
        if max_prefix_tokens == Some(0) {
            return Err(MindfallError::Validation(
                "hybrid_max_prefix_tokens must be > 0".into(),
            ));
        }
        self.hybrid_max_prefix_tokens = max_prefix_tokens;
        self.recompute_prefix_key()?;
        Ok(self)
    }

    /// Bind an optional effective page byte ceiling (`wire <= max_page_bytes && expanded_fp32 <=
    /// max_page_bytes`) to a compile request and fold it into `prefix_key` when set.
    pub fn with_hybrid_max_page_bytes(mut self, max_page_bytes: Option<u64>) -> Result<Self> {
        if let Some(cap) = max_page_bytes {
            if cap == 0 || cap > crate::hybrid_state_page::MAX_HYBRID_PAGE_BYTES as u64 {
                return Err(MindfallError::Validation(format!(
                    "hybrid_max_page_bytes {cap} out of range 1..={}",
                    crate::hybrid_state_page::MAX_HYBRID_PAGE_BYTES
                )));
            }
        }
        self.hybrid_max_page_bytes = max_page_bytes;
        self.recompute_prefix_key()?;
        Ok(self)
    }

    /// Attach Approach 2 hybrid-state (`MHSP`/`CHSP`) capture/manifest framing metadata and
    /// fold the hybrid contract fields into `prefix_key` so distinct families or system prompts
    /// never collide in scheduler deduplication.
    #[allow(clippy::too_many_arguments)]
    pub fn with_hybrid_context(
        mut self,
        family: HybridFamily,
        system_prompt: Option<String>,
        system_prompt_sha256: String,
        separator: String,
        question: Option<String>,
        question_sha256: Option<String>,
        packed_evidence: Option<String>,
        tmax: Option<u32>,
    ) -> Result<Self> {
        self.hybrid_family = Some(family.as_str().to_string());
        self.hybrid_system_prompt = system_prompt;
        self.hybrid_system_prompt_sha256 = Some(system_prompt_sha256);
        self.hybrid_separator = Some(separator);
        self.hybrid_question = question;
        self.hybrid_question_sha256 = question_sha256;
        self.hybrid_packed_evidence = packed_evidence;
        self.hybrid_tmax = tmax;
        self.recompute_hybrid_prefix_key()?;
        Ok(self)
    }

    /// Canonical deduplication key `(tenant_id, repo_id, prefix_key)`.
    pub fn dedup_key(&self) -> (i64, i64, String) {
        (self.tenant_id, self.repo_id, self.prefix_key.clone())
    }
}

/// Wire format of a verified [`CompiledPageArtifact`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompiledPageFormat {
    /// `MKKV` v2 mixed-precision KV cache page.
    MongrelKvV2,
    /// `MHSP` v1/v2 Qwen4 hybrid-state page.
    Mhsp,
    /// `CHSP` v1/v2 Cascade 3 hybrid-state page.
    Chsp,
}

impl CompiledPageFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MongrelKvV2 => "mkkv_v2",
            Self::Mhsp => "mhsp",
            Self::Chsp => "chsp",
        }
    }

    pub const fn from_hybrid_family(family: HybridFamily) -> Self {
        match family {
            HybridFamily::Qwen4 => Self::Mhsp,
            HybridFamily::Cascade => Self::Chsp,
        }
    }

    pub const fn hybrid_family(self) -> Option<HybridFamily> {
        match self {
            Self::MongrelKvV2 => None,
            Self::Mhsp => Some(HybridFamily::Qwen4),
            Self::Chsp => Some(HybridFamily::Cascade),
        }
    }
}

/// Verified compiled page artifact returned by a [`PageCompiler`].
#[derive(Debug, Clone)]
pub struct CompiledPageArtifact {
    pub format: CompiledPageFormat,
    pub page_ref: String,
    pub manifest: MemoryPageManifest,
    pub payload: PagePayload,
    pub prefix_key_input: Option<MongrelKvPrefixKeyInput>,
    pub n_tokens: u32,
    pub blob_bytes: usize,
    pub observation_class: PrefixObservationClass,
}

impl CompiledPageArtifact {
    /// Construct a fully checksum-verified `MongrelKV` v2 page artifact bound to `request`.
    ///
    /// Fails closed if `mongrel_kv_v2_bytes` is not a valid `MongrelKV` v2 blob or if
    /// `request` carries invalid scope/evidence metadata.
    #[allow(clippy::too_many_arguments)]
    pub fn from_mongrel_kv_v2(
        request: &AsyncPageCompileRequest,
        page_ref: impl Into<String>,
        mongrel_kv_v2_bytes: Vec<u8>,
        tokenizer_fingerprint: impl Into<String>,
        model_fingerprint: impl Into<String>,
        adapter_fingerprint: Option<String>,
        position_contract: impl Into<String>,
        hmac_key: Option<&PageHmacKey>,
    ) -> Result<Self> {
        if request.tenant_id <= 0 || request.repo_id <= 0 {
            return Err(MindfallError::Authorization(format!(
                "invalid scope ({}, {}) for compiled page artifact",
                request.tenant_id, request.repo_id
            )));
        }
        if let Some(ref req_fam) = request.hybrid_family {
            return Err(MindfallError::Validation(format!(
                "received MongrelKV v2 (MKKV) artifact for hybrid-state ('{req_fam}') compile request"
            )));
        }
        let primary = request.evidence_items.first().ok_or_else(|| {
            MindfallError::Validation("compiled page request has no evidence items".into())
        })?;
        let blob = decode_mongrel_kv_blob(&mongrel_kv_v2_bytes)?;
        if !blob.is_mixed_v2 {
            return Err(MindfallError::Validation(
                "compiled page latent blob must be MongrelKV v2 (mixed_v2)".into(),
            ));
        }

        let page_ref = page_ref.into();
        let tokenizer_fp = tokenizer_fingerprint.into();
        let model_fp = model_fingerprint.into();
        let pos_contract = position_contract.into();
        if pos_contract.is_empty() {
            return Err(MindfallError::Validation(
                "compiled page position_contract must not be empty".into(),
            ));
        }

        let raw_bytes = request.evidence_text.as_bytes().to_vec();
        let content_hash = sha256_bytes_hex(&raw_bytes);
        let checksum = compute_combined_checksum(&raw_bytes, Some(&mongrel_kv_v2_bytes));
        let layer_set: Vec<u16> = blob.layers.iter().map(|l| l.layer_id).collect();
        let layer_quants: Vec<(u16, crate::memory_page::KvQuantKind)> = blob
            .layers
            .iter()
            .map(|l| (l.layer_id, l.effective_quant(blob.quant)))
            .collect();
        let constituent_memory_ids: Vec<i64> = if request.evidence_items.len() > 1 {
            request.evidence_items.iter().map(|i| i.memory_id).collect()
        } else {
            Vec::new()
        };
        let ordered_revisions: Vec<(i64, i64, String)> = request
            .evidence_items
            .iter()
            .map(|i| (i.memory_id, i.revision_ts, i.content_hash.clone()))
            .collect();

        let mut manifest = MemoryPageManifest {
            memory_id: primary.memory_id,
            revision_id: primary.revision_ts,
            parent_id: None,
            lineage_id: primary.memory_id,
            principal_scope: (request.tenant_id, request.repo_id),
            policy_generation: request.policy_generation.max(1),
            transaction_generation: request.scope_epoch.max(1),
            valid_from_ts: primary.revision_ts,
            valid_to_ts: primary.valid_to_ts,
            content_hash,
            source_byte_ranges: vec![(0, raw_bytes.len())],
            tokenizer_fingerprint: tokenizer_fp.clone(),
            token_ids: Vec::new(),
            byte_token_map: Vec::new(),
            embedder_fingerprint: String::new(),
            representation_kind: "mongrel_kv".to_string(),
            model_fingerprint: model_fp.clone(),
            adapter_fingerprint: adapter_fingerprint.clone(),
            layer_set,
            shape: vec![
                blob.layers.len(),
                blob.n_tokens as usize,
                blob.n_kv_heads as usize,
            ],
            dtype: "mixed_v2".to_string(),
            quantization: "mixed_v2".to_string(),
            position_contract: pos_contract.clone(),
            payload_reference: page_ref.clone(),
            checksum,
            manifest_hmac_hex: None,
            manifest_schema: None,
            ordered_revisions: Vec::new(),
            prefix_token_sha256: None,
            n_pos: None,
            tmax: None,
            enable_thinking: None,
            separator: None,
            family: None,
            question_sha256: None,
            system_prompt_sha256: None,
            chunk_spans: Vec::new(),
            rank0_chunk_id: None,
            chunk_layout_unknown: false,
            constituent_memory_ids,
            captured_token_origin: Some(0),
            media_digest: None,
            mrope_delta: None,
            mrope_sec: None,
            next_image_idx: None,
            mmproj_fingerprint: None,
        };
        if let Some(key) = hmac_key {
            manifest.sign_hmac(key.as_bytes())?;
        }

        let blob_bytes = mongrel_kv_v2_bytes.len();
        let n_tokens = blob.n_tokens;
        let payload = PagePayload {
            raw_bytes,
            latent_blob: Some(mongrel_kv_v2_bytes),
        };
        verify_manifest_and_mongrel_kv_blob(&manifest, payload.latent_blob.as_deref())?;

        let prefix_key_input = MongrelKvPrefixKeyInput {
            tenant_id: request.tenant_id,
            repo_id: request.repo_id,
            snapshot_epoch: manifest.transaction_generation.max(1),
            policy_generation: manifest.policy_generation,
            ordered_revisions,
            tokenizer_fingerprint: tokenizer_fp,
            model_fingerprint: model_fp,
            adapter_fingerprint,
            scope: blob.scope,
            quant: blob.quant,
            position_contract: pos_contract,
            format_version: Some(MONGREL_KV_VERSION_V2),
            layer_quants: Some(layer_quants),
            system_prompt_sha256: None,
        };

        Ok(Self {
            format: CompiledPageFormat::MongrelKvV2,
            page_ref,
            manifest,
            payload,
            prefix_key_input: Some(prefix_key_input),
            n_tokens,
            blob_bytes,
            observation_class: PrefixObservationClass::PersistentWorkspace,
        })
    }

    /// Construct a fully validated `MHSP` (Qwen4) or `CHSP` (Cascade 3) schema-2 composite
    /// hybrid-state page artifact bound to `request`.
    ///
    /// Validates the magic, common 152-byte envelope, full family header & tensor layout
    /// (`Qwen4StatePage::decode` / `CascadeStatePage::decode`), expected serving fingerprints
    /// (when provided), schema-2 composite invariants, and combined checksum.
    #[allow(clippy::too_many_arguments)]
    pub fn from_hybrid_state(
        request: &AsyncPageCompileRequest,
        page_ref: impl Into<String>,
        hybrid_bytes: Vec<u8>,
        expected_tokenizer_fingerprint: Option<&str>,
        expected_model_fingerprint: Option<&str>,
        expected_adapter_fingerprint: Option<&str>,
        hmac_key: Option<&PageHmacKey>,
    ) -> Result<Self> {
        if request.tenant_id <= 0 || request.repo_id <= 0 {
            return Err(MindfallError::Authorization(format!(
                "invalid scope ({}, {}) for compiled hybrid page artifact",
                request.tenant_id, request.repo_id
            )));
        }
        let primary = request.evidence_items.first().ok_or_else(|| {
            MindfallError::Validation("compiled hybrid page request has no evidence items".into())
        })?;
        let family = detect_hybrid_family(&hybrid_bytes)?;
        if let Some(ref req_fam) = request.hybrid_family {
            if !req_fam.eq_ignore_ascii_case(family.as_str()) {
                return Err(MindfallError::Validation(format!(
                    "compiled hybrid page magic family '{}' != requested hybrid_family '{req_fam}'",
                    family.as_str()
                )));
            }
        }
        let env = HybridEnvelope::decode(&hybrid_bytes)?;
        let recurrent_quant = env.recurrent_quant()?;
        if env.n_pos == 0 || env.tmax == 0 {
            return Err(MindfallError::Validation(format!(
                "compiled hybrid page has invalid zero envelope bounds (n_pos={}, tmax={})",
                env.n_pos, env.tmax
            )));
        }
        if let Some(max_prefix_tokens) = request.hybrid_max_prefix_tokens {
            if env.n_pos > max_prefix_tokens {
                return Err(MindfallError::Validation(format!(
                    "compiled hybrid page n_pos {} exceeds requested hybrid_max_prefix_tokens ceiling {max_prefix_tokens}",
                    env.n_pos
                )));
            }
        }
        if env.prefix_token_sha256 == [0u8; 32] {
            return Err(MindfallError::Validation(
                "compiled hybrid page carries an all-zero prefix_token_sha256".into(),
            ));
        }

        // Decode `Qwen4StatePage` at most once (reusing it for expanded-byte cap enforcement,
        // geometry, multimodal extension binding, and final manifest cross-check).
        let decoded_qwen4 = if family == HybridFamily::Qwen4 {
            Some(crate::qwen4_state_page::Qwen4StatePage::decode(
                &hybrid_bytes,
            )?)
        } else {
            None
        };
        if let Some(max_page_bytes) = request.hybrid_max_page_bytes {
            let expanded = if let Some(ref page) = decoded_qwen4 {
                let rows: Vec<_> = page.layers.iter().map(|l| l.row).collect();
                crate::qwen4_state_page::estimate_mhsp_page_sizes_with_version(
                    &page.header,
                    &rows,
                    page.envelope.n_pos,
                    recurrent_quant,
                    page.multimodal_ext.is_some(),
                )?
                .expanded_total_bytes
            } else {
                crate::memory_page::hybrid_page_expanded_fp32_bytes(family, &hybrid_bytes)?
            };
            if (hybrid_bytes.len() as u64) > max_page_bytes || expanded > max_page_bytes {
                return Err(MindfallError::Validation(format!(
                    "compiled hybrid page size (wire={} B, expanded_fp32={expanded} B) exceeds requested hybrid_max_page_bytes ceiling {max_page_bytes}",
                    hybrid_bytes.len()
                )));
            }
        }
        let geometry = if let Some(ref page) = decoded_qwen4 {
            crate::memory_page::hybrid_manifest_geometry_from_qwen4(page)?
        } else {
            hybrid_manifest_geometry(family, &hybrid_bytes, env.n_pos)?
        };

        let hex32 = |bytes: &[u8; 32]| -> String {
            let mut s = String::with_capacity(64);
            for b in bytes {
                use std::fmt::Write as _;
                let _ = write!(s, "{b:02x}");
            }
            s
        };
        let env_model_fp = hex32(&env.model_fingerprint);
        let env_tok_fp = hex32(&env.tokenizer_fingerprint);
        let env_adapter_fp = hex32(&env.adapter_fingerprint);
        let env_prefix_sha = hex32(&env.prefix_token_sha256);

        if let Some(ref exp_prefix) = request.hybrid_expected_prefix_sha256 {
            if !env_prefix_sha.eq_ignore_ascii_case(exp_prefix) {
                return Err(MindfallError::Validation(format!(
                    "compiled hybrid page prefix_token_sha256 '{env_prefix_sha}' != expected '{exp_prefix}'"
                )));
            }
        }
        if family == HybridFamily::Cascade && env.adapter_fingerprint != [0u8; 32] {
            return Err(MindfallError::Authorization(
                "Cascade hybrid-state page must carry an all-zero adapter fingerprint".into(),
            ));
        }
        let exp_model = expected_model_fingerprint
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                MindfallError::Validation(
                    "compiled hybrid page requires explicit expected model_fingerprint".into(),
                )
            })?;
        if !env_model_fp.eq_ignore_ascii_case(exp_model) {
            return Err(MindfallError::Validation(format!(
                "compiled hybrid page model_fingerprint '{env_model_fp}' != expected '{exp_model}'"
            )));
        }
        let exp_tok = expected_tokenizer_fingerprint
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                MindfallError::Validation(
                    "compiled hybrid page requires explicit expected tokenizer_fingerprint".into(),
                )
            })?;
        if !env_tok_fp.eq_ignore_ascii_case(exp_tok) {
            return Err(MindfallError::Validation(format!(
                "compiled hybrid page tokenizer_fingerprint '{env_tok_fp}' != expected '{exp_tok}'"
            )));
        }
        if let Some(exp_adapter) = expected_adapter_fingerprint.filter(|s| !s.is_empty()) {
            if !env_adapter_fp.eq_ignore_ascii_case(exp_adapter) {
                return Err(MindfallError::Validation(format!(
                    "compiled hybrid page adapter_fingerprint '{env_adapter_fp}' != expected '{exp_adapter}'"
                )));
            }
        } else if env.adapter_fingerprint != [0u8; 32] {
            return Err(MindfallError::Authorization(format!(
                "compiled hybrid page carries unexpected non-zero adapter_fingerprint '{env_adapter_fp}' when no adapter was expected"
            )));
        }

        let page_ref = page_ref.into();
        let raw_bytes = match (
            request.hybrid_packed_evidence.as_deref(),
            request.hybrid_separator.as_deref(),
            request.hybrid_question.as_deref(),
        ) {
            (Some(packed), Some(sep), Some(q)) => format!("{packed}{sep}{q}").into_bytes(),
            (Some(packed), _, _) => packed.as_bytes().to_vec(),
            _ => request.evidence_text.as_bytes().to_vec(),
        };
        let content_hash = sha256_bytes_hex(&raw_bytes);
        let checksum = compute_combined_checksum(&raw_bytes, Some(&hybrid_bytes));

        let ordered_revisions: Vec<OrderedRevision> = request
            .evidence_items
            .iter()
            .map(|item| OrderedRevision {
                memory_id: item.memory_id,
                revision_id: item.memory_id,
                lineage_id: if item.lineage_id > 0 {
                    item.lineage_id
                } else {
                    item.memory_id
                },
                content_hash: item.content_hash.clone(),
                valid_from_ts: item.revision_ts,
                valid_to_ts: item.valid_to_ts,
                repo_id: item.repo_id,
            })
            .collect();
        let first_rev = &ordered_revisions[0];
        let system_prompt_sha256 = request
            .hybrid_system_prompt_sha256
            .clone()
            .unwrap_or_else(|| sha256_bytes_hex(b""));
        let separator = request
            .hybrid_separator
            .clone()
            .unwrap_or_else(|| "\n\n".to_string());

        let mm_ext = decoded_qwen4.as_ref().and_then(|page| page.multimodal_ext);
        let mmproj_fingerprint = match request.hybrid_mmproj_fingerprint.as_deref() {
            Some(raw_fp) => {
                let fp = raw_fp.trim();
                let valid = fp.len() == 64
                    && fp.bytes().all(|b| b.is_ascii_hexdigit())
                    && !fp.bytes().all(|b| b == b'0');
                if !valid {
                    return Err(MindfallError::Validation(
                        "compiled hybrid page hybrid_mmproj_fingerprint must be a non-zero 64-character hex SHA-256"
                            .into(),
                    ));
                }
                if !mm_ext.is_some_and(|ext| ext.has_media()) {
                    return Err(MindfallError::Validation(
                        "compiled hybrid page carries hybrid_mmproj_fingerprint but payload is not an MHSP v3 HAS_MEDIA page"
                            .into(),
                    ));
                }
                Some(fp.to_ascii_lowercase())
            }
            None => None,
        };
        if let Some(ext) = mm_ext {
            if ext.has_media() && (ext.next_image_idx as usize) != ordered_revisions.len() {
                return Err(MindfallError::Validation(format!(
                    "compiled MHSP v3 page next_image_idx {} does not match ordered evidence item count {}",
                    ext.next_image_idx,
                    ordered_revisions.len()
                )));
            }
        }
        let (media_digest, mrope_delta, mrope_sec, next_image_idx) = match mm_ext {
            Some(ext) => (
                ext.has_media().then(|| ext.media_digest_hex()),
                ext.has_canvas_mrope().then_some(ext.mrope_delta),
                ext.has_canvas_mrope().then_some(ext.mrope_sec),
                ext.has_media().then_some(ext.next_image_idx),
            ),
            None => (None, None, None, None),
        };

        let mut manifest = MemoryPageManifest {
            memory_id: first_rev.memory_id,
            revision_id: first_rev.revision_id,
            parent_id: None,
            lineage_id: first_rev.lineage_id,
            principal_scope: (request.tenant_id, primary.repo_id),
            policy_generation: request.policy_generation.max(1),
            transaction_generation: request.scope_epoch.max(1),
            valid_from_ts: first_rev.valid_from_ts,
            valid_to_ts: first_rev.valid_to_ts,
            content_hash,
            source_byte_ranges: vec![(0, raw_bytes.len())],
            tokenizer_fingerprint: env_tok_fp,
            token_ids: Vec::new(),
            byte_token_map: Vec::new(),
            embedder_fingerprint: String::new(),
            representation_kind: family.representation_kind().to_string(),
            model_fingerprint: env_model_fp,
            adapter_fingerprint: Some(env_adapter_fp),
            layer_set: geometry.layer_set,
            shape: geometry.shape,
            dtype: geometry.dtype,
            quantization: geometry.quantization,
            position_contract: geometry.position_contract,
            payload_reference: page_ref.clone(),
            checksum,
            manifest_hmac_hex: None,
            manifest_schema: Some(COMPOSITE_MANIFEST_SCHEMA),
            ordered_revisions,
            prefix_token_sha256: Some(env_prefix_sha),
            n_pos: Some(env.n_pos),
            tmax: Some(env.tmax),
            enable_thinking: Some(false),
            separator: Some(separator),
            family: Some(family.as_str().to_string()),
            question_sha256: request.hybrid_question_sha256.clone(),
            system_prompt_sha256: Some(system_prompt_sha256),
            chunk_spans: Vec::new(),
            rank0_chunk_id: None,
            chunk_layout_unknown: false,
            constituent_memory_ids: Vec::new(),
            captured_token_origin: None,
            media_digest,
            mrope_delta,
            mrope_sec,
            next_image_idx,
            mmproj_fingerprint,
        };
        manifest.validate_composite_schema()?;
        if let Some(ref page) = decoded_qwen4 {
            crate::memory_page::verify_manifest_and_decoded_qwen4(&manifest, page)?;
        } else {
            verify_manifest_and_hybrid_blob(&manifest, &hybrid_bytes)?;
        }
        if let Some(key) = hmac_key {
            manifest.sign_hmac(key.as_bytes())?;
        }

        let blob_bytes = hybrid_bytes.len();
        let n_tokens = env.n_pos;
        let payload = PagePayload {
            raw_bytes,
            latent_blob: Some(hybrid_bytes),
        };
        Ok(Self {
            format: CompiledPageFormat::from_hybrid_family(family),
            page_ref,
            manifest,
            payload,
            prefix_key_input: None,
            n_tokens,
            blob_bytes,
            observation_class: PrefixObservationClass::PersistentWorkspace,
        })
    }

    /// Detect the compiled page wire format from its first 4 magic bytes (`MKKV`, `MHSP`, `CHSP`)
    /// and dispatch through the corresponding strict decoder, manifest builder, and validator.
    #[allow(clippy::too_many_arguments)]
    pub fn from_wire_bytes(
        request: &AsyncPageCompileRequest,
        page_ref: impl Into<String>,
        wire_bytes: Vec<u8>,
        mkkv_tokenizer_fp: impl Into<String>,
        mkkv_model_fp: impl Into<String>,
        expected_hybrid_tokenizer_fp: Option<&str>,
        expected_hybrid_model_fp: Option<&str>,
        adapter_fingerprint: Option<String>,
        position_contract: impl Into<String>,
        hmac_key: Option<&PageHmacKey>,
    ) -> Result<Self> {
        let Some(magic) = wire_bytes.get(0..4) else {
            return Err(MindfallError::Validation(
                "compiled page payload shorter than 4-byte wire magic".into(),
            ));
        };
        match magic {
            b"MKKV" => Self::from_mongrel_kv_v2(
                request,
                page_ref,
                wire_bytes,
                mkkv_tokenizer_fp,
                mkkv_model_fp,
                adapter_fingerprint,
                position_contract,
                hmac_key,
            ),
            b"MHSP" | b"CHSP" => Self::from_hybrid_state(
                request,
                page_ref,
                wire_bytes,
                expected_hybrid_tokenizer_fp,
                expected_hybrid_model_fp,
                adapter_fingerprint.as_deref(),
                hmac_key,
            ),
            other => Err(MindfallError::Validation(format!(
                "unsupported compiled page wire magic {:02x?} (expected MKKV, MHSP, or CHSP)",
                other
            ))),
        }
    }
}

/// Pluggable backend compiler trait supporting `llama.cpp`, `vllm`, `sglang`, `strata`,
/// `tqllm`, `tintero`, `mlx-lm`, `tripi-server`, and deterministic unit test mocks.
pub trait PageCompiler: Send + Sync {
    fn compile_page(&self, request: &AsyncPageCompileRequest) -> Result<CompiledPageArtifact>;
}

/// Pure-`std` HTTP/1.1 page compiler targeting a backend's `/v1/mongrelkv/compile` endpoint.
#[derive(Debug, Clone)]
pub struct HttpPageCompiler {
    host: String,
    port: u16,
    path: String,
    timeout: Duration,
    default_tokenizer_fp: String,
    default_model_fp: String,
    default_adapter_fp: Option<String>,
    hmac_key: Option<PageHmacKey>,
}

impl HttpPageCompiler {
    /// Parse an HTTP URL like `http://127.0.0.1:8000/v1/mongrelkv/compile`.
    pub fn from_url(
        url: &str,
        timeout: Duration,
        default_tokenizer_fp: impl Into<String>,
        default_model_fp: impl Into<String>,
        default_adapter_fp: Option<String>,
        hmac_key: Option<PageHmacKey>,
    ) -> Result<Self> {
        let stripped = url.trim().strip_prefix("http://").ok_or_else(|| {
            MindfallError::Validation(format!(
                "async compile endpoint '{url}' must start with http://"
            ))
        })?;
        let (host_port, path) = match stripped.find('/') {
            Some(idx) => (&stripped[..idx], &stripped[idx..]),
            None => (stripped, "/v1/mongrelkv/compile"),
        };
        if host_port.is_empty() || path.contains('\r') || path.contains('\n') {
            return Err(MindfallError::Validation(format!(
                "invalid async compile endpoint URL '{url}'"
            )));
        }
        let (host, port) = if let Some(rest) = host_port.strip_prefix('[') {
            let (h, tail) = rest.split_once(']').ok_or_else(|| {
                MindfallError::Validation(format!("invalid IPv6 host in '{url}'"))
            })?;
            let port = if let Some(p) = tail.strip_prefix(':') {
                p.parse::<u16>().map_err(|_| {
                    MindfallError::Validation(format!("invalid port '{p}' in '{url}'"))
                })?
            } else if tail.is_empty() {
                80
            } else {
                return Err(MindfallError::Validation(format!(
                    "invalid host:port '{host_port}' in '{url}'"
                )));
            };
            (h.to_string(), port)
        } else if let Some((h, p)) = host_port.rsplit_once(':') {
            let port = p
                .parse::<u16>()
                .map_err(|_| MindfallError::Validation(format!("invalid port '{p}' in '{url}'")))?;
            (h.to_string(), port)
        } else {
            (host_port.to_string(), 80)
        };
        if host.is_empty() || host.contains('\r') || host.contains('\n') {
            return Err(MindfallError::Validation(format!(
                "empty or malformed host in async compile endpoint '{url}'"
            )));
        }
        Ok(Self {
            host,
            port,
            path: path.to_string(),
            timeout,
            default_tokenizer_fp: default_tokenizer_fp.into(),
            default_model_fp: default_model_fp.into(),
            default_adapter_fp,
            hmac_key,
        })
    }

    pub fn host(&self) -> &str {
        &self.host
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn path(&self) -> &str {
        &self.path
    }
}

impl PageCompiler for HttpPageCompiler {
    fn compile_page(&self, request: &AsyncPageCompileRequest) -> Result<CompiledPageArtifact> {
        let reusable_prefix_sha256 = request.reusable_hybrid_prefix_sha256();
        let mut body_val = serde_json::json!({
            "tenant_id": request.tenant_id,
            "repo_id": request.repo_id,
            "scope_epoch": request.scope_epoch,
            "policy_generation": request.policy_generation,
            "prefix_key": request.prefix_key,
            "evidence_sha256": request.evidence_sha256,
            "reusable_prefix_sha256": reusable_prefix_sha256,
            "evidence_text": request.evidence_text,
            "memory_ids": request.evidence_items.iter().map(|i| i.memory_id).collect::<Vec<_>>(),
            "model_fingerprint": request.model_fingerprint,
            "tokenizer_fingerprint": request.tokenizer_fingerprint,
            "adapter_fingerprint": request.adapter_fingerprint,
        });
        if let Some(ref fam) = request.hybrid_family {
            body_val["hybrid_family"] = serde_json::Value::String(fam.clone());
        }
        if let Some(ref sys) = request.hybrid_system_prompt {
            body_val["system_prompt"] = serde_json::Value::String(sys.clone());
        }
        if let Some(ref sep) = request.hybrid_separator {
            body_val["separator"] = serde_json::Value::String(sep.clone());
        }
        if let Some(ref packed) = request.hybrid_packed_evidence {
            body_val["packed_evidence"] = serde_json::Value::String(packed.clone());
        }
        if let Some(ref q) = request.hybrid_question {
            body_val["question"] = serde_json::Value::String(q.clone());
        }
        if let Some(tmax) = request.hybrid_tmax {
            body_val["tmax"] = serde_json::json!(tmax);
        }
        if let Some(ref exp_pfx) = request.hybrid_expected_prefix_sha256 {
            body_val["expected_prefix_sha256"] = serde_json::Value::String(exp_pfx.clone());
        }
        if let Some(ref mmproj_fp) = request.hybrid_mmproj_fingerprint {
            body_val["mmproj_fingerprint"] = serde_json::Value::String(mmproj_fp.clone());
        }
        let body = body_val.to_string();

        let addrs: Vec<SocketAddr> = (self.host.as_str(), self.port)
            .to_socket_addrs()
            .map_err(|e| {
                MindfallError::Runtime(format!(
                    "resolve async compile host {}:{}: {e}",
                    self.host, self.port
                ))
            })?
            .collect();
        let addr = *addrs.first().ok_or_else(|| {
            MindfallError::Runtime(format!(
                "no socket address resolved for {}:{}",
                self.host, self.port
            ))
        })?;
        let mut stream = TcpStream::connect_timeout(&addr, self.timeout).map_err(|e| {
            MindfallError::Runtime(format!(
                "connect async compile endpoint {}:{}: {e}",
                self.host, self.port
            ))
        })?;
        let _ = stream.set_read_timeout(Some(self.timeout));
        let _ = stream.set_write_timeout(Some(self.timeout));

        let host_hdr = if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        };
        let req_raw = format!(
            "POST {} HTTP/1.1\r\nHost: {host_hdr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.path,
            body.len(),
            body
        );
        stream
            .write_all(req_raw.as_bytes())
            .map_err(|e| MindfallError::Runtime(format!("async compile HTTP write failed: {e}")))?;
        stream
            .flush()
            .map_err(|e| MindfallError::Runtime(format!("async compile HTTP flush failed: {e}")))?;

        // Apply format-specific response bounds upfront and read HTTP headers BEFORE buffering
        // the response body so binary responses stay within `max_blob` (never 1.33 GiB base64
        // ceiling) and hybrid requests never allocate beyond `MAX_HYBRID_PAGE_BYTES`.
        const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
        let max_blob = if request.hybrid_family.is_some() {
            MAX_HYBRID_PAGE_BYTES
        } else {
            resolve_max_mongrel_kv_blob_bytes()?
        };
        let max_json_body = (max_blob / 3).saturating_mul(4).saturating_add(1024 * 1024);

        let mut head_buf = Vec::with_capacity(1024);
        let mut chunk = [0u8; 4096];
        let sep = loop {
            if let Some(pos) = head_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos;
            }
            if head_buf.len() >= MAX_HTTP_HEADER_BYTES {
                return Err(MindfallError::Validation(
                    "async compile HTTP response headers exceeded 64 KiB limit".into(),
                ));
            }
            let n = stream.read(&mut chunk).map_err(|e| {
                MindfallError::Runtime(format!("async compile HTTP header read failed: {e}"))
            })?;
            if n == 0 {
                return Err(MindfallError::Runtime(
                    "malformed HTTP response from async compile endpoint (truncated headers)"
                        .into(),
                ));
            }
            head_buf.extend_from_slice(&chunk[..n]);
        };

        let head = std::str::from_utf8(&head_buf[..sep])
            .map_err(|_| {
                MindfallError::Runtime("non-UTF8 HTTP header from async compile endpoint".into())
            })?
            .to_string();
        let status_line = head.lines().next().unwrap_or_default();
        let status_code: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);

        let mut is_binary = false;
        let mut saw_content_type_binary: Option<bool> = None;
        let mut hdr_content_length: Option<usize> = None;
        let mut hdr_page_ref: Option<String> = None;
        let mut hdr_hybrid_family: Option<String> = None;
        let mut hdr_hybrid_sha256: Option<String> = None;
        let mut hdr_hybrid_n_pos: Option<u32> = None;
        let mut hdr_hybrid_prefix_sha: Option<String> = None;
        let mut hdr_prefix_key: Option<String> = None;
        let mut hdr_reusable_prefix_sha: Option<String> = None;
        let mut hdr_evidence_sha: Option<String> = None;
        let mut hdr_mmproj_fp: Option<String> = None;
        let set_unique_str_hdr = |slot: &mut Option<String>, name: &str, val: &str| -> Result<()> {
            if val.is_empty() {
                return Err(MindfallError::Validation(format!(
                    "async compile HTTP header '{name}' must not be empty"
                )));
            }
            if let Some(prev) = slot.as_deref() {
                if prev != val {
                    return Err(MindfallError::Validation(format!(
                        "conflicting duplicate HTTP header '{name}': '{prev}' vs '{val}'"
                    )));
                }
                return Ok(());
            }
            *slot = Some(val.to_string());
            Ok(())
        };
        for line in head.lines().skip(1) {
            if let Some((k, v)) = line.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                let vt = v.trim();
                match kl.as_str() {
                    "content-type" => {
                        if vt.is_empty() {
                            return Err(MindfallError::Validation(
                                "async compile HTTP header 'Content-Type' must not be empty".into(),
                            ));
                        }
                        let ct_bin = vt
                            .to_ascii_lowercase()
                            .starts_with("application/octet-stream");
                        if let Some(prev_bin) = saw_content_type_binary {
                            if prev_bin != ct_bin {
                                return Err(MindfallError::Validation(
                                    "conflicting duplicate HTTP header 'Content-Type'".into(),
                                ));
                            }
                        } else {
                            saw_content_type_binary = Some(ct_bin);
                        }
                        is_binary = ct_bin;
                    }
                    "content-length" => {
                        if vt.is_empty() {
                            return Err(MindfallError::Validation(
                                "async compile HTTP header 'Content-Length' must not be empty"
                                    .into(),
                            ));
                        }
                        let parsed_len = vt.parse::<usize>().map_err(|_| {
                            MindfallError::Validation(format!(
                                "invalid Content-Length header '{vt}' from async compile endpoint"
                            ))
                        })?;
                        if let Some(prev_len) = hdr_content_length {
                            if prev_len != parsed_len {
                                return Err(MindfallError::Validation(format!(
                                    "conflicting duplicate HTTP header 'Content-Length': {prev_len} vs {parsed_len}"
                                )));
                            }
                        } else {
                            hdr_content_length = Some(parsed_len);
                        }
                    }
                    "x-mindfall-page-ref" => {
                        set_unique_str_hdr(&mut hdr_page_ref, "X-Mindfall-Page-Ref", vt)?;
                    }
                    "x-tripi-hybrid-family" => {
                        set_unique_str_hdr(&mut hdr_hybrid_family, "X-TriPi-Hybrid-Family", vt)?;
                    }
                    "x-tripi-hybrid-sha256" => {
                        set_unique_str_hdr(&mut hdr_hybrid_sha256, "X-TriPi-Hybrid-Sha256", vt)?;
                    }
                    "x-tripi-hybrid-n-pos" => {
                        if vt.is_empty() {
                            return Err(MindfallError::Validation(
                                "async compile HTTP header 'X-TriPi-Hybrid-N-Pos' must not be empty"
                                    .into(),
                            ));
                        }
                        let parsed_n = vt.parse::<u32>().map_err(|_| {
                            MindfallError::Validation(format!(
                                "invalid X-TriPi-Hybrid-N-Pos header '{vt}'"
                            ))
                        })?;
                        if let Some(prev_n) = hdr_hybrid_n_pos {
                            if prev_n != parsed_n {
                                return Err(MindfallError::Validation(format!(
                                    "conflicting duplicate HTTP header 'X-TriPi-Hybrid-N-Pos': {prev_n} vs {parsed_n}"
                                )));
                            }
                        } else {
                            hdr_hybrid_n_pos = Some(parsed_n);
                        }
                    }
                    "x-tripi-hybrid-prefix-sha256" => {
                        set_unique_str_hdr(
                            &mut hdr_hybrid_prefix_sha,
                            "X-TriPi-Hybrid-Prefix-Sha256",
                            vt,
                        )?;
                    }
                    "x-mindfall-prefix-key" => {
                        set_unique_str_hdr(&mut hdr_prefix_key, "X-Mindfall-Prefix-Key", vt)?;
                    }
                    "x-mindfall-reusable-prefix-sha256" => {
                        set_unique_str_hdr(
                            &mut hdr_reusable_prefix_sha,
                            "X-Mindfall-Reusable-Prefix-Sha256",
                            vt,
                        )?;
                    }
                    "x-mindfall-evidence-sha256" => {
                        set_unique_str_hdr(
                            &mut hdr_evidence_sha,
                            "X-Mindfall-Evidence-Sha256",
                            vt,
                        )?;
                    }
                    "x-tripi-hybrid-mmproj-fingerprint" | "x-mindfall-mmproj-fingerprint" => {
                        set_unique_str_hdr(&mut hdr_mmproj_fp, "mmproj_fingerprint header", vt)?;
                    }
                    _ => {}
                }
            }
        }

        let max_body_bytes = if is_binary { max_blob } else { max_json_body };
        if let Some(decl_len) = hdr_content_length {
            if decl_len > max_body_bytes {
                return Err(MindfallError::Validation(format!(
                    "async compile HTTP Content-Length ({decl_len} B) exceeds allowed limit ({max_body_bytes} B)"
                )));
            }
        }

        let mut resp_body = head_buf.split_off(sep + 4);
        if resp_body.len() > max_body_bytes {
            return Err(MindfallError::Validation(
                "async compile HTTP response exceeded maximum allowed size".into(),
            ));
        }
        let remaining_cap = max_body_bytes.saturating_sub(resp_body.len());
        let mut limited = stream.take((remaining_cap as u64).saturating_add(1));
        limited
            .read_to_end(&mut resp_body)
            .map_err(|e| MindfallError::Runtime(format!("async compile HTTP read failed: {e}")))?;
        if resp_body.len() > max_body_bytes {
            return Err(MindfallError::Validation(
                "async compile HTTP response exceeded maximum allowed size".into(),
            ));
        }
        if !(200..300).contains(&status_code) {
            let preview = String::from_utf8_lossy(&resp_body[..resp_body.len().min(256)]);
            return Err(MindfallError::Runtime(format!(
                "async compile HTTP error {status_code}: {preview}"
            )));
        }
        if let Some(decl_len) = hdr_content_length {
            if decl_len != resp_body.len() {
                return Err(MindfallError::Validation(format!(
                    "async compile HTTP Content-Length {decl_len} disagrees with actual {} byte body",
                    resp_body.len()
                )));
            }
        }

        let is_hex_sha256 = |s: &str| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit());
        let caller_mkkv_tok = request
            .tokenizer_fingerprint
            .as_deref()
            .unwrap_or(self.default_tokenizer_fp.as_str());
        let caller_mkkv_model = request
            .model_fingerprint
            .as_deref()
            .unwrap_or(self.default_model_fp.as_str());
        let caller_adapter = request
            .adapter_fingerprint
            .as_deref()
            .or(self.default_adapter_fp.as_deref());
        let expected_hybrid_tok = request.tokenizer_fingerprint.as_deref().or_else(|| {
            is_hex_sha256(&self.default_tokenizer_fp).then_some(self.default_tokenizer_fp.as_str())
        });
        let expected_hybrid_model = request.model_fingerprint.as_deref().or_else(|| {
            is_hex_sha256(&self.default_model_fp).then_some(self.default_model_fp.as_str())
        });

        // Scope default hybrid page_refs by principal + policy + prefix_key + blob digest so
        // identical payload bytes from different authorization/revision contexts never collide.
        let default_ref_for = |raw_blob: &[u8]| -> String {
            match raw_blob.get(0..4) {
                Some(b"MHSP") | Some(b"CHSP") => {
                    let fam_tag = if raw_blob.starts_with(b"MHSP") {
                        "qwen4"
                    } else {
                        "cascade"
                    };
                    let blob_sha = sha256_bytes_hex(raw_blob);
                    let scoped = format!(
                        "hs:{fam_tag}:{}:{}:{}:{}:{blob_sha}",
                        request.tenant_id,
                        request.repo_id,
                        request.policy_generation,
                        request.prefix_key
                    );
                    let scoped_sha = sha256_bytes_hex(scoped.as_bytes());
                    format!("hs_{fam_tag}_{}", &scoped_sha[..32])
                }
                _ => format!(
                    "async_t{}_r{}_{}",
                    request.tenant_id,
                    request.repo_id,
                    &request.prefix_key[..request.prefix_key.len().min(16)]
                ),
            }
        };

        let verify_hybrid_prefix_binding = |env_prefix_sha: &str,
                                            json_prefix_key: Option<&str>,
                                            hdr_prefix_key: Option<&str>,
                                            json_reusable_sha: Option<&str>,
                                            hdr_reusable_sha: Option<&str>,
                                            json_evidence_sha: Option<&str>,
                                            hdr_evidence_sha: Option<&str>,
                                            json_mmproj_fp: Option<&str>,
                                            hdr_mmproj_fp: Option<&str>|
         -> Result<()> {
            let mut bound = false;
            let mut mmproj_bound = false;
            for (src, val) in [
                ("JSON prefix_key", json_prefix_key),
                ("X-Mindfall-Prefix-Key", hdr_prefix_key),
            ] {
                if let Some(pk) = val {
                    if !pk.eq_ignore_ascii_case(&request.prefix_key) {
                        return Err(MindfallError::Validation(format!(
                            "compiled hybrid response {src} '{pk}' != requested '{}'",
                            request.prefix_key
                        )));
                    }
                    bound = true;
                    mmproj_bound = true;
                }
            }
            for (src, val) in [
                ("JSON reusable_prefix_sha256", json_reusable_sha),
                ("X-Mindfall-Reusable-Prefix-Sha256", hdr_reusable_sha),
            ] {
                if let Some(rsha) = val {
                    if !rsha.eq_ignore_ascii_case(&reusable_prefix_sha256) {
                        return Err(MindfallError::Validation(format!(
                            "compiled hybrid response {src} '{rsha}' != requested '{reusable_prefix_sha256}'"
                        )));
                    }
                    bound = true;
                    mmproj_bound = true;
                }
            }
            // Validate evidence_sha256 whenever supplied, but NEVER treat evidence_sha256 alone
            // as sufficient reusable-prefix binding (it omits system_prompt, separator, and
            // packed_evidence framing).
            for (src, val) in [
                ("JSON evidence_sha256", json_evidence_sha),
                ("X-Mindfall-Evidence-Sha256", hdr_evidence_sha),
            ] {
                if let Some(esha) = val {
                    if !esha.eq_ignore_ascii_case(&request.evidence_sha256) {
                        return Err(MindfallError::Validation(format!(
                            "compiled hybrid response {src} '{esha}' != requested '{}'",
                            request.evidence_sha256
                        )));
                    }
                }
            }
            for (src, val) in [
                ("JSON mmproj_fingerprint", json_mmproj_fp),
                ("mmproj_fingerprint header", hdr_mmproj_fp),
            ] {
                if let Some(got_fp) = val {
                    let trimmed = got_fp.trim();
                    let valid = trimmed.len() == 64
                        && trimmed.bytes().all(|b| b.is_ascii_hexdigit())
                        && !trimmed.bytes().all(|b| b == b'0');
                    if !valid {
                        return Err(MindfallError::Validation(format!(
                            "compiled hybrid response {src} '{got_fp}' is not a valid non-zero 64-character hex SHA-256"
                        )));
                    }
                    let Some(ref exp_fp) = request.hybrid_mmproj_fingerprint else {
                        return Err(MindfallError::Validation(format!(
                            "compiled hybrid response carries unexpected {src} '{got_fp}' when request had no hybrid_mmproj_fingerprint"
                        )));
                    };
                    if !crate::ledger::constant_time_eq(
                        trimmed.to_ascii_lowercase().as_bytes(),
                        exp_fp.to_ascii_lowercase().as_bytes(),
                    ) {
                        return Err(MindfallError::Validation(format!(
                            "compiled hybrid response {src} '{got_fp}' != requested '{exp_fp}'"
                        )));
                    }
                    mmproj_bound = true;
                }
            }
            if let Some(ref exp_pfx) = request.hybrid_expected_prefix_sha256 {
                if !env_prefix_sha.eq_ignore_ascii_case(exp_pfx) {
                    return Err(MindfallError::Validation(format!(
                        "compiled hybrid envelope prefix_token_sha256 '{env_prefix_sha}' != expected '{exp_pfx}'"
                    )));
                }
                bound = true;
            }
            if env_prefix_sha.eq_ignore_ascii_case(&reusable_prefix_sha256) {
                bound = true;
                mmproj_bound = true;
            }
            if !bound {
                return Err(MindfallError::Validation(
                    "compiled hybrid HTTP response is not cryptographically bound to the requested reusable prefix (missing matching prefix_key, reusable_prefix_sha256, or expected prefix_token_sha256)".into(),
                ));
            }
            if request.hybrid_mmproj_fingerprint.is_some() && !mmproj_bound {
                return Err(MindfallError::Validation(
                    "compiled hybrid HTTP response is not bound to the requested hybrid_mmproj_fingerprint (missing matching mmproj_fingerprint, prefix_key, or reusable_prefix_sha256)".into(),
                ));
            }
            Ok(())
        };

        if is_binary {
            let is_hybrid_magic = resp_body.starts_with(b"MHSP") || resp_body.starts_with(b"CHSP");
            if is_hybrid_magic && resp_body.len() > MAX_HYBRID_PAGE_BYTES {
                return Err(MindfallError::Validation(format!(
                    "compiled hybrid binary response ({} B) exceeds MAX_HYBRID_PAGE_BYTES ({MAX_HYBRID_PAGE_BYTES} B)",
                    resp_body.len()
                )));
            }
            let body_sha = is_hybrid_magic.then(|| sha256_bytes_hex(&resp_body));
            let page_ref = hdr_page_ref.unwrap_or_else(|| default_ref_for(&resp_body));
            let artifact = CompiledPageArtifact::from_wire_bytes(
                request,
                page_ref,
                resp_body,
                caller_mkkv_tok.to_string(),
                caller_mkkv_model.to_string(),
                expected_hybrid_tok,
                expected_hybrid_model,
                caller_adapter.map(ToString::to_string),
                "zero_based_v1",
                self.hmac_key.as_ref(),
            )?;
            if let Some(family) = artifact.format.hybrid_family() {
                if hdr_content_length.is_none() {
                    return Err(MindfallError::Validation(
                        "binary hybrid compile response missing required Content-Length header"
                            .into(),
                    ));
                }
                let fam_hdr = hdr_hybrid_family.as_deref().ok_or_else(|| {
                    MindfallError::Validation(
                        "binary hybrid compile response missing required X-TriPi-Hybrid-Family header"
                            .into(),
                    )
                })?;
                if !fam_hdr.eq_ignore_ascii_case(family.route_segment())
                    && !fam_hdr.eq_ignore_ascii_case(family.as_str())
                {
                    return Err(MindfallError::Validation(format!(
                        "X-TriPi-Hybrid-Family '{fam_hdr}' does not match compiled family '{}'",
                        family.as_str()
                    )));
                }
                let sha_hdr = hdr_hybrid_sha256.as_deref().ok_or_else(|| {
                    MindfallError::Validation(
                        "binary hybrid compile response missing required X-TriPi-Hybrid-Sha256 header"
                            .into(),
                    )
                })?;
                let computed_body_sha = body_sha.as_deref().unwrap_or("");
                if !sha_hdr.eq_ignore_ascii_case(computed_body_sha) {
                    return Err(MindfallError::Validation(format!(
                        "X-TriPi-Hybrid-Sha256 '{sha_hdr}' disagrees with body digest '{computed_body_sha}'"
                    )));
                }
                let n_pos = hdr_hybrid_n_pos.ok_or_else(|| {
                    MindfallError::Validation(
                        "binary hybrid compile response missing required X-TriPi-Hybrid-N-Pos header"
                            .into(),
                    )
                })?;
                if artifact.manifest.n_pos != Some(n_pos) {
                    return Err(MindfallError::Validation(format!(
                        "X-TriPi-Hybrid-N-Pos {n_pos} != compiled hybrid envelope n_pos {:?}",
                        artifact.manifest.n_pos
                    )));
                }
                let psha = hdr_hybrid_prefix_sha.as_deref().ok_or_else(|| {
                    MindfallError::Validation(
                        "binary hybrid compile response missing required X-TriPi-Hybrid-Prefix-Sha256 header"
                            .into(),
                    )
                })?;
                if !is_hex_sha256(psha) {
                    return Err(MindfallError::Validation(format!(
                        "X-TriPi-Hybrid-Prefix-Sha256 '{psha}' is not a 64-character hex digest"
                    )));
                }
                let env_psha = artifact
                    .manifest
                    .prefix_token_sha256
                    .as_deref()
                    .unwrap_or("");
                if !env_psha.eq_ignore_ascii_case(psha) {
                    return Err(MindfallError::Validation(
                        "X-TriPi-Hybrid-Prefix-Sha256 does not match compiled hybrid envelope"
                            .into(),
                    ));
                }
                verify_hybrid_prefix_binding(
                    env_psha,
                    None,
                    hdr_prefix_key.as_deref(),
                    None,
                    hdr_reusable_prefix_sha.as_deref(),
                    None,
                    hdr_evidence_sha.as_deref(),
                    None,
                    hdr_mmproj_fp.as_deref(),
                )?;
            }
            return Ok(artifact);
        }

        let parsed: serde_json::Value = serde_json::from_slice(&resp_body)?;
        let obj = parsed.as_object().ok_or_else(|| {
            MindfallError::Validation("async compile JSON response must be a JSON object".into())
        })?;
        // Require EXACTLY ONE recognized payload field (reject contradictory multiple fields
        // or non-string / empty values fail-closed).
        const PAYLOAD_KEYS: [&str; 5] = [
            "mongrel_kv_v2_b64",
            "hybrid_state_b64",
            "mhsp_b64",
            "chsp_b64",
            "page_b64",
        ];
        let mut present_payloads: Vec<(&str, &serde_json::Value)> = Vec::new();
        for key in PAYLOAD_KEYS {
            if let Some(val) = obj.get(key) {
                present_payloads.push((key, val));
            }
        }
        if present_payloads.is_empty() {
            return Err(MindfallError::Validation(
                "async compile JSON response missing payload field ('mongrel_kv_v2_b64', 'hybrid_state_b64', 'mhsp_b64', 'chsp_b64', or 'page_b64')".into(),
            ));
        }
        if present_payloads.len() > 1 {
            let names: Vec<&str> = present_payloads.iter().map(|(k, _)| *k).collect();
            return Err(MindfallError::Validation(format!(
                "async compile JSON response contains contradictory payload fields: {names:?}"
            )));
        }
        let (field_name, payload_val) = present_payloads[0];
        let b64 = payload_val
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                MindfallError::Validation(format!(
                    "async compile JSON payload field '{field_name}' must be a non-empty string"
                ))
            })?;
        let field_max_blob = match field_name {
            "hybrid_state_b64" | "mhsp_b64" | "chsp_b64" => MAX_HYBRID_PAGE_BYTES.min(max_blob),
            _ => max_blob,
        };
        let raw_blob = decode_base64_rfc4648_bounded(b64, field_max_blob)?;
        let magic = raw_blob.get(0..4).ok_or_else(|| {
            MindfallError::Validation("decoded async compile payload shorter than 4 bytes".into())
        })?;
        let field_magic_ok = match field_name {
            "mongrel_kv_v2_b64" => magic == b"MKKV",
            "hybrid_state_b64" => magic == b"MHSP" || magic == b"CHSP",
            "mhsp_b64" => magic == b"MHSP",
            "chsp_b64" => magic == b"CHSP",
            "page_b64" => magic == b"MKKV" || magic == b"MHSP" || magic == b"CHSP",
            _ => false,
        };
        if !field_magic_ok {
            return Err(MindfallError::Validation(format!(
                "async compile JSON field '{field_name}' decoded to incompatible wire magic {:02x?}",
                magic
            )));
        }
        if (magic == b"MHSP" || magic == b"CHSP") && raw_blob.len() > MAX_HYBRID_PAGE_BYTES {
            return Err(MindfallError::Validation(format!(
                "decoded hybrid payload ({} B) exceeds MAX_HYBRID_PAGE_BYTES ({MAX_HYBRID_PAGE_BYTES} B)",
                raw_blob.len()
            )));
        }
        if let Some(fmt_val) = obj.get("format") {
            let fmt = fmt_val.as_str().ok_or_else(|| {
                MindfallError::Validation(
                    "async compile JSON 'format' field must be a string".into(),
                )
            })?;
            let fmt_ok = match fmt.trim().to_ascii_lowercase().as_str() {
                "mkkv" | "mkkv_v2" | "mongrel_kv" | "mongrel_kv_v2" => magic == b"MKKV",
                "mhsp" | "qwen4_hybrid_state" => magic == b"MHSP",
                "chsp" | "cascade_hybrid_state" => magic == b"CHSP",
                other => {
                    return Err(MindfallError::Validation(format!(
                        "unsupported async compile JSON format '{other}'"
                    )));
                }
            };
            if !fmt_ok {
                return Err(MindfallError::Validation(format!(
                    "async compile JSON format '{fmt}' disagrees with decoded wire magic {:02x?}",
                    magic
                )));
            }
        }

        let is_hybrid_blob = magic == b"MHSP" || magic == b"CHSP";

        // Distinguish absent JSON fields from explicit `null`, empty/whitespace strings, or
        // non-string values. Hybrid metadata and prefix-binding fields ALWAYS reject explicit
        // `null`; optional MKKV-only response fields tolerate explicit `null` as absent while
        // still rejecting empty/whitespace strings and non-string types.
        let opt_strict_json_str = |key: &str| -> Result<Option<&str>> {
            match obj.get(key) {
                None => Ok(None),
                Some(serde_json::Value::String(s)) if !s.trim().is_empty() => Ok(Some(s.as_str())),
                Some(_) => Err(MindfallError::Validation(format!(
                    "async compile JSON field '{key}' must be a non-empty string"
                ))),
            }
        };
        let opt_optional_mkkv_json_str = |key: &str| -> Result<Option<&str>> {
            if is_hybrid_blob {
                return opt_strict_json_str(key);
            }
            match obj.get(key) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(serde_json::Value::String(s)) if !s.trim().is_empty() => Ok(Some(s.as_str())),
                Some(_) => Err(MindfallError::Validation(format!(
                    "async compile JSON field '{key}' must be a non-empty string"
                ))),
            }
        };

        let json_page_ref = opt_optional_mkkv_json_str("page_ref")?;
        let json_tok_fp = opt_optional_mkkv_json_str("tokenizer_fingerprint")?;
        let json_model_fp = opt_optional_mkkv_json_str("model_fingerprint")?;
        let json_adapter_fp = match obj.get("adapter_fingerprint") {
            None => None,
            Some(serde_json::Value::Null) => {
                if caller_adapter.is_some() {
                    return Err(MindfallError::Validation(
                        "async compile JSON adapter_fingerprint is null but caller expected an adapter"
                            .into(),
                    ));
                }
                None
            }
            Some(serde_json::Value::String(s)) if !s.trim().is_empty() => Some(s.as_str()),
            Some(_) => {
                return Err(MindfallError::Validation(
                    "async compile JSON field 'adapter_fingerprint' must be a non-empty string"
                        .into(),
                ));
            }
        };
        let json_pos_contract = opt_optional_mkkv_json_str("position_contract")?;
        let json_prefix_key = opt_strict_json_str("prefix_key")?;
        let json_reusable_sha = opt_strict_json_str("reusable_prefix_sha256")?;
        let json_evidence_sha = opt_strict_json_str("evidence_sha256")?;
        let json_blob_sha = opt_strict_json_str("sha256")?;
        let json_prefix_token_sha = opt_strict_json_str("prefix_token_sha256")?;
        let json_family = opt_strict_json_str("family")?;
        let json_mmproj_fp = opt_strict_json_str("mmproj_fingerprint")?;

        // NEVER allow response JSON metadata to override caller-expected fingerprints.
        if is_hybrid_blob {
            let exp_tok = expected_hybrid_tok.ok_or_else(|| {
                MindfallError::Validation(
                    "hybrid compile requires caller-expected tokenizer_fingerprint".into(),
                )
            })?;
            let exp_model = expected_hybrid_model.ok_or_else(|| {
                MindfallError::Validation(
                    "hybrid compile requires caller-expected model_fingerprint".into(),
                )
            })?;
            if let Some(gt) = json_tok_fp {
                if !gt.eq_ignore_ascii_case(exp_tok) {
                    return Err(MindfallError::Validation(format!(
                        "async compile JSON tokenizer_fingerprint '{gt}' != caller expected '{exp_tok}'"
                    )));
                }
            }
            if let Some(gm) = json_model_fp {
                if !gm.eq_ignore_ascii_case(exp_model) {
                    return Err(MindfallError::Validation(format!(
                        "async compile JSON model_fingerprint '{gm}' != caller expected '{exp_model}'"
                    )));
                }
            }
            if let Some(ga) = json_adapter_fp {
                match caller_adapter {
                    Some(exp_a) => {
                        if !ga.eq_ignore_ascii_case(exp_a) {
                            return Err(MindfallError::Validation(format!(
                                "async compile JSON adapter_fingerprint '{ga}' != caller expected '{exp_a}'"
                            )));
                        }
                    }
                    None => {
                        let is_all_zero = ga.len() == 64 && ga.bytes().all(|b| b == b'0');
                        if !is_all_zero {
                            return Err(MindfallError::Validation(format!(
                                "async compile JSON adapter_fingerprint '{ga}' conflicts with caller expectation (no adapter)"
                            )));
                        }
                    }
                }
            }
        } else {
            if let Some(gt) = json_tok_fp {
                if gt != caller_mkkv_tok {
                    return Err(MindfallError::Validation(format!(
                        "async compile JSON tokenizer_fingerprint '{gt}' != caller expected '{caller_mkkv_tok}'"
                    )));
                }
            }
            if let Some(gm) = json_model_fp {
                if gm != caller_mkkv_model {
                    return Err(MindfallError::Validation(format!(
                        "async compile JSON model_fingerprint '{gm}' != caller expected '{caller_mkkv_model}'"
                    )));
                }
            }
            if let Some(ga) = json_adapter_fp {
                match caller_adapter {
                    Some(exp_a) if ga == exp_a => {}
                    Some(exp_a) => {
                        return Err(MindfallError::Validation(format!(
                            "async compile JSON adapter_fingerprint '{ga}' != caller expected '{exp_a}'"
                        )));
                    }
                    None => {
                        return Err(MindfallError::Validation(format!(
                            "async compile JSON adapter_fingerprint '{ga}' conflicts with caller expectation (none)"
                        )));
                    }
                }
            }
        }

        let computed_blob_sha =
            (is_hybrid_blob || json_blob_sha.is_some() || hdr_hybrid_sha256.is_some())
                .then(|| sha256_bytes_hex(&raw_blob));
        if let (Some(decl_sha), Some(actual_sha)) = (json_blob_sha, computed_blob_sha.as_deref()) {
            if !is_hex_sha256(decl_sha) || !decl_sha.eq_ignore_ascii_case(actual_sha) {
                return Err(MindfallError::Validation(format!(
                    "async compile JSON sha256 '{decl_sha}' disagrees with decoded payload digest '{actual_sha}'"
                )));
            }
        }
        if let (Some(hdr_sha), Some(actual_sha)) =
            (hdr_hybrid_sha256.as_deref(), computed_blob_sha.as_deref())
        {
            if !is_hex_sha256(hdr_sha) || !hdr_sha.eq_ignore_ascii_case(actual_sha) {
                return Err(MindfallError::Validation(format!(
                    "X-TriPi-Hybrid-Sha256 '{hdr_sha}' disagrees with decoded payload digest '{actual_sha}'"
                )));
            }
        }

        if let (Some(jp), Some(hp)) = (json_page_ref, hdr_page_ref.as_deref()) {
            if jp != hp {
                return Err(MindfallError::Validation(format!(
                    "async compile JSON page_ref '{jp}' disagrees with X-Mindfall-Page-Ref '{hp}'"
                )));
            }
        }
        let page_ref = json_page_ref
            .map(ToString::to_string)
            .or(hdr_page_ref)
            .unwrap_or_else(|| default_ref_for(&raw_blob));
        let pos_contract = json_pos_contract.unwrap_or("zero_based_v1");

        let artifact = CompiledPageArtifact::from_wire_bytes(
            request,
            page_ref,
            raw_blob,
            caller_mkkv_tok.to_string(),
            caller_mkkv_model.to_string(),
            expected_hybrid_tok,
            expected_hybrid_model,
            caller_adapter.map(ToString::to_string),
            pos_contract,
            self.hmac_key.as_ref(),
        )?;

        if let Some(family) = artifact.format.hybrid_family() {
            // Enforce the exact same required hybrid metadata contract on JSON responses as
            // binary responses: family, full payload sha256, n_pos, prefix_token_sha256, and
            // request-prefix binding (each may be supplied in JSON or X-TriPi-Hybrid-* header,
            // and if both are supplied both must match).
            let mut saw_family = false;
            for (src, val) in [
                ("JSON family", json_family),
                ("X-TriPi-Hybrid-Family", hdr_hybrid_family.as_deref()),
            ] {
                if let Some(gf) = val {
                    if !gf.eq_ignore_ascii_case(family.as_str())
                        && !gf.eq_ignore_ascii_case(family.route_segment())
                    {
                        return Err(MindfallError::Validation(format!(
                            "async compile {src} '{gf}' != compiled family '{}'",
                            family.as_str()
                        )));
                    }
                    saw_family = true;
                }
            }
            if !saw_family {
                return Err(MindfallError::Validation(
                    "async compile JSON hybrid response missing required 'family' (or X-TriPi-Hybrid-Family)".into(),
                ));
            }
            if json_blob_sha.is_none() && hdr_hybrid_sha256.is_none() {
                return Err(MindfallError::Validation(
                    "async compile JSON hybrid response missing required 'sha256' (or X-TriPi-Hybrid-Sha256)".into(),
                ));
            }
            let json_n_pos = match obj.get("n_pos") {
                None => None,
                Some(n_pos_val) => Some(
                    n_pos_val
                        .as_u64()
                        .and_then(|v| u32::try_from(v).ok())
                        .ok_or_else(|| {
                            MindfallError::Validation(
                                "async compile JSON 'n_pos' field must be a u32".into(),
                            )
                        })?,
                ),
            };
            let mut saw_n_pos = false;
            for (src, val) in [
                ("JSON n_pos", json_n_pos),
                ("X-TriPi-Hybrid-N-Pos", hdr_hybrid_n_pos),
            ] {
                if let Some(n_pos) = val {
                    if artifact.manifest.n_pos != Some(n_pos) {
                        return Err(MindfallError::Validation(format!(
                            "async compile {src} {n_pos} != compiled hybrid envelope n_pos {:?}",
                            artifact.manifest.n_pos
                        )));
                    }
                    saw_n_pos = true;
                }
            }
            if !saw_n_pos {
                return Err(MindfallError::Validation(
                    "async compile JSON hybrid response missing required 'n_pos' (or X-TriPi-Hybrid-N-Pos)".into(),
                ));
            }
            let env_psha = artifact
                .manifest
                .prefix_token_sha256
                .as_deref()
                .unwrap_or("");
            let mut saw_prefix_sha = false;
            for (src, val) in [
                ("JSON prefix_token_sha256", json_prefix_token_sha),
                (
                    "X-TriPi-Hybrid-Prefix-Sha256",
                    hdr_hybrid_prefix_sha.as_deref(),
                ),
            ] {
                if let Some(gp) = val {
                    if !is_hex_sha256(gp) || !gp.eq_ignore_ascii_case(env_psha) {
                        return Err(MindfallError::Validation(format!(
                            "async compile {src} disagrees with compiled hybrid envelope"
                        )));
                    }
                    saw_prefix_sha = true;
                }
            }
            if !saw_prefix_sha {
                return Err(MindfallError::Validation(
                    "async compile JSON hybrid response missing required 'prefix_token_sha256' (or X-TriPi-Hybrid-Prefix-Sha256)".into(),
                ));
            }
            verify_hybrid_prefix_binding(
                env_psha,
                json_prefix_key,
                hdr_prefix_key.as_deref(),
                json_reusable_sha,
                hdr_reusable_prefix_sha.as_deref(),
                json_evidence_sha,
                hdr_evidence_sha.as_deref(),
                json_mmproj_fp,
                hdr_mmproj_fp.as_deref(),
            )?;
        }

        Ok(artifact)
    }
}

/// Outcome of calling [`AsyncPageCompileScheduler::enqueue`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AsyncCompileEnqueueOutcome {
    Enqueued,
    Deduped,
    DroppedQueueFull,
    DisabledOrShutdown,
    RejectedStaleOrInvalid(String),
    SkippedBelowMinHits { seen: u32, required: u32 },
}

/// Live telemetry snapshot for [`AsyncPageCompileScheduler`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncCompileTelemetry {
    pub enqueued: u64,
    pub deduped: u64,
    pub completed: u64,
    #[serde(default)]
    pub completed_mkkv: u64,
    #[serde(default)]
    pub completed_mhsp: u64,
    #[serde(default)]
    pub completed_chsp: u64,
    pub discarded_stale_epoch: u64,
    #[serde(default)]
    pub quarantine_failures: u64,
    pub failed: u64,
    pub dropped_queue_full: u64,
    pub pending_queue_len: usize,
    pub in_flight: usize,
    pub current_scope_epoch: u64,
    #[serde(default)]
    pub persist_writes: u64,
    #[serde(default)]
    pub persist_bytes_written: u64,
    #[serde(default)]
    pub persist_failures: u64,
    #[serde(default)]
    pub max_session_lock_hold_us: u64,
    #[serde(default)]
    pub skipped_below_min_hits: u64,
    #[serde(default)]
    pub deferred_idle_grace: u64,
}

// Work with identical evidence in different scope epochs cannot share a
// result. Keep this identity private to the queue and the active worker.
type CompileJobKey = ((i64, i64, String), u64);

fn compile_job_key(req: &AsyncPageCompileRequest) -> CompileJobKey {
    (req.dedup_key(), req.scope_epoch)
}

#[derive(Debug, Clone)]
struct CompletedPageEntry {
    page_ref: String,
    stat_snapshot: Option<PageArtifactStatSnapshot>,
}

fn manifest_matches_compile_request(
    manifest: &MemoryPageManifest,
    req: &AsyncPageCompileRequest,
) -> bool {
    if manifest.principal_scope != (req.tenant_id, req.repo_id)
        || manifest.policy_generation != req.policy_generation.max(1)
    {
        return false;
    }
    if let Some(ref req_fam) = req.hybrid_family {
        let Some(man_fam) = manifest.hybrid_family() else {
            return false;
        };
        if !man_fam.as_str().eq_ignore_ascii_case(req_fam) {
            return false;
        }
        // Require every serving-critical composite/hybrid manifest field checked by
        // `select_hybrid_page` so tampered/stripped unsigned manifests never stay Deduped.
        if manifest.manifest_schema != Some(COMPOSITE_MANIFEST_SCHEMA)
            || !manifest.is_composite()
            || manifest.enable_thinking != Some(false)
        {
            return false;
        }
        if manifest.family.as_deref() != Some(man_fam.as_str()) {
            return false;
        }
        if let Some(req_tmax) = req.hybrid_tmax {
            if manifest.tmax != Some(req_tmax) {
                return false;
            }
        }
        if manifest.system_prompt_sha256 != req.hybrid_system_prompt_sha256
            || manifest.separator != req.hybrid_separator
        {
            return false;
        }
        let is_zero_hex = |s: &str| s.len() == 64 && s.bytes().all(|b| b == b'0');
        let adapter_ok = match (
            manifest.adapter_fingerprint.as_deref(),
            req.adapter_fingerprint.as_deref(),
        ) {
            (Some(m), Some(r)) => m.eq_ignore_ascii_case(r),
            (None, None) => true,
            (Some(m), None) => is_zero_hex(m),
            (None, Some(r)) => is_zero_hex(r),
        };
        if !adapter_ok {
            return false;
        }
        if manifest.ordered_revisions.len() != req.evidence_items.len() {
            return false;
        }
        for (rev, item) in manifest
            .ordered_revisions
            .iter()
            .zip(req.evidence_items.iter())
        {
            if rev.memory_id != item.memory_id
                || rev.repo_id != item.repo_id
                || rev.valid_from_ts != item.revision_ts
                || rev.valid_to_ts != item.valid_to_ts
                || rev.content_hash != item.content_hash
            {
                return false;
            }
        }
        if let Some(ref tok) = req.tokenizer_fingerprint {
            if !manifest.tokenizer_fingerprint.eq_ignore_ascii_case(tok) {
                return false;
            }
        }
        if let Some(ref model) = req.model_fingerprint {
            if !manifest.model_fingerprint.eq_ignore_ascii_case(model) {
                return false;
            }
        }
        if let Some(ref exp_pfx) = req.hybrid_expected_prefix_sha256 {
            if !manifest
                .prefix_token_sha256
                .as_deref()
                .is_some_and(|p| p.eq_ignore_ascii_case(exp_pfx))
            {
                return false;
            }
        }
        let mmproj_ok = match (
            manifest.mmproj_fingerprint.as_deref(),
            req.hybrid_mmproj_fingerprint.as_deref(),
        ) {
            (Some(m), Some(r)) => crate::ledger::constant_time_eq(
                m.to_ascii_lowercase().as_bytes(),
                r.to_ascii_lowercase().as_bytes(),
            ),
            (None, None) => true,
            _ => false,
        };
        if !mmproj_ok {
            return false;
        }
        return true;
    }

    // MKKV v2 request compatibility checks.
    if manifest.representation_kind != "mongrel_kv" || manifest.quantization != "mixed_v2" {
        return false;
    }
    let Some(primary) = req.evidence_items.first() else {
        return false;
    };
    if manifest.memory_id != primary.memory_id
        || manifest.content_hash != req.evidence_sha256
        || manifest.adapter_fingerprint != req.adapter_fingerprint
    {
        return false;
    }
    if let Some(ref tok) = req.tokenizer_fingerprint {
        if manifest.tokenizer_fingerprint != *tok {
            return false;
        }
    }
    if let Some(ref model) = req.model_fingerprint {
        if manifest.model_fingerprint != *model {
            return false;
        }
    }
    if req.evidence_items.len() > 1 {
        let expected_ids: Vec<i64> = req.evidence_items.iter().map(|i| i.memory_id).collect();
        if manifest.constituent_memory_ids != expected_ids {
            return false;
        }
    } else if !manifest.constituent_memory_ids.is_empty() {
        return false;
    }
    true
}

#[derive(Debug)]
struct QueuedCompileJob {
    req: AsyncPageCompileRequest,
    enqueued_disk_rev: u64,
}

#[derive(Debug)]
struct SchedulerState {
    queue: VecDeque<QueuedCompileJob>,
    queued_keys: HashSet<CompileJobKey>,
    in_flight_key: Option<CompileJobKey>,
    completed_keys: HashMap<CompileJobKey, CompletedPageEntry>,
    completed_order: VecDeque<CompileJobKey>,
    evidence_hit_counts: HashMap<CompileJobKey, u32>,
    evidence_hit_order: VecDeque<CompileJobKey>,
    shutdown: bool,
    epoch_seq: u64,
    global_epoch: u64,
    tenant_epochs: HashMap<i64, u64>,
    scope_epochs: BTreeMap<(i64, i64), u64>,
    enqueued: u64,
    deduped: u64,
    completed: u64,
    completed_mkkv: u64,
    completed_mhsp: u64,
    completed_chsp: u64,
    discarded_stale_epoch: u64,
    failed: u64,
    dropped_queue_full: u64,
    max_session_lock_hold_us: u64,
    skipped_below_min_hits: u64,
    deferred_idle_grace: u64,
    last_turn_ended_at: Option<Instant>,
    last_deferred_turn_end: Option<Instant>,
    last_error: Option<String>,
    last_published_page_ref: Option<String>,
    last_compiled_format: Option<CompiledPageFormat>,
}

impl SchedulerState {
    const MAX_COMPLETED_KEYS: usize = 4096;

    fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            queued_keys: HashSet::new(),
            in_flight_key: None,
            completed_keys: HashMap::new(),
            completed_order: VecDeque::new(),
            evidence_hit_counts: HashMap::new(),
            evidence_hit_order: VecDeque::new(),
            shutdown: false,
            epoch_seq: 1,
            global_epoch: 1,
            tenant_epochs: HashMap::new(),
            scope_epochs: BTreeMap::new(),
            enqueued: 0,
            deduped: 0,
            completed: 0,
            completed_mkkv: 0,
            completed_mhsp: 0,
            completed_chsp: 0,
            discarded_stale_epoch: 0,
            failed: 0,
            dropped_queue_full: 0,
            max_session_lock_hold_us: 0,
            skipped_below_min_hits: 0,
            deferred_idle_grace: 0,
            last_turn_ended_at: None,
            last_deferred_turn_end: None,
            last_error: None,
            last_published_page_ref: None,
            last_compiled_format: None,
        }
    }

    fn effective_scope_epoch(&self, tenant_id: i64, repo_id: i64) -> u64 {
        let t_ep = self.tenant_epochs.get(&tenant_id).copied().unwrap_or(1);
        let s_ep = self
            .scope_epochs
            .get(&(tenant_id, repo_id))
            .copied()
            .unwrap_or(1);
        self.global_epoch.max(t_ep).max(s_ep)
    }

    fn next_epoch(&mut self) -> u64 {
        self.epoch_seq = self.epoch_seq.saturating_add(1);
        self.epoch_seq
    }

    fn prune_stale_completed(&mut self) {
        let global = self.global_epoch;
        let tenant_epochs = &self.tenant_epochs;
        let scope_epochs = &self.scope_epochs;
        self.completed_keys.retain(|((tid, rid, _), ep), _| {
            let t_ep = tenant_epochs.get(tid).copied().unwrap_or(1);
            let s_ep = scope_epochs.get(&(*tid, *rid)).copied().unwrap_or(1);
            *ep == global.max(t_ep).max(s_ep)
        });
        self.completed_order
            .retain(|k| self.completed_keys.contains_key(k));
        self.evidence_hit_counts.retain(|((tid, rid, _), ep), _| {
            let t_ep = tenant_epochs.get(tid).copied().unwrap_or(1);
            let s_ep = scope_epochs.get(&(*tid, *rid)).copied().unwrap_or(1);
            *ep == global.max(t_ep).max(s_ep)
        });
        self.evidence_hit_order
            .retain(|k| self.evidence_hit_counts.contains_key(k));
    }

    fn record_evidence_hit(&mut self, key: &CompileJobKey) -> u32 {
        if let Some(count) = self.evidence_hit_counts.get_mut(key) {
            *count = count.saturating_add(1);
            return *count;
        }
        if self.evidence_hit_counts.len() >= Self::MAX_COMPLETED_KEYS {
            self.prune_stale_completed();
            while self.evidence_hit_counts.len() >= Self::MAX_COMPLETED_KEYS {
                let Some(oldest) = self.evidence_hit_order.pop_front() else {
                    break;
                };
                self.evidence_hit_counts.remove(&oldest);
            }
        }
        self.evidence_hit_counts.insert(key.clone(), 1);
        self.evidence_hit_order.push_back(key.clone());
        1
    }

    fn record_completed(
        &mut self,
        key: CompileJobKey,
        page_ref: String,
        stat_snapshot: Option<PageArtifactStatSnapshot>,
    ) {
        let entry = CompletedPageEntry {
            page_ref,
            stat_snapshot,
        };
        if let Some(existing) = self.completed_keys.get_mut(&key) {
            *existing = entry;
            return;
        }
        if self.completed_keys.len() >= Self::MAX_COMPLETED_KEYS {
            self.prune_stale_completed();
            while self.completed_keys.len() >= Self::MAX_COMPLETED_KEYS {
                let Some(oldest) = self.completed_order.pop_front() else {
                    break;
                };
                self.completed_keys.remove(&oldest);
            }
        }
        self.completed_keys.insert(key.clone(), entry);
        self.completed_order.push_back(key);
    }

    fn invalidate_completed_key(&mut self, key: &CompileJobKey) -> bool {
        if self.completed_keys.remove(key).is_some() {
            self.completed_order.retain(|k| k != key);
            true
        } else {
            false
        }
    }

    fn invalidate_completed_page_ref(&mut self, page_ref: &str) -> usize {
        let before = self.completed_keys.len();
        self.completed_keys.retain(|_, e| e.page_ref != page_ref);
        let removed = before.saturating_sub(self.completed_keys.len());
        if removed > 0 {
            self.completed_order
                .retain(|k| self.completed_keys.contains_key(k));
        }
        removed
    }

    fn bump_scope(&mut self, tenant_id: i64, repo_id: i64) -> u64 {
        let next = self.next_epoch();
        self.scope_epochs.insert((tenant_id, repo_id), next);
        self.prune_stale_completed();
        next
    }

    fn bump_tenant(&mut self, tenant_id: i64) -> u64 {
        let next = self.next_epoch();
        self.tenant_epochs.insert(tenant_id, next);
        self.prune_stale_completed();
        next
    }

    fn bump_global(&mut self) -> u64 {
        let next = self.next_epoch();
        self.global_epoch = next;
        self.completed_keys.clear();
        self.completed_order.clear();
        self.evidence_hit_counts.clear();
        self.evidence_hit_order.clear();
        next
    }

    // Reclaim stale slots before applying backpressure. A full rotation keeps
    // the relative order of live jobs without growing the bounded queue.
    fn reclaim_stale_slots(&mut self) {
        for _ in 0..self.queue.len() {
            let Some(job) = self.queue.pop_front() else {
                break;
            };
            if job.req.scope_epoch == self.effective_scope_epoch(job.req.tenant_id, job.req.repo_id)
            {
                self.queue.push_back(job);
            } else {
                self.queued_keys.remove(&compile_job_key(&job.req));
                self.discarded_stale_epoch = self.discarded_stale_epoch.saturating_add(1);
            }
        }
    }

    fn is_idle(&self) -> bool {
        self.queue.is_empty() && self.in_flight_key.is_none()
    }
}

#[derive(Debug, Default)]
struct PersistWriterState {
    pending: Option<PrefixKvCachePersistSnapshot>,
    latest_submitted_gen: u64,
    in_flight_gen: Option<u64>,
    last_persisted_gen: u64,
    writes: u64,
    bytes_written: u64,
    failures: u64,
    last_error: Option<String>,
    shutdown: bool,
}

impl PersistWriterState {
    fn is_idle(&self) -> bool {
        self.pending.is_none() && self.in_flight_gen.is_none()
    }
}

/// Generation-ordered background persistence writer for `_mindfall_prefix_kv_index.json`.
///
/// Moves JSON serialization, exclusive store-lock waits, and file/dir `fsync` completely out
/// of the `kv_page_session` mutex while preserving strict generation ordering (older
/// snapshots can never overwrite newer registrations or invalidations) and surfacing write
/// errors in telemetry rather than discarding them.
struct PrefixIndexPersistWriter {
    page_store: Arc<MemoryPageStore>,
    state: Mutex<PersistWriterState>,
    work_cv: Condvar,
    idle_cv: Condvar,
}

impl PrefixIndexPersistWriter {
    fn spawn(page_store: Arc<MemoryPageStore>) -> Result<(Arc<Self>, JoinHandle<()>)> {
        let writer = Arc::new(Self {
            page_store,
            state: Mutex::new(PersistWriterState::default()),
            work_cv: Condvar::new(),
            idle_cv: Condvar::new(),
        });
        let bg = Arc::clone(&writer);
        let handle = thread::Builder::new()
            .name("mindfall-prefix-index-persist".into())
            .spawn(move || bg.writer_loop())
            .map_err(|e| {
                MindfallError::Runtime(format!("spawn prefix index persist writer failed: {e}"))
            })?;
        Ok((writer, handle))
    }

    fn submit(&self, snapshot: PrefixKvCachePersistSnapshot) -> bool {
        let Ok(mut state) = self.state.lock() else {
            return false;
        };
        if state.shutdown {
            return false;
        }
        let gen = snapshot.generation();
        if gen == 0 || gen <= state.latest_submitted_gen {
            return false;
        }
        state.latest_submitted_gen = gen;
        state.pending = Some(snapshot);
        self.work_cv.notify_one();
        true
    }

    fn wait_for_idle(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let Ok(mut state) = self.state.lock() else {
            return false;
        };
        while !state.is_idle() {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let wait_dur = deadline.saturating_duration_since(now);
            match self.idle_cv.wait_timeout(state, wait_dur) {
                Ok((g, res)) => {
                    state = g;
                    if !state.is_idle() && res.timed_out() {
                        return false;
                    }
                }
                Err(_) => return false,
            }
        }
        true
    }

    fn signal_shutdown(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.shutdown = true;
            self.work_cv.notify_all();
            self.idle_cv.notify_all();
        }
    }

    fn stats(&self) -> (u64, u64, u64, u64, Option<String>) {
        let Ok(state) = self.state.lock() else {
            return (0, 0, 0, 0, None);
        };
        (
            state.writes,
            state.bytes_written,
            state.failures,
            state.last_persisted_gen,
            state.last_error.clone(),
        )
    }

    fn writer_loop(self: Arc<Self>) {
        loop {
            let snap = {
                let Ok(mut state) = self.state.lock() else {
                    return;
                };
                loop {
                    if let Some(next_snap) = state.pending.take() {
                        state.in_flight_gen = Some(next_snap.generation());
                        break next_snap;
                    }
                    if state.shutdown {
                        state.in_flight_gen = None;
                        self.idle_cv.notify_all();
                        return;
                    }
                    if state.is_idle() {
                        self.idle_cv.notify_all();
                    }
                    state = match self.work_cv.wait(state) {
                        Ok(g) => g,
                        Err(_) => return,
                    };
                }
            };

            let gen = snap.generation();
            let res = PrefixKvCacheIndex::save_snapshot_to_store(&snap, &self.page_store);

            if let Ok(mut state) = self.state.lock() {
                state.in_flight_gen = None;
                match res {
                    Ok((_path, nbytes)) => {
                        state.writes = state.writes.saturating_add(1);
                        state.bytes_written = state.bytes_written.saturating_add(nbytes as u64);
                        state.last_persisted_gen = state.last_persisted_gen.max(gen);
                    }
                    Err(err) => {
                        state.failures = state.failures.saturating_add(1);
                        let msg = format!("prefix index persistence failed (gen={gen}): {err}");
                        eprintln!("[mindfall] warning: {msg}");
                        state.last_error = Some(msg);
                    }
                }
                if state.is_idle() {
                    self.idle_cv.notify_all();
                }
            }
        }
    }
}

#[doc(hidden)]
pub type AfterPublishHook = Arc<dyn Fn(&str) + Send + Sync>;

struct SchedulerInner {
    config: AsyncPageCompileConfig,
    compiler: Arc<dyn PageCompiler>,
    store: Option<Arc<MindfallStore>>,
    page_store: Option<Arc<MemoryPageStore>>,
    kv_page_session: Option<Arc<Mutex<MongrelKvPageSession>>>,
    standalone_prefix_index: Option<Arc<Mutex<PrefixKvCacheIndex>>>,
    persist_writer: Option<Arc<PrefixIndexPersistWriter>>,
    session_writer_id: u64,
    session_reconciled_disk_rev: AtomicU64,
    standalone_writer_id: u64,
    standalone_reconciled_disk_rev: AtomicU64,
    quarantine_failures: AtomicU64,
    after_publish_hook: Mutex<Option<AfterPublishHook>>,
    state: Mutex<SchedulerState>,
    work_cv: Condvar,
    idle_cv: Condvar,
    active_turns: AtomicUsize,
}

impl SchedulerInner {
    fn validate_artifact_and_store(
        &self,
        req: &AsyncPageCompileRequest,
        artifact: &mut CompiledPageArtifact,
    ) -> std::result::Result<(), CompileRejectReason> {
        if artifact.manifest.principal_scope != (req.tenant_id, req.repo_id) {
            return Err(CompileRejectReason::Failed(format!(
                "compiled page principal_scope {:?} != request ({}, {})",
                artifact.manifest.principal_scope, req.tenant_id, req.repo_id
            )));
        }
        if artifact.manifest.payload_reference != artifact.page_ref {
            return Err(CompileRejectReason::Failed(format!(
                "compiled manifest payload_reference '{}' != page_ref '{}'",
                artifact.manifest.payload_reference, artifact.page_ref
            )));
        }

        // Verify format-specific metadata and constituent binding against authorized request items.
        let allowed_ids: HashSet<i64> = req.evidence_items.iter().map(|i| i.memory_id).collect();
        match artifact.format {
            CompiledPageFormat::MongrelKvV2 => {
                let Some(ref pki) = artifact.prefix_key_input else {
                    return Err(CompileRejectReason::Failed(
                        "compiled MongrelKV v2 artifact missing prefix_key_input".into(),
                    ));
                };
                if pki.tenant_id != req.tenant_id || pki.repo_id != req.repo_id {
                    return Err(CompileRejectReason::Failed(format!(
                        "compiled prefix_key_input scope ({}, {}) != request ({}, {})",
                        pki.tenant_id, pki.repo_id, req.tenant_id, req.repo_id
                    )));
                }
                let declared_ids = artifact
                    .manifest
                    .resolve_constituent_memory_ids(&[], &[])
                    .map_err(|e| CompileRejectReason::Failed(e.to_string()))?;
                if declared_ids.is_empty()
                    || declared_ids.iter().any(|id| !allowed_ids.contains(id))
                {
                    return Err(CompileRejectReason::Failed(
                        "compiled page constituent_memory_ids do not match authorized request items"
                            .into(),
                    ));
                }
            }
            CompiledPageFormat::Mhsp | CompiledPageFormat::Chsp => {
                let expected_family = artifact
                    .format
                    .hybrid_family()
                    .expect("hybrid format always maps to HybridFamily");
                if !artifact.manifest.is_composite() {
                    return Err(CompileRejectReason::Failed(
                        "compiled hybrid-state artifact must be a schema-2 composite manifest"
                            .into(),
                    ));
                }
                if artifact.manifest.hybrid_family() != Some(expected_family) {
                    return Err(CompileRejectReason::Failed(format!(
                        "compiled hybrid-state manifest family {:?} != {:?}",
                        artifact.manifest.hybrid_family(),
                        expected_family
                    )));
                }
                artifact
                    .manifest
                    .validate_composite_schema()
                    .map_err(|e| CompileRejectReason::Failed(e.to_string()))?;
                let req_by_id: HashMap<i64, &AsyncCompileEvidenceItem> = req
                    .evidence_items
                    .iter()
                    .map(|i| (i.memory_id, i))
                    .collect();
                if artifact.manifest.ordered_revisions.is_empty() {
                    return Err(CompileRejectReason::Failed(
                        "compiled hybrid-state manifest has empty ordered_revisions".into(),
                    ));
                }
                for rev in &artifact.manifest.ordered_revisions {
                    let Some(item) = req_by_id.get(&rev.memory_id) else {
                        return Err(CompileRejectReason::Failed(format!(
                            "compiled hybrid-state ordered_revision memory_id={} is not in authorized request items",
                            rev.memory_id
                        )));
                    };
                    if rev.repo_id != item.repo_id
                        || rev.valid_from_ts != item.revision_ts
                        || rev.valid_to_ts != item.valid_to_ts
                        || rev.content_hash != item.content_hash
                    {
                        return Err(CompileRejectReason::Failed(format!(
                            "compiled hybrid-state ordered_revision memory_id={} metadata disagrees with request",
                            rev.memory_id
                        )));
                    }
                }
            }
        }

        // Optionally sign manifest with configured HMAC key before verification/publish.
        if let Some(ref key) = self.config.page_hmac_key {
            if artifact.manifest.manifest_hmac_hex.is_none() {
                artifact
                    .manifest
                    .sign_hmac(key.as_bytes())
                    .map_err(|e| CompileRejectReason::Failed(e.to_string()))?;
            } else {
                artifact
                    .manifest
                    .verify_hmac(key.as_bytes())
                    .map_err(|e| CompileRejectReason::Failed(e.to_string()))?;
            }
        }

        // Enforce MAX_MANIFEST_BYTES upfront so compiler-controlled metadata can never
        // publish an unreadable manifest into the shared store.
        let serialized_manifest_len = serde_json::to_vec_pretty(&artifact.manifest)
            .map_err(|e| CompileRejectReason::Failed(e.to_string()))?
            .len();
        if serialized_manifest_len > MAX_MANIFEST_BYTES {
            return Err(CompileRejectReason::Failed(format!(
                "compiled manifest for '{}' ({serialized_manifest_len} B) exceeds MAX_MANIFEST_BYTES ({MAX_MANIFEST_BYTES} B)",
                artifact.page_ref
            )));
        }

        // Verify raw content_hash, combined checksum, and format-specific latent wire validity.
        let raw_hash = sha256_bytes_hex(&artifact.payload.raw_bytes);
        if raw_hash != artifact.manifest.content_hash {
            return Err(CompileRejectReason::Failed(
                "compiled page raw content_hash mismatch".into(),
            ));
        }
        let combined = compute_combined_checksum(
            &artifact.payload.raw_bytes,
            artifact.payload.latent_blob.as_deref(),
        );
        if combined != artifact.manifest.checksum {
            return Err(CompileRejectReason::Failed(
                "compiled page combined checksum mismatch".into(),
            ));
        }
        match artifact.format {
            CompiledPageFormat::MongrelKvV2 => {
                verify_manifest_and_mongrel_kv_blob(
                    &artifact.manifest,
                    artifact.payload.latent_blob.as_deref(),
                )
                .map_err(|e| CompileRejectReason::Failed(e.to_string()))?;
            }
            CompiledPageFormat::Mhsp | CompiledPageFormat::Chsp => {
                let latent = artifact.payload.latent_blob.as_deref().ok_or_else(|| {
                    CompileRejectReason::Failed(
                        "compiled hybrid-state artifact missing latent_blob".into(),
                    )
                })?;
                let summary = verify_manifest_and_hybrid_blob(&artifact.manifest, latent)
                    .map_err(|e| CompileRejectReason::Failed(e.to_string()))?;
                if let Some(max_prefix_tokens) = req.hybrid_max_prefix_tokens {
                    if summary.n_pos > max_prefix_tokens {
                        return Err(CompileRejectReason::Failed(format!(
                            "compiled hybrid page n_pos {} exceeds effective hybrid_max_prefix_tokens ceiling {max_prefix_tokens}",
                            summary.n_pos
                        )));
                    }
                }
                if let Some(max_page_bytes) = req.hybrid_max_page_bytes {
                    if (latent.len() as u64) > max_page_bytes
                        || summary.expanded_fp32_bytes > max_page_bytes
                    {
                        return Err(CompileRejectReason::Failed(format!(
                            "compiled hybrid page size (wire={} B, expanded_fp32={} B) exceeds effective hybrid_max_page_bytes ceiling {max_page_bytes}",
                            latent.len(),
                            summary.expanded_fp32_bytes
                        )));
                    }
                }
            }
        }

        // Check scope_epoch freshness BEFORE touching store or disk.
        {
            let guard = self
                .state
                .lock()
                .map_err(|_| CompileRejectReason::Failed("scheduler mutex poisoned".into()))?;
            if guard.effective_scope_epoch(req.tenant_id, req.repo_id) != req.scope_epoch {
                return Err(CompileRejectReason::StaleEpoch);
            }
        }

        // Verify live MindfallStore state: no pending invalidations and every constituent
        // memory is still active with identical revision bounds.
        if let Some(ref store) = self.store {
            let invalidated_ids: HashSet<i64> = store
                .pending_kv_invalidation_receipts(req.tenant_id)
                .map_err(|e| CompileRejectReason::Failed(e.to_string()))?
                .into_iter()
                .map(|(_, mid)| mid)
                .collect();
            for item in &req.evidence_items {
                if invalidated_ids.contains(&item.memory_id) {
                    return Err(CompileRejectReason::StaleEpoch);
                }
                let Some(rec) = store
                    .get_memory(item.memory_id)
                    .map_err(|e| CompileRejectReason::Failed(e.to_string()))?
                else {
                    return Err(CompileRejectReason::StaleEpoch);
                };
                if rec.state != "active"
                    || rec.tenant_id != req.tenant_id
                    || rec.repo_id != item.repo_id
                    || rec.valid_from_ts != item.revision_ts
                    || rec.valid_to_ts != item.valid_to_ts
                {
                    return Err(CompileRejectReason::StaleEpoch);
                }
            }
        }

        Ok(())
    }

    fn publish_and_register(
        &self,
        req: &AsyncPageCompileRequest,
        enqueued_disk_rev: u64,
        mut artifact: CompiledPageArtifact,
    ) -> std::result::Result<(CompiledPageFormat, String), CompileRejectReason> {
        self.validate_artifact_and_store(req, &mut artifact)?;

        // Final epoch check immediately before disk publish.
        {
            let guard = self
                .state
                .lock()
                .map_err(|_| CompileRejectReason::Failed("scheduler mutex poisoned".into()))?;
            if guard.effective_scope_epoch(req.tenant_id, req.repo_id) != req.scope_epoch {
                return Err(CompileRejectReason::StaleEpoch);
            }
        }

        // Publish immutable artifact atomically into MemoryPageStore (idempotent ONLY when
        // every immutable manifest identity & authorization field agrees). If an unreadable/
        // corrupt manifest (or orphaned partial files with no manifest) occupies `page_ref`,
        // quarantine it ONCE under the store lock and retry atomic publish; valid readable
        // manifests are NEVER touched.
        let mut newly_published = false;
        if let Some(ref page_store) = self.page_store {
            let mut retried_corrupt_quarantine = false;
            loop {
                match page_store.stage_and_publish(&artifact.manifest, &artifact.payload) {
                    Ok(()) => {
                        newly_published = true;
                        break;
                    }
                    Err(MindfallError::Validation(msg)) if msg.contains("already exists") => {
                        let hmac_bytes = self.config.page_hmac_key.as_ref().map(|k| k.as_bytes());
                        if !retried_corrupt_quarantine
                            && page_store
                                .quarantine_corrupt_manifest_page(&artifact.page_ref, hmac_bytes)
                                .map_err(|e| CompileRejectReason::Failed(e.to_string()))?
                        {
                            retried_corrupt_quarantine = true;
                            continue;
                        }
                        let existing_manifest = match artifact.format {
                            CompiledPageFormat::MongrelKvV2 => {
                                let (existing_manifest, _) = page_store
                                    .load_verified(
                                        &artifact.page_ref,
                                        &artifact.manifest.tokenizer_fingerprint,
                                        &artifact.manifest.model_fingerprint,
                                        PageTransport::Latent,
                                    )
                                    .map_err(|e| CompileRejectReason::Failed(e.to_string()))?;
                                existing_manifest
                            }
                            CompiledPageFormat::Mhsp | CompiledPageFormat::Chsp => {
                                let hmac_bytes =
                                    self.config.page_hmac_key.as_ref().map(|k| k.as_bytes());
                                let (existing_manifest, _raw, existing_lat) = page_store
                                    .load_verified_for_cartridge(&artifact.page_ref, hmac_bytes)
                                    .map_err(|e| CompileRejectReason::Failed(e.to_string()))?;
                                let lat = existing_lat.ok_or_else(|| {
                                    CompileRejectReason::Failed(format!(
                                        "existing hybrid page_ref '{}' missing .lat blob",
                                        artifact.page_ref
                                    ))
                                })?;
                                verify_manifest_and_hybrid_blob(&existing_manifest, &lat)
                                    .map_err(|e| CompileRejectReason::Failed(e.to_string()))?;
                                existing_manifest
                            }
                        };
                        if !manifests_share_immutable_identity(
                            &existing_manifest,
                            &artifact.manifest,
                        ) {
                            return Err(CompileRejectReason::Failed(format!(
                                "conflicting existing page_ref '{}' identity mismatch: {msg}",
                                artifact.page_ref
                            )));
                        }
                        break;
                    }
                    Err(e) => return Err(CompileRejectReason::Failed(e.to_string())),
                }
            }
        }

        let mut hook_panicked = false;
        if newly_published {
            let hook = self.after_publish_hook.lock().ok().and_then(|g| g.clone());
            if let Some(cb) = hook {
                if catch_unwind(AssertUnwindSafe(|| cb(&artifact.page_ref))).is_err() {
                    hook_panicked = true;
                }
            }
        }

        let quarantine_raced = |newly_pub: bool, page_ref: &str| -> CompileRejectReason {
            if newly_pub {
                if let Some(ref page_store) = self.page_store {
                    if let Err(err) = page_store.quarantine_raced_page(page_ref) {
                        self.quarantine_failures.fetch_add(1, Ordering::AcqRel);
                        return CompileRejectReason::StaleEpochQuarantineFailed(format!(
                            "stale epoch quarantine cleanup failed for '{page_ref}': {err}"
                        ));
                    }
                }
            }
            CompileRejectReason::StaleEpoch
        };
        let fail_and_quarantine =
            |newly_pub: bool, page_ref: &str, err_msg: String| -> CompileRejectReason {
                if let q @ CompileRejectReason::StaleEpochQuarantineFailed(_) =
                    quarantine_raced(newly_pub, page_ref)
                {
                    return q;
                }
                CompileRejectReason::Failed(err_msg)
            };

        // Check epoch immediately after disk publish; if an epoch bump raced during
        // `stage_and_publish`, quarantine our newly published artifact before reporting
        // `StaleEpoch` so stale hybrid/MKKV files are never left discoverable on disk.
        let raced_stale_after_publish = {
            let guard = self.state.lock().map_err(|_| {
                fail_and_quarantine(
                    newly_published,
                    &artifact.page_ref,
                    "scheduler mutex poisoned".into(),
                )
            })?;
            guard.effective_scope_epoch(req.tenant_id, req.repo_id) != req.scope_epoch
        };
        if raced_stale_after_publish {
            return Err(quarantine_raced(newly_published, &artifact.page_ref));
        }
        if hook_panicked {
            return Err(fail_and_quarantine(
                newly_published,
                &artifact.page_ref,
                "after_publish_hook panicked".into(),
            ));
        }

        // Register MKKV v2 pages into attached MongrelKvPageSession / standalone PrefixKvCacheIndex.
        // Hybrid-state (MHSP/CHSP) pages are schema-2 composites discovered directly via
        // MemoryPageStore + CompositePageIndex during `select_hybrid_page`.
        //
        // Persistence I/O (compact JSON serialization, store lockfile wait, file/dir fsync)
        // is dispatched off-lock to the generation-ordered `PrefixIndexPersistWriter` so the
        // `kv_page_session` mutex is held ONLY for in-memory insert + O(1) Arc snapshot.
        if let Some(ref prefix_key_input) = artifact.prefix_key_input {
            let cache_prefix_key = match prefix_key_input.compute_hex() {
                Ok(k) => k,
                Err(e) => {
                    return Err(fail_and_quarantine(
                        newly_published,
                        &artifact.page_ref,
                        e.to_string(),
                    ));
                }
            };
            let artifact_mem_ids: Vec<i64> =
                req.evidence_items.iter().map(|i| i.memory_id).collect();

            // Phase 0: Load authoritative on-disk tombstones ONCE (zero mutexes held) before
            // mutating either `standalone_prefix_index` or `kv_page_session`.
            let mut need_session_load = false;
            let mut need_standalone_load = false;
            if let Some(ref ps) = self.page_store {
                if self.kv_page_session.is_some() {
                    let reconciled_rev = self.session_reconciled_disk_rev.load(Ordering::Acquire);
                    let check_rev = if self.store.is_none() {
                        reconciled_rev.min(enqueued_disk_rev)
                    } else {
                        reconciled_rev
                    };
                    need_session_load = ps.prefix_index_may_have_external_tombstones_after(
                        self.session_writer_id,
                        check_rev,
                    );
                }
                if self.standalone_prefix_index.is_some() {
                    let reconciled_rev =
                        self.standalone_reconciled_disk_rev.load(Ordering::Acquire);
                    let check_rev = if self.store.is_none() {
                        reconciled_rev.min(enqueued_disk_rev)
                    } else {
                        reconciled_rev
                    };
                    need_standalone_load = ps.prefix_index_may_have_external_tombstones_after(
                        self.standalone_writer_id,
                        check_rev,
                    );
                }
            }
            let shared_on_disk = if need_session_load || need_standalone_load {
                if let Some(ref ps) = self.page_store {
                    match PrefixKvCacheIndex::load_from_store(ps) {
                        Ok(idx) => Some(idx),
                        Err(err) if self.store.is_none() => {
                            return Err(fail_and_quarantine(
                                newly_published,
                                &artifact.page_ref,
                                format!("headless prefix index tombstone check failed: {err}"),
                            ));
                        }
                        Err(_) => None,
                    }
                } else {
                    None
                }
            } else {
                None
            };
            // For headless (`store: None`) compiles, stamp inserted entries with the highest
            // disk revision actually validated in Phase 0 (never live `reconciled_disk_revision`),
            // so a concurrent watcher invalidation + external reconcile between Phase 0 and
            // Phase 2 can never stamp a pre-watcher artifact with a post-watcher revision.
            let headless_stamp_rev = shared_on_disk.as_ref().map_or(enqueued_disk_rev, |d| {
                d.reconciled_disk_revision().max(enqueued_disk_rev)
            });

            // Phase 1: Reconcile external tombstones and check headless revocation across BOTH
            // attached indexes BEFORE inserting the new artifact into EITHER index, so a
            // rejection on one can never leave a dangling entry or queued persist snapshot in
            // the other.
            let mut persist_snap: Option<PrefixKvCachePersistSnapshot> = None;
            let mut headless_revoked_any = false;
            if let (Some(ref session_arc), Some(on_disk)) =
                (&self.kv_page_session, shared_on_disk.as_ref())
            {
                let lock_start = Instant::now();
                let mut sess = match session_arc.lock() {
                    Ok(g) => g,
                    Err(_) => {
                        return Err(fail_and_quarantine(
                            newly_published,
                            &artifact.page_ref,
                            "kv_page_session mutex poisoned".into(),
                        ));
                    }
                };
                let writer_gen = sess.prefix_index.persist_generation();
                if self.store.is_none()
                    && on_disk.has_external_tombstone_for_revisions_after(
                        self.session_writer_id,
                        writer_gen,
                        enqueued_disk_rev,
                        req.tenant_id,
                        &cache_prefix_key,
                        &artifact_mem_ids,
                    )
                {
                    headless_revoked_any = true;
                }
                let mut ws = std::mem::replace(
                    &mut sess.working_set,
                    crate::working_set::WorkingSetController::new(
                        crate::working_set::WorkingSetBudget::default(),
                    ),
                );
                let dropped = sess
                    .prefix_index
                    .reconcile_external_tombstones_with_working_set(on_disk, Some(&mut ws));
                sess.working_set = ws;
                self.session_reconciled_disk_rev.store(
                    sess.prefix_index.reconciled_disk_revision(),
                    Ordering::Release,
                );
                if dropped > 0 && self.config.persist_prefix_index {
                    persist_snap = Some(sess.prefix_index.snapshot_for_persist());
                }
                let hold_us = lock_start.elapsed().as_micros() as u64;
                drop(sess);
                self.record_session_lock_hold_us(hold_us);
            }
            if let (Some(ref idx_arc), Some(on_disk)) =
                (&self.standalone_prefix_index, shared_on_disk.as_ref())
            {
                let mut idx = match idx_arc.lock() {
                    Ok(g) => g,
                    Err(_) => {
                        if let Some(snap) = persist_snap {
                            self.submit_persist_snapshot(snap);
                        }
                        return Err(fail_and_quarantine(
                            newly_published,
                            &artifact.page_ref,
                            "prefix_index mutex poisoned".into(),
                        ));
                    }
                };
                let writer_gen = idx.persist_generation();
                if self.store.is_none()
                    && on_disk.has_external_tombstone_for_revisions_after(
                        self.standalone_writer_id,
                        writer_gen,
                        enqueued_disk_rev,
                        req.tenant_id,
                        &cache_prefix_key,
                        &artifact_mem_ids,
                    )
                {
                    headless_revoked_any = true;
                }
                let dropped = idx.reconcile_external_tombstones(on_disk);
                self.standalone_reconciled_disk_rev
                    .store(idx.reconciled_disk_revision(), Ordering::Release);
                if dropped > 0 && self.config.persist_prefix_index && self.kv_page_session.is_none()
                {
                    persist_snap = Some(idx.snapshot_for_persist());
                }
                drop(idx);
            }
            if headless_revoked_any {
                if let Some(snap) = persist_snap {
                    self.submit_persist_snapshot(snap);
                }
                return Err(quarantine_raced(newly_published, &artifact.page_ref));
            }

            // Phase 2: Register `standalone_prefix_index` FIRST (capturing its exact prior
            // per-key state for rollback; standalone has no `working_set` and never owns
            // persistence when `kv_page_session` is attached) and `kv_page_session` SECOND so
            // live session readers/snapshots NEVER observe provisional state if standalone fails.
            let mut standalone_rollback = None;
            if let Some(ref idx_arc) = self.standalone_prefix_index {
                let mut idx = match idx_arc.lock() {
                    Ok(g) => g,
                    Err(_) => {
                        if let Some(snap) = persist_snap {
                            self.submit_persist_snapshot(snap);
                        }
                        return Err(fail_and_quarantine(
                            newly_published,
                            &artifact.page_ref,
                            "prefix_index mutex poisoned".into(),
                        ));
                    }
                };
                let mut rollback_token = idx.capture_entry_rollback(&cache_prefix_key);
                let ins_res = if self.store.is_none() {
                    let eff_rev = self.page_store.as_ref().map_or(0, |ps| {
                        idx.effective_stamp_rev_for_store(ps, headless_stamp_rev)
                    });
                    idx.insert_with_class_and_disk_rev(
                        prefix_key_input,
                        &artifact.page_ref,
                        artifact.blob_bytes,
                        artifact.n_tokens,
                        artifact.observation_class,
                        None,
                        eff_rev,
                    )
                } else {
                    idx.insert_with_class(
                        prefix_key_input,
                        &artifact.page_ref,
                        artifact.blob_bytes,
                        artifact.n_tokens,
                        artifact.observation_class,
                        None,
                    )
                };
                let inserted_standalone_key = match ins_res {
                    Ok(k) => k,
                    Err(e) => {
                        drop(idx);
                        if let Some(snap) = persist_snap {
                            self.submit_persist_snapshot(snap);
                        }
                        return Err(fail_and_quarantine(
                            newly_published,
                            &artifact.page_ref,
                            e.to_string(),
                        ));
                    }
                };
                rollback_token.set_inserted_state(
                    idx.entry_inserted_seq(&inserted_standalone_key)
                        .unwrap_or(0),
                    idx.origin_store_root(),
                );

                let raced_stale = self
                    .state
                    .lock()
                    .map(|g| g.effective_scope_epoch(req.tenant_id, req.repo_id) != req.scope_epoch)
                    .unwrap_or(true);
                if raced_stale {
                    let _ = idx.invalidate_repo_all(req.tenant_id, req.repo_id);
                    if self.config.persist_prefix_index && self.kv_page_session.is_none() {
                        persist_snap = Some(idx.snapshot_for_persist());
                    }
                    drop(idx);
                    if let Some(snap) = persist_snap {
                        self.submit_persist_snapshot(snap);
                    }
                    return Err(quarantine_raced(newly_published, &artifact.page_ref));
                }
                standalone_rollback = Some(rollback_token);
                if self.config.persist_prefix_index && self.kv_page_session.is_none() {
                    persist_snap = Some(idx.snapshot_for_persist());
                }
                drop(idx);
            }

            if let Some(ref session_arc) = self.kv_page_session {
                let rollback_standalone = |stale_race: bool,
                                           token: Option<
                    crate::memory_page::PrefixEntryRollbackToken,
                >| {
                    if let (Some(ref idx_arc), Some(tok)) = (&self.standalone_prefix_index, token) {
                        if let Ok(mut idx) = idx_arc.lock() {
                            if stale_race {
                                let _ = idx.invalidate_repo_all(req.tenant_id, req.repo_id);
                            } else {
                                idx.apply_entry_rollback(tok);
                            }
                        }
                    }
                };
                let lock_start = Instant::now();
                let mut sess = match session_arc.lock() {
                    Ok(g) => g,
                    Err(_) => {
                        rollback_standalone(false, standalone_rollback.take());
                        if let Some(snap) = persist_snap {
                            self.submit_persist_snapshot(snap);
                        }
                        return Err(fail_and_quarantine(
                            newly_published,
                            &artifact.page_ref,
                            "kv_page_session mutex poisoned".into(),
                        ));
                    }
                };
                let mut ws = std::mem::replace(
                    &mut sess.working_set,
                    crate::working_set::WorkingSetController::new(
                        crate::working_set::WorkingSetBudget::default(),
                    ),
                );
                let ins_res = if self.store.is_none() {
                    let eff_rev = self.page_store.as_ref().map_or(0, |ps| {
                        sess.prefix_index
                            .effective_stamp_rev_for_store(ps, headless_stamp_rev)
                    });
                    sess.prefix_index.insert_with_class_and_disk_rev(
                        prefix_key_input,
                        &artifact.page_ref,
                        artifact.blob_bytes,
                        artifact.n_tokens,
                        artifact.observation_class,
                        Some(&mut ws),
                        eff_rev,
                    )
                } else {
                    sess.prefix_index.insert_with_class(
                        prefix_key_input,
                        &artifact.page_ref,
                        artifact.blob_bytes,
                        artifact.n_tokens,
                        artifact.observation_class,
                        Some(&mut ws),
                    )
                };
                sess.working_set = ws;
                let inserted_key = match ins_res {
                    Ok(k) => k,
                    Err(e) => {
                        let hold_us = lock_start.elapsed().as_micros() as u64;
                        drop(sess);
                        self.record_session_lock_hold_us(hold_us);
                        rollback_standalone(false, standalone_rollback.take());
                        if let Some(snap) = persist_snap {
                            self.submit_persist_snapshot(snap);
                        }
                        return Err(fail_and_quarantine(
                            newly_published,
                            &artifact.page_ref,
                            e.to_string(),
                        ));
                    }
                };

                // Re-verify epoch after insertion; if a mutation raced concurrently, immediately
                // evict the newly inserted key fail-closed and submit the post-eviction higher
                // generation snapshot so an older snapshot can never resurrect it on disk!
                let raced_stale = self
                    .state
                    .lock()
                    .map(|g| g.effective_scope_epoch(req.tenant_id, req.repo_id) != req.scope_epoch)
                    .unwrap_or(true);
                if raced_stale {
                    let ws_key =
                        PrefixKvCacheIndex::ws_cache_key(req.tenant_id, req.repo_id, &inserted_key);
                    let _ = sess.working_set.remove(&ws_key, "stale_async_compile_race");
                    let _ = sess
                        .prefix_index
                        .invalidate_repo_all(req.tenant_id, req.repo_id);
                    if self.config.persist_prefix_index {
                        persist_snap = Some(sess.prefix_index.snapshot_for_persist());
                    }
                    let hold_us = lock_start.elapsed().as_micros() as u64;
                    drop(sess);
                    self.record_session_lock_hold_us(hold_us);
                    rollback_standalone(true, standalone_rollback.take());
                    if let Some(snap) = persist_snap {
                        self.submit_persist_snapshot(snap);
                    }
                    return Err(quarantine_raced(newly_published, &artifact.page_ref));
                }
                if self.config.persist_prefix_index {
                    persist_snap = Some(sess.prefix_index.snapshot_for_persist());
                }
                let hold_us = lock_start.elapsed().as_micros() as u64;
                drop(sess);
                self.record_session_lock_hold_us(hold_us);
            }

            if let Some(snap) = persist_snap {
                self.submit_persist_snapshot(snap);
            }
        }

        Ok((artifact.format, artifact.page_ref))
    }

    fn record_session_lock_hold_us(&self, hold_us: u64) {
        if let Ok(mut state) = self.state.lock() {
            if hold_us > state.max_session_lock_hold_us {
                state.max_session_lock_hold_us = hold_us;
            }
        }
    }

    fn submit_persist_snapshot(&self, snapshot: PrefixKvCachePersistSnapshot) -> bool {
        if let Some(ref writer) = self.persist_writer {
            writer.submit(snapshot)
        } else {
            false
        }
    }

    fn worker_loop(self: Arc<Self>) {
        loop {
            let job = {
                let Ok(mut state) = self.state.lock() else {
                    return;
                };
                loop {
                    if state.shutdown {
                        state.in_flight_key = None;
                        self.idle_cv.notify_all();
                        return;
                    }
                    let blocked_by_turn = self.config.wait_for_idle_turn
                        && self.active_turns.load(Ordering::Acquire) > 0;
                    if !blocked_by_turn && !state.queue.is_empty() {
                        // Optional idle-grace delay after the last active turn ended:
                        // interruptible immediately if a new turn enters `enter_turn()` or on shutdown.
                        if self.config.idle_grace_ms > 0 {
                            if let Some(ended_at) = state.last_turn_ended_at {
                                let grace = Duration::from_millis(self.config.idle_grace_ms);
                                let elapsed = ended_at.elapsed();
                                if elapsed < grace {
                                    if state.last_deferred_turn_end != Some(ended_at) {
                                        state.last_deferred_turn_end = Some(ended_at);
                                        state.deferred_idle_grace =
                                            state.deferred_idle_grace.saturating_add(1);
                                    }
                                    let wait_dur = grace.saturating_sub(elapsed);
                                    state = match self.work_cv.wait_timeout(state, wait_dur) {
                                        Ok((g, _)) => g,
                                        Err(_) => return,
                                    };
                                    continue;
                                }
                            }
                        }
                        if let Some(next_job) = state.queue.pop_front() {
                            let dkey = compile_job_key(&next_job.req);
                            state.queued_keys.remove(&dkey);
                            if state
                                .effective_scope_epoch(next_job.req.tenant_id, next_job.req.repo_id)
                                != next_job.req.scope_epoch
                            {
                                state.discarded_stale_epoch =
                                    state.discarded_stale_epoch.saturating_add(1);
                                if state.is_idle() {
                                    self.idle_cv.notify_all();
                                }
                                continue;
                            }
                            state.in_flight_key = Some(dkey);
                            break next_job;
                        }
                    }
                    if state.is_idle() {
                        self.idle_cv.notify_all();
                    }
                    state = match self.work_cv.wait(state) {
                        Ok(g) => g,
                        Err(_) => return,
                    };
                }
            };
            let QueuedCompileJob {
                req,
                enqueued_disk_rev,
            } = job;

            let compile_res = catch_unwind(AssertUnwindSafe(|| self.compiler.compile_page(&req)));
            let outcome = match compile_res {
                Ok(Ok(artifact)) => self.publish_and_register(&req, enqueued_disk_rev, artifact),
                Ok(Err(err)) => Err(CompileRejectReason::Failed(err.to_string())),
                Err(_) => Err(CompileRejectReason::Failed("page compiler panicked".into())),
            };

            // Capture post-publish file stat snapshot outside `self.state` mutex so `enqueue()`
            // can fast-path large (`> 16 MiB`) unchanged pages without re-hashing gigabytes.
            let completed_stat = match &outcome {
                Ok((_, page_ref)) => self
                    .page_store
                    .as_ref()
                    .and_then(|ps| ps.stat_page_artifact(page_ref).ok()),
                Err(_) => None,
            };

            if let Ok(mut state) = self.state.lock() {
                let done_key = state.in_flight_key.take();
                match outcome {
                    Ok((fmt, page_ref)) => {
                        state.completed = state.completed.saturating_add(1);
                        match fmt {
                            CompiledPageFormat::MongrelKvV2 => {
                                state.completed_mkkv = state.completed_mkkv.saturating_add(1);
                            }
                            CompiledPageFormat::Mhsp => {
                                state.completed_mhsp = state.completed_mhsp.saturating_add(1);
                            }
                            CompiledPageFormat::Chsp => {
                                state.completed_chsp = state.completed_chsp.saturating_add(1);
                            }
                        }
                        state.last_compiled_format = Some(fmt);
                        state.last_published_page_ref = Some(page_ref.clone());
                        if let Some(k) = done_key {
                            state.record_completed(k, page_ref, completed_stat);
                        }
                    }
                    Err(CompileRejectReason::StaleEpoch) => {
                        state.discarded_stale_epoch = state.discarded_stale_epoch.saturating_add(1);
                    }
                    Err(CompileRejectReason::StaleEpochQuarantineFailed(reason)) => {
                        state.discarded_stale_epoch = state.discarded_stale_epoch.saturating_add(1);
                        state.failed = state.failed.saturating_add(1);
                        state.last_error = Some(reason);
                    }
                    Err(CompileRejectReason::Failed(reason)) => {
                        state.failed = state.failed.saturating_add(1);
                        state.last_error = Some(reason);
                    }
                }
                if state.is_idle() {
                    self.idle_cv.notify_all();
                }
            }
        }
    }
}

enum CompileRejectReason {
    StaleEpoch,
    StaleEpochQuarantineFailed(String),
    Failed(String),
}

/// RAII guard marking an active inference turn on the backend so `A1a` post-turn
/// compilation never fires concurrently with an active prefill/decode turn.
pub struct ActiveTurnGuard {
    inner: Arc<SchedulerInner>,
}

impl Drop for ActiveTurnGuard {
    fn drop(&mut self) {
        // Hold `state` mutex across `active_turns` decrement + `last_turn_ended_at` update so
        // the worker thread (which also inspects `active_turns` under `state`) can NEVER observe
        // `active_turns == 0` before `last_turn_ended_at` is recorded for the idle-grace window.
        if let Ok(mut guard) = self.inner.state.lock() {
            let prev = self.inner.active_turns.fetch_sub(1, Ordering::AcqRel);
            if prev == 1 {
                guard.last_turn_ended_at = Some(Instant::now());
                self.inner.work_cv.notify_one();
            }
        } else {
            self.inner.active_turns.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Bounded, deduplicated, fail-closed post-turn asynchronous page compilation scheduler.
///
/// Safe to share across pooled [`crate::runtime::MindfallRuntime`] instances via `Arc`.
pub struct AsyncPageCompileScheduler {
    inner: Arc<SchedulerInner>,
    worker: Mutex<Option<JoinHandle<()>>>,
    persist_worker: Mutex<Option<JoinHandle<()>>>,
}

impl AsyncPageCompileScheduler {
    /// Create a new post-turn async page compile scheduler.
    ///
    /// Spawns a single background worker (`max_inflight = 1`) only when `config.enabled == true`.
    pub fn new(
        config: AsyncPageCompileConfig,
        compiler: Arc<dyn PageCompiler>,
        store: Option<Arc<MindfallStore>>,
        page_store: Option<Arc<MemoryPageStore>>,
        kv_page_session: Option<Arc<Mutex<MongrelKvPageSession>>>,
    ) -> Result<Self> {
        Self::with_standalone_prefix_index(
            config,
            compiler,
            store,
            page_store,
            kv_page_session,
            None,
        )
    }

    /// Create a scheduler that also registers compiled pages into a standalone
    /// `PrefixKvCacheIndex` (in addition to `kv_page_session` if provided).
    pub fn with_standalone_prefix_index(
        config: AsyncPageCompileConfig,
        compiler: Arc<dyn PageCompiler>,
        store: Option<Arc<MindfallStore>>,
        page_store: Option<Arc<MemoryPageStore>>,
        kv_page_session: Option<Arc<Mutex<MongrelKvPageSession>>>,
        standalone_prefix_index: Option<Arc<Mutex<PrefixKvCacheIndex>>>,
    ) -> Result<Self> {
        config.validate()?;
        // Restart durability guard: if an untouched empty `kv_page_session` is attached
        // alongside a populated `page_store`, hydrate its `prefix_index` from disk so
        // publishing a new page after restart never wipes previously persisted index entries.
        let (session_writer_id, session_reconciled_disk_rev) =
            if let Some(ref sess_arc) = kv_page_session {
                let mut sess = sess_arc
                    .lock()
                    .map_err(|_| MindfallError::Runtime("kv_page_session mutex poisoned".into()))?;
                if let Some(ref ps) = page_store {
                    let stats = sess.prefix_index.stats();
                    if sess.prefix_index.is_empty()
                        && sess.prefix_index.persist_generation() == 0
                        && stats.hits == 0
                        && stats.misses == 0
                        && stats.invalidations == 0
                    {
                        let loaded = PrefixKvCacheIndex::load_from_store(ps)?;
                        if !loaded.is_empty() || loaded.base_disk_revision() > 0 {
                            sess.prefix_index = loaded;
                        }
                    }
                }
                (
                    sess.prefix_index.writer_id(),
                    sess.prefix_index.reconciled_disk_revision(),
                )
            } else {
                (0, 0)
            };
        let (standalone_writer_id, standalone_reconciled_disk_rev) =
            if let Some(ref idx_arc) = standalone_prefix_index {
                let mut idx = idx_arc
                    .lock()
                    .map_err(|_| MindfallError::Runtime("prefix_index mutex poisoned".into()))?;
                if let Some(ref ps) = page_store {
                    let stats = idx.stats();
                    if idx.is_empty()
                        && idx.persist_generation() == 0
                        && stats.hits == 0
                        && stats.misses == 0
                        && stats.invalidations == 0
                    {
                        let loaded = PrefixKvCacheIndex::load_from_store(ps)?;
                        if !loaded.is_empty() || loaded.base_disk_revision() > 0 {
                            *idx = loaded;
                        }
                    }
                }
                (idx.writer_id(), idx.reconciled_disk_revision())
            } else {
                (0, 0)
            };
        let enabled = config.enabled;
        let (persist_writer, persist_handle) = if enabled && config.persist_prefix_index {
            if let Some(ref ps) = page_store {
                let (w, h) = PrefixIndexPersistWriter::spawn(Arc::clone(ps))?;
                (Some(w), Some(h))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        let inner = Arc::new(SchedulerInner {
            config,
            compiler,
            store,
            page_store,
            kv_page_session,
            standalone_prefix_index,
            persist_writer,
            session_writer_id,
            session_reconciled_disk_rev: AtomicU64::new(session_reconciled_disk_rev),
            standalone_writer_id,
            standalone_reconciled_disk_rev: AtomicU64::new(standalone_reconciled_disk_rev),
            quarantine_failures: AtomicU64::new(0),
            after_publish_hook: Mutex::new(None),
            state: Mutex::new(SchedulerState::new()),
            work_cv: Condvar::new(),
            idle_cv: Condvar::new(),
            active_turns: AtomicUsize::new(0),
        });
        let handle = if enabled {
            let worker_inner = Arc::clone(&inner);
            let h = thread::Builder::new()
                .name("mindfall-async-page-compile".into())
                .spawn(move || worker_inner.worker_loop())
                .map_err(|e| {
                    if let Some(ref pw) = inner.persist_writer {
                        pw.signal_shutdown();
                    }
                    MindfallError::Runtime(format!("spawn async page compile worker failed: {e}"))
                })?;
            Some(h)
        } else {
            None
        };
        Ok(Self {
            inner,
            worker: Mutex::new(handle),
            persist_worker: Mutex::new(persist_handle),
        })
    }

    pub fn config(&self) -> &AsyncPageCompileConfig {
        &self.inner.config
    }

    pub fn is_enabled(&self) -> bool {
        self.inner.config.enabled
    }

    /// Mark an inference turn as active on this backend until the returned guard is dropped.
    pub fn enter_turn(&self) -> ActiveTurnGuard {
        let prev = self.inner.active_turns.fetch_add(1, Ordering::AcqRel);
        if prev == 0 && self.inner.config.idle_grace_ms > 0 {
            // Wake worker immediately if it is sleeping in idle-grace wait so it resets cleanly.
            if let Ok(_guard) = self.inner.state.lock() {
                self.inner.work_cv.notify_one();
            }
        }
        ActiveTurnGuard {
            inner: Arc::clone(&self.inner),
        }
    }

    /// Current effective scope epoch for `(tenant_id, repo_id)`.
    pub fn scope_epoch(&self, tenant_id: i64, repo_id: i64) -> u64 {
        self.inner
            .state
            .lock()
            .map(|s| s.effective_scope_epoch(tenant_id, repo_id))
            .unwrap_or(0)
    }

    /// Bump the scope epoch for `(tenant_id, repo_id)` so any queued or in-flight compile
    /// captured before this mutation is discarded fail-closed.
    pub fn bump_scope_epoch(&self, tenant_id: i64, repo_id: i64) -> u64 {
        let Ok(mut state) = self.inner.state.lock() else {
            return 0;
        };
        state.bump_scope(tenant_id, repo_id)
    }

    /// Bump the scope epoch across all repositories belonging to `tenant_id`.
    pub fn bump_tenant_scope_epoch(&self, tenant_id: i64) -> u64 {
        let Ok(mut state) = self.inner.state.lock() else {
            return 0;
        };
        state.bump_tenant(tenant_id)
    }

    /// Bump the global scope epoch across all tenants and repositories.
    pub fn bump_global_scope_epoch(&self) -> u64 {
        let Ok(mut state) = self.inner.state.lock() else {
            return 0;
        };
        state.bump_global()
    }

    /// Enqueue a novel evidence bundle for post-turn background page compilation.
    ///
    /// Non-blocking: never waits on compilation I/O or GPU work.
    pub fn enqueue(&self, req: AsyncPageCompileRequest) -> AsyncCompileEnqueueOutcome {
        if !self.inner.config.enabled {
            return AsyncCompileEnqueueOutcome::DisabledOrShutdown;
        }
        if req.tenant_id <= 0 || req.repo_id <= 0 {
            return AsyncCompileEnqueueOutcome::RejectedStaleOrInvalid(format!(
                "invalid scope ({}, {})",
                req.tenant_id, req.repo_id
            ));
        }
        if req.prefix_key.is_empty() || req.evidence_items.is_empty() {
            return AsyncCompileEnqueueOutcome::RejectedStaleOrInvalid(
                "empty prefix_key or evidence_items".into(),
            );
        }

        let enqueued_disk_rev = if self.inner.store.is_none() {
            self.inner
                .page_store
                .as_ref()
                .map(|ps| ps.current_prefix_index_disk_revision())
                .unwrap_or(0)
        } else {
            0
        };
        let dkey = compile_job_key(&req);
        let mut verified_probe: Option<(String, Option<PageArtifactStatSnapshot>)> = None;
        let mut probes = 0usize;
        let mut state = loop {
            let Ok(mut state) = self.inner.state.lock() else {
                return AsyncCompileEnqueueOutcome::DisabledOrShutdown;
            };
            if state.shutdown {
                return AsyncCompileEnqueueOutcome::DisabledOrShutdown;
            }
            let current_ep = state.effective_scope_epoch(req.tenant_id, req.repo_id);
            if req.scope_epoch != current_ep {
                state.discarded_stale_epoch = state.discarded_stale_epoch.saturating_add(1);
                return AsyncCompileEnqueueOutcome::RejectedStaleOrInvalid(format!(
                    "stale scope_epoch {} != current {current_ep}",
                    req.scope_epoch
                ));
            }
            if state.queued_keys.contains(&dkey) || state.in_flight_key.as_ref() == Some(&dkey) {
                state.deduped = state.deduped.saturating_add(1);
                return AsyncCompileEnqueueOutcome::Deduped;
            }
            if let Some(completed_entry) = state.completed_keys.get(&dkey).cloned() {
                let Some(ref ps) = self.inner.page_store else {
                    state.deduped = state.deduped.saturating_add(1);
                    return AsyncCompileEnqueueOutcome::Deduped;
                };
                if let Some((ref probed_ref, ref intact_stat)) = verified_probe {
                    if probed_ref == &completed_entry.page_ref {
                        if let Some(fresh_stat) = *intact_stat {
                            if let Some(slot) = state.completed_keys.get_mut(&dkey) {
                                slot.stat_snapshot = Some(fresh_stat);
                            }
                            state.deduped = state.deduped.saturating_add(1);
                            return AsyncCompileEnqueueOutcome::Deduped;
                        }
                        state.invalidate_completed_key(&dkey);
                        break state;
                    }
                }
                if probes >= 3 {
                    state.invalidate_completed_key(&dkey);
                    break state;
                }
                // Release global scheduler mutex BEFORE O(1)-RAM on-disk verification
                // (stat-cached header check for >16 MiB pages; streaming 64 KiB SHA-256 +
                // header/metadata cross-check for <=16 MiB or stat-changed pages), then
                // reacquire and revalidate shutdown, epoch, queue, in-flight, and dedup state.
                drop(state);
                let hmac_bytes = self
                    .inner
                    .config
                    .page_hmac_key
                    .as_ref()
                    .map(|k| k.as_bytes());
                match ps.verify_completed_page(
                    &completed_entry.page_ref,
                    completed_entry.stat_snapshot.as_ref(),
                    hmac_bytes,
                ) {
                    CompletedPageProbe::Intact { manifest, stat } => {
                        let compatible = manifest_matches_compile_request(&manifest, &req);
                        verified_probe =
                            Some((completed_entry.page_ref, compatible.then_some(stat)));
                        probes += 1;
                        continue;
                    }
                    CompletedPageProbe::CorruptOrIncomplete => {
                        verified_probe = Some((completed_entry.page_ref, None));
                        probes += 1;
                        continue;
                    }
                    CompletedPageProbe::NonDestructiveError(msg) => {
                        if let Ok(mut st) = self.inner.state.lock() {
                            st.failed = st.failed.saturating_add(1);
                            st.last_error = Some(msg.clone());
                        }
                        return AsyncCompileEnqueueOutcome::RejectedStaleOrInvalid(msg);
                    }
                }
            }
            break state;
        };

        // Optional N-hit selective admission (`min_evidence_hits > 1`): admit a novel bundle
        // into the compile queue only once it has been requested at least `min_evidence_hits`
        // times within the current scope epoch, eliminating wasted compiles on one-off queries.
        if self.inner.config.min_evidence_hits > 1 {
            let seen = state.record_evidence_hit(&dkey);
            let required = self.inner.config.min_evidence_hits;
            if seen < required {
                state.skipped_below_min_hits = state.skipped_below_min_hits.saturating_add(1);
                return AsyncCompileEnqueueOutcome::SkippedBelowMinHits { seen, required };
            }
        }

        if state.queue.len() >= self.inner.config.max_queue_len {
            state.reclaim_stale_slots();
        }
        if state.queue.len() >= self.inner.config.max_queue_len {
            if self.inner.config.drop_oldest_on_full {
                if let Some(evicted) = state.queue.pop_front() {
                    state.queued_keys.remove(&compile_job_key(&evicted.req));
                }
                state.dropped_queue_full = state.dropped_queue_full.saturating_add(1);
            } else {
                state.dropped_queue_full = state.dropped_queue_full.saturating_add(1);
                return AsyncCompileEnqueueOutcome::DroppedQueueFull;
            }
        }

        state.queued_keys.insert(dkey);
        state.queue.push_back(QueuedCompileJob {
            req,
            enqueued_disk_rev,
        });
        state.enqueued = state.enqueued.saturating_add(1);
        self.inner.work_cv.notify_one();
        AsyncCompileEnqueueOutcome::Enqueued
    }

    /// Invalidate any cached completed-job deduplication entries associated with `page_ref`
    /// (for example after an artifact is removed, corrupted, or fails reuse validation) so
    /// subsequent turns can recover by recompiling cleanly.
    pub fn invalidate_completed_page_ref(&self, page_ref: &str) -> usize {
        let Ok(mut state) = self.inner.state.lock() else {
            return 0;
        };
        state.invalidate_completed_page_ref(page_ref)
    }

    /// Record an enqueue-time prevalidation failure (e.g., failed invalidation-outbox lookup)
    /// in scheduler telemetry so fail-closed skips are never silent.
    pub fn record_enqueue_rejection(&self, reason: impl Into<String>) {
        if let Ok(mut state) = self.inner.state.lock() {
            state.failed = state.failed.saturating_add(1);
            state.last_error = Some(reason.into());
        }
    }

    /// Install an optional callback invoked immediately after a newly published artifact
    /// finishes `stage_and_publish` and before the post-publish epoch check (primarily for
    /// deterministic publication-boundary concurrency verification).
    #[doc(hidden)]
    pub fn set_after_publish_hook(&self, hook: Option<AfterPublishHook>) {
        if let Ok(mut guard) = self.inner.after_publish_hook.lock() {
            *guard = hook;
        }
    }

    /// Most recent background compilation error message, if any.
    pub fn last_error(&self) -> Option<String> {
        self.inner
            .state
            .lock()
            .ok()
            .and_then(|s| s.last_error.clone())
    }

    /// Most recently published page reference, if any.
    pub fn last_published_page_ref(&self) -> Option<String> {
        self.inner
            .state
            .lock()
            .ok()
            .and_then(|s| s.last_published_page_ref.clone())
    }

    /// Wire format of the most recently completed page artifact, if any.
    pub fn last_compiled_format(&self) -> Option<CompiledPageFormat> {
        self.inner
            .state
            .lock()
            .ok()
            .and_then(|s| s.last_compiled_format)
    }

    /// Whether a background generation-ordered prefix-index persistence writer is active.
    pub fn has_persist_writer(&self) -> bool {
        self.inner.persist_writer.is_some()
    }

    /// Submit an off-lock, generation-tagged `PrefixKvCachePersistSnapshot` to the background
    /// persistence writer (strictly ignoring snapshots with generation <= latest submitted).
    pub fn submit_prefix_index_snapshot(&self, snapshot: PrefixKvCachePersistSnapshot) -> bool {
        self.inner.submit_persist_snapshot(snapshot)
    }

    /// Invalidate entries referencing any memory ID in `memory_ids` for `tenant_id` in the
    /// scheduler's attached `standalone_prefix_index` (e.g. multi-slot prewarm mode where
    /// `kv_page_session` is `None`), and persist the post-invalidation snapshot when
    /// `standalone_prefix_index` owns persistence.
    pub fn invalidate_standalone_memories(
        &self,
        tenant_id: i64,
        memory_ids: &[i64],
    ) -> Result<usize> {
        if tenant_id <= 0 || memory_ids.is_empty() {
            return Ok(0);
        }
        let Some(ref idx_arc) = self.inner.standalone_prefix_index else {
            return Ok(0);
        };
        let (evicted, persist_snap) = {
            let mut idx = idx_arc
                .lock()
                .map_err(|_| MindfallError::Runtime("prefix_index mutex poisoned".into()))?;
            let mut total = 0usize;
            for &mid in memory_ids {
                total = total.saturating_add(idx.invalidate_memory_revision(tenant_id, mid, None));
            }
            let snap = if total > 0
                && self.inner.config.persist_prefix_index
                && self.inner.kv_page_session.is_none()
            {
                Some(idx.snapshot_for_persist())
            } else {
                None
            };
            (total, snap)
        };
        if let Some(snap) = persist_snap {
            if self.inner.persist_writer.is_some() {
                let _ = self.inner.submit_persist_snapshot(snap);
            } else if let Some(ref ps) = self.inner.page_store {
                if ps
                    .root()
                    .join(crate::memory_page::PREFIX_KV_INDEX_FILENAME)
                    .is_file()
                {
                    let _ = PrefixKvCacheIndex::save_snapshot_to_store(&snap, ps)?;
                }
            }
        }
        Ok(evicted)
    }

    /// Wait until all queued and in-flight prefix-index persistence writes finish.
    pub fn wait_for_persist_idle(&self, timeout: Duration) -> bool {
        match self.inner.persist_writer {
            Some(ref pw) => pw.wait_for_idle(timeout),
            None => true,
        }
    }

    /// Most recent prefix-index persistence error message, if any.
    pub fn last_persist_error(&self) -> Option<String> {
        self.inner
            .persist_writer
            .as_ref()
            .and_then(|pw| pw.stats().4)
    }

    /// Highest `PrefixKvCacheIndex` mutation generation durably written to disk so far.
    pub fn last_persisted_generation(&self) -> u64 {
        self.inner
            .persist_writer
            .as_ref()
            .map(|pw| pw.stats().3)
            .unwrap_or(0)
    }

    /// Snapshot current scheduler counters and state.
    pub fn telemetry(&self) -> AsyncCompileTelemetry {
        let Ok(state) = self.inner.state.lock() else {
            return AsyncCompileTelemetry {
                quarantine_failures: self.inner.quarantine_failures.load(Ordering::Acquire),
                ..AsyncCompileTelemetry::default()
            };
        };
        let quarantine_failures = self.inner.quarantine_failures.load(Ordering::Acquire);
        let (persist_writes, persist_bytes_written, persist_failures, _, _) = self
            .inner
            .persist_writer
            .as_ref()
            .map(|pw| pw.stats())
            .unwrap_or((0, 0, 0, 0, None));
        AsyncCompileTelemetry {
            enqueued: state.enqueued,
            deduped: state.deduped,
            completed: state.completed,
            completed_mkkv: state.completed_mkkv,
            completed_mhsp: state.completed_mhsp,
            completed_chsp: state.completed_chsp,
            discarded_stale_epoch: state.discarded_stale_epoch,
            quarantine_failures,
            failed: state.failed,
            dropped_queue_full: state.dropped_queue_full,
            pending_queue_len: state.queue.len(),
            in_flight: usize::from(state.in_flight_key.is_some()),
            current_scope_epoch: state.epoch_seq,
            persist_writes,
            persist_bytes_written,
            persist_failures,
            max_session_lock_hold_us: state.max_session_lock_hold_us,
            skipped_below_min_hits: state.skipped_below_min_hits,
            deferred_idle_grace: state.deferred_idle_grace,
        }
    }

    /// Wait until all queued and in-flight compile jobs AND off-lock prefix-index persistence
    /// writes finish, or until `timeout` elapses. Returns `true` if idle was reached before `timeout`.
    pub fn wait_for_idle(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let compile_idle = {
            let Ok(mut state) = self.inner.state.lock() else {
                return false;
            };
            while !state.is_idle() && !state.shutdown {
                let now = Instant::now();
                if now >= deadline {
                    return false;
                }
                let wait_dur = deadline.saturating_duration_since(now);
                match self.inner.idle_cv.wait_timeout(state, wait_dur) {
                    Ok((g, res)) => {
                        state = g;
                        if !state.is_idle() && res.timed_out() {
                            return false;
                        }
                    }
                    Err(_) => return false,
                }
            }
            state.is_idle()
        };
        if !compile_idle {
            return false;
        }
        if let Some(ref pw) = self.inner.persist_writer {
            let remaining = deadline.saturating_duration_since(Instant::now());
            return pw.wait_for_idle(remaining);
        }
        true
    }

    /// Signal the background worker to stop, join it, and then drain & join the persistence
    /// writer cleanly so the latest registered generation is durably flushed (idempotent).
    pub fn shutdown(&self) {
        if let Ok(mut state) = self.inner.state.lock() {
            state.shutdown = true;
            self.inner.work_cv.notify_all();
            self.inner.idle_cv.notify_all();
        }
        if let Ok(mut guard) = self.worker.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
        if let Some(ref pw) = self.inner.persist_writer {
            pw.signal_shutdown();
        }
        if let Ok(mut guard) = self.persist_worker.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for AsyncPageCompileScheduler {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn manifests_share_immutable_identity(
    existing: &MemoryPageManifest,
    candidate: &MemoryPageManifest,
) -> bool {
    let opt_hex_ct_eq = |a: Option<&str>, b: Option<&str>| -> bool {
        match (a, b) {
            (Some(x), Some(y)) => crate::ledger::constant_time_eq(
                x.to_ascii_lowercase().as_bytes(),
                y.to_ascii_lowercase().as_bytes(),
            ),
            (None, None) => true,
            _ => false,
        }
    };
    existing.payload_reference == candidate.payload_reference
        && existing.manifest_schema == candidate.manifest_schema
        && existing.principal_scope == candidate.principal_scope
        && existing.policy_generation == candidate.policy_generation
        && existing.memory_id == candidate.memory_id
        && existing.revision_id == candidate.revision_id
        && existing.valid_from_ts == candidate.valid_from_ts
        && existing.valid_to_ts == candidate.valid_to_ts
        && existing.representation_kind == candidate.representation_kind
        && existing.model_fingerprint == candidate.model_fingerprint
        && existing.tokenizer_fingerprint == candidate.tokenizer_fingerprint
        && existing.adapter_fingerprint == candidate.adapter_fingerprint
        && existing.layer_set == candidate.layer_set
        && existing.shape == candidate.shape
        && existing.dtype == candidate.dtype
        && existing.quantization == candidate.quantization
        && existing.position_contract == candidate.position_contract
        && existing.system_prompt_sha256 == candidate.system_prompt_sha256
        && existing.separator == candidate.separator
        && existing.family == candidate.family
        && existing.enable_thinking == candidate.enable_thinking
        && existing.n_pos == candidate.n_pos
        && existing.tmax == candidate.tmax
        && existing.captured_token_origin == candidate.captured_token_origin
        && opt_hex_ct_eq(
            existing.media_digest.as_deref(),
            candidate.media_digest.as_deref(),
        )
        && existing.mrope_delta == candidate.mrope_delta
        && existing.mrope_sec == candidate.mrope_sec
        && existing.next_image_idx == candidate.next_image_idx
        && opt_hex_ct_eq(
            existing.mmproj_fingerprint.as_deref(),
            candidate.mmproj_fingerprint.as_deref(),
        )
        && existing.prefix_token_sha256 == candidate.prefix_token_sha256
        && existing.ordered_revisions == candidate.ordered_revisions
        && existing.constituent_memory_ids == candidate.constituent_memory_ids
        && existing.content_hash == candidate.content_hash
        && existing.checksum == candidate.checksum
}

fn decode_base64_rfc4648_bounded(input: &str, max_decoded_bytes: usize) -> Result<Vec<u8>> {
    let raw_bytes = input.as_bytes();
    let has_ws = raw_bytes.iter().any(|b| b.is_ascii_whitespace());
    let owned_clean: Vec<u8>;
    let clean: &[u8] = if has_ws {
        owned_clean = raw_bytes
            .iter()
            .copied()
            .filter(|b| !b.is_ascii_whitespace())
            .collect();
        &owned_clean
    } else {
        raw_bytes
    };
    if !clean.len().is_multiple_of(4) {
        return Err(MindfallError::Validation(
            "invalid base64 length in async compile response".into(),
        ));
    }
    let padding = if clean.ends_with(b"==") {
        2
    } else if clean.ends_with(b"=") {
        1
    } else {
        0
    };
    let expected_len = (clean.len() / 4)
        .checked_mul(3)
        .and_then(|v| v.checked_sub(padding))
        .ok_or_else(|| MindfallError::Validation("base64 decoded size overflow".into()))?;
    if expected_len > max_decoded_bytes {
        return Err(MindfallError::Validation(format!(
            "base64 decoded payload ({expected_len} B) exceeds maximum allowed limit ({max_decoded_bytes} B)"
        )));
    }
    let decode_val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(expected_len);
    let (chunks, _) = clean.as_chunks::<4>();
    for (ci, chunk) in chunks.iter().enumerate() {
        let is_last = (ci + 1) * 4 == clean.len();
        let a = decode_val(chunk[0]).ok_or_else(|| {
            MindfallError::Validation("invalid base64 character in async compile response".into())
        })?;
        let b = decode_val(chunk[1]).ok_or_else(|| {
            MindfallError::Validation("invalid base64 character in async compile response".into())
        })?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] == b'=' {
            if !is_last || chunk[3] != b'=' {
                return Err(MindfallError::Validation(
                    "malformed base64 padding in async compile response".into(),
                ));
            }
            break;
        }
        let c = decode_val(chunk[2]).ok_or_else(|| {
            MindfallError::Validation("invalid base64 character in async compile response".into())
        })?;
        out.push((b << 4) | (c >> 2));
        if chunk[3] == b'=' {
            if !is_last {
                return Err(MindfallError::Validation(
                    "malformed base64 padding in async compile response".into(),
                ));
            }
            break;
        }
        let d = decode_val(chunk[3]).ok_or_else(|| {
            MindfallError::Validation("invalid base64 character in async compile response".into())
        })?;
        out.push((c << 6) | d);
    }
    Ok(out)
}

#[cfg(test)]
mod v8_tests {
    use super::*;

    #[test]
    fn quarantine_failures_atomic_remains_visible_when_state_mutex_poisoned() {
        struct NoopCompiler;
        impl PageCompiler for NoopCompiler {
            fn compile_page(&self, _req: &AsyncPageCompileRequest) -> Result<CompiledPageArtifact> {
                Err(MindfallError::Runtime("unused".into()))
            }
        }
        let sched = AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: false,
                ..Default::default()
            },
            Arc::new(NoopCompiler),
            None,
            None,
            None,
        )
        .unwrap();
        sched
            .inner
            .quarantine_failures
            .fetch_add(1, Ordering::AcqRel);
        let inner = Arc::clone(&sched.inner);
        let _ = std::thread::spawn(move || {
            let _g = inner.state.lock().unwrap();
            panic!("poison scheduler state mutex");
        })
        .join();
        assert!(sched.inner.state.lock().is_err());
        assert_eq!(
            sched.telemetry().quarantine_failures,
            1,
            "telemetry().quarantine_failures must remain visible via AtomicU64 even when state mutex is poisoned"
        );
    }
}
