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
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::error::{MindfallError, Result};
use crate::memory_page::{
    compute_combined_checksum, decode_mongrel_kv_blob, sha256_bytes_hex,
    verify_manifest_and_mongrel_kv_blob, MemoryPageManifest, MemoryPageStore, MongrelKvPageSession,
    MongrelKvPrefixKeyInput, PagePayload, PageTransport, PrefixKvCacheIndex,
    PrefixObservationClass, MAX_MONGREL_KV_BLOB_BYTES, MONGREL_KV_VERSION_V2,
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
        })
    }

    /// Canonical deduplication key `(tenant_id, repo_id, prefix_key)`.
    pub fn dedup_key(&self) -> (i64, i64, String) {
        (self.tenant_id, self.repo_id, self.prefix_key.clone())
    }
}

/// Verified compiled page artifact returned by a [`PageCompiler`].
#[derive(Debug, Clone)]
pub struct CompiledPageArtifact {
    pub page_ref: String,
    pub manifest: MemoryPageManifest,
    pub payload: PagePayload,
    pub prefix_key_input: MongrelKvPrefixKeyInput,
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
            page_ref,
            manifest,
            payload,
            prefix_key_input,
            n_tokens,
            blob_bytes,
            observation_class: PrefixObservationClass::PersistentWorkspace,
        })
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
        let body = serde_json::json!({
            "tenant_id": request.tenant_id,
            "repo_id": request.repo_id,
            "scope_epoch": request.scope_epoch,
            "policy_generation": request.policy_generation,
            "prefix_key": request.prefix_key,
            "evidence_sha256": request.evidence_sha256,
            "evidence_text": request.evidence_text,
            "memory_ids": request.evidence_items.iter().map(|i| i.memory_id).collect::<Vec<_>>(),
            "model_fingerprint": request.model_fingerprint,
            "tokenizer_fingerprint": request.tokenizer_fingerprint,
            "adapter_fingerprint": request.adapter_fingerprint,
        })
        .to_string();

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

        // Bound response read to 256 MiB + 1 MiB header/base64 headroom (base64 expands 4/3).
        let max_resp_bytes = (MAX_MONGREL_KV_BLOB_BYTES / 3 * 4) + 1024 * 1024;
        let mut resp = Vec::new();
        let mut limited = stream.take((max_resp_bytes as u64).saturating_add(1));
        limited
            .read_to_end(&mut resp)
            .map_err(|e| MindfallError::Runtime(format!("async compile HTTP read failed: {e}")))?;
        if resp.len() > max_resp_bytes {
            return Err(MindfallError::Validation(
                "async compile HTTP response exceeded maximum allowed size".into(),
            ));
        }

        let sep = resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .ok_or_else(|| {
                MindfallError::Runtime("malformed HTTP response from async compile endpoint".into())
            })?;
        let head = std::str::from_utf8(&resp[..sep]).map_err(|_| {
            MindfallError::Runtime("non-UTF8 HTTP header from async compile endpoint".into())
        })?;
        let status_line = head.lines().next().unwrap_or_default();
        let status_code: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let resp_body = &resp[sep + 4..];
        if !(200..300).contains(&status_code) {
            let preview = String::from_utf8_lossy(&resp_body[..resp_body.len().min(256)]);
            return Err(MindfallError::Runtime(format!(
                "async compile HTTP error {status_code}: {preview}"
            )));
        }

        let mut is_binary = false;
        let mut hdr_page_ref: Option<String> = None;
        for line in head.lines().skip(1) {
            if let Some((k, v)) = line.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                let vt = v.trim();
                if kl == "content-type"
                    && vt
                        .to_ascii_lowercase()
                        .starts_with("application/octet-stream")
                {
                    is_binary = true;
                } else if kl == "x-mindfall-page-ref" && !vt.is_empty() {
                    hdr_page_ref = Some(vt.to_string());
                }
            }
        }

        let default_ref = format!(
            "async_t{}_r{}_{}",
            request.tenant_id,
            request.repo_id,
            &request.prefix_key[..request.prefix_key.len().min(16)]
        );
        if is_binary {
            let tok_fp = request
                .tokenizer_fingerprint
                .clone()
                .unwrap_or_else(|| self.default_tokenizer_fp.clone());
            let model_fp = request
                .model_fingerprint
                .clone()
                .unwrap_or_else(|| self.default_model_fp.clone());
            let adapter_fp = request
                .adapter_fingerprint
                .clone()
                .or_else(|| self.default_adapter_fp.clone());
            return CompiledPageArtifact::from_mongrel_kv_v2(
                request,
                hdr_page_ref.unwrap_or(default_ref),
                resp_body.to_vec(),
                tok_fp,
                model_fp,
                adapter_fp,
                "zero_based_v1",
                self.hmac_key.as_ref(),
            );
        }

        let parsed: serde_json::Value = serde_json::from_slice(resp_body)?;
        let b64 = parsed
            .get("mongrel_kv_v2_b64")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                MindfallError::Validation(
                    "async compile JSON response missing 'mongrel_kv_v2_b64'".into(),
                )
            })?;
        let raw_blob = decode_base64_rfc4648(b64)?;
        let page_ref = parsed
            .get("page_ref")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .or(hdr_page_ref)
            .unwrap_or(default_ref);
        let tok_fp = parsed
            .get("tokenizer_fingerprint")
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
            .or_else(|| request.tokenizer_fingerprint.clone())
            .unwrap_or_else(|| self.default_tokenizer_fp.clone());
        let model_fp = parsed
            .get("model_fingerprint")
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
            .or_else(|| request.model_fingerprint.clone())
            .unwrap_or_else(|| self.default_model_fp.clone());
        let adapter_fp = parsed
            .get("adapter_fingerprint")
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
            .or_else(|| request.adapter_fingerprint.clone())
            .or_else(|| self.default_adapter_fp.clone());
        let pos_contract = parsed
            .get("position_contract")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("zero_based_v1");

        CompiledPageArtifact::from_mongrel_kv_v2(
            request,
            page_ref,
            raw_blob,
            tok_fp,
            model_fp,
            adapter_fp,
            pos_contract,
            self.hmac_key.as_ref(),
        )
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
}

/// Live telemetry snapshot for [`AsyncPageCompileScheduler`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncCompileTelemetry {
    pub enqueued: u64,
    pub deduped: u64,
    pub completed: u64,
    pub discarded_stale_epoch: u64,
    pub failed: u64,
    pub dropped_queue_full: u64,
    pub pending_queue_len: usize,
    pub in_flight: usize,
    pub current_scope_epoch: u64,
}

#[derive(Debug)]
struct SchedulerState {
    queue: VecDeque<AsyncPageCompileRequest>,
    queued_keys: HashSet<(i64, i64, String)>,
    in_flight_key: Option<(i64, i64, String)>,
    shutdown: bool,
    epoch_seq: u64,
    global_epoch: u64,
    tenant_epochs: HashMap<i64, u64>,
    scope_epochs: BTreeMap<(i64, i64), u64>,
    enqueued: u64,
    deduped: u64,
    completed: u64,
    discarded_stale_epoch: u64,
    failed: u64,
    dropped_queue_full: u64,
    last_error: Option<String>,
}

impl SchedulerState {
    fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            queued_keys: HashSet::new(),
            in_flight_key: None,
            shutdown: false,
            epoch_seq: 1,
            global_epoch: 1,
            tenant_epochs: HashMap::new(),
            scope_epochs: BTreeMap::new(),
            enqueued: 0,
            deduped: 0,
            completed: 0,
            discarded_stale_epoch: 0,
            failed: 0,
            dropped_queue_full: 0,
            last_error: None,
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

    fn bump_scope(&mut self, tenant_id: i64, repo_id: i64) -> u64 {
        let next = self.next_epoch();
        self.scope_epochs.insert((tenant_id, repo_id), next);
        next
    }

    fn bump_tenant(&mut self, tenant_id: i64) -> u64 {
        let next = self.next_epoch();
        self.tenant_epochs.insert(tenant_id, next);
        next
    }

    fn bump_global(&mut self) -> u64 {
        let next = self.next_epoch();
        self.global_epoch = next;
        next
    }

    fn is_idle(&self) -> bool {
        self.queue.is_empty() && self.in_flight_key.is_none()
    }
}

struct SchedulerInner {
    config: AsyncPageCompileConfig,
    compiler: Arc<dyn PageCompiler>,
    store: Option<Arc<MindfallStore>>,
    page_store: Option<Arc<MemoryPageStore>>,
    kv_page_session: Option<Arc<Mutex<MongrelKvPageSession>>>,
    standalone_prefix_index: Option<Arc<Mutex<PrefixKvCacheIndex>>>,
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
        if artifact.prefix_key_input.tenant_id != req.tenant_id
            || artifact.prefix_key_input.repo_id != req.repo_id
        {
            return Err(CompileRejectReason::Failed(format!(
                "compiled prefix_key_input scope ({}, {}) != request ({}, {})",
                artifact.prefix_key_input.tenant_id,
                artifact.prefix_key_input.repo_id,
                req.tenant_id,
                req.repo_id
            )));
        }
        if artifact.manifest.payload_reference != artifact.page_ref {
            return Err(CompileRejectReason::Failed(format!(
                "compiled manifest payload_reference '{}' != page_ref '{}'",
                artifact.manifest.payload_reference, artifact.page_ref
            )));
        }

        // Verify every declared constituent belongs to the authorized request items.
        let allowed_ids: HashSet<i64> = req.evidence_items.iter().map(|i| i.memory_id).collect();
        let declared_ids = artifact
            .manifest
            .resolve_constituent_memory_ids(&[], &[])
            .map_err(|e| CompileRejectReason::Failed(e.to_string()))?;
        if declared_ids.is_empty() || declared_ids.iter().any(|id| !allowed_ids.contains(id)) {
            return Err(CompileRejectReason::Failed(
                "compiled page constituent_memory_ids do not match authorized request items".into(),
            ));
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

        // Verify raw content_hash, combined checksum, and MongrelKV wire validity.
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
        verify_manifest_and_mongrel_kv_blob(
            &artifact.manifest,
            artifact.payload.latent_blob.as_deref(),
        )
        .map_err(|e| CompileRejectReason::Failed(e.to_string()))?;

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
        mut artifact: CompiledPageArtifact,
    ) -> std::result::Result<(), CompileRejectReason> {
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

        // Publish immutable artifact atomically into MemoryPageStore (idempotent if identical ref exists).
        if let Some(ref page_store) = self.page_store {
            match page_store.stage_and_publish(&artifact.manifest, &artifact.payload) {
                Ok(()) => {}
                Err(MindfallError::Validation(msg)) if msg.contains("already exists") => {
                    let (existing_manifest, _) = page_store
                        .load_verified(
                            &artifact.page_ref,
                            &artifact.manifest.tokenizer_fingerprint,
                            &artifact.manifest.model_fingerprint,
                            PageTransport::Latent,
                        )
                        .map_err(|e| CompileRejectReason::Failed(e.to_string()))?;
                    if existing_manifest.checksum != artifact.manifest.checksum {
                        return Err(CompileRejectReason::Failed(format!(
                            "conflicting existing page_ref '{}': {msg}",
                            artifact.page_ref
                        )));
                    }
                }
                Err(e) => return Err(CompileRejectReason::Failed(e.to_string())),
            }
        }

        // Check epoch again before registering into live session / prefix index.
        {
            let guard = self
                .state
                .lock()
                .map_err(|_| CompileRejectReason::Failed("scheduler mutex poisoned".into()))?;
            if guard.effective_scope_epoch(req.tenant_id, req.repo_id) != req.scope_epoch {
                return Err(CompileRejectReason::StaleEpoch);
            }
        }

        // Register into attached MongrelKvPageSession (prefix_index + working_set).
        if let Some(ref session_arc) = self.kv_page_session {
            let mut sess = session_arc.lock().map_err(|_| {
                CompileRejectReason::Failed("kv_page_session mutex poisoned".into())
            })?;
            let mut ws = std::mem::replace(
                &mut sess.working_set,
                crate::working_set::WorkingSetController::new(
                    crate::working_set::WorkingSetBudget::default(),
                ),
            );
            let ins_res = sess.prefix_index.insert_with_class(
                &artifact.prefix_key_input,
                &artifact.page_ref,
                artifact.blob_bytes,
                artifact.n_tokens,
                artifact.observation_class,
                Some(&mut ws),
            );
            sess.working_set = ws;
            let inserted_key = ins_res.map_err(|e| CompileRejectReason::Failed(e.to_string()))?;

            // Re-verify epoch after insertion; if a mutation raced concurrently, immediately
            // evict the newly inserted key fail-closed!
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
                return Err(CompileRejectReason::StaleEpoch);
            }
            if self.config.persist_prefix_index {
                if let Some(ref page_store) = self.page_store {
                    let _ = sess.prefix_index.save_to_store(page_store);
                }
            }
        }

        // Also register into an optional standalone PrefixKvCacheIndex if attached.
        if let Some(ref idx_arc) = self.standalone_prefix_index {
            let mut idx = idx_arc
                .lock()
                .map_err(|_| CompileRejectReason::Failed("prefix_index mutex poisoned".into()))?;
            idx.insert_with_class(
                &artifact.prefix_key_input,
                &artifact.page_ref,
                artifact.blob_bytes,
                artifact.n_tokens,
                artifact.observation_class,
                None,
            )
            .map_err(|e| CompileRejectReason::Failed(e.to_string()))?;

            let raced_stale = self
                .state
                .lock()
                .map(|g| g.effective_scope_epoch(req.tenant_id, req.repo_id) != req.scope_epoch)
                .unwrap_or(true);
            if raced_stale {
                let _ = idx.invalidate_repo_all(req.tenant_id, req.repo_id);
                return Err(CompileRejectReason::StaleEpoch);
            }
            if self.config.persist_prefix_index && self.kv_page_session.is_none() {
                if let Some(ref page_store) = self.page_store {
                    let _ = idx.save_to_store(page_store);
                }
            }
        }

        Ok(())
    }

    fn worker_loop(self: Arc<Self>) {
        loop {
            let req = {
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
                    if !blocked_by_turn {
                        if let Some(next_req) = state.queue.pop_front() {
                            let dkey = next_req.dedup_key();
                            state.queued_keys.remove(&dkey);
                            if state.effective_scope_epoch(next_req.tenant_id, next_req.repo_id)
                                != next_req.scope_epoch
                            {
                                state.discarded_stale_epoch =
                                    state.discarded_stale_epoch.saturating_add(1);
                                if state.is_idle() {
                                    self.idle_cv.notify_all();
                                }
                                continue;
                            }
                            state.in_flight_key = Some(dkey);
                            break next_req;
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

            let compile_res = catch_unwind(AssertUnwindSafe(|| self.compiler.compile_page(&req)));
            let outcome = match compile_res {
                Ok(Ok(artifact)) => self.publish_and_register(&req, artifact),
                Ok(Err(err)) => Err(CompileRejectReason::Failed(err.to_string())),
                Err(_) => Err(CompileRejectReason::Failed("page compiler panicked".into())),
            };

            if let Ok(mut state) = self.state.lock() {
                state.in_flight_key = None;
                match outcome {
                    Ok(()) => {
                        state.completed = state.completed.saturating_add(1);
                    }
                    Err(CompileRejectReason::StaleEpoch) => {
                        state.discarded_stale_epoch = state.discarded_stale_epoch.saturating_add(1);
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
    Failed(String),
}

/// RAII guard marking an active inference turn on the backend so `A1a` post-turn
/// compilation never fires concurrently with an active prefill/decode turn.
pub struct ActiveTurnGuard {
    inner: Arc<SchedulerInner>,
}

impl Drop for ActiveTurnGuard {
    fn drop(&mut self) {
        let prev = self.inner.active_turns.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            // Backend just transitioned to idle -> wake worker if a compile job is queued.
            if let Ok(_guard) = self.inner.state.lock() {
                self.inner.work_cv.notify_one();
            }
        }
    }
}

/// Bounded, deduplicated, fail-closed post-turn asynchronous page compilation scheduler.
///
/// Safe to share across pooled [`crate::runtime::MindfallRuntime`] instances via `Arc`.
pub struct AsyncPageCompileScheduler {
    inner: Arc<SchedulerInner>,
    worker: Mutex<Option<JoinHandle<()>>>,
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
        let enabled = config.enabled;
        let inner = Arc::new(SchedulerInner {
            config,
            compiler,
            store,
            page_store,
            kv_page_session,
            standalone_prefix_index,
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
                    MindfallError::Runtime(format!("spawn async page compile worker failed: {e}"))
                })?;
            Some(h)
        } else {
            None
        };
        Ok(Self {
            inner,
            worker: Mutex::new(handle),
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
        self.inner.active_turns.fetch_add(1, Ordering::AcqRel);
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

        let dkey = req.dedup_key();
        if state.queued_keys.contains(&dkey) || state.in_flight_key.as_ref() == Some(&dkey) {
            state.deduped = state.deduped.saturating_add(1);
            return AsyncCompileEnqueueOutcome::Deduped;
        }

        if state.queue.len() >= self.inner.config.max_queue_len {
            if self.inner.config.drop_oldest_on_full {
                if let Some(evicted) = state.queue.pop_front() {
                    state.queued_keys.remove(&evicted.dedup_key());
                }
                state.dropped_queue_full = state.dropped_queue_full.saturating_add(1);
            } else {
                state.dropped_queue_full = state.dropped_queue_full.saturating_add(1);
                return AsyncCompileEnqueueOutcome::DroppedQueueFull;
            }
        }

        state.queued_keys.insert(dkey);
        state.queue.push_back(req);
        state.enqueued = state.enqueued.saturating_add(1);
        self.inner.work_cv.notify_one();
        AsyncCompileEnqueueOutcome::Enqueued
    }

    /// Most recent background compilation error message, if any.
    pub fn last_error(&self) -> Option<String> {
        self.inner
            .state
            .lock()
            .ok()
            .and_then(|s| s.last_error.clone())
    }

    /// Snapshot current scheduler counters and state.
    pub fn telemetry(&self) -> AsyncCompileTelemetry {
        let Ok(state) = self.inner.state.lock() else {
            return AsyncCompileTelemetry::default();
        };
        AsyncCompileTelemetry {
            enqueued: state.enqueued,
            deduped: state.deduped,
            completed: state.completed,
            discarded_stale_epoch: state.discarded_stale_epoch,
            failed: state.failed,
            dropped_queue_full: state.dropped_queue_full,
            pending_queue_len: state.queue.len(),
            in_flight: usize::from(state.in_flight_key.is_some()),
            current_scope_epoch: state.epoch_seq,
        }
    }

    /// Wait until all queued and in-flight compile jobs finish, or until `timeout` elapses.
    /// Returns `true` if idle was reached before `timeout`.
    pub fn wait_for_idle(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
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
    }

    /// Signal the background worker to stop and join it cleanly (idempotent).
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
    }
}

impl Drop for AsyncPageCompileScheduler {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn decode_base64_rfc4648(input: &str) -> Result<Vec<u8>> {
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !clean.len().is_multiple_of(4) {
        return Err(MindfallError::Validation(
            "invalid base64 length in async compile response".into(),
        ));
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
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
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
