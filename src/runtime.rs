use std::collections::{BTreeMap, HashSet, VecDeque};
use std::io::{Read as _, Write as _};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use mongreldb_core::query::VectorMetric;
use mongreldb_core::{
    EmbeddingError, EmbeddingNormalization, EmbeddingProvider, EmbeddingRequest, EmbeddingResponse,
    ExecutionControl,
};
use xxhash_rust::xxh3::xxh3_64;

use crate::adaptive_router::{
    choose_execution_route, prompt_is_temporal_or_multi_hop, prompt_requires_audit_trail,
    AdaptiveRoutingPolicy, ExecutionRoute, RoutingSignals,
};
use crate::attribution::{
    export_span_attributions, verify_attribution_grounding, AttributionAuditReport,
    RawAttributionWeight,
};
use crate::contracts::EmbedderFingerprint;
use crate::error::{MindfallError, Result};
use crate::hybrid_state_page::{
    HybridEnvelope, HybridFamily, HybridPageBudgetGeometry, HybridRecurrentQuant,
    HYBRID_ENVELOPE_BYTES, HYBRID_FINGERPRINT_BYTES, HYBRID_STATE_PAGE_VERSION_V3,
    MAX_HYBRID_PAGE_BYTES,
};
use crate::ledger::TurnLedger;
use crate::literal_handoff::{
    decide_multi_hop_refresh, execute_literal_handoff, verify_post_handoff_prefix,
    LiteralHandoffPlan, RefreshDecision, RefreshPolicy, RefreshSignals,
};
use crate::literal_vm::{AuthorizedLiteralSource, LiteralVmOp};
use crate::model_family::{FamilyContract, ModelFamily};
use crate::pipeline_scheduler::{OverlapTelemetry, PipelineScheduler, PrefetchTaskSpec};
use crate::protocol::{
    extract_next_control_span, format_error_result, has_partial_control_tag, MemoryControlOp,
    ProtocolContext, ProtocolExecutor, ProtocolOutcome, QueryMode,
};
use crate::qwen4_state_page::{
    MhspMultimodalExt, Qwen4Header, Qwen4StatePage, MHSP_FIXED_HEADER_BYTES,
    MHSP_MAX_NEXT_IMAGE_IDX, MHSP_MM_EXT_BYTES,
};
use crate::reranker::Reranker;
use crate::store::{MindfallSearch, MindfallStore};
use crate::time_travel::{
    compare_revisions_from_candidates, explain_temporal_selection, query_temporal_candidates,
    TimeTravelAudit,
};
use crate::tokenizer::{encode_query_sparse_terms, tokenize_code};
use crate::verifier::{
    verify_answer, CitationAllowlistTrie, CitationTrieAudit, TurnEvidenceMap, VerificationReport,
    VerifierPolicy,
};

/// Token identifier compatible with `llama.cpp`'s `llama_token` (`int32_t`).
pub type LlamaToken = i32;

/// Pluggable deterministic local Rust `EmbeddingProvider` using L2-normalized
/// signed feature hashing over code-aware tokens and bigrams.
///
/// Serves as a zero-dependency local embedder for offline testing and CLI smoke
/// runs while allowing any Rust `EmbeddingProvider` (e.g., an ONNX or tensor
/// 150M retriever) to be plugged into `MindfallRuntime`.
#[derive(Debug, Clone)]
pub struct HashEmbeddingProvider {
    dim: u32,
    model_id: String,
}

impl HashEmbeddingProvider {
    pub fn new(dim: u32) -> Self {
        Self {
            dim: dim.max(1),
            model_id: format!("mindfall-hash-{}d", dim.max(1)),
        }
    }

    pub fn embed_one(&self, text: &str) -> Vec<f32> {
        let dim = self.dim as usize;
        let mut vec = vec![0.0f32; dim];
        let tokens = tokenize_code(text);
        if tokens.is_empty() {
            vec[0] = 1.0;
            return vec;
        }
        for tok in &tokens {
            let h = xxh3_64(tok.as_bytes());
            let idx = (h as usize) % dim;
            let sign = if (h >> 63) == 0 { 1.0f32 } else { -1.0f32 };
            vec[idx] += sign;
        }
        for win in tokens.windows(2) {
            let mut bigram = String::with_capacity(win[0].len() + win[1].len() + 1);
            bigram.push_str(&win[0]);
            bigram.push('\x1f');
            bigram.push_str(&win[1]);
            let h = xxh3_64(bigram.as_bytes());
            let idx = (h as usize) % dim;
            let sign = if (h >> 63) == 0 { 0.5f32 } else { -0.5f32 };
            vec[idx] += sign;
        }
        let norm: f32 = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 1e-12 {
            for v in &mut vec {
                *v /= norm;
            }
        } else {
            vec[0] = 1.0;
        }
        vec
    }

    /// Representation-compatibility fingerprint for `HashEmbeddingProvider` (P0.5, R10B P2-06).
    pub fn fingerprint(&self) -> EmbedderFingerprint {
        EmbedderFingerprint {
            provider_id: self.provider_id().to_string(),
            model_id: self.model_id().to_string(),
            model_version: self.model_version().to_string(),
            weights_sha256: None,
            tokenizer_sha256: None,
            preprocessing_version: self.preprocessing_version().to_string(),
            pooling: "xxh3-bag-of-tokens".to_string(),
            dimension: self.dim,
            normalization: "l2".to_string(),
            max_seq_len: 0,
            sparse_scheme: "mindfall-boosted-sparse-v1".to_string(),
        }
    }
}

impl EmbeddingProvider for HashEmbeddingProvider {
    fn provider_id(&self) -> &str {
        "mindfall-hash"
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn model_version(&self) -> &str {
        "1"
    }

    fn dimension(&self) -> u32 {
        self.dim
    }

    fn normalization(&self) -> EmbeddingNormalization {
        EmbeddingNormalization::L2
    }

    fn preprocessing_version(&self) -> &str {
        "code-tok-v1"
    }

    fn embed(
        &self,
        request: EmbeddingRequest<'_>,
    ) -> std::result::Result<EmbeddingResponse, EmbeddingError> {
        let vectors = request.texts.iter().map(|t| self.embed_one(t)).collect();
        Ok(EmbeddingResponse { vectors })
    }
}

/// Abstract in-process LLM decoding backend supporting mid-stream KV cache
/// injection of `<mem_result>` tokens.
pub trait LlamaBackend: Send {
    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<LlamaToken>>;
    fn detokenize(&self, token: LlamaToken) -> Result<String>;
    /// Feed prompt or injected `<mem_result>` tokens directly into the active KV cache.
    fn ingest_tokens(&mut self, tokens: &[LlamaToken]) -> Result<()>;
    /// Sample the next token from the active KV cache. Returns `Ok(None)` on EOS.
    fn sample_next_token(&mut self) -> Result<Option<LlamaToken>>;
    /// Current token position inside the active KV cache.
    fn kv_position(&self) -> usize;
    /// Clear the KV cache for a fresh session.
    fn reset_kv(&mut self) -> Result<()>;
    /// Optional structured chat history & conversation ID hint for chat-capable
    /// backends (e.g. `TriPiBackend` talking to `tripi-server`).
    fn set_chat_history(&mut self, _messages: &[(String, String)], _conversation_id: Option<&str>) {
    }
    /// Trusted runtime notification of whether the active turn has injected
    /// memory or KV/hybrid page state (never derived from untrusted user text).
    fn set_memory_context_active(&mut self, _active: bool) {}
    /// Optional real `(prompt_tokens, completion_tokens)` reported by a remote
    /// inference server across all generation steps in the current turn.
    fn last_usage(&self) -> Option<(usize, usize)> {
        None
    }
    /// Optional `finish_reason` reported by the backend for the latest completion step.
    fn last_finish_reason(&self) -> Option<&str> {
        None
    }
    /// Optional per-turn override for `max_tokens` per generation step (used by `--serve`).
    fn set_max_tokens_per_step(&mut self, _max_tokens: Option<usize>) {}
    /// Raw per-turn `max_tokens` override currently installed (None if unset), used to save/restore cleanly.
    fn raw_max_tokens_per_step_override(&self) -> Option<usize> {
        None
    }
    /// Active per-step `max_tokens` cap installed on the backend (request override if set).
    fn effective_max_tokens_per_step(&self) -> Option<usize> {
        None
    }
    /// Whether `sample_next_token()` drains a pre-generated UTF-8 character stream whose
    /// real model token budget is already enforced upstream (e.g. `TriPiBackend` passing
    /// `max_tokens` to `tripi-server` / `llama-server` / `tripi-cli`).
    ///
    /// Token-by-token backends (`LlamaCppBackend`, `ScriptedLlamaBackend`, and test mocks)
    /// return `false` so `MindfallRuntime` enforces `sampled_steps >= max_tokens` directly.
    fn sample_steps_are_utf8_chars(&self) -> bool {
        false
    }
    /// Whether the backend still has unread pre-generated tokens buffered in memory
    /// (used to detect local safety-cap truncation without issuing extra network/CLI fetches).
    fn has_buffered_tokens(&self) -> bool {
        false
    }
    /// Optional turn-level BPE token ceiling installed by `MindfallRuntime` for the active
    /// turn without modifying the caller's `raw_max_tokens_per_step_override()`.
    fn set_turn_token_budget(&mut self, _max_tokens: Option<usize>) {}
    /// Raw turn-level BPE token ceiling currently installed by `MindfallRuntime` (`None` if
    /// unset), used to save and restore cleanly across turns and fallbacks.
    fn raw_turn_token_budget(&self) -> Option<usize> {
        None
    }
    /// Save the active `(turn_token_budget, baseline)` state so nested or fallback turns
    /// restore it verbatim (including any outer baseline) on normal exit, error, or unwind.
    fn turn_token_budget_state(&self) -> (Option<usize>, usize) {
        (self.raw_turn_token_budget(), 0)
    }
    /// Restore a previously saved `(turn_token_budget, baseline)` state verbatim.
    fn restore_turn_token_budget_state(&mut self, state: (Option<usize>, usize)) {
        self.set_turn_token_budget(state.0);
    }
    /// Optional effective model context window (tokens) used for aggregate `<mem_result>` budgeting.
    fn effective_context_window(&self) -> Option<usize> {
        None
    }
    /// Optional latest known context usage (prompt + completion tokens) in the active turn.
    fn latest_context_tokens(&self) -> Option<usize> {
        None
    }
    /// Optional remaining generation budget (tokens) reserved when budgeting `<mem_result>` evidence.
    fn remaining_generation_budget(&self) -> Option<usize> {
        None
    }
    /// Trigger lazy backend capability discovery before context budgeting, if supported.
    fn ensure_capabilities_discovered(&mut self) {}
    /// Whether this backend supports direct `MongrelKV` v2 latent KV-page injection.
    fn supports_mongrel_kv_v2(&self) -> bool {
        false
    }
    /// Whether this backend supports immutable content-addressed resident `MongrelKV` page handles.
    fn supports_mongrel_kv_page_cache(&self) -> bool {
        false
    }
    /// Whether `/health` advertises Cascade 3 hybrid-state support.
    /// Never derived from any MongrelKV capability flag.
    fn supports_cascade_hybrid_state(&self) -> bool {
        false
    }
    /// Whether `/health` advertises Qwen4 hybrid-state support.
    /// Never derived from any MongrelKV capability flag.
    fn supports_qwen4_hybrid_state(&self) -> bool {
        false
    }
    /// Whether this backend serves the family-scoped hybrid-state routes
    /// (`/v1/hybridstate/{cascade|qwen4}/...`). Never derived from any MongrelKV flag.
    fn supports_hybrid_state(&self) -> bool {
        false
    }
    /// Capture one ordered hybrid prefix state from the family capture route.
    /// Default backends fail closed.
    fn capture_hybrid_state(
        &mut self,
        _request: &HybridCaptureRequest<'_>,
        _max_page_bytes: usize,
    ) -> Result<CapturedHybridPage> {
        Err(MindfallError::Validation(
            "backend does not support hybrid-state capture".into(),
        ))
    }
    /// Capture one multimodal `MHSP v3` prefix state (`capture_mode = "multimodal_prefix"`).
    /// Default backends fail closed.
    fn capture_multimodal_hybrid_state(
        &mut self,
        _request: &HybridMultimodalCaptureRequest<'_>,
        _max_page_bytes: usize,
    ) -> Result<CapturedHybridPage> {
        Err(MindfallError::Validation(
            "backend does not support multimodal hybrid-state capture".into(),
        ))
    }
    /// Register one hybrid page in the tenant-scoped TriPi hybrid cache.
    /// Default backends fail closed.
    fn load_hybrid_state(
        &mut self,
        _family: HybridFamily,
        _page_bytes: &[u8],
        _tenant_id: &str,
        _model: Option<&str>,
    ) -> Result<HybridLoadOutcome> {
        Err(MindfallError::Validation(
            "backend does not support hybrid-state load".into(),
        ))
    }
    /// Delete any registered hybrid handle and clear pending hybrid-state fields.
    /// Default backends are a no-op.
    fn clear_hybrid_state(&mut self) {}
    /// Whether this backend keeps leased hybrid-state pages resident in the server cache
    /// across turns (`--hybrid-keep-resident`; default `false`).
    fn keep_hybrid_resident(&self) -> bool {
        false
    }
    /// Probe whether a previously leased hybrid page is still resident in the server cache
    /// using a zero-body `X-TriPi-Hybrid-Lease: true` request. Returns `Ok(None)` on cache miss.
    /// `manifest_digest` binds the complete canonical serialized manifest (including envelope
    /// fields such as `prefix_token_sha256`, `shape`, `quantization`, `position_contract`, and
    /// `representation_kind`).
    fn probe_resident_hybrid_state(
        &mut self,
        _family: HybridFamily,
        _page_ref: &str,
        _manifest_digest: &[u8; 32],
        _tenant_id: &str,
        _model: Option<&str>,
    ) -> Result<Option<HybridLoadOutcome>> {
        Ok(None)
    }
    /// Record the most recently loaded hybrid handle in the local resident lease table.
    fn record_resident_hybrid_page(
        &mut self,
        _family: HybridFamily,
        _page_ref: &str,
        _manifest_digest: &[u8; 32],
        _tenant_id: &str,
    ) {
    }
    /// Execute one cold Approach 1 Text RAG chat turn over ordered hybrid-packed messages
    /// without injecting any hybrid state page.
    fn run_hybrid_text_rag_messages(
        &mut self,
        _messages: Vec<serde_json::Value>,
        _max_tokens: usize,
        _model: Option<&str>,
    ) -> Result<String> {
        Err(MindfallError::Validation(
            "backend does not support direct hybrid text RAG messages".into(),
        ))
    }
    /// Stage the ordered chat messages restored alongside a loaded hybrid page handle.
    /// Default backends fail closed.
    fn stage_hybrid_restore(
        &mut self,
        _tenant_id: &str,
        _messages: Vec<serde_json::Value>,
    ) -> Result<()> {
        Err(MindfallError::Validation(
            "backend does not support hybrid-state restore".into(),
        ))
    }
    /// Stage a suffix-only multimodal `MHSP v3` restore (`hybrid_state_suffix_mode: true`
    /// with constant-time `hybrid_state_media_digest` pin). Default backends fail closed.
    fn stage_multimodal_hybrid_restore(
        &mut self,
        _tenant_id: &str,
        _messages: Vec<serde_json::Value>,
        _media_digest: &str,
    ) -> Result<()> {
        Err(MindfallError::Validation(
            "backend does not support multimodal hybrid-state suffix restore".into(),
        ))
    }
    /// Begin one generation step against the restored hybrid prefix (no text ingest).
    /// Default backends fail closed.
    fn begin_hybrid_generation(&mut self) -> Result<()> {
        Err(MindfallError::Validation(
            "backend does not support hybrid-state restore".into(),
        ))
    }
    /// Whether the server rejected the hybrid restore request (HTTP 400) before generation.
    fn hybrid_restore_fallback_occurred(&self) -> bool {
        false
    }
    /// Serving family contract loaded via `--family-contract`.
    fn hybrid_serving_contract(&self) -> Option<&crate::model_family::FamilyContract> {
        None
    }
    /// Optional exact model tokenizer count for budget-accurate hybrid prefix packing.
    /// Backends using char-stream tokenization should return `None` so callers fall back
    /// to `protocol::estimate_model_tokens`.
    fn exact_model_token_count(&self, _text: &str, _add_special: bool) -> Option<usize> {
        None
    }
    /// Optional explicit model-geometry parameters `(fixed_expanded_bytes, expanded_bytes_per_token)`
    /// configured on this backend (takes precedence over `FamilyContract` geometry).
    fn hybrid_page_budget_geometry(&self) -> Option<HybridPageBudgetGeometry> {
        None
    }
    /// Optional model-geometry parameters discovered dynamically from `/health` (used ONLY
    /// when neither `RuntimeConfig`, explicit backend override, nor `FamilyContract` provides
    /// exact geometry).
    fn discovered_hybrid_page_budget_geometry(&self) -> Option<HybridPageBudgetGeometry> {
        None
    }
    /// Bind the adapter fingerprint every hybrid-state page envelope must carry.
    ///
    /// `None` means no request-time adapter is loaded, which requires an all-zero
    /// envelope `adapter_fp`.
    fn set_expected_hybrid_adapter_fingerprint(
        &mut self,
        _fp: Option<[u8; crate::hybrid_state_page::HYBRID_FINGERPRINT_BYTES]>,
    ) {
    }
    /// Family served by the family-scoped hybrid-state routes, when advertised.
    fn hybrid_state_family(&self) -> Option<HybridFamily> {
        None
    }
    /// Attempt to inject a pre-verified `PreparedKvPage` directly into the backend's KV cache.
    /// Returns `Ok(true)` only when the page was genuinely injected into live attention state.
    fn inject_mongrel_kv_page(
        &mut self,
        _page: &crate::memory_page::PreparedKvPage,
    ) -> Result<bool> {
        Ok(false)
    }
    /// For backends that stage `MongrelKV` v2 pages and inject them asynchronously during generation
    /// (e.g. `TriPiBackend` over HTTP), returns `Some(true)` only after the backend confirms
    /// genuine latent injection in the current turn, `Some(false)` when denied/not injected,
    /// and `None` when the backend does not report confirmation (`BackendInjectionConfirmation::Unknown`).
    fn confirmed_mongrel_kv_injection(&self) -> Option<bool> {
        None
    }
    /// For hybrid-state (`MHSP`/`CHSP`) backends, returns `Some(true)` when the backend
    /// explicitly confirmed hybrid state restore, `Some(false)` when explicitly denied, or
    /// `None` when confirmation was omitted (`BackendInjectionConfirmation::Unknown`).
    fn confirmed_hybrid_state_restore(&self) -> Option<bool> {
        None
    }
    /// Clear any unconsumed staged `MongrelKV` v2 page and prior-turn injection confirmation
    /// at a turn boundary without clearing tenant binding or cached server capabilities.
    fn clear_pending_mongrel_kv_state(&mut self) {}
    /// Whether this backend advertises `p10b` `MongrelKV` attention sculpting
    /// (`supports_mongrelkv_attn_sculpt: true` on `/health`).
    fn supports_mongrel_kv_attn_sculpt(&self) -> bool {
        false
    }
    /// Stage an optional validated `MongrelKvAttnSculptRequest` alongside the currently
    /// staged `MongrelKV` page. Backends without sculpting support default to a no-op.
    fn set_mongrel_kv_attn_sculpt(
        &mut self,
        _sculpt: Option<crate::memory_page::MongrelKvAttnSculptRequest>,
    ) -> Result<()> {
        Ok(())
    }
    /// Whether this backend supports per-request tenant-isolated `literal_hints` L2 PLD speculation.
    fn supports_literal_hints(&self) -> bool {
        false
    }
    /// Replace per-request authorized literal hints for subsequent decode calls in this turn.
    fn set_literal_hints(&mut self, _hints: Vec<String>) {}
    /// Bind an explicit tenant namespace for backend prefix-cache isolation.
    fn set_tenant_id(&mut self, _tenant_id: String) {}
    /// Optional per-phase latency & server stats captured during the most recent turn step.
    fn last_kv_turn_telemetry(&self) -> Option<KvTurnTelemetry> {
        None
    }
}

/// Explicit backend confirmation status for latent KV (`MKKV`) or hybrid-state (`MHSP`/`CHSP`)
/// page injection on a turn.
///
/// Never infers confirmation from local staging when a backend omits explicit confirmation.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum BackendInjectionConfirmation {
    /// No latent KV or hybrid-state page was staged/restored on this turn.
    #[default]
    NotAttempted,
    /// Backend explicitly confirmed genuine latent injection / hybrid state restore.
    Confirmed,
    /// Backend explicitly reported that injection / restore did not occur.
    Denied,
    /// Page was staged/loaded, but the backend omitted confirmation.
    Unknown,
}

/// Per-phase latency and server telemetry captured on `TriPiBackend` HTTP turns.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct KvTurnTelemetry {
    pub stage_hash_ms: f64,
    pub b64_encode_ms: f64,
    pub register_ms: f64,
    pub http_roundtrip_ms: f64,
    pub used_resident_handle: bool,
    pub used_inline_fallback: bool,
    #[serde(alias = "mongrel_kv_injected")]
    pub mongrel_kv_injected: bool,
    #[serde(alias = "raw_mongrel_kv_bytes")]
    pub raw_mongrel_kv_bytes: usize,
    pub ttft_ms: Option<f64>,
    pub decode_tps: Option<f64>,
    pub pp_tps: Option<f64>,
    pub toks_per_pass: Option<f64>,
    #[serde(alias = "mongrel_kv_dequant_ms")]
    pub mongrel_kv_dequant_ms: Option<f64>,
    #[serde(alias = "mongrel_kv_inject_ms")]
    pub mongrel_kv_inject_ms: Option<f64>,
    pub pld_l2_accepted: Option<u64>,
    pub prefix_hit: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mongrel_kv_attn_sculpt: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mongrel_kv_decode_pos_shift: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mongrel_kv_cite_lock_triggered: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mongrel_kv_cited_chunk_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_state_inject_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retrieval_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page_resolution_ms: Option<f64>,
}

/// Per-turn `MongrelKV` attention sculpting (`p10b`) report surfaced in `RuntimeTurnOutput`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct KvAttnSculptTurnReport {
    pub requested: bool,
    pub applied: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank0_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank0_span: Option<(u32, u32)>,
    pub chunk_span_count: usize,
    pub decode_pos_shift: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cite_lock_triggered: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cited_chunk_id: Option<String>,
}

fn current_wall_clock_ns() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos().min(i64::MAX as u128) as i64)
        .unwrap_or(1_000)
}

fn encode_char_tokens(text: &str) -> Vec<LlamaToken> {
    text.chars().map(|c| (c as i32) + 1).collect()
}

fn decode_char_token(token: LlamaToken, backend_name: &str) -> Result<char> {
    if token < 1 {
        return Err(MindfallError::Runtime(format!(
            "{backend_name} token {token} out of Unicode scalar range"
        )));
    }
    char::from_u32((token - 1) as u32).ok_or_else(|| {
        MindfallError::Runtime(format!(
            "{backend_name} token {token} is not a valid Unicode scalar"
        ))
    })
}

/// Deterministic zero-dependency `LlamaBackend` for unit/integration tests and
/// offline CLI smoke runs without `libllama.so`.
///
/// Emits a scripted UTF-8 stream token-by-token (using a lossless 1-char-per-token
/// Unicode scalar vocabulary) and records every `<mem_result>` injected into the active KV cache.
#[derive(Debug, Clone)]
pub struct ScriptedLlamaBackend {
    script_tokens: Vec<LlamaToken>,
    cursor: usize,
    kv_pos: usize,
    ingested_texts: Vec<String>,
}

impl ScriptedLlamaBackend {
    pub fn from_script(script: &str) -> Self {
        let script_tokens = encode_char_tokens(script);
        Self {
            script_tokens,
            cursor: 0,
            kv_pos: 0,
            ingested_texts: Vec::new(),
        }
    }

    /// All text segments ingested into the KV cache (initial prompt + every
    /// mid-stream `<mem_result>` block).
    pub fn ingested_texts(&self) -> &[String] {
        &self.ingested_texts
    }
}

impl LlamaBackend for ScriptedLlamaBackend {
    fn tokenize(&self, text: &str, _add_special: bool) -> Result<Vec<LlamaToken>> {
        Ok(encode_char_tokens(text))
    }

    fn detokenize(&self, token: LlamaToken) -> Result<String> {
        Ok(decode_char_token(token, "scripted backend")?.to_string())
    }

    fn ingest_tokens(&mut self, tokens: &[LlamaToken]) -> Result<()> {
        let mut text = String::with_capacity(tokens.len());
        for &tok in tokens {
            text.push(decode_char_token(tok, "scripted backend")?);
        }
        self.ingested_texts.push(text);
        self.kv_pos += tokens.len();
        Ok(())
    }

    fn sample_next_token(&mut self) -> Result<Option<LlamaToken>> {
        if self.cursor >= self.script_tokens.len() {
            return Ok(None);
        }
        let tok = self.script_tokens[self.cursor];
        self.cursor += 1;
        self.kv_pos += 1;
        Ok(Some(tok))
    }

    fn kv_position(&self) -> usize {
        self.kv_pos
    }

    fn reset_kv(&mut self) -> Result<()> {
        self.cursor = 0;
        self.kv_pos = 0;
        self.ingested_texts.clear();
        Ok(())
    }
}

/// HTTP endpoint style for `TriPiMode::Server`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TriPiServerEndpoint {
    /// OpenAI chat completions (`POST /v1/chat/completions`), using `tripi-server`'s
    /// native chat template rendering, stop strings, and split-prefix KV checkpoints.
    #[default]
    ChatCompletions,
    /// Raw text completions (`POST /v1/completions`).
    Completions,
}

/// Transport mode for `TriPiBackend`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TriPiMode {
    /// Invoke the `tripi-cli` binary directly.
    Cli {
        binary: PathBuf,
        model_path: PathBuf,
    },
    /// Talk HTTP/1.1 (`POST /v1/chat/completions` or `POST /v1/completions`) to a
    /// running `tripi-server` (leveraging split-prefix KV cache reuse across
    /// `<mem_result>` injections). When `model_name` is empty, `TriPiBackend`
    /// auto-discovers the served model ID from `GET /v1/models` (or `GET /health`).
    Server {
        host: String,
        port: u16,
        model_name: String,
    },
    /// Talk clean OpenAI-compatible HTTP/1.1 to a stock `llama.cpp` `llama-server`
    /// (`GET /props` + `GET /v1/models`, `cache_prompt: true`, zero TriPi-only fields).
    LlamaServer {
        host: String,
        port: u16,
        model_name: String,
    },
}

/// Configuration for connecting to a stock `llama.cpp` `llama-server` instance.
#[derive(Debug, Clone)]
pub struct LlamaServerConfig {
    pub host: String,
    pub port: u16,
    /// Optional explicit model name; auto-discovered from `GET /v1/models` when empty.
    pub model_name: String,
    /// HTTP endpoint mode (`ChatCompletions` by default).
    pub server_endpoint: TriPiServerEndpoint,
    /// Optional system prompt sent as the initial `system` message in `ChatCompletions` mode.
    pub system_prompt: Option<String>,
    /// Forward `llama-server`'s `cache_prompt` flag for KV prefix reuse (default `true`).
    pub cache_prompt: bool,
    /// Max tokens requested per generation step.
    pub max_tokens_per_step: usize,
    /// Optional repetition penalty forwarded to `llama-server`.
    pub repeat_penalty: Option<f32>,
    /// Optional context window override for evidence budgeting (auto-discovered from `GET /props` when `None`).
    pub effective_context_window: Option<usize>,
}

impl Default for LlamaServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 8080,
            model_name: String::new(),
            server_endpoint: TriPiServerEndpoint::ChatCompletions,
            system_prompt: None,
            cache_prompt: true,
            max_tokens_per_step: 512,
            repeat_penalty: None,
            effective_context_window: None,
        }
    }
}

/// Configuration for `TriPiBackend` (targeting TriPi on Orange Pi / ARM64 or x86-64).
#[derive(Debug, Clone)]
pub struct TriPiConfig {
    pub mode: TriPiMode,
    /// Server HTTP endpoint mode (`ChatCompletions` by default).
    pub server_endpoint: TriPiServerEndpoint,
    /// Optional system prompt sent as the initial `system` message in `ChatCompletions` mode.
    pub system_prompt: Option<String>,
    /// Pin split-prefix KV checkpoints on `tripi-server` across `<mem_query>` / `<mem_result>` hops.
    pub pin_prefix: bool,
    /// Optional explicit conversation ID for `tripi-server` prefix checkpoint scoping
    /// (auto-generated per session when `None`).
    pub conversation_id: Option<String>,
    /// Optional DSpark / DFlash / DFlash2 drafter GGUF or directory (`--drafter`).
    pub drafter_path: Option<PathBuf>,
    /// Speculative draft block length (`--drafter-k`, e.g. `3` for `nemotron-bolt-e4b-accel-spec`).
    pub drafter_k: Option<u32>,
    /// Optional multimodal projector GGUF (`--mmproj`).
    pub mmproj_path: Option<PathBuf>,
    /// Optional image attachment path (`--image`, requires `--mmproj`).
    pub image_path: Option<PathBuf>,
    /// Optional Zhouyi NPU weight cache directory (`--npu-cache`).
    pub npu_cache_path: Option<PathBuf>,
    /// Optional profile label (e.g. `nemotron-bolt-e4b-accel-spec`).
    pub profile: Option<String>,
    /// Max tokens requested per TriPi generation step.
    pub max_tokens_per_step: usize,
    /// Optional repetition penalty forwarded to `tripi-server` when explicitly configured.
    pub repeat_penalty: Option<f32>,
    /// Optional override for the effective context window (tokens) used when budgeting
    /// `<mem_result>` evidence. When `None`, auto-discovered from `/health`.
    pub effective_context_window: Option<usize>,
    /// Extra raw CLI arguments forwarded to `tripi-cli`.
    pub extra_cli_args: Vec<String>,
}

impl TriPiConfig {
    /// Preset matching TriPi's `nemotron-bolt-e4b-accel-spec` profile
    /// (`NVIDIA-Nemotron-3.5-Bolt-E4B` Q4_K_M + DFlash drafter `k=3` + optional `mmproj`).
    pub fn nemotron_bolt_e4b_accel_spec(
        tripi_cli: impl Into<PathBuf>,
        model_path: impl Into<PathBuf>,
        drafter_path: impl Into<PathBuf>,
        mmproj_path: Option<PathBuf>,
    ) -> Self {
        Self {
            mode: TriPiMode::Cli {
                binary: tripi_cli.into(),
                model_path: model_path.into(),
            },
            server_endpoint: TriPiServerEndpoint::ChatCompletions,
            system_prompt: None,
            pin_prefix: true,
            conversation_id: None,
            drafter_path: Some(drafter_path.into()),
            drafter_k: Some(3),
            mmproj_path,
            image_path: None,
            npu_cache_path: None,
            profile: Some("nemotron-bolt-e4b-accel-spec".into()),
            max_tokens_per_step: 512,
            repeat_penalty: None,
            effective_context_window: None,
            extra_cli_args: Vec::new(),
        }
    }

    /// Build the exact `tripi-cli` argument vector for a given prompt string.
    pub fn build_cli_args(&self, prompt: &str) -> Result<Vec<String>> {
        let TriPiMode::Cli { model_path, .. } = &self.mode else {
            return Err(MindfallError::Runtime(
                "build_cli_args called on non-CLI TriPiMode".into(),
            ));
        };
        let mut args = vec![
            "-m".into(),
            model_path.to_string_lossy().into_owned(),
            "--prompt".into(),
            prompt.to_string(),
            "-n".into(),
            self.max_tokens_per_step.to_string(),
        ];
        if let Some(ref drafter) = self.drafter_path {
            args.push("--drafter".into());
            args.push(drafter.to_string_lossy().into_owned());
        }
        if let Some(k) = self.drafter_k {
            args.push("--drafter-k".into());
            args.push(k.to_string());
        }
        if let Some(ref mmproj) = self.mmproj_path {
            args.push("--mmproj".into());
            args.push(mmproj.to_string_lossy().into_owned());
        }
        if let Some(ref img) = self.image_path {
            args.push("--image".into());
            args.push(img.to_string_lossy().into_owned());
        }
        if let Some(ref npu_cache) = self.npu_cache_path {
            args.push("--npu-cache".into());
            args.push(npu_cache.to_string_lossy().into_owned());
        }
        if let Some(rp) = self.repeat_penalty.filter(|v| *v > 1.0001) {
            args.push("--repeat-penalty".into());
            args.push(rp.to_string());
        }
        args.extend(self.extra_cli_args.iter().cloned());
        Ok(args)
    }
}

/// Zero-Python Rust `LlamaBackend` driving TriPi (`tripi-cli` or `tripi-server`).
///
/// Streams generated Unicode scalars into `MindfallRuntime` and, whenever a `<mem_*>`
/// control span closes mid-stream, discards any pre-result lookahead tokens,
/// appends `<mem_result>` to the accumulated context, and resumes generation
/// conditioned on the new memory result (reusing `tripi-server`'s split-prefix
/// KV cache in server mode).
/// Continuation transport mode used by `TriPiBackend` across CLI and server modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriPiContinuationMode {
    /// Subprocess `tripi-cli` mode (no persistent HTTP continuation).
    Cli,
    /// Server `/v1/chat/completions` mode before `/health` architecture discovery completes.
    PendingDiscovery,
    /// Server `/v1/chat/completions` continuation using the official `"assistant_prefill"` field.
    ChatAssistantPrefill,
    /// Arch-exact inline assistant turn via `/v1/completions` (matches Approach 1 SFT).
    InlineCompletions,
    /// Fallback `/v1/chat/completions` injecting `<mem_result>` as a `role: "user"` message.
    ChatUserFallback,
    /// Direct raw prompt `/v1/completions` endpoint.
    RawCompletions,
}

#[derive(Debug, Clone)]
pub struct TriPiBackend {
    config: TriPiConfig,
    context: String,
    base_chat_messages: Vec<(String, String)>,
    chat_messages: Vec<(String, String)>,
    preset_history: Option<Vec<(String, String)>>,
    pending_assistant: String,
    inline_assistant_turn: String,
    in_mid_turn_continuation: bool,
    resolved_model_name: Option<String>,
    discovered_arch: Option<String>,
    discovered_effective_context_window: Option<usize>,
    discovered_has_fused_topk: Option<bool>,
    discovered_supports_assistant_prefill: Option<bool>,
    discovered_supports_per_request_lora_scale: Option<bool>,
    discovered_lora_memory_scale: Option<f32>,
    discovered_lora_plain_scale: Option<f32>,
    discovered_supports_mongrel_kv_v2: Option<bool>,
    discovered_supports_mongrel_kv_page_cache: Option<bool>,
    discovered_supports_mongrel_kv_binary_put: Option<bool>,
    discovered_supports_mongrel_kv_kv_min_pos: Option<bool>,
    discovered_supports_mongrel_kv_attn_sculpt: Option<bool>,
    discovered_supports_literal_hints: Option<bool>,
    discovered_supports_cascade_hybrid_state: Option<bool>,
    discovered_supports_qwen4_hybrid_state: Option<bool>,
    discovered_hybrid_budget_geometry: Option<HybridPageBudgetGeometry>,
    explicit_hybrid_budget_geometry: Option<HybridPageBudgetGeometry>,
    family_contract: Option<Arc<FamilyContract>>,
    last_renderer_digest: Option<String>,
    last_prompt_sha256: Option<String>,
    capabilities_discovered: bool,
    health_discovered: bool,
    discovery_attempted_this_turn: bool,
    warned_chat_fallback: bool,
    warned_repeat_penalty: bool,
    session_conversation_id: String,
    accum_prompt_tokens: usize,
    accum_completion_tokens: usize,
    /// Separate budget-accounting counter used to deplete per-turn BPE caps across hops
    /// even when `usage` is absent (`TriPiMode::Cli` or omitted HTTP `usage`) or reports
    /// `completion_tokens == 0` alongside non-empty text, keeping `last_usage()` strictly exact.
    accum_budget_tokens: usize,
    latest_prompt_tokens: Option<usize>,
    latest_completion_tokens: Option<usize>,
    usage_steps: usize,
    usage_complete: bool,
    buffer: Vec<char>,
    cursor: usize,
    needs_generation: bool,
    kv_pos: usize,
    step_count: usize,
    turn_max_tokens_override: Option<usize>,
    runtime_turn_max_tokens: Option<usize>,
    runtime_turn_budget_baseline: usize,
    pending_mongrel_kv_v2_raw: Option<Arc<Vec<u8>>>,
    pending_mongrel_kv_page_handle: Option<String>,
    pending_mongrel_kv_sha256: Option<String>,
    pending_mongrel_kv_pos_offset: usize,
    pending_mongrel_kv_n_tokens: u32,
    pending_mongrel_kv_attn_sculpt: Option<crate::memory_page::MongrelKvAttnSculptRequest>,
    pending_mongrel_kv_stage_ms: f64,
    confirmed_mongrel_kv_injected: bool,
    last_kv_telemetry: Option<KvTurnTelemetry>,
    registered_mongrel_kv_handles: VecDeque<(String, String)>,
    pending_literal_hints: Vec<String>,
    runtime_tenant_id: Option<String>,
    lora_memory_scale_override: Option<f32>,
    /// Optional `llama-server` adapter ID for dynamic per-request LoRA gating:
    /// sends `lora: [{"id": id, "scale": memory_scale}]` ONLY when trusted
    /// runtime state has active memory/KV injection, and `scale: 0.0` otherwise.
    llama_lora_gate_id: Option<u32>,
    /// Tracks the last `llama-server` dynamic LoRA scale sent on this backend so
    /// scale transitions disable `cache_prompt` and never cross-contaminate KV slots.
    last_llama_lora_scale: Option<f32>,
    has_injected_memory_this_turn: bool,
    last_finish_reason: Option<String>,
    pending_hybrid_family: Option<HybridFamily>,
    pending_hybrid_page_handle: Option<String>,
    pending_hybrid_sha256: Option<String>,
    pending_hybrid_n_pos: Option<u32>,
    /// Ordered chat messages restored alongside a loaded hybrid page handle.
    pending_hybrid_messages: Option<Vec<serde_json::Value>>,
    /// Tenant bound to the staged hybrid restore request.
    pending_hybrid_tenant: Option<String>,
    /// When `true`, `/v1/chat/completions` sends `hybrid_state_suffix_mode: true` with
    /// `hybrid_state_media_digest` for multimodal `MHSP v3` suffix-only continuation.
    pending_hybrid_suffix_mode: bool,
    /// Verified 64-hex `media_digest` pinned onto suffix-only multimodal restore requests.
    pending_hybrid_media_digest: Option<String>,
    /// Set when the server rejected the hybrid restore request (HTTP 400) before generation.
    pending_hybrid_fallback_occurred: bool,
    /// Explicit server confirmation from hybrid-state restore response (`Some(true)`/`Some(false)`/`None`).
    confirmed_hybrid_state_restored: Option<bool>,
    max_hybrid_page_bytes: usize,
    /// Adapter fingerprint every hybrid page envelope must carry; `None` means
    /// "no request-time adapter loaded", which requires an all-zero envelope field.
    expected_hybrid_adapter_fp: Option<[u8; HYBRID_FINGERPRINT_BYTES]>,
    /// Opt-in resident hybrid lease mode (`--hybrid-keep-resident`, default `false`).
    keep_hybrid_resident: bool,
    /// Bounded in-process lease table mapping canonical full-manifest digest + fingerprint tuple
    /// to `(handle, wire_sha256, n_pos, wire_bytes, seq)` for zero-body warm lease probes.
    resident_hybrid_leases:
        std::collections::HashMap<ResidentHybridLeaseKey, ResidentHybridLeaseVal>,
    resident_hybrid_lease_seq: u64,
    resident_hybrid_evictions: u64,
    pending_hybrid_stage_hash_ms: f64,
    pending_hybrid_register_ms: f64,
    pending_hybrid_used_resident: bool,
    pending_hybrid_wire_bytes: usize,
}

type ResidentHybridLeaseKey = (
    String,
    HybridFamily,
    String,
    [u8; 32],
    [u8; HYBRID_FINGERPRINT_BYTES],
    [u8; HYBRID_FINGERPRINT_BYTES],
    [u8; HYBRID_FINGERPRINT_BYTES],
);

#[derive(Debug, Clone)]
struct ResidentHybridLeaseVal {
    handle: String,
    wire_sha256: String,
    n_pos: u32,
    wire_bytes: usize,
    seq: u64,
}

const MAX_RESIDENT_HYBRID_LEASES: usize = 64;

impl TriPiBackend {
    /// Construct a backend speaking clean OpenAI / `llama.cpp` HTTP/1.1 to `llama-server`.
    pub fn llama_server(cfg: LlamaServerConfig) -> Self {
        Self::new(TriPiConfig {
            mode: TriPiMode::LlamaServer {
                host: cfg.host,
                port: cfg.port,
                model_name: cfg.model_name,
            },
            server_endpoint: cfg.server_endpoint,
            system_prompt: cfg.system_prompt,
            pin_prefix: cfg.cache_prompt,
            conversation_id: None,
            drafter_path: None,
            drafter_k: None,
            mmproj_path: None,
            image_path: None,
            npu_cache_path: None,
            profile: None,
            max_tokens_per_step: cfg.max_tokens_per_step,
            repeat_penalty: cfg.repeat_penalty,
            effective_context_window: cfg.effective_context_window,
            extra_cli_args: Vec::new(),
        })
    }

    pub fn new(config: TriPiConfig) -> Self {
        let session_conversation_id = config
            .conversation_id
            .clone()
            .unwrap_or_else(|| format!("mindfall-{}", current_wall_clock_ns()));
        Self {
            config,
            context: String::new(),
            base_chat_messages: Vec::new(),
            chat_messages: Vec::new(),
            preset_history: None,
            pending_assistant: String::new(),
            inline_assistant_turn: String::new(),
            in_mid_turn_continuation: false,
            resolved_model_name: None,
            discovered_arch: None,
            discovered_effective_context_window: None,
            discovered_has_fused_topk: None,
            discovered_supports_assistant_prefill: None,
            discovered_supports_per_request_lora_scale: None,
            discovered_lora_memory_scale: None,
            discovered_lora_plain_scale: None,
            discovered_supports_mongrel_kv_v2: None,
            discovered_supports_mongrel_kv_page_cache: None,
            discovered_supports_mongrel_kv_binary_put: None,
            discovered_supports_mongrel_kv_kv_min_pos: None,
            discovered_supports_mongrel_kv_attn_sculpt: None,
            discovered_supports_literal_hints: None,
            discovered_supports_cascade_hybrid_state: None,
            discovered_supports_qwen4_hybrid_state: None,
            discovered_hybrid_budget_geometry: None,
            explicit_hybrid_budget_geometry: None,
            family_contract: None,
            last_renderer_digest: None,
            last_prompt_sha256: None,
            capabilities_discovered: false,
            health_discovered: false,
            discovery_attempted_this_turn: false,
            warned_chat_fallback: false,
            warned_repeat_penalty: false,
            session_conversation_id,
            accum_prompt_tokens: 0,
            accum_completion_tokens: 0,
            accum_budget_tokens: 0,
            latest_prompt_tokens: None,
            latest_completion_tokens: None,
            usage_steps: 0,
            usage_complete: true,
            buffer: Vec::new(),
            cursor: 0,
            needs_generation: false,
            kv_pos: 0,
            step_count: 0,
            turn_max_tokens_override: None,
            runtime_turn_max_tokens: None,
            runtime_turn_budget_baseline: 0,
            pending_mongrel_kv_v2_raw: None,
            pending_mongrel_kv_page_handle: None,
            pending_mongrel_kv_sha256: None,
            pending_mongrel_kv_pos_offset: 0,
            pending_mongrel_kv_n_tokens: 0,
            pending_mongrel_kv_attn_sculpt: None,
            pending_mongrel_kv_stage_ms: 0.0,
            confirmed_mongrel_kv_injected: false,
            last_kv_telemetry: None,
            registered_mongrel_kv_handles: VecDeque::new(),
            pending_literal_hints: Vec::new(),
            runtime_tenant_id: None,
            lora_memory_scale_override: None,
            llama_lora_gate_id: None,
            last_llama_lora_scale: None,
            has_injected_memory_this_turn: false,
            last_finish_reason: None,
            pending_hybrid_family: None,
            pending_hybrid_page_handle: None,
            pending_hybrid_sha256: None,
            pending_hybrid_n_pos: None,
            pending_hybrid_messages: None,
            pending_hybrid_tenant: None,
            pending_hybrid_suffix_mode: false,
            pending_hybrid_media_digest: None,
            pending_hybrid_fallback_occurred: false,
            confirmed_hybrid_state_restored: None,
            max_hybrid_page_bytes: MAX_HYBRID_PAGE_BYTES,
            expected_hybrid_adapter_fp: None,
            keep_hybrid_resident: false,
            resident_hybrid_leases: std::collections::HashMap::new(),
            resident_hybrid_lease_seq: 0,
            resident_hybrid_evictions: 0,
            pending_hybrid_stage_hash_ms: 0.0,
            pending_hybrid_register_ms: 0.0,
            pending_hybrid_used_resident: false,
            pending_hybrid_wire_bytes: 0,
        }
    }

    pub fn config(&self) -> &TriPiConfig {
        &self.config
    }

    pub fn step_count(&self) -> usize {
        self.step_count
    }

    pub fn discovered_arch(&self) -> Option<&str> {
        self.discovered_arch.as_deref()
    }

    pub fn discovered_model_id(&self) -> Option<&str> {
        self.resolved_model_name.as_deref()
    }

    pub fn discovered_effective_context_window(&self) -> Option<usize> {
        self.discovered_effective_context_window
    }

    pub fn discovered_has_fused_topk(&self) -> Option<bool> {
        self.discovered_has_fused_topk
    }

    pub fn discovered_supports_assistant_prefill(&self) -> Option<bool> {
        self.discovered_supports_assistant_prefill
    }

    pub fn discovered_supports_per_request_lora_scale(&self) -> Option<bool> {
        self.discovered_supports_per_request_lora_scale
    }

    pub fn discovered_lora_memory_scale(&self) -> Option<f32> {
        self.discovered_lora_memory_scale
    }

    pub fn discovered_lora_plain_scale(&self) -> Option<f32> {
        self.discovered_lora_plain_scale
    }

    /// Configure an explicit memory-turn `lora_scale` override (`[0.0, 16.0]`).
    /// Sent ONLY when `/health` advertises `supports_per_request_lora_scale: true`.
    pub fn with_lora_memory_scale(mut self, scale: Option<f32>) -> Self {
        self.lora_memory_scale_override = scale;
        self
    }

    pub fn set_lora_memory_scale(&mut self, scale: Option<f32>) {
        self.lora_memory_scale_override = scale;
    }

    /// Enable opt-in dynamic per-request LoRA gating for `TriPiMode::LlamaServer`:
    /// gates adapter `gate_id` to `0.0` on non-memory turns (zero regression on
    /// standalone coding) and `lora_memory_scale_override.unwrap_or(1.0)` ONLY
    /// when trusted runtime state injects memory or a KV/hybrid page.
    pub fn with_llama_lora_gate_id(mut self, gate_id: Option<u32>) -> Self {
        self.llama_lora_gate_id = gate_id;
        self
    }

    pub fn set_llama_lora_gate_id(&mut self, gate_id: Option<u32>) {
        self.llama_lora_gate_id = gate_id;
    }

    pub fn discovered_supports_mongrel_kv_v2(&self) -> Option<bool> {
        self.discovered_supports_mongrel_kv_v2
    }

    pub fn discovered_supports_mongrel_kv_page_cache(&self) -> Option<bool> {
        self.discovered_supports_mongrel_kv_page_cache
    }

    pub fn discovered_supports_mongrel_kv_binary_put(&self) -> Option<bool> {
        self.discovered_supports_mongrel_kv_binary_put
    }

    fn supports_mongrel_kv_binary_put(&self) -> bool {
        self.discovered_supports_mongrel_kv_binary_put == Some(true)
    }

    pub fn discovered_supports_mongrel_kv_attn_sculpt(&self) -> Option<bool> {
        self.discovered_supports_mongrel_kv_attn_sculpt
    }

    pub fn discovered_supports_literal_hints(&self) -> Option<bool> {
        self.discovered_supports_literal_hints
    }

    /// Attach a loaded serving contract (`--family-contract`).
    pub fn with_family_contract(mut self, contract: Option<FamilyContract>) -> Self {
        self.family_contract = contract.map(Arc::new);
        self
    }

    pub fn family_contract(&self) -> Option<&FamilyContract> {
        self.family_contract.as_deref()
    }

    pub fn discovered_supports_cascade_hybrid_state(&self) -> Option<bool> {
        self.discovered_supports_cascade_hybrid_state
    }

    pub fn discovered_supports_qwen4_hybrid_state(&self) -> Option<bool> {
        self.discovered_supports_qwen4_hybrid_state
    }

    pub fn discovered_hybrid_budget_geometry(&self) -> Option<HybridPageBudgetGeometry> {
        self.discovered_hybrid_budget_geometry
    }

    /// Configure an explicit model-geometry budget override on this backend.
    pub fn with_hybrid_page_budget_geometry(
        mut self,
        geometry: HybridPageBudgetGeometry,
    ) -> Result<Self> {
        geometry.validate()?;
        self.explicit_hybrid_budget_geometry = Some(geometry);
        Ok(self)
    }

    pub fn last_renderer_digest(&self) -> Option<&str> {
        self.last_renderer_digest.as_deref()
    }

    pub fn last_prompt_sha256(&self) -> Option<&str> {
        self.last_prompt_sha256.as_deref()
    }

    /// Bolt `MKKV` staging is permitted only on the Bolt family; Cascade 3 and
    /// Qwen4 never stage `MKKV` pages or POST `/v1/mongrelkv`.
    fn allows_mongrel_kv_staging(&self) -> bool {
        match self.discovered_arch.as_deref() {
            None => true,
            Some(arch) => ModelFamily::from_arch(arch)
                .map(|family| family.allows_mongrel_kv_staging())
                .unwrap_or(false),
        }
    }

    /// Chat stop sequences derived from the family registry: Bolt keeps its
    /// byte-for-byte list, Cascade 3 and Qwen4 start from the contract `stop`.
    fn chat_stop_sequences(&self) -> Vec<String> {
        match self.family_contract.as_deref() {
            Some(contract) => contract.stop_sequences().to_vec(),
            None => ModelFamily::bolt_chat_stop_sequences(),
        }
    }

    fn family_reasoning_effort(&self) -> Option<String> {
        self.family_contract
            .as_deref()
            .and_then(|contract| contract.reasoning_effort())
            .map(ToString::to_string)
    }

    fn enforce_renderer_digest(&self) -> Result<()> {
        let Some(contract) = self.family_contract.as_deref() else {
            return Ok(());
        };
        match self.last_renderer_digest.as_deref() {
            None => Err(MindfallError::Validation(format!(
                "chat tripi_stats.renderer_digest is absent; family-contract renderer_digest '{}' cannot be verified",
                contract.renderer_digest()
            ))),
            Some(digest) if digest != contract.renderer_digest() => {
                Err(MindfallError::Validation(format!(
                    "chat tripi_stats.renderer_digest '{digest}' does not match family-contract renderer_digest '{}'",
                    contract.renderer_digest()
                )))
            }
            Some(_) => Ok(()),
        }
    }

    /// Fail-closed family gate for every generation step.
    fn enforce_family_gate(&mut self) -> Result<()> {
        self.discover_capabilities_once();
        if let Some(contract) = self.family_contract.as_deref() {
            if !matches!(self.config.mode, TriPiMode::Server { .. }) {
                return Err(MindfallError::Validation(
                    "--family-contract requires --tripi-server (live chat renderer path)".into(),
                ));
            }
            if self.config.server_endpoint != TriPiServerEndpoint::ChatCompletions {
                return Err(MindfallError::Validation(
                    "--family-contract requires --tripi-endpoint chat (/v1/chat/completions)"
                        .into(),
                ));
            }
            let arch = self.discovered_arch.as_deref().ok_or_else(|| {
                MindfallError::Validation(
                    "--family-contract is configured but /health did not report an arch".into(),
                )
            })?;
            let live_family = ModelFamily::from_arch(arch)?;
            if contract.arch() != arch {
                return Err(MindfallError::Validation(format!(
                    "/health arch '{arch}' does not match family-contract arch '{}'",
                    contract.arch()
                )));
            }
            if contract.family()? != live_family {
                return Err(MindfallError::Validation(format!(
                    "family-contract family '{}' does not match /health arch '{arch}'",
                    contract.family
                )));
            }
            if self.in_mid_turn_continuation
                && self.continuation_mode() != TriPiContinuationMode::ChatAssistantPrefill
            {
                return Err(MindfallError::Validation(format!(
                    "mid-turn continuation requires continuation_mode() == ChatAssistantPrefill (arch '{arch}')"
                )));
            }
            return Ok(());
        }
        if let Some(arch) = self.discovered_arch.as_deref() {
            let family = ModelFamily::from_arch(arch)?;
            if family.requires_family_contract() {
                return Err(MindfallError::Validation(format!(
                    "arch '{arch}' ({}) requires --family-contract",
                    family.as_str()
                )));
            }
        }
        Ok(())
    }

    fn discover_capabilities_once(&mut self) {
        if let TriPiMode::LlamaServer { host, port, .. } = self.config.mode.clone() {
            if self.capabilities_discovered || self.discovery_attempted_this_turn {
                return;
            }
            self.discovery_attempted_this_turn = true;
            let disc = discover_llama_server_info(&host, port);
            if disc.health_ok {
                self.health_discovered = true;
            }
            if disc.has_any() || disc.model_id.is_some() {
                self.capabilities_discovered = true;
            }
            if self.resolved_model_name.is_none() {
                self.resolved_model_name = disc.model_id;
            }
            if self.discovered_effective_context_window.is_none() {
                self.discovered_effective_context_window = disc.effective_context_window;
            }
            if self.discovered_supports_mongrel_kv_v2.is_none() {
                self.discovered_supports_mongrel_kv_v2 = disc.supports_mongrel_kv_v2;
            }
            if self.discovered_supports_mongrel_kv_page_cache.is_none() {
                self.discovered_supports_mongrel_kv_page_cache =
                    disc.supports_mongrel_kv_page_cache;
            }
            if self.discovered_supports_mongrel_kv_binary_put.is_none() {
                self.discovered_supports_mongrel_kv_binary_put =
                    disc.supports_mongrel_kv_binary_put;
            }
            if self.discovered_supports_mongrel_kv_kv_min_pos.is_none() {
                self.discovered_supports_mongrel_kv_kv_min_pos =
                    disc.supports_mongrel_kv_kv_min_pos;
            }
            return;
        }
        let TriPiMode::Server { host, port, .. } = self.config.mode.clone() else {
            return;
        };
        if (self.capabilities_discovered && self.health_discovered)
            || self.discovery_attempted_this_turn
        {
            return;
        }
        self.discovery_attempted_this_turn = true;
        let disc = discover_server_info(&host, port);
        if disc.health_ok {
            self.health_discovered = true;
        }
        if disc.has_any() && disc.model_id.is_some() {
            self.capabilities_discovered = true;
        }
        if self.resolved_model_name.is_none() {
            self.resolved_model_name = disc.model_id;
        }
        if self.discovered_arch.is_none() {
            self.discovered_arch = disc.arch;
        }
        if self.discovered_effective_context_window.is_none() {
            self.discovered_effective_context_window = disc.effective_context_window;
        }
        if self.discovered_has_fused_topk.is_none() {
            self.discovered_has_fused_topk = disc.has_fused_topk;
        }
        if self.discovered_supports_assistant_prefill.is_none() {
            self.discovered_supports_assistant_prefill = disc.supports_assistant_prefill;
        }
        if self.discovered_supports_per_request_lora_scale.is_none() {
            self.discovered_supports_per_request_lora_scale = disc.supports_per_request_lora_scale;
        }
        if self.discovered_lora_memory_scale.is_none() {
            self.discovered_lora_memory_scale = disc.lora_memory_scale;
        }
        if self.discovered_lora_plain_scale.is_none() {
            self.discovered_lora_plain_scale = disc.lora_plain_scale;
        }
        if self.discovered_supports_mongrel_kv_v2.is_none() {
            self.discovered_supports_mongrel_kv_v2 = disc.supports_mongrel_kv_v2;
        }
        if self.discovered_supports_mongrel_kv_page_cache.is_none() {
            self.discovered_supports_mongrel_kv_page_cache = disc.supports_mongrel_kv_page_cache;
        }
        if self.discovered_supports_mongrel_kv_binary_put.is_none() {
            self.discovered_supports_mongrel_kv_binary_put = disc.supports_mongrel_kv_binary_put;
        }
        if self.discovered_supports_mongrel_kv_kv_min_pos.is_none() {
            self.discovered_supports_mongrel_kv_kv_min_pos = disc.supports_mongrel_kv_kv_min_pos;
        }
        if self.discovered_supports_mongrel_kv_attn_sculpt.is_none() {
            self.discovered_supports_mongrel_kv_attn_sculpt = disc.supports_mongrel_kv_attn_sculpt;
        }
        if self.discovered_supports_literal_hints.is_none() {
            self.discovered_supports_literal_hints = disc.supports_literal_hints;
        }
        if self.discovered_supports_cascade_hybrid_state.is_none() {
            self.discovered_supports_cascade_hybrid_state = disc.supports_cascade_hybrid_state;
        }
        if self.discovered_supports_qwen4_hybrid_state.is_none() {
            self.discovered_supports_qwen4_hybrid_state = disc.supports_qwen4_hybrid_state;
        }
        if self.discovered_hybrid_budget_geometry.is_none() {
            self.discovered_hybrid_budget_geometry = disc.hybrid_budget_geometry;
        }
    }

    pub fn continuation_mode(&self) -> TriPiContinuationMode {
        match self.config.mode {
            TriPiMode::Cli { .. } => return TriPiContinuationMode::Cli,
            TriPiMode::LlamaServer { .. } => {
                return match self.config.server_endpoint {
                    TriPiServerEndpoint::Completions => TriPiContinuationMode::RawCompletions,
                    TriPiServerEndpoint::ChatCompletions => TriPiContinuationMode::ChatUserFallback,
                };
            }
            TriPiMode::Server { .. } => {}
        }
        match self.config.server_endpoint {
            TriPiServerEndpoint::Completions => TriPiContinuationMode::RawCompletions,
            TriPiServerEndpoint::ChatCompletions => {
                if self.discovered_supports_assistant_prefill == Some(true) {
                    TriPiContinuationMode::ChatAssistantPrefill
                } else if !self.discovery_attempted_this_turn
                    && !self.capabilities_discovered
                    && self.discovered_arch.is_none()
                {
                    TriPiContinuationMode::PendingDiscovery
                } else if self
                    .discovered_arch
                    .as_deref()
                    .is_some_and(is_supported_inline_arch)
                {
                    TriPiContinuationMode::InlineCompletions
                } else {
                    TriPiContinuationMode::ChatUserFallback
                }
            }
        }
    }

    fn charge_budget_tokens(&mut self, reported_completion: Option<usize>, text: &str) {
        let charged = match reported_completion {
            Some(c) if c > 0 || text.is_empty() => c,
            _ if text.is_empty() => 0,
            _ => crate::protocol::estimate_model_tokens(text).max(1),
        };
        self.accum_budget_tokens = self.accum_budget_tokens.saturating_add(charged);
    }

    /// Effective BPE `max_tokens` budget for the next upstream generation request.
    ///
    /// - If a per-turn request override (`set_max_tokens_per_step`) is installed, it acts as a
    ///   cumulative turn budget (also bounded by `runtime_turn_max_tokens` when set).
    /// - Otherwise, each step is bounded by `self.config.max_tokens_per_step`, clamped by any
    ///   remaining `runtime_turn_max_tokens` turn budget.
    fn effective_request_max_tokens(&self) -> usize {
        let turn_used = self
            .accum_budget_tokens
            .saturating_sub(self.runtime_turn_budget_baseline);
        match (self.turn_max_tokens_override, self.runtime_turn_max_tokens) {
            (Some(ov), Some(turn_cap)) => ov
                .saturating_sub(self.accum_budget_tokens)
                .min(turn_cap.saturating_sub(turn_used)),
            (Some(ov), None) => ov.saturating_sub(self.accum_budget_tokens),
            (None, Some(turn_cap)) => self
                .config
                .max_tokens_per_step
                .min(turn_cap.saturating_sub(turn_used)),
            (None, None) => self.config.max_tokens_per_step,
        }
    }

    fn has_cumulative_turn_budget(&self) -> bool {
        self.turn_max_tokens_override.is_some() || self.runtime_turn_max_tokens.is_some()
    }

    fn fetch_next_chunk(&mut self) -> Result<String> {
        let effective_max_tokens = self.effective_request_max_tokens();
        if self.has_cumulative_turn_budget() && effective_max_tokens == 0 {
            // Discard any unconsumed staged page without erasing an already-confirmed
            // injection from an earlier step in this same turn (Codex R22-P2-01).
            self.pending_mongrel_kv_v2_raw = None;
            self.pending_mongrel_kv_page_handle = None;
            self.pending_mongrel_kv_sha256 = None;
            self.pending_mongrel_kv_pos_offset = 0;
            self.pending_mongrel_kv_n_tokens = 0;
            self.pending_mongrel_kv_attn_sculpt = None;
            self.pending_mongrel_kv_stage_ms = 0.0;
            return Ok(String::new());
        }
        self.enforce_family_gate()?;
        if !self.allows_mongrel_kv_staging() {
            self.clear_pending_mongrel_kv_state();
        }
        self.step_count += 1;
        match self.config.mode.clone() {
            TriPiMode::Cli { binary, .. } => {
                let mut cli_cfg = self.config.clone();
                cli_cfg.max_tokens_per_step = effective_max_tokens;
                let args = cli_cfg.build_cli_args(&self.context)?;
                let output = Command::new(&binary).args(&args).output().map_err(|e| {
                    MindfallError::Runtime(format!(
                        "failed to spawn tripi-cli '{}': {e}",
                        binary.display()
                    ))
                })?;
                if !output.status.success() {
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    return Err(MindfallError::Runtime(format!(
                        "tripi-cli exited with {}: {}",
                        output.status,
                        stderr.trim()
                    )));
                }
                let text = String::from_utf8_lossy(&output.stdout).into_owned();
                self.charge_budget_tokens(None, &text);
                Ok(text)
            }
            TriPiMode::LlamaServer {
                host,
                port,
                model_name,
            } => {
                self.discover_capabilities_once();
                let effective_model = if !model_name.is_empty() {
                    Some(model_name)
                } else {
                    self.resolved_model_name.clone()
                };
                let (path, mut payload_obj) = match self.config.server_endpoint {
                    TriPiServerEndpoint::ChatCompletions => {
                        let msgs: Vec<serde_json::Value> = if !self.chat_messages.is_empty() {
                            self.chat_messages
                                .iter()
                                .map(|(role, content)| {
                                    serde_json::json!({
                                        "role": role,
                                        "content": content
                                    })
                                })
                                .collect()
                        } else {
                            vec![serde_json::json!({
                                "role": "user",
                                "content": self.context
                            })]
                        };
                        let mut obj = serde_json::json!({
                            "messages": msgs,
                            "max_tokens": effective_max_tokens,
                            "temperature": 0.0,
                            "stream": false,
                            "cache_prompt": self.config.pin_prefix,
                            "stop": ["</mem_query>"]
                        });
                        if let Some(rp) = self.config.repeat_penalty {
                            obj["repeat_penalty"] = serde_json::json!(rp);
                        }
                        if let Some(m) = effective_model.as_deref().filter(|s| !s.is_empty()) {
                            obj["model"] = serde_json::Value::String(m.to_string());
                        }
                        ("/v1/chat/completions", obj)
                    }
                    TriPiServerEndpoint::Completions => {
                        let mut obj = serde_json::json!({
                            "prompt": self.context,
                            "max_tokens": effective_max_tokens,
                            "temperature": 0.0,
                            "stream": false,
                            "cache_prompt": self.config.pin_prefix,
                            "stop": ["</mem_query>"]
                        });
                        if let Some(rp) = self.config.repeat_penalty {
                            obj["repeat_penalty"] = serde_json::json!(rp);
                        }
                        if let Some(m) = effective_model.as_deref().filter(|s| !s.is_empty()) {
                            obj["model"] = serde_json::Value::String(m.to_string());
                        }
                        ("/v1/completions", obj)
                    }
                };
                let pending_mongrel_kv_raw = self.pending_mongrel_kv_v2_raw.take();
                let pending_mongrel_kv_handle = self.pending_mongrel_kv_page_handle.take();
                let pending_mongrel_kv_sha256 = self.pending_mongrel_kv_sha256.take();
                let pending_mongrel_kv_off = self.pending_mongrel_kv_pos_offset;
                let _pending_mongrel_kv_attn_sculpt = self.pending_mongrel_kv_attn_sculpt.take();
                let stage_hash_ms = self.pending_mongrel_kv_stage_ms;
                self.pending_mongrel_kv_pos_offset = 0;
                self.pending_mongrel_kv_n_tokens = 0;
                self.pending_mongrel_kv_stage_ms = 0.0;
                let raw_mongrel_kv_bytes = pending_mongrel_kv_raw.as_ref().map_or(0, |b| b.len());
                let mongrel_kv_sent =
                    pending_mongrel_kv_raw.is_some() || pending_mongrel_kv_handle.is_some();

                let mut lazy_mongrel_kv_b64: Option<String> = None;
                let mut b64_encode_ms = 0.0f64;
                let mut register_ms = 0.0f64;
                let get_mongrel_kv_b64 =
                    |slot: &mut Option<String>, enc_ms: &mut f64| -> Option<String> {
                        if slot.is_none() {
                            let t_b64 = std::time::Instant::now();
                            *slot = pending_mongrel_kv_raw
                                .as_deref()
                                .map(|v| encode_base64_rfc4648(v.as_slice()));
                            *enc_ms += t_b64.elapsed().as_secs_f64() * 1000.0;
                        }
                        slot.clone()
                    };
                let tenant_key = self
                    .runtime_tenant_id
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("default")
                    .to_string();
                let mut used_handle: Option<String> = None;
                let mut used_inline_fallback = false;
                if mongrel_kv_sent {
                    payload_obj["cache_prompt"] = serde_json::json!(false);
                    if let Some(ref tid) = self.runtime_tenant_id {
                        if !tid.is_empty() {
                            payload_obj["tenant_id"] = serde_json::Value::String(tid.clone());
                        }
                    }
                    if let Some(ref handle) = pending_mongrel_kv_handle {
                        if self.supports_mongrel_kv_page_cache() {
                            let key = (tenant_key.clone(), handle.clone());
                            let is_warm =
                                self.registered_mongrel_kv_handles.iter().any(|k| k == &key);
                            if is_warm {
                                used_handle = Some(handle.clone());
                            } else if let Some(ref exp_sha) = pending_mongrel_kv_sha256 {
                                let use_bin = self.supports_mongrel_kv_binary_put();
                                let reg_out_opt = if use_bin {
                                    if let Some(raw_bytes) = pending_mongrel_kv_raw.as_deref() {
                                        let t_reg = std::time::Instant::now();
                                        let out = register_mongrel_kv_page_binary_http(
                                            &host,
                                            port,
                                            handle,
                                            exp_sha,
                                            raw_bytes.as_slice(),
                                            self.runtime_tenant_id.as_deref(),
                                            effective_model.as_deref(),
                                        )?;
                                        register_ms += t_reg.elapsed().as_secs_f64() * 1000.0;
                                        Some(out)
                                    } else {
                                        None
                                    }
                                } else if let Some(b64) =
                                    get_mongrel_kv_b64(&mut lazy_mongrel_kv_b64, &mut b64_encode_ms)
                                {
                                    let t_reg = std::time::Instant::now();
                                    let out = register_mongrel_kv_page_http(
                                        &host,
                                        port,
                                        handle,
                                        exp_sha,
                                        &b64,
                                        self.runtime_tenant_id.as_deref(),
                                    )?;
                                    register_ms += t_reg.elapsed().as_secs_f64() * 1000.0;
                                    Some(out)
                                } else {
                                    None
                                };
                                if let Some(reg_out) = reg_out_opt {
                                    match reg_out {
                                        MongrelKvRegisterOutcome::Registered => {
                                            self.remember_mongrel_kv_handle(key);
                                            used_handle = Some(handle.clone());
                                        }
                                        MongrelKvRegisterOutcome::CacheFullFallback => {
                                            used_inline_fallback = true;
                                        }
                                    }
                                }
                            }
                        } else {
                            used_inline_fallback = true;
                        }
                    } else if pending_mongrel_kv_raw.is_some() {
                        used_inline_fallback = true;
                    }

                    if let Some(ref h) = used_handle {
                        payload_obj["mongrel_kv_page_handle"] =
                            serde_json::Value::String(h.clone());
                        if pending_mongrel_kv_off > 0 {
                            payload_obj["mongrel_kv_pos_offset"] =
                                serde_json::json!(pending_mongrel_kv_off);
                        }
                    } else if used_inline_fallback {
                        if let Some(b64) =
                            get_mongrel_kv_b64(&mut lazy_mongrel_kv_b64, &mut b64_encode_ms)
                        {
                            payload_obj["mongrel_kv_v2_b64"] = serde_json::Value::String(b64);
                            if pending_mongrel_kv_off > 0 {
                                payload_obj["mongrel_kv_pos_offset"] =
                                    serde_json::json!(pending_mongrel_kv_off);
                            }
                        }
                    }
                }
                if let Some(gate_id) = self.llama_lora_gate_id {
                    let has_memory_ctx = self.has_injected_memory_this_turn
                        || used_handle.is_some()
                        || used_inline_fallback
                        || self.pending_hybrid_page_handle.is_some();
                    let active_scale = if has_memory_ctx {
                        self.lora_memory_scale_override
                            .filter(|s| s.is_finite() && (0.0..=16.0).contains(s))
                            .unwrap_or(1.0)
                    } else {
                        0.0
                    };
                    payload_obj["lora"] = serde_json::json!([{
                        "id": gate_id,
                        "scale": active_scale,
                    }]);
                    if self.last_llama_lora_scale != Some(active_scale) {
                        payload_obj["cache_prompt"] = serde_json::json!(false);
                        self.last_llama_lora_scale = Some(active_scale);
                    }
                }

                let t_http = std::time::Instant::now();
                let (status_code, status_text, body_bytes) =
                    post_json_http_raw(&host, port, path, &payload_obj.to_string())?;
                let mut http_roundtrip_ms = t_http.elapsed().as_secs_f64() * 1000.0;
                let body_bytes = if status_code == 404 {
                    if let Some(ref h) = used_handle {
                        let key = (tenant_key.clone(), h.clone());
                        self.registered_mongrel_kv_handles.retain(|k| k != &key);
                        if let Some(ref exp_sha) = pending_mongrel_kv_sha256 {
                            if pending_mongrel_kv_raw.is_some() {
                                let mut retry_obj = payload_obj.clone();
                                retry_obj
                                    .as_object_mut()
                                    .map(|m| m.remove("mongrel_kv_page_handle"));
                                let reg_out = if self.supports_mongrel_kv_binary_put() {
                                    let raw_bytes = pending_mongrel_kv_raw.as_deref().unwrap();
                                    let t_reg = std::time::Instant::now();
                                    let out = register_mongrel_kv_page_binary_http(
                                        &host,
                                        port,
                                        h,
                                        exp_sha,
                                        raw_bytes.as_slice(),
                                        self.runtime_tenant_id.as_deref(),
                                        effective_model.as_deref(),
                                    )?;
                                    register_ms += t_reg.elapsed().as_secs_f64() * 1000.0;
                                    out
                                } else {
                                    let b64 = get_mongrel_kv_b64(
                                        &mut lazy_mongrel_kv_b64,
                                        &mut b64_encode_ms,
                                    )
                                    .expect("pending_mongrel_kv_raw checked Some");
                                    let t_reg = std::time::Instant::now();
                                    let out = register_mongrel_kv_page_http(
                                        &host,
                                        port,
                                        h,
                                        exp_sha,
                                        &b64,
                                        self.runtime_tenant_id.as_deref(),
                                    )?;
                                    register_ms += t_reg.elapsed().as_secs_f64() * 1000.0;
                                    out
                                };
                                match reg_out {
                                    MongrelKvRegisterOutcome::Registered => {
                                        self.remember_mongrel_kv_handle(key);
                                        retry_obj["mongrel_kv_page_handle"] =
                                            serde_json::Value::String(h.clone());
                                    }
                                    MongrelKvRegisterOutcome::CacheFullFallback => {
                                        let b64 = get_mongrel_kv_b64(
                                            &mut lazy_mongrel_kv_b64,
                                            &mut b64_encode_ms,
                                        )
                                        .expect("pending_mongrel_kv_raw checked Some");
                                        retry_obj["mongrel_kv_v2_b64"] =
                                            serde_json::Value::String(b64);
                                        used_inline_fallback = true;
                                        used_handle = None;
                                    }
                                }
                                let t_http2 = std::time::Instant::now();
                                let (retry_status, retry_status_text, retry_body) =
                                    post_json_http_raw(&host, port, path, &retry_obj.to_string())?;
                                http_roundtrip_ms += t_http2.elapsed().as_secs_f64() * 1000.0;
                                if !(200..300).contains(&retry_status) {
                                    return Err(MindfallError::Runtime(format!(
                                        "llama-server HTTP {retry_status_text} after resident MongrelKV re-register: {}",
                                        String::from_utf8_lossy(&retry_body)
                                    )));
                                }
                                retry_body
                            } else {
                                return Err(MindfallError::Runtime(format!(
                                    "llama-server HTTP 404 for resident MongrelKV handle {h} with no fallback bytes"
                                )));
                            }
                        } else {
                            return Err(MindfallError::Runtime(format!(
                                "llama-server HTTP 404 for resident MongrelKV handle {h} with no fallback sha256"
                            )));
                        }
                    } else {
                        return Err(MindfallError::Runtime(format!(
                            "llama-server HTTP {status_text}: {}",
                            String::from_utf8_lossy(&body_bytes)
                        )));
                    }
                } else if !(200..300).contains(&status_code) {
                    return Err(MindfallError::Runtime(format!(
                        "llama-server HTTP {status_text}: {}",
                        String::from_utf8_lossy(&body_bytes)
                    )));
                } else {
                    body_bytes
                };
                let parsed: serde_json::Value = serde_json::from_slice(&body_bytes)?;
                if mongrel_kv_sent {
                    if parsed.get("mongrel_kv_injected").and_then(|v| v.as_bool()) != Some(true) {
                        return Err(MindfallError::Runtime(
                            "llama-server did not confirm mongrel_kv_injected=true for MongrelKV v2 request"
                                .into(),
                        ));
                    }
                    self.confirmed_mongrel_kv_injected = true;
                }
                let timings = parsed.get("timings");
                let num_opt = |k: &str| {
                    parsed
                        .get(k)
                        .and_then(|v| v.as_f64())
                        .or_else(|| timings.and_then(|t| t.get(k)).and_then(|v| v.as_f64()))
                };
                let step_tel = KvTurnTelemetry {
                    stage_hash_ms,
                    b64_encode_ms,
                    register_ms,
                    http_roundtrip_ms,
                    used_resident_handle: used_handle.is_some(),
                    used_inline_fallback,
                    mongrel_kv_injected: mongrel_kv_sent && self.confirmed_mongrel_kv_injected,
                    raw_mongrel_kv_bytes,
                    ttft_ms: num_opt("ttft_ms").or_else(|| {
                        timings
                            .and_then(|t| t.get("prompt_ms"))
                            .and_then(|v| v.as_f64())
                    }),
                    decode_tps: num_opt("decode_tps").or_else(|| {
                        timings
                            .and_then(|t| t.get("predicted_per_second"))
                            .and_then(|v| v.as_f64())
                    }),
                    pp_tps: num_opt("pp_tps").or_else(|| {
                        timings
                            .and_then(|t| t.get("prompt_per_second"))
                            .and_then(|v| v.as_f64())
                    }),
                    toks_per_pass: None,
                    mongrel_kv_dequant_ms: num_opt("mongrel_kv_dequant_ms"),
                    mongrel_kv_inject_ms: num_opt("mongrel_kv_inject_ms"),
                    pld_l2_accepted: None,
                    prefix_hit: timings
                        .and_then(|t| t.get("cache_n"))
                        .and_then(|v| v.as_u64())
                        .map(|n| n > 0),
                    mongrel_kv_attn_sculpt: None,
                    mongrel_kv_decode_pos_shift: None,
                    mongrel_kv_cite_lock_triggered: None,
                    mongrel_kv_cited_chunk_id: None,
                    hybrid_state_inject_ms: None,
                    retrieval_ms: None,
                    page_resolution_ms: None,
                };
                self.last_kv_telemetry = match self.last_kv_telemetry.take() {
                    Some(mut prev) if prev.mongrel_kv_injected && !step_tel.mongrel_kv_injected => {
                        prev.http_roundtrip_ms += step_tel.http_roundtrip_ms;
                        Some(prev)
                    }
                    _ => Some(step_tel),
                };
                let step_usage = parsed.get("usage").and_then(|usage| {
                    let pt = usize::try_from(usage.get("prompt_tokens")?.as_u64()?).ok()?;
                    let ct = usize::try_from(usage.get("completion_tokens")?.as_u64()?).ok()?;
                    Some((pt, ct))
                });
                if let Some((p, c)) = step_usage {
                    self.accum_prompt_tokens = self.accum_prompt_tokens.saturating_add(p);
                    self.accum_completion_tokens = self.accum_completion_tokens.saturating_add(c);
                    self.latest_prompt_tokens = Some(p);
                    self.latest_completion_tokens = Some(c);
                    self.usage_steps += 1;
                } else {
                    self.latest_prompt_tokens = None;
                    self.latest_completion_tokens = None;
                    self.usage_complete = false;
                }
                let choice = parsed
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                    .ok_or_else(|| {
                        MindfallError::Runtime("llama-server response missing choices[0]".into())
                    })?;
                let finish_reason = choice
                    .get("finish_reason")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                self.last_finish_reason =
                    (!finish_reason.is_empty()).then(|| finish_reason.to_string());
                let content_val = choice
                    .get("message")
                    .and_then(|m| m.get("content"))
                    .or_else(|| choice.get("text"));
                let text = match content_val {
                    Some(serde_json::Value::String(s)) => s.clone(),
                    Some(serde_json::Value::Null) => String::new(),
                    _ => {
                        return Err(MindfallError::Runtime(
                            "llama-server response missing choices[0].message.content / choices[0].text"
                                .into(),
                        ))
                    }
                };
                let matched_stop = choice
                    .get("matched_stop")
                    .and_then(|v| v.as_str())
                    .or_else(|| choice.get("stop_reason").and_then(|v| v.as_str()));
                let out_text = if finish_reason == "stop" {
                    reappend_stripped_control_closing_tag(&text, matched_stop)
                } else {
                    text
                };
                self.charge_budget_tokens(step_usage.map(|(_, c)| c), &out_text);
                Ok(out_text)
            }
            TriPiMode::Server {
                host,
                port,
                model_name,
            } => {
                self.discover_capabilities_once();
                if let Some(handle) = self.pending_hybrid_page_handle.clone() {
                    let messages = self.pending_hybrid_messages.clone().ok_or_else(|| {
                        MindfallError::Validation(
                            "hybrid-state restore requires staged pending_hybrid_messages".into(),
                        )
                    })?;
                    let effective_model = if !model_name.is_empty() {
                        Some(model_name.clone())
                    } else {
                        self.resolved_model_name.clone()
                    };
                    return self.fetch_hybrid_restore_chunk(
                        &host,
                        port,
                        effective_max_tokens,
                        handle,
                        messages,
                        effective_model,
                    );
                }
                if self.config.repeat_penalty.is_some_and(|rp| rp > 1.0001)
                    && self.discovered_has_fused_topk == Some(false)
                    && !self.warned_repeat_penalty
                {
                    self.warned_repeat_penalty = true;
                    eprintln!(
                        "[mindfall_runtime] WARNING: repeat_penalty={:?} requested against tripi-server with has_fused_topk=false; decode may fall back to slow full-vocab CPU logits",
                        self.config.repeat_penalty
                    );
                }
                let effective_model = if !model_name.is_empty() {
                    Some(model_name)
                } else {
                    self.resolved_model_name.clone()
                };

                let family_stop = self.chat_stop_sequences();
                let family_reasoning_effort = self.family_reasoning_effort();
                let use_assistant_prefill = self.config.server_endpoint
                    == TriPiServerEndpoint::ChatCompletions
                    && self.in_mid_turn_continuation
                    && self.discovered_supports_assistant_prefill == Some(true);
                let use_inline_continuation = !use_assistant_prefill
                    && self.config.server_endpoint == TriPiServerEndpoint::ChatCompletions
                    && self.in_mid_turn_continuation
                    && self
                        .discovered_arch
                        .as_deref()
                        .is_some_and(is_supported_inline_arch);
                if self.config.server_endpoint == TriPiServerEndpoint::ChatCompletions
                    && self.in_mid_turn_continuation
                    && !use_assistant_prefill
                    && !use_inline_continuation
                    && !self.warned_chat_fallback
                {
                    self.warned_chat_fallback = true;
                    eprintln!(
                        "[mindfall_runtime] WARNING: /health did not advertise assistant_prefill or a supported inline arch (discovered_arch={:?}); falling back to role=\"user\" <mem_result> injection",
                        self.discovered_arch
                    );
                }

                let (path, mut payload_obj) = if use_assistant_prefill {
                    let msgs: Vec<serde_json::Value> = self
                        .base_chat_messages
                        .iter()
                        .map(|(role, content)| {
                            serde_json::json!({
                                "role": role,
                                "content": content
                            })
                        })
                        .collect();
                    let mut obj = serde_json::json!({
                        "messages": msgs,
                        "assistant_prefill": self.inline_assistant_turn,
                        "max_tokens": effective_max_tokens,
                        "temperature": 0.0,
                        "stream": false,
                        "enable_thinking": false,
                        "pin_prefix": self.config.pin_prefix,
                        "conversation_id": self.session_conversation_id,
                        "stop": family_stop.clone()
                    });
                    if let Some(rp) = self.config.repeat_penalty {
                        obj["repeat_penalty"] = serde_json::json!(rp);
                    }
                    if let Some(m) = effective_model.as_deref().filter(|s| !s.is_empty()) {
                        obj["model"] = serde_json::Value::String(m.to_string());
                    }
                    ("/v1/chat/completions", obj)
                } else if use_inline_continuation {
                    let arch = self.discovered_arch.as_deref().unwrap_or("gemma4");
                    let inline_prompt = render_arch_inline_prompt(
                        arch,
                        &self.base_chat_messages,
                        &self.inline_assistant_turn,
                    );
                    let mut obj = serde_json::json!({
                        "prompt": inline_prompt,
                        "max_tokens": effective_max_tokens,
                        "temperature": 0.0,
                        "stream": false,
                        "enable_thinking": false,
                        "pin_prefix": self.config.pin_prefix,
                        "conversation_id": self.session_conversation_id,
                        "stop": [
                            "</mem_query>",
                            "<turn|>",
                            "<eos>",
                            "<|im_end|>"
                        ]
                    });
                    if let Some(rp) = self.config.repeat_penalty {
                        obj["repeat_penalty"] = serde_json::json!(rp);
                    }
                    if let Some(m) = effective_model.as_deref().filter(|s| !s.is_empty()) {
                        obj["model"] = serde_json::Value::String(m.to_string());
                    }
                    ("/v1/completions", obj)
                } else {
                    match self.config.server_endpoint {
                        TriPiServerEndpoint::ChatCompletions => {
                            let msgs: Vec<serde_json::Value> = if !self.chat_messages.is_empty() {
                                self.chat_messages
                                    .iter()
                                    .map(|(role, content)| {
                                        serde_json::json!({
                                            "role": role,
                                            "content": content
                                        })
                                    })
                                    .collect()
                            } else {
                                vec![serde_json::json!({
                                    "role": "user",
                                    "content": self.context
                                })]
                            };
                            let mut obj = serde_json::json!({
                                "messages": msgs,
                                "max_tokens": effective_max_tokens,
                                "temperature": 0.0,
                                "stream": false,
                                "enable_thinking": false,
                                "pin_prefix": self.config.pin_prefix,
                                "conversation_id": self.session_conversation_id,
                                "stop": family_stop.clone()
                            });
                            if let Some(rp) = self.config.repeat_penalty {
                                obj["repeat_penalty"] = serde_json::json!(rp);
                            }
                            if let Some(m) = effective_model.as_deref().filter(|s| !s.is_empty()) {
                                obj["model"] = serde_json::Value::String(m.to_string());
                            }
                            ("/v1/chat/completions", obj)
                        }
                        TriPiServerEndpoint::Completions => {
                            let mut obj = serde_json::json!({
                                "prompt": self.context,
                                "max_tokens": effective_max_tokens,
                                "temperature": 0.0,
                                "stream": false,
                                "enable_thinking": false,
                                "pin_prefix": self.config.pin_prefix,
                                "conversation_id": self.session_conversation_id,
                                "stop": ["</mem_query>"]
                            });
                            if let Some(rp) = self.config.repeat_penalty {
                                obj["repeat_penalty"] = serde_json::json!(rp);
                            }
                            if let Some(m) = effective_model.as_deref().filter(|s| !s.is_empty()) {
                                obj["model"] = serde_json::Value::String(m.to_string());
                            }
                            ("/v1/completions", obj)
                        }
                    }
                };

                if let Some(effort) = family_reasoning_effort.as_deref() {
                    payload_obj["reasoning_effort"] = serde_json::Value::String(effort.to_string());
                }
                let pending_mongrel_kv_raw = self.pending_mongrel_kv_v2_raw.take();
                let pending_mongrel_kv_handle = self.pending_mongrel_kv_page_handle.take();
                let pending_mongrel_kv_sha256 = self.pending_mongrel_kv_sha256.take();
                let pending_mongrel_kv_off = self.pending_mongrel_kv_pos_offset;
                let pending_mongrel_kv_attn_sculpt = self.pending_mongrel_kv_attn_sculpt.take();
                let stage_hash_ms = self.pending_mongrel_kv_stage_ms;
                self.pending_mongrel_kv_pos_offset = 0;
                self.pending_mongrel_kv_n_tokens = 0;
                self.pending_mongrel_kv_stage_ms = 0.0;
                let raw_mongrel_kv_bytes = pending_mongrel_kv_raw.as_ref().map_or(0, |b| b.len());
                let mongrel_kv_sent =
                    pending_mongrel_kv_raw.is_some() || pending_mongrel_kv_handle.is_some();
                payload_obj["include_tripi_stats"] = serde_json::json!(true);
                // Lazily base64-encode raw MongrelKV bytes ONLY on cold register, inline fallback, or 404 retry
                // so warm-handle hits avoid encoding ~34 MiB -> ~45 MiB per request (Codex R30 P2-01).
                let mut lazy_mongrel_kv_b64: Option<String> = None;
                let mut b64_encode_ms = 0.0f64;
                let mut register_ms = 0.0f64;
                let get_mongrel_kv_b64 =
                    |slot: &mut Option<String>, enc_ms: &mut f64| -> Option<String> {
                        if slot.is_none() {
                            let t_b64 = std::time::Instant::now();
                            *slot = pending_mongrel_kv_raw
                                .as_deref()
                                .map(|v| encode_base64_rfc4648(v.as_slice()));
                            *enc_ms += t_b64.elapsed().as_secs_f64() * 1000.0;
                        }
                        slot.clone()
                    };
                if self.supports_literal_hints() && !self.pending_literal_hints.is_empty() {
                    payload_obj["literal_hints"] = serde_json::json!(self.pending_literal_hints);
                }
                let tenant_key = self
                    .runtime_tenant_id
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("default")
                    .to_string();
                if let Some(ref tid) = self.runtime_tenant_id {
                    if !tid.is_empty() {
                        payload_obj["tenant_id"] = serde_json::Value::String(tid.clone());
                    }
                }
                let mut used_handle: Option<String> = None;
                let mut used_inline_fallback = false;
                if let Some(ref handle) = pending_mongrel_kv_handle {
                    if self.supports_mongrel_kv_page_cache() {
                        let key = (tenant_key.clone(), handle.clone());
                        let is_warm = self.registered_mongrel_kv_handles.iter().any(|k| k == &key);
                        if is_warm {
                            used_handle = Some(handle.clone());
                        } else if let Some(ref exp_sha) = pending_mongrel_kv_sha256 {
                            let use_bin = self.supports_mongrel_kv_binary_put();
                            let reg_out_opt = if use_bin {
                                if let Some(raw_bytes) = pending_mongrel_kv_raw.as_deref() {
                                    let t_reg = std::time::Instant::now();
                                    let out = register_mongrel_kv_page_binary_http(
                                        &host,
                                        port,
                                        handle,
                                        exp_sha,
                                        raw_bytes.as_slice(),
                                        self.runtime_tenant_id.as_deref(),
                                        effective_model.as_deref(),
                                    )?;
                                    register_ms += t_reg.elapsed().as_secs_f64() * 1000.0;
                                    Some(out)
                                } else {
                                    None
                                }
                            } else if let Some(b64) =
                                get_mongrel_kv_b64(&mut lazy_mongrel_kv_b64, &mut b64_encode_ms)
                            {
                                let t_reg = std::time::Instant::now();
                                let out = register_mongrel_kv_page_http(
                                    &host,
                                    port,
                                    handle,
                                    exp_sha,
                                    &b64,
                                    self.runtime_tenant_id.as_deref(),
                                )?;
                                register_ms += t_reg.elapsed().as_secs_f64() * 1000.0;
                                Some(out)
                            } else {
                                None
                            };
                            if let Some(reg_out) = reg_out_opt {
                                match reg_out {
                                    MongrelKvRegisterOutcome::Registered => {
                                        self.remember_mongrel_kv_handle(key);
                                        used_handle = Some(handle.clone());
                                    }
                                    MongrelKvRegisterOutcome::CacheFullFallback => {
                                        used_inline_fallback = true;
                                    }
                                }
                            }
                        }
                    } else {
                        used_inline_fallback = true;
                    }
                } else if pending_mongrel_kv_raw.is_some() {
                    used_inline_fallback = true;
                }

                if let Some(ref h) = used_handle {
                    payload_obj["mongrel_kv_page_handle"] = serde_json::Value::String(h.clone());
                    if pending_mongrel_kv_off > 0 {
                        payload_obj["mongrel_kv_pos_offset"] =
                            serde_json::json!(pending_mongrel_kv_off);
                    }
                } else if used_inline_fallback {
                    if let Some(b64) =
                        get_mongrel_kv_b64(&mut lazy_mongrel_kv_b64, &mut b64_encode_ms)
                    {
                        payload_obj["mongrel_kv_v2_b64"] = serde_json::Value::String(b64);
                        if pending_mongrel_kv_off > 0 {
                            payload_obj["mongrel_kv_pos_offset"] =
                                serde_json::json!(pending_mongrel_kv_off);
                        }
                    }
                }
                let has_memory_ctx = self.has_injected_memory_this_turn
                    || used_handle.is_some()
                    || used_inline_fallback
                    || self.pending_hybrid_page_handle.is_some();
                let mut sculpt_sent = false;
                if (used_handle.is_some() || used_inline_fallback)
                    && self.supports_mongrel_kv_attn_sculpt()
                {
                    if let Some(ref sculpt) = pending_mongrel_kv_attn_sculpt {
                        payload_obj["mongrel_kv_attn_sculpt"] = serde_json::to_value(sculpt)?;
                        sculpt_sent = true;
                    }
                }
                if self.discovered_supports_per_request_lora_scale == Some(true) && has_memory_ctx {
                    if let Some(scale) = self
                        .lora_memory_scale_override
                        .or(self.discovered_lora_memory_scale)
                        .filter(|s| s.is_finite() && (0.0..=16.0).contains(s))
                    {
                        payload_obj["lora_scale"] = serde_json::json!(scale);
                    }
                }

                let t_http = std::time::Instant::now();
                let (status_code, status_text, body_bytes) =
                    post_json_http_raw(&host, port, path, &payload_obj.to_string())?;
                let mut http_roundtrip_ms = t_http.elapsed().as_secs_f64() * 1000.0;
                let body_bytes = if status_code == 404 {
                    if let Some(ref h) = used_handle {
                        let key = (tenant_key.clone(), h.clone());
                        self.registered_mongrel_kv_handles.retain(|k| k != &key);
                        if let Some(ref exp_sha) = pending_mongrel_kv_sha256 {
                            if pending_mongrel_kv_raw.is_some() {
                                let mut retry_obj = payload_obj.clone();
                                retry_obj
                                    .as_object_mut()
                                    .map(|m| m.remove("mongrel_kv_page_handle"));
                                let reg_out = if self.supports_mongrel_kv_binary_put() {
                                    let raw_bytes = pending_mongrel_kv_raw.as_deref().unwrap();
                                    let t_reg = std::time::Instant::now();
                                    let out = register_mongrel_kv_page_binary_http(
                                        &host,
                                        port,
                                        h,
                                        exp_sha,
                                        raw_bytes.as_slice(),
                                        self.runtime_tenant_id.as_deref(),
                                        effective_model.as_deref(),
                                    )?;
                                    register_ms += t_reg.elapsed().as_secs_f64() * 1000.0;
                                    out
                                } else {
                                    let b64 = get_mongrel_kv_b64(
                                        &mut lazy_mongrel_kv_b64,
                                        &mut b64_encode_ms,
                                    )
                                    .expect("pending_mongrel_kv_raw checked Some");
                                    let t_reg = std::time::Instant::now();
                                    let out = register_mongrel_kv_page_http(
                                        &host,
                                        port,
                                        h,
                                        exp_sha,
                                        &b64,
                                        self.runtime_tenant_id.as_deref(),
                                    )?;
                                    register_ms += t_reg.elapsed().as_secs_f64() * 1000.0;
                                    out
                                };
                                match reg_out {
                                    MongrelKvRegisterOutcome::Registered => {
                                        self.remember_mongrel_kv_handle(key);
                                        retry_obj["mongrel_kv_page_handle"] =
                                            serde_json::Value::String(h.clone());
                                    }
                                    MongrelKvRegisterOutcome::CacheFullFallback => {
                                        let b64 = get_mongrel_kv_b64(
                                            &mut lazy_mongrel_kv_b64,
                                            &mut b64_encode_ms,
                                        )
                                        .expect("pending_mongrel_kv_raw checked Some");
                                        retry_obj["mongrel_kv_v2_b64"] =
                                            serde_json::Value::String(b64);
                                        used_inline_fallback = true;
                                        used_handle = None;
                                    }
                                }
                                let t_http2 = std::time::Instant::now();
                                let (retry_status, retry_status_text, retry_body) =
                                    post_json_http_raw(&host, port, path, &retry_obj.to_string())?;
                                http_roundtrip_ms += t_http2.elapsed().as_secs_f64() * 1000.0;
                                if !(200..300).contains(&retry_status) {
                                    return Err(MindfallError::Runtime(format!(
                                        "tripi-server HTTP {retry_status_text} after resident MongrelKV re-register: {}",
                                        String::from_utf8_lossy(&retry_body)
                                    )));
                                }
                                retry_body
                            } else {
                                return Err(MindfallError::Runtime(format!(
                                    "tripi-server HTTP 404 for resident MongrelKV handle {h} with no fallback bytes"
                                )));
                            }
                        } else {
                            return Err(MindfallError::Runtime(format!(
                                "tripi-server HTTP 404 for resident MongrelKV handle {h} with no fallback sha256"
                            )));
                        }
                    } else {
                        return Err(MindfallError::Runtime(format!(
                            "tripi-server HTTP {status_text}: {}",
                            String::from_utf8_lossy(&body_bytes)
                        )));
                    }
                } else if !(200..300).contains(&status_code) {
                    return Err(MindfallError::Runtime(format!(
                        "tripi-server HTTP {status_text}: {}",
                        String::from_utf8_lossy(&body_bytes)
                    )));
                } else {
                    body_bytes
                };
                let parsed: serde_json::Value = serde_json::from_slice(&body_bytes)?;
                let ts_stats = parsed.get("tripi_stats");
                self.last_renderer_digest = ts_stats
                    .and_then(|t| t.get("renderer_digest"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);
                self.last_prompt_sha256 = ts_stats
                    .and_then(|t| t.get("prompt_sha256"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);
                self.enforce_renderer_digest()?;
                if mongrel_kv_sent {
                    if parsed.get("mongrel_kv_injected").and_then(|v| v.as_bool()) != Some(true) {
                        return Err(MindfallError::Runtime(
                            "tripi-server did not confirm mongrel_kv_injected=true for MongrelKV v2 request"
                                .into(),
                        ));
                    }
                    self.confirmed_mongrel_kv_injected = true;
                }
                let ts_obj = parsed.get("tripi_stats");
                let num_opt = |k: &str| {
                    parsed
                        .get(k)
                        .and_then(|v| v.as_f64())
                        .or_else(|| ts_obj.and_then(|t| t.get(k)).and_then(|v| v.as_f64()))
                };
                let u64_opt = |k: &str| {
                    parsed
                        .get(k)
                        .and_then(|v| v.as_u64())
                        .or_else(|| ts_obj.and_then(|t| t.get(k)).and_then(|v| v.as_u64()))
                };
                let bool_opt = |k: &str| {
                    parsed
                        .get(k)
                        .and_then(|v| v.as_bool())
                        .or_else(|| ts_obj.and_then(|t| t.get(k)).and_then(|v| v.as_bool()))
                };
                let str_opt = |k: &str| {
                    parsed
                        .get(k)
                        .and_then(|v| v.as_str())
                        .or_else(|| ts_obj.and_then(|t| t.get(k)).and_then(|v| v.as_str()))
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string)
                };
                let mongrel_kv_attn_sculpt_resp =
                    bool_opt("mongrel_kv_attn_sculpt").or_else(|| bool_opt("mkkv_attn_sculpt"));
                if sculpt_sent && mongrel_kv_attn_sculpt_resp != Some(true) {
                    return Err(MindfallError::Runtime(
                        "tripi-server did not confirm mkkv_attn_sculpt=true for sculpted MongrelKV request"
                            .into(),
                    ));
                }
                let step_tel = KvTurnTelemetry {
                    stage_hash_ms,
                    b64_encode_ms,
                    register_ms,
                    http_roundtrip_ms,
                    used_resident_handle: used_handle.is_some(),
                    used_inline_fallback,
                    mongrel_kv_injected: mongrel_kv_sent && self.confirmed_mongrel_kv_injected,
                    raw_mongrel_kv_bytes,
                    ttft_ms: num_opt("ttft_ms"),
                    decode_tps: num_opt("decode_tps"),
                    pp_tps: num_opt("pp_tps"),
                    toks_per_pass: num_opt("toks_per_pass"),
                    // TriPi v1.16.2 wire-protocol literal fallback for telemetry keys.
                    mongrel_kv_dequant_ms: num_opt("mongrel_kv_dequant_ms")
                        .or_else(|| num_opt("mkkv_dequant_ms")),
                    mongrel_kv_inject_ms: num_opt("mongrel_kv_inject_ms")
                        .or_else(|| num_opt("mkkv_inject_ms")),
                    pld_l2_accepted: u64_opt("pld_l2_accepted"),
                    prefix_hit: bool_opt("prefix_hit"),
                    mongrel_kv_attn_sculpt: mongrel_kv_attn_sculpt_resp,
                    mongrel_kv_decode_pos_shift: u64_opt("mongrel_kv_decode_pos_shift")
                        .or_else(|| u64_opt("mkkv_decode_pos_shift"))
                        .and_then(|v| u32::try_from(v).ok()),
                    mongrel_kv_cite_lock_triggered: bool_opt("mongrel_kv_cite_lock_triggered")
                        .or_else(|| bool_opt("mkkv_cite_lock_triggered")),
                    mongrel_kv_cited_chunk_id: str_opt("mongrel_kv_cited_chunk_id")
                        .or_else(|| str_opt("mkkv_cited_chunk_id")),
                    hybrid_state_inject_ms: num_opt("hybrid_state_inject_ms"),
                    retrieval_ms: None,
                    page_resolution_ms: None,
                };
                // Preserve first-step MongrelKV injection metrics and TTFT across multi-step
                // continuation turns while accumulating total HTTP roundtrip latency (Codex P2-04).
                self.last_kv_telemetry = match self.last_kv_telemetry.take() {
                    Some(mut prev) if prev.mongrel_kv_injected && !step_tel.mongrel_kv_injected => {
                        prev.http_roundtrip_ms += step_tel.http_roundtrip_ms;
                        Some(prev)
                    }
                    _ => Some(step_tel),
                };
                let step_usage = parsed.get("usage").and_then(|usage| {
                    let pt = usize::try_from(usage.get("prompt_tokens")?.as_u64()?).ok()?;
                    let ct = usize::try_from(usage.get("completion_tokens")?.as_u64()?).ok()?;
                    Some((pt, ct))
                });
                if let Some((p, c)) = step_usage {
                    self.accum_prompt_tokens = self.accum_prompt_tokens.saturating_add(p);
                    self.accum_completion_tokens = self.accum_completion_tokens.saturating_add(c);
                    self.latest_prompt_tokens = Some(p);
                    self.latest_completion_tokens = Some(c);
                    self.usage_steps += 1;
                } else {
                    self.latest_prompt_tokens = None;
                    self.latest_completion_tokens = None;
                    self.usage_complete = false;
                }
                let choice = parsed
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                    .ok_or_else(|| {
                        MindfallError::Runtime("tripi-server response missing choices[0]".into())
                    })?;
                let finish_reason = choice
                    .get("finish_reason")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                self.last_finish_reason =
                    (!finish_reason.is_empty()).then(|| finish_reason.to_string());
                let content_val = choice
                    .get("message")
                    .and_then(|m| m.get("content"))
                    .or_else(|| choice.get("text"));
                let text = match content_val {
                    Some(serde_json::Value::String(s)) => s.clone(),
                    Some(serde_json::Value::Null) => String::new(),
                    _ => {
                        return Err(MindfallError::Runtime(
                            "tripi-server response missing choices[0].message.content / choices[0].text"
                                .into(),
                        ))
                    }
                };
                let matched_stop = choice
                    .get("matched_stop")
                    .and_then(|v| v.as_str())
                    .or_else(|| choice.get("stop_reason").and_then(|v| v.as_str()));
                let out_text = if finish_reason == "stop" {
                    reappend_stripped_control_closing_tag(&text, matched_stop)
                } else {
                    text
                };
                self.charge_budget_tokens(step_usage.map(|(_, c)| c), &out_text);
                Ok(out_text)
            }
        }
    }
}

/// If the inference server stopped on a control closing tag and stripped the
/// matched stop sequence from its response, re-append the closing tag safely:
/// - When `matched_stop` is explicitly provided by the server, honor it strictly
///   (and never re-append on unrelated stops like `<turn|>`, `<eos>`, `<|im_end|>`).
/// - When `matched_stop` is absent (OpenAI-strict servers like `tripi-server`),
///   ONLY re-append read-only `</mem_query>` when an unclosed `<mem_query ...>`
///   has non-empty body content. NEVER auto-close `<mem_write>` or `<mem_supersede>`.
fn has_tag_boundary(s: &str, prefix_len: usize) -> bool {
    matches!(
        s.as_bytes().get(prefix_len),
        None | Some(b' ' | b'\t' | b'\n' | b'\r' | b'>' | b'/')
    )
}

fn find_tag_close_gt(s: &str) -> Option<usize> {
    let mut in_quote: Option<u8> = None;
    for (idx, b) in s.bytes().enumerate() {
        match in_quote {
            Some(q) if b == q => in_quote = None,
            Some(_) => {}
            None if b == b'"' || b == b'\'' => in_quote = Some(b),
            None if b == b'>' => return Some(idx),
            None => {}
        }
    }
    None
}

fn rfind_tag_with_boundary(text: &str, prefix: &str) -> Option<usize> {
    let mut end = text.len();
    while let Some(pos) = text[..end].rfind(prefix) {
        if has_tag_boundary(&text[pos..], prefix.len()) {
            return Some(pos);
        }
        if pos == 0 {
            break;
        }
        end = pos;
    }
    None
}

fn reappend_stripped_control_closing_tag(text: &str, matched_stop: Option<&str>) -> String {
    if let Some(stop_tag) = matched_stop {
        let open_prefix = match stop_tag {
            "</mem_query>" => "<mem_query",
            "</mem_write>" => "<mem_write",
            "</mem_supersede>" => "<mem_supersede",
            "</mem_retire>" => "<mem_retire",
            _ => return text.to_string(),
        };
        if let Some(open_pos) = rfind_tag_with_boundary(text, open_prefix) {
            let after_open = &text[open_pos..];
            if let Some(rel_gt) = find_tag_close_gt(after_open) {
                let is_self_closing = after_open[..rel_gt].trim_end().ends_with('/');
                if !is_self_closing && !after_open.contains(stop_tag) {
                    let mut out = String::with_capacity(text.len() + stop_tag.len());
                    out.push_str(text);
                    out.push_str(stop_tag);
                    return out;
                }
            }
        }
        return text.to_string();
    }

    if let Some(open_pos) = rfind_tag_with_boundary(text, "<mem_query") {
        let after_open = &text[open_pos..];
        if let Some(rel_gt) = find_tag_close_gt(after_open) {
            let is_self_closing = after_open[..rel_gt].trim_end().ends_with('/');
            if !is_self_closing
                && !after_open.contains("</mem_query>")
                && !after_open[rel_gt + 1..].trim().is_empty()
            {
                let mut out = String::with_capacity(text.len() + "</mem_query>".len());
                out.push_str(text);
                out.push_str("</mem_query>");
                return out;
            }
        }
    }
    text.to_string()
}

/// Render an arch-exact inline assistant continuation prompt matching `tripi_chat_render`
/// so mid-turn `<mem_result>` injections stay inside the same assistant turn as Approach 1 SFT.
fn render_arch_inline_prompt(
    arch: &str,
    base_messages: &[(String, String)],
    inline_assistant_turn: &str,
) -> String {
    let mut out = String::new();
    match arch {
        "gemma4" | "gemma3n" => {
            for (role, content) in base_messages {
                let mapped = match role.as_str() {
                    "developer" => "system",
                    "assistant" => "model",
                    other => other,
                };
                out.push_str("<|turn>");
                out.push_str(mapped);
                out.push('\n');
                out.push_str(content);
                out.push_str("<turn|>\n");
            }
            out.push_str("<|turn>model\n");
            out.push_str(inline_assistant_turn);
        }
        "llama" | "llama3" => {
            out.push_str("<|begin_of_text|>");
            for (role, content) in base_messages {
                out.push_str("<|start_header_id|>");
                out.push_str(role);
                out.push_str("<|end_header_id|>\n\n");
                out.push_str(content);
                out.push_str("<|eot_id|>");
            }
            out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            out.push_str(inline_assistant_turn);
        }
        _ => {
            // Default ChatML / Qwen3.5 format
            for (role, content) in base_messages {
                let mapped = if role == "developer" { "system" } else { role };
                out.push_str("<|im_start|>");
                out.push_str(mapped);
                out.push('\n');
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            out.push_str("<|im_start|>assistant\n");
            out.push_str(inline_assistant_turn);
        }
    }
    out
}

fn is_supported_inline_arch(arch: &str) -> bool {
    matches!(
        arch.to_ascii_lowercase().as_str(),
        "gemma4"
            | "gemma3n"
            | "llama"
            | "llama3"
            | "qwen"
            | "qwen2"
            | "qwen3"
            | "qwen3.5"
            | "chatml"
    )
}

fn connect_with_timeout(host: &str, port: u16, timeout: Duration) -> std::io::Result<TcpStream> {
    let addrs: Vec<_> = (host, port).to_socket_addrs()?.collect();
    let mut last_err = std::io::Error::new(
        std::io::ErrorKind::AddrNotAvailable,
        format!("no resolved addresses for {host}:{port}"),
    );
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(stream) => return Ok(stream),
            Err(e) => last_err = e,
        }
    }
    Err(last_err)
}

const MAX_HTTP_RESPONSE_BYTES: u64 = 16 * 1024 * 1024;

/// Generous upper bound on UTF-8 scalar characters per BPE model token used solely as a
/// DoS/safety cap when draining pre-generated char-stream backends (`TriPiBackend`).
/// Real BPE token limits are enforced upstream via `max_tokens` in the server/CLI request.
const MAX_UTF8_CHARS_PER_MODEL_TOKEN: usize = 128;

fn max_sample_steps_for_backend<B: LlamaBackend>(backend: &B, token_budget: usize) -> usize {
    if backend.sample_steps_are_utf8_chars() {
        token_budget
            .saturating_mul(MAX_UTF8_CHARS_PER_MODEL_TOKEN)
            .min(MAX_HTTP_RESPONSE_BYTES as usize)
    } else {
        token_budget
    }
}

/// Resolve reported generated model tokens for a completed turn:
/// - Returns `0` when the turn had zero generation step budget.
/// - Prefers authoritative server `usage.completion_tokens` delta when available (unless a
///   char-stream server reported `0` tokens for non-empty text).
/// - For char-stream backends without usable server `usage` (e.g. `TriPiMode::Cli` or HTTP
///   servers omitting `usage`), estimates model BPE tokens from the drained generated text
///   instead of reporting raw UTF-8 character counts.
/// - For real token-by-token backends, returns exact `sampled_steps`.
fn resolved_tokens_generated<B: LlamaBackend>(
    backend: &B,
    max_sample_steps: usize,
    sampled_steps: usize,
    prev_completion_tokens: usize,
    generated_text: &str,
) -> usize {
    if max_sample_steps == 0 {
        return 0;
    }
    if let Some((_, completion)) = backend.last_usage() {
        let delta = completion.saturating_sub(prev_completion_tokens);
        if delta > 0 || generated_text.is_empty() || !backend.sample_steps_are_utf8_chars() {
            return delta;
        }
    }
    if backend.sample_steps_are_utf8_chars() {
        if generated_text.is_empty() {
            0
        } else {
            crate::protocol::estimate_model_tokens(generated_text).max(1)
        }
    } else {
        sampled_steps
    }
}

fn read_bounded_http_response(stream: &mut impl std::io::Read) -> std::io::Result<Vec<u8>> {
    let mut raw = Vec::new();
    let mut limited = stream.take(MAX_HTTP_RESPONSE_BYTES + 1);
    limited.read_to_end(&mut raw)?;
    if raw.len() as u64 > MAX_HTTP_RESPONSE_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("HTTP response exceeded {MAX_HTTP_RESPONSE_BYTES} byte limit"),
        ));
    }
    Ok(raw)
}

fn http_get_json(host: &str, port: u16, path: &str) -> Option<serde_json::Value> {
    let addr = format!("{host}:{port}");
    let mut stream = connect_with_timeout(host, port, Duration::from_secs(5)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).ok()?;
    let raw = read_bounded_http_response(&mut stream).ok()?;
    let body = extract_http_body(&raw).ok()?;
    serde_json::from_slice(&body).ok()
}

#[derive(Debug, Default, Clone)]
struct ServerDiscovery {
    health_ok: bool,
    model_id: Option<String>,
    arch: Option<String>,
    effective_context_window: Option<usize>,
    has_fused_topk: Option<bool>,
    supports_assistant_prefill: Option<bool>,
    supports_per_request_lora_scale: Option<bool>,
    lora_memory_scale: Option<f32>,
    lora_plain_scale: Option<f32>,
    supports_mongrel_kv_v2: Option<bool>,
    supports_mongrel_kv_page_cache: Option<bool>,
    supports_mongrel_kv_binary_put: Option<bool>,
    supports_mongrel_kv_kv_min_pos: Option<bool>,
    supports_mongrel_kv_attn_sculpt: Option<bool>,
    supports_literal_hints: Option<bool>,
    supports_cascade_hybrid_state: Option<bool>,
    supports_qwen4_hybrid_state: Option<bool>,
    hybrid_budget_geometry: Option<HybridPageBudgetGeometry>,
}

impl ServerDiscovery {
    fn has_any(&self) -> bool {
        self.model_id.is_some()
            || self.arch.is_some()
            || self.effective_context_window.is_some()
            || self.has_fused_topk.is_some()
            || self.supports_assistant_prefill.is_some()
            || self.supports_per_request_lora_scale.is_some()
            || self.lora_memory_scale.is_some()
            || self.lora_plain_scale.is_some()
            || self.supports_mongrel_kv_v2.is_some()
            || self.supports_mongrel_kv_page_cache.is_some()
            || self.supports_mongrel_kv_binary_put.is_some()
            || self.supports_mongrel_kv_kv_min_pos.is_some()
            || self.supports_mongrel_kv_attn_sculpt.is_some()
            || self.supports_literal_hints.is_some()
            || self.supports_cascade_hybrid_state.is_some()
            || self.supports_qwen4_hybrid_state.is_some()
            || self.hybrid_budget_geometry.is_some()
    }
}

fn parse_hybrid_budget_geometry_from_health(
    health: &serde_json::Value,
) -> Option<HybridPageBudgetGeometry> {
    // Never guess fixed recurrent-state overhead (which varies widely with Mamba/GDN dims):
    // require explicit `hybrid_fixed_expanded_bytes` on `/health`.
    let fixed_expanded_bytes = health
        .get("hybrid_fixed_expanded_bytes")
        .and_then(|v| v.as_u64())?;
    if let Some(expanded_bytes_per_token) = health
        .get("hybrid_expanded_bytes_per_token")
        .and_then(|v| v.as_u64())
        .filter(|&v| v > 0)
    {
        return Some(HybridPageBudgetGeometry {
            fixed_expanded_bytes,
            expanded_bytes_per_token,
        });
    }
    let n_kv_heads = health
        .get("n_kv_heads")
        .and_then(|v| v.as_u64())
        .filter(|&v| v > 0)?;
    let head_dim = health
        .get("head_dim")
        .and_then(|v| v.as_u64())
        .filter(|&v| v > 0)?;
    if let Some(n_qsa) = health
        .get("n_qsa")
        .and_then(|v| v.as_u64())
        .filter(|&v| v > 0)
    {
        let has_mtp = health
            .get("has_mtp")
            .and_then(|v| v.as_bool().map(u64::from).or_else(|| v.as_u64()))
            .unwrap_or(1)
            .min(1);
        let kv_layers = n_qsa.checked_add(has_mtp)?;
        let kv_per_tok = kv_layers
            .checked_mul(2)?
            .checked_mul(n_kv_heads)?
            .checked_mul(head_dim)?
            .checked_mul(4)?;
        // Require explicit `idx_hd` (note `0` is valid for non-indexer Qwen3.5/MiniCPM-V-4.7
        // models) rather than guessing `128`, which would under-bound models with `idx_hd > 128`.
        let idx_hd = health.get("idx_hd").and_then(|v| v.as_u64())?;
        // Default omitted `idx_kpool` conservatively to `1` (worst-case pooling density) so
        // models with `idx_kpool = 4` (Qwen4-35B) are never under-bounded.
        let idx_kpool = health
            .get("idx_kpool")
            .and_then(|v| v.as_u64())
            .filter(|&v| v > 0)
            .unwrap_or(1);
        let pool_per_tok = idx_hd.checked_mul(4)?.div_ceil(idx_kpool);
        let per_tok = kv_per_tok
            .checked_add(4)?
            .checked_add(n_qsa.checked_mul(pool_per_tok)?)?;
        return Some(HybridPageBudgetGeometry {
            fixed_expanded_bytes,
            expanded_bytes_per_token: per_tok,
        });
    }
    if let Some(n_attn) = health
        .get("n_attn")
        .and_then(|v| v.as_u64())
        .filter(|&v| v > 0)
    {
        let per_tok = n_attn
            .checked_mul(2)?
            .checked_mul(n_kv_heads)?
            .checked_mul(head_dim)?
            .checked_mul(4)?;
        return Some(HybridPageBudgetGeometry {
            fixed_expanded_bytes,
            expanded_bytes_per_token: per_tok,
        });
    }
    None
}

fn discover_server_info(host: &str, port: u16) -> ServerDiscovery {
    let mut disc = ServerDiscovery::default();
    if let Some(health) = http_get_json(host, port, "/health") {
        disc.health_ok = true;
        disc.model_id = health
            .get("model")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        disc.arch = health
            .get("arch")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        disc.effective_context_window = health
            .get("effective_context_window")
            .and_then(|v| v.as_u64())
            .filter(|&v| v > 0)
            .or_else(|| {
                health
                    .get("global_kv_window")
                    .and_then(|v| v.as_u64())
                    .filter(|&v| v > 0)
            })
            .or_else(|| {
                health
                    .get("tmax")
                    .and_then(|v| v.as_u64())
                    .filter(|&v| v > 0)
            })
            .map(|v| v as usize);
        disc.has_fused_topk = health.get("has_fused_topk").and_then(|v| v.as_bool());
        disc.supports_assistant_prefill = health
            .get("supports_assistant_prefill")
            .and_then(|v| v.as_bool());
        disc.supports_per_request_lora_scale = health
            .get("supports_per_request_lora_scale")
            .and_then(|v| v.as_bool());
        disc.lora_memory_scale = health
            .get("lora_memory_scale")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .filter(|v| v.is_finite() && (0.0..=16.0).contains(v));
        disc.lora_plain_scale = health
            .get("lora_plain_scale")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .filter(|v| v.is_finite() && (0.0..=16.0).contains(v));
        disc.supports_mongrel_kv_v2 = health
            .get("supports_mongrel_kv_v2")
            .and_then(|v| v.as_bool());
        disc.supports_mongrel_kv_page_cache = health
            .get("supports_mongrel_kv_page_cache")
            .and_then(|v| v.as_bool());
        // TriPi v1.16.2 wire-protocol literal fallbacks for /health capabilities.
        disc.supports_mongrel_kv_binary_put = health
            .get("supports_mongrel_kv_binary_put")
            .or_else(|| health.get("supports_mkkv_binary_put"))
            .and_then(|v| v.as_bool());
        disc.supports_mongrel_kv_kv_min_pos = health
            .get("supports_mongrel_kv_kv_min_pos")
            .or_else(|| health.get("supports_mkkv_kv_min_pos"))
            .and_then(|v| v.as_bool());
        disc.supports_mongrel_kv_attn_sculpt = health
            .get("supports_mongrelkv_attn_sculpt")
            .and_then(|v| v.as_bool());
        disc.supports_literal_hints = health
            .get("supports_literal_hints")
            .and_then(|v| v.as_bool());
        // Hybrid-state flags are parsed independently: a missing key is false,
        // and neither flag is ever derived from an MKKV capability flag.
        disc.supports_cascade_hybrid_state = health
            .get("supports_cascade_hybrid_state")
            .and_then(|v| v.as_bool());
        disc.supports_qwen4_hybrid_state = health
            .get("supports_qwen4_hybrid_state")
            .and_then(|v| v.as_bool());
        disc.hybrid_budget_geometry = parse_hybrid_budget_geometry_from_health(&health);
    }
    if disc.model_id.is_none() {
        if let Some(models) = http_get_json(host, port, "/v1/models") {
            disc.model_id = models
                .get("data")
                .and_then(|d| d.as_array())
                .and_then(|a| a.first())
                .and_then(|m| m.get("id"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
        }
    }
    disc
}

fn discover_llama_server_info(host: &str, port: u16) -> ServerDiscovery {
    let mut disc = ServerDiscovery::default();
    let parse_mkkv_caps = |doc: &serde_json::Value, d: &mut ServerDiscovery| {
        if d.supports_mongrel_kv_v2.is_none() {
            d.supports_mongrel_kv_v2 = doc.get("supports_mongrel_kv_v2").and_then(|v| v.as_bool());
        }
        if d.supports_mongrel_kv_page_cache.is_none() {
            d.supports_mongrel_kv_page_cache = doc
                .get("supports_mongrel_kv_page_cache")
                .and_then(|v| v.as_bool());
        }
        if d.supports_mongrel_kv_binary_put.is_none() {
            d.supports_mongrel_kv_binary_put = doc
                .get("supports_mongrel_kv_binary_put")
                .or_else(|| doc.get("supports_mkkv_binary_put"))
                .and_then(|v| v.as_bool());
        }
        if d.supports_mongrel_kv_kv_min_pos.is_none() {
            d.supports_mongrel_kv_kv_min_pos = doc
                .get("supports_mongrel_kv_kv_min_pos")
                .or_else(|| doc.get("supports_mkkv_kv_min_pos"))
                .and_then(|v| v.as_bool());
        }
    };
    if let Some(props) = http_get_json(host, port, "/props") {
        disc.health_ok = true;
        disc.effective_context_window = props
            .get("default_generation_settings")
            .and_then(|s| s.get("n_ctx"))
            .and_then(|v| v.as_u64())
            .filter(|&v| v > 0)
            .map(|v| v as usize);
        parse_mkkv_caps(&props, &mut disc);
    } else if let Some(health) = http_get_json(host, port, "/health") {
        disc.health_ok = true;
        parse_mkkv_caps(&health, &mut disc);
    }
    if let Some(models) = http_get_json(host, port, "/v1/models") {
        disc.model_id = models
            .get("data")
            .and_then(|d| d.as_array())
            .and_then(|a| a.first())
            .and_then(|m| m.get("id"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
    }
    disc
}

fn headers_have_chunked_transfer_encoding(headers: &str) -> bool {
    headers.lines().skip(1).any(|line| {
        line.split_once(':').is_some_and(|(k, v)| {
            k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.split(',')
                    .any(|tok| tok.trim().eq_ignore_ascii_case("chunked"))
        })
    })
}

fn decode_http_chunked_body(raw_body: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw_body.len() {
        let rel_crlf = raw_body[pos..]
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| {
                MindfallError::Runtime(
                    "malformed chunked HTTP response: missing chunk size CRLF".into(),
                )
            })?;
        let size_line = std::str::from_utf8(&raw_body[pos..pos + rel_crlf])
            .map_err(|_| MindfallError::Runtime("non-UTF-8 chunk size in HTTP response".into()))?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        if hex_part.is_empty() {
            return Err(MindfallError::Runtime(
                "empty chunk size in chunked HTTP response".into(),
            ));
        }
        let chunk_len = usize::from_str_radix(hex_part, 16).map_err(|_| {
            MindfallError::Runtime(format!("invalid chunk size '{hex_part}' in HTTP response"))
        })?;
        pos += rel_crlf + 2;
        if chunk_len == 0 {
            return Ok(out);
        }
        let end = pos.checked_add(chunk_len).ok_or_else(|| {
            MindfallError::Runtime("chunked HTTP response length overflow".into())
        })?;
        let end_crlf = end.checked_add(2).ok_or_else(|| {
            MindfallError::Runtime("chunked HTTP response length overflow".into())
        })?;
        if end_crlf > raw_body.len() || &raw_body[end..end_crlf] != b"\r\n" {
            return Err(MindfallError::Runtime(
                "truncated chunk payload or missing trailing CRLF in HTTP response".into(),
            ));
        }
        let next_out_len = out.len().checked_add(chunk_len).ok_or_else(|| {
            MindfallError::Runtime("decoded chunked HTTP body length overflow".into())
        })?;
        if next_out_len as u64 > MAX_HTTP_RESPONSE_BYTES {
            return Err(MindfallError::Runtime(format!(
                "decoded chunked HTTP body exceeded {MAX_HTTP_RESPONSE_BYTES} byte limit"
            )));
        }
        out.extend_from_slice(&raw_body[pos..end]);
        pos = end_crlf;
    }
    Err(MindfallError::Runtime(
        "truncated chunked HTTP response: missing terminating 0-length chunk".into(),
    ))
}

fn split_and_decode_http_body(raw: &[u8]) -> Result<(&str, Vec<u8>)> {
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| {
            MindfallError::Runtime("malformed HTTP response from tripi-server".into())
        })?;
    let headers = std::str::from_utf8(&raw[..sep])
        .map_err(|_| MindfallError::Runtime("non-UTF-8 HTTP headers from tripi-server".into()))?;
    let raw_body = &raw[sep + 4..];
    let decoded = if headers_have_chunked_transfer_encoding(headers) {
        decode_http_chunked_body(raw_body)?
    } else {
        raw_body.to_vec()
    };
    Ok((headers, decoded))
}

fn extract_http_body(raw: &[u8]) -> Result<Vec<u8>> {
    let (headers, body) = split_and_decode_http_body(raw)?;
    let status_line = headers.lines().next().unwrap_or("");
    if !status_line.contains(" 200 ") && !status_line.ends_with(" 200") {
        let snippet_raw = String::from_utf8_lossy(&body);
        let snippet: String = snippet_raw.trim().chars().take(512).collect();
        if snippet.is_empty() {
            return Err(MindfallError::Runtime(format!(
                "tripi-server returned HTTP error: {status_line}"
            )));
        }
        return Err(MindfallError::Runtime(format!(
            "tripi-server returned HTTP error: {status_line}: {snippet}"
        )));
    }
    Ok(body)
}

impl LlamaBackend for TriPiBackend {
    fn tokenize(&self, text: &str, _add_special: bool) -> Result<Vec<LlamaToken>> {
        Ok(encode_char_tokens(text))
    }

    fn detokenize(&self, token: LlamaToken) -> Result<String> {
        Ok(decode_char_token(token, "TriPiBackend")?.to_string())
    }

    fn ingest_tokens(&mut self, tokens: &[LlamaToken]) -> Result<()> {
        let mut segment = String::with_capacity(tokens.len());
        for &tok in tokens {
            segment.push(decode_char_token(tok, "TriPiBackend")?);
        }
        self.context.push_str(&segment);
        if self.chat_messages.is_empty() {
            if let Some(hist) = self.preset_history.take() {
                self.base_chat_messages = hist.clone();
                self.chat_messages = hist;
            } else {
                if let Some(sys) = self
                    .config
                    .system_prompt
                    .as_deref()
                    .filter(|s| !s.is_empty())
                {
                    self.chat_messages.push(("system".into(), sys.to_string()));
                }
                self.chat_messages.push(("user".into(), segment));
                self.base_chat_messages = self.chat_messages.clone();
            }
            self.inline_assistant_turn.clear();
            self.in_mid_turn_continuation = false;
            self.discovery_attempted_this_turn = false;
            self.has_injected_memory_this_turn = false;
        } else {
            let asst = std::mem::take(&mut self.pending_assistant);
            if !asst.is_empty() {
                self.chat_messages.push(("assistant".into(), asst.clone()));
                self.inline_assistant_turn.push_str(&asst);
            }
            if !self.inline_assistant_turn.ends_with('\n') && !self.inline_assistant_turn.is_empty()
            {
                self.inline_assistant_turn.push('\n');
            }
            self.inline_assistant_turn.push_str(&segment);
            self.inline_assistant_turn.push('\n');
            self.chat_messages.push(("user".into(), segment));
            self.in_mid_turn_continuation = true;
        }
        // Discard any pre-result buffered lookahead so the next decode step is
        // strictly conditioned on the newly injected `<mem_result>`.
        self.buffer.clear();
        self.cursor = 0;
        self.needs_generation = true;
        self.kv_pos += tokens.len();
        Ok(())
    }

    fn sample_next_token(&mut self) -> Result<Option<LlamaToken>> {
        if self.needs_generation {
            self.needs_generation = false;
            self.buffer = self.fetch_next_chunk()?.chars().collect();
            self.cursor = 0;
        }
        if self.cursor >= self.buffer.len() {
            return Ok(None);
        }
        let c = self.buffer[self.cursor];
        self.cursor += 1;
        self.context.push(c);
        self.pending_assistant.push(c);
        self.kv_pos += 1;
        Ok(Some((c as i32) + 1))
    }

    fn kv_position(&self) -> usize {
        self.kv_pos
    }

    fn reset_kv(&mut self) -> Result<()> {
        self.context.clear();
        self.base_chat_messages.clear();
        self.chat_messages.clear();
        self.preset_history = None;
        self.pending_assistant.clear();
        self.inline_assistant_turn.clear();
        self.in_mid_turn_continuation = false;
        self.discovery_attempted_this_turn = false;
        self.accum_prompt_tokens = 0;
        self.accum_completion_tokens = 0;
        self.accum_budget_tokens = 0;
        self.runtime_turn_budget_baseline = 0;
        self.latest_prompt_tokens = None;
        self.latest_completion_tokens = None;
        self.usage_steps = 0;
        self.usage_complete = true;
        self.session_conversation_id = self
            .config
            .conversation_id
            .clone()
            .unwrap_or_else(|| format!("mindfall-{}", current_wall_clock_ns()));
        self.buffer.clear();
        self.cursor = 0;
        self.needs_generation = false;
        self.kv_pos = 0;
        self.step_count = 0;
        self.clear_pending_mongrel_kv_state();
        self.pending_literal_hints.clear();
        self.runtime_tenant_id = None;
        self.has_injected_memory_this_turn = false;
        self.last_finish_reason = None;
        Ok(())
    }

    fn set_chat_history(&mut self, messages: &[(String, String)], conversation_id: Option<&str>) {
        // Clear all per-turn state for warm multi-turn reuse while preserving
        // discovered server capabilities and session conversation identity.
        self.context.clear();
        self.base_chat_messages.clear();
        self.chat_messages.clear();
        self.preset_history = Some(messages.to_vec());
        self.pending_assistant.clear();
        self.inline_assistant_turn.clear();
        self.in_mid_turn_continuation = false;
        self.discovery_attempted_this_turn = false;
        self.accum_prompt_tokens = 0;
        self.accum_completion_tokens = 0;
        self.accum_budget_tokens = 0;
        self.runtime_turn_budget_baseline = 0;
        self.latest_prompt_tokens = None;
        self.latest_completion_tokens = None;
        self.usage_steps = 0;
        self.usage_complete = true;
        self.buffer.clear();
        self.cursor = 0;
        self.needs_generation = false;
        self.kv_pos = 0;
        self.step_count = 0;
        self.clear_pending_mongrel_kv_state();
        self.pending_literal_hints.clear();
        self.has_injected_memory_this_turn = false;
        self.last_finish_reason = None;
        if let Some(cid) = conversation_id.filter(|s| !s.is_empty()) {
            self.session_conversation_id = cid.to_string();
        }
    }

    fn set_memory_context_active(&mut self, active: bool) {
        self.has_injected_memory_this_turn = active;
    }

    fn last_usage(&self) -> Option<(usize, usize)> {
        if self.usage_steps > 0 && self.usage_complete {
            Some((self.accum_prompt_tokens, self.accum_completion_tokens))
        } else {
            None
        }
    }

    fn last_finish_reason(&self) -> Option<&str> {
        self.last_finish_reason.as_deref()
    }

    fn set_max_tokens_per_step(&mut self, max_tokens: Option<usize>) {
        self.turn_max_tokens_override = max_tokens;
    }

    fn raw_max_tokens_per_step_override(&self) -> Option<usize> {
        self.turn_max_tokens_override
    }

    fn effective_max_tokens_per_step(&self) -> Option<usize> {
        self.turn_max_tokens_override
            .or(Some(self.config.max_tokens_per_step))
    }

    fn sample_steps_are_utf8_chars(&self) -> bool {
        true
    }

    fn has_buffered_tokens(&self) -> bool {
        self.cursor < self.buffer.len()
    }

    fn set_turn_token_budget(&mut self, max_tokens: Option<usize>) {
        self.runtime_turn_max_tokens = max_tokens;
        self.runtime_turn_budget_baseline = if max_tokens.is_some() {
            self.accum_budget_tokens
        } else {
            0
        };
    }

    fn raw_turn_token_budget(&self) -> Option<usize> {
        self.runtime_turn_max_tokens
    }

    fn turn_token_budget_state(&self) -> (Option<usize>, usize) {
        (
            self.runtime_turn_max_tokens,
            self.runtime_turn_budget_baseline,
        )
    }

    fn restore_turn_token_budget_state(&mut self, state: (Option<usize>, usize)) {
        self.runtime_turn_max_tokens = state.0;
        self.runtime_turn_budget_baseline = state.1;
    }

    fn effective_context_window(&self) -> Option<usize> {
        self.config
            .effective_context_window
            .or(self.discovered_effective_context_window)
    }

    fn latest_context_tokens(&self) -> Option<usize> {
        self.latest_prompt_tokens
            .map(|p| p + self.latest_completion_tokens.unwrap_or(0))
            .or_else(|| {
                if self.context.is_empty() {
                    None
                } else {
                    Some(crate::protocol::estimate_model_tokens(&self.context))
                }
            })
    }

    fn remaining_generation_budget(&self) -> Option<usize> {
        Some(self.effective_request_max_tokens())
    }

    fn ensure_capabilities_discovered(&mut self) {
        self.discover_capabilities_once();
    }

    fn supports_mongrel_kv_v2(&self) -> bool {
        self.discovered_supports_mongrel_kv_v2 == Some(true) && self.allows_mongrel_kv_staging()
    }

    fn supports_mongrel_kv_page_cache(&self) -> bool {
        self.discovered_supports_mongrel_kv_page_cache == Some(true)
            && self.allows_mongrel_kv_staging()
    }

    fn supports_cascade_hybrid_state(&self) -> bool {
        self.discovered_supports_cascade_hybrid_state == Some(true)
    }

    fn supports_qwen4_hybrid_state(&self) -> bool {
        self.discovered_supports_qwen4_hybrid_state == Some(true)
    }

    fn inject_mongrel_kv_page(
        &mut self,
        page: &crate::memory_page::PreparedKvPage,
    ) -> Result<bool> {
        if !self.supports_mongrel_kv_v2() {
            return Ok(false);
        }
        if page.tenant_id() <= 0 {
            return Err(MindfallError::Authorization(format!(
                "PreparedKvPage has non-positive tenant_id={}; refusing HTTP MongrelKV injection",
                page.tenant_id()
            )));
        }
        let expected_tid = format!("mf_t{}", page.tenant_id());
        if self.runtime_tenant_id.as_deref() != Some(expected_tid.as_str()) {
            return Err(MindfallError::Authorization(format!(
                "PreparedKvPage tenant_id={} does not match active TriPiBackend tenant_id {:?}",
                page.tenant_id(),
                self.runtime_tenant_id
            )));
        }
        if page.cached_pos_offset() != 0 {
            return Err(MindfallError::Validation(format!(
                "PreparedKvPage has nonzero cached_pos_offset={}; HTTP MongrelKV v2 wire requires zero-origin pages until source+dest offsets are supported",
                page.cached_pos_offset()
            )));
        }
        if self.discovered_supports_mongrel_kv_kv_min_pos == Some(false)
            && (!matches!(page.scope, crate::kv_economics::MongrelKvScope::Full0To23)
                || page.pos_offset() > 0)
        {
            return Err(MindfallError::Validation(format!(
                "Connected tripi-server advertises supports_mongrel_kv_kv_min_pos=false (legacy 16-word .tnpu bundle); refusing partial-scope ({:?}) or offset ({}) MongrelKV page — rebuild bundle with tripi >= 91b7923",
                page.scope,
                page.pos_offset()
            )));
        }
        let raw = page.raw_mongrel_kv_bytes();
        if raw.is_empty() {
            return Err(MindfallError::Validation(
                "PreparedKvPage has empty raw_mongrel_kv_bytes; cannot inject over HTTP".into(),
            ));
        }
        let t_stage = std::time::Instant::now();
        self.confirmed_mongrel_kv_injected = false;
        // Zero-copy Arc clone — avoids duplicating 22–34 MiB raw MongrelKV bytes on every warm turn.
        self.pending_mongrel_kv_v2_raw = Some(page.raw_mongrel_kv_bytes_arc());
        if self.supports_mongrel_kv_page_cache() {
            let pre_sha = page.raw_mongrel_kv_sha256();
            let (handle, sha256) = if !pre_sha.is_empty() && pre_sha.len() >= 32 {
                (
                    format!(
                        "mkkv_{}",
                        /* TriPi v1.16.2 wire-protocol literal */ &pre_sha[..32]
                    ),
                    pre_sha.to_string(),
                )
            } else {
                mongrel_kv_page_handle_and_sha256(raw)
            };
            self.pending_mongrel_kv_page_handle = Some(handle);
            self.pending_mongrel_kv_sha256 = Some(sha256);
        } else {
            self.pending_mongrel_kv_page_handle = None;
            self.pending_mongrel_kv_sha256 = None;
        }
        self.pending_mongrel_kv_pos_offset = page.pos_offset();
        self.pending_mongrel_kv_n_tokens = page.n_tokens;
        self.pending_mongrel_kv_attn_sculpt = None;
        self.pending_mongrel_kv_stage_ms = t_stage.elapsed().as_secs_f64() * 1000.0;
        Ok(true)
    }

    fn confirmed_mongrel_kv_injection(&self) -> Option<bool> {
        Some(self.confirmed_mongrel_kv_injected)
    }

    fn confirmed_hybrid_state_restore(&self) -> Option<bool> {
        self.confirmed_hybrid_state_restored
    }

    fn clear_pending_mongrel_kv_state(&mut self) {
        self.pending_mongrel_kv_v2_raw = None;
        self.pending_mongrel_kv_page_handle = None;
        self.pending_mongrel_kv_sha256 = None;
        self.pending_mongrel_kv_pos_offset = 0;
        self.pending_mongrel_kv_n_tokens = 0;
        self.pending_mongrel_kv_attn_sculpt = None;
        self.pending_mongrel_kv_stage_ms = 0.0;
        self.confirmed_mongrel_kv_injected = false;
        self.last_kv_telemetry = None;
        self.pending_literal_hints.clear();
    }

    fn supports_mongrel_kv_attn_sculpt(&self) -> bool {
        matches!(self.config.mode, TriPiMode::Server { .. })
            && self.discovered_supports_mongrel_kv_attn_sculpt == Some(true)
            && self.allows_mongrel_kv_staging()
    }

    fn set_mongrel_kv_attn_sculpt(
        &mut self,
        sculpt: Option<crate::memory_page::MongrelKvAttnSculptRequest>,
    ) -> Result<()> {
        let Some(req) = sculpt else {
            self.pending_mongrel_kv_attn_sculpt = None;
            return Ok(());
        };
        if !matches!(self.config.mode, TriPiMode::Server { .. }) {
            return Err(MindfallError::Validation(
                "mongrel_kv_attn_sculpt is only supported in TriPiMode::Server".into(),
            ));
        }
        if !self.supports_mongrel_kv_attn_sculpt() {
            return Err(MindfallError::Validation(
                "connected tripi-server does not advertise supports_mongrelkv_attn_sculpt=true"
                    .into(),
            ));
        }
        if (self.pending_mongrel_kv_v2_raw.is_none()
            && self.pending_mongrel_kv_page_handle.is_none())
            || self.pending_mongrel_kv_n_tokens == 0
        {
            return Err(MindfallError::Validation(
                "mongrel_kv_attn_sculpt requires a staged MongrelKV page with n_tokens > 0".into(),
            ));
        }
        req.validate(self.pending_mongrel_kv_n_tokens)?;
        self.pending_mongrel_kv_attn_sculpt = Some(req);
        Ok(())
    }

    fn supports_hybrid_state(&self) -> bool {
        (self.discovered_supports_cascade_hybrid_state == Some(true)
            || self.discovered_supports_qwen4_hybrid_state == Some(true))
            && self
                .discovered_arch
                .as_deref()
                .and_then(hybrid_family_for_arch)
                .is_some()
    }

    fn capture_hybrid_state(
        &mut self,
        request: &HybridCaptureRequest<'_>,
        max_page_bytes: usize,
    ) -> Result<CapturedHybridPage> {
        self.capture_hybrid_state_impl(request, max_page_bytes)
    }

    fn capture_multimodal_hybrid_state(
        &mut self,
        request: &HybridMultimodalCaptureRequest<'_>,
        max_page_bytes: usize,
    ) -> Result<CapturedHybridPage> {
        self.capture_multimodal_hybrid_state_impl(request, max_page_bytes)
    }

    fn load_hybrid_state(
        &mut self,
        family: HybridFamily,
        page_bytes: &[u8],
        tenant_id: &str,
        model: Option<&str>,
    ) -> Result<HybridLoadOutcome> {
        self.load_hybrid_state_impl(family, page_bytes, tenant_id, model)
    }

    fn clear_hybrid_state(&mut self) {
        self.clear_hybrid_state_impl();
    }

    fn keep_hybrid_resident(&self) -> bool {
        self.keep_hybrid_resident
    }

    fn probe_resident_hybrid_state(
        &mut self,
        family: HybridFamily,
        page_ref: &str,
        manifest_digest: &[u8; 32],
        tenant_id: &str,
        model: Option<&str>,
    ) -> Result<Option<HybridLoadOutcome>> {
        self.probe_resident_hybrid_state_impl(family, page_ref, manifest_digest, tenant_id, model)
    }

    fn record_resident_hybrid_page(
        &mut self,
        family: HybridFamily,
        page_ref: &str,
        manifest_digest: &[u8; 32],
        tenant_id: &str,
    ) {
        self.record_resident_hybrid_page_impl(family, page_ref, manifest_digest, tenant_id);
    }

    fn run_hybrid_text_rag_messages(
        &mut self,
        messages: Vec<serde_json::Value>,
        max_tokens: usize,
        model: Option<&str>,
    ) -> Result<String> {
        self.run_hybrid_text_rag_messages_impl(messages, max_tokens, model)
    }

    fn stage_hybrid_restore(
        &mut self,
        tenant_id: &str,
        messages: Vec<serde_json::Value>,
    ) -> Result<()> {
        validate_hybrid_tenant(tenant_id)?;
        if self.pending_hybrid_page_handle.is_none() {
            return Err(MindfallError::Validation(
                "no loaded hybrid page handle to restore".into(),
            ));
        }
        if self.pending_hybrid_tenant.as_deref() != Some(tenant_id) {
            return Err(MindfallError::Authorization(format!(
                "cannot stage hybrid restore for tenant '{tenant_id}': loaded handle is bound to {:?}",
                self.pending_hybrid_tenant
            )));
        }
        self.pending_hybrid_messages = Some(messages);
        self.pending_hybrid_suffix_mode = false;
        self.pending_hybrid_media_digest = None;
        self.pending_hybrid_fallback_occurred = false;
        self.confirmed_hybrid_state_restored = None;
        Ok(())
    }

    fn stage_multimodal_hybrid_restore(
        &mut self,
        tenant_id: &str,
        messages: Vec<serde_json::Value>,
        media_digest: &str,
    ) -> Result<()> {
        validate_hybrid_tenant(tenant_id)?;
        if self.pending_hybrid_page_handle.is_none() {
            return Err(MindfallError::Validation(
                "no loaded hybrid page handle to restore".into(),
            ));
        }
        if self.pending_hybrid_tenant.as_deref() != Some(tenant_id) {
            return Err(MindfallError::Authorization(format!(
                "cannot stage multimodal hybrid restore for tenant '{tenant_id}': loaded handle is bound to {:?}",
                self.pending_hybrid_tenant
            )));
        }
        let digest_bytes = hex_decode_32(media_digest).ok_or_else(|| {
            MindfallError::Validation(
                "multimodal hybrid restore media_digest must be a 64-character hex SHA-256".into(),
            )
        })?;
        if digest_bytes.iter().all(|&b| b == 0) {
            return Err(MindfallError::Validation(
                "multimodal hybrid restore media_digest must be non-zero".into(),
            ));
        }
        self.pending_hybrid_messages = Some(messages);
        self.pending_hybrid_suffix_mode = true;
        self.pending_hybrid_media_digest = Some(media_digest.to_ascii_lowercase());
        self.pending_hybrid_fallback_occurred = false;
        self.confirmed_hybrid_state_restored = None;
        Ok(())
    }

    fn begin_hybrid_generation(&mut self) -> Result<()> {
        if self.pending_hybrid_page_handle.is_none() || self.pending_hybrid_messages.is_none() {
            return Err(MindfallError::Validation(
                "hybrid-state restore is not staged".into(),
            ));
        }
        self.buffer.clear();
        self.cursor = 0;
        self.pending_assistant.clear();
        self.in_mid_turn_continuation = false;
        self.accum_prompt_tokens = 0;
        self.accum_completion_tokens = 0;
        self.accum_budget_tokens = 0;
        self.runtime_turn_budget_baseline = 0;
        self.latest_prompt_tokens = None;
        self.latest_completion_tokens = None;
        self.usage_steps = 0;
        self.usage_complete = true;
        self.last_finish_reason = None;
        self.needs_generation = true;
        Ok(())
    }

    fn hybrid_restore_fallback_occurred(&self) -> bool {
        self.pending_hybrid_fallback_occurred
    }

    fn hybrid_serving_contract(&self) -> Option<&crate::model_family::FamilyContract> {
        self.family_contract.as_deref()
    }

    fn hybrid_page_budget_geometry(&self) -> Option<HybridPageBudgetGeometry> {
        self.explicit_hybrid_budget_geometry
    }

    fn discovered_hybrid_page_budget_geometry(&self) -> Option<HybridPageBudgetGeometry> {
        self.discovered_hybrid_budget_geometry
    }

    fn set_expected_hybrid_adapter_fingerprint(
        &mut self,
        fp: Option<[u8; HYBRID_FINGERPRINT_BYTES]>,
    ) {
        self.expected_hybrid_adapter_fp = fp;
    }

    fn hybrid_state_family(&self) -> Option<HybridFamily> {
        self.hybrid_family().ok()
    }

    fn last_kv_turn_telemetry(&self) -> Option<KvTurnTelemetry> {
        self.last_kv_telemetry.clone()
    }

    fn supports_literal_hints(&self) -> bool {
        self.discovered_supports_literal_hints == Some(true)
    }

    fn set_literal_hints(&mut self, hints: Vec<String>) {
        self.pending_literal_hints = sanitize_literal_hints(hints);
    }

    fn set_tenant_id(&mut self, tenant_id: String) {
        let next = if tenant_id.is_empty() || tenant_id.len() > 63 {
            None
        } else {
            Some(tenant_id)
        };
        // Preserve staged/confirmed MongrelKV state on identical valid tenant reassignment (Codex R20-P1-01).
        if next.is_none() || self.runtime_tenant_id != next {
            self.clear_pending_mongrel_kv_state();
        }
        self.runtime_tenant_id = next;
    }
}

const MAX_REGISTERED_MONGREL_KV_HANDLES: usize = 64;

enum MongrelKvRegisterOutcome {
    Registered,
    CacheFullFallback,
}

impl TriPiBackend {
    fn remember_mongrel_kv_handle(&mut self, key: (String, String)) {
        self.registered_mongrel_kv_handles.retain(|k| k != &key);
        if self.registered_mongrel_kv_handles.len() >= MAX_REGISTERED_MONGREL_KV_HANDLES {
            self.registered_mongrel_kv_handles.pop_front();
        }
        self.registered_mongrel_kv_handles.push_back(key);
    }
}

fn mongrel_kv_page_handle_and_sha256(raw: &[u8]) -> (String, String) {
    use sha2::{Digest as _, Sha256};
    let digest = Sha256::digest(raw);
    let mut sha = String::with_capacity(64);
    for b in &digest {
        sha.push_str(&format!("{b:02x}"));
    }
    let handle = format!(
        "mkkv_{}",
        /* TriPi v1.16.2 wire-protocol literal */ &sha[..32]
    );
    (handle, sha)
}

fn parse_http_status_line(raw: &[u8]) -> Result<(u16, String)> {
    let line_end = raw.windows(2).position(|w| w == b"\r\n").ok_or_else(|| {
        MindfallError::Runtime("malformed HTTP status line from tripi-server".into())
    })?;
    let line = std::str::from_utf8(&raw[..line_end]).map_err(|_| {
        MindfallError::Runtime("non-UTF8 HTTP status line from tripi-server".into())
    })?;
    if line.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(MindfallError::Runtime(
            "invalid control character in HTTP status line from tripi-server".into(),
        ));
    }
    let (proto, rest) = line.split_once(' ').ok_or_else(|| {
        MindfallError::Runtime("malformed HTTP status line from tripi-server".into())
    })?;
    if proto != "HTTP/1.1" && proto != "HTTP/1.0" {
        return Err(MindfallError::Runtime(format!(
            "unsupported HTTP protocol from tripi-server: {proto}"
        )));
    }
    let (code_str, reason) = match rest.split_once(' ') {
        Some((c, r)) => (c, r),
        None => (rest, ""),
    };
    if code_str.len() != 3 || !code_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(MindfallError::Runtime(format!(
            "invalid HTTP status code from tripi-server: {code_str}"
        )));
    }
    let status = code_str
        .parse::<u16>()
        .map_err(|_| MindfallError::Runtime(format!("invalid HTTP status code: {code_str}")))?;
    let status_text = if reason.is_empty() {
        code_str.to_string()
    } else {
        format!("{code_str} {reason}")
    };
    Ok((status, status_text))
}

fn post_json_http_raw(
    host: &str,
    port: u16,
    path: &str,
    payload: &str,
) -> Result<(u16, String, Vec<u8>)> {
    let addr = format!("{host}:{port}");
    let mut stream = connect_with_timeout(host, port, Duration::from_secs(10)).map_err(|e| {
        MindfallError::Runtime(format!("failed to connect to tripi-server {addr}: {e}"))
    })?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(300)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(300)));
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        payload.len(),
        payload
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| MindfallError::Runtime(format!("tripi-server write failed: {e}")))?;
    let raw = read_bounded_http_response(&mut stream)
        .map_err(|e| MindfallError::Runtime(format!("tripi-server read failed: {e}")))?;
    let (status, status_text) = parse_http_status_line(&raw)?;
    let (_headers, body) = split_and_decode_http_body(&raw)?;
    Ok((status, status_text, body))
}

fn post_binary_http_raw(
    host: &str,
    port: u16,
    path: &str,
    content_type: &str,
    extra_headers: &[(&str, &str)],
    body: &[u8],
) -> Result<(u16, String, Vec<u8>)> {
    let addr = format!("{host}:{port}");
    let mut stream = connect_with_timeout(host, port, Duration::from_secs(10)).map_err(|e| {
        MindfallError::Runtime(format!("failed to connect to tripi-server {addr}: {e}"))
    })?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(300)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(300)));
    let mut hdr = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (k, v) in extra_headers {
        hdr.push_str(&format!("{k}: {v}\r\n"));
    }
    hdr.push_str("Connection: close\r\n\r\n");
    stream
        .write_all(hdr.as_bytes())
        .and_then(|_| stream.write_all(body))
        .map_err(|e| MindfallError::Runtime(format!("tripi-server write failed: {e}")))?;
    let raw = read_bounded_http_response(&mut stream)
        .map_err(|e| MindfallError::Runtime(format!("tripi-server read failed: {e}")))?;
    let (status, status_text) = parse_http_status_line(&raw)?;
    let (_headers, body) = split_and_decode_http_body(&raw)?;
    Ok((status, status_text, body))
}

fn parse_mongrel_kv_register_response(
    handle: &str,
    expected_sha256: &str,
    status: u16,
    status_text: &str,
    resp_bytes: &[u8],
) -> Result<MongrelKvRegisterOutcome> {
    if status == 507 {
        return Ok(MongrelKvRegisterOutcome::CacheFullFallback);
    }
    if !(200..300).contains(&status) {
        return Err(MindfallError::Runtime(format!(
            "tripi-server resident MongrelKV registration failed HTTP {status_text}: {}",
            String::from_utf8_lossy(resp_bytes)
        )));
    }
    let parsed: serde_json::Value = serde_json::from_slice(resp_bytes).map_err(|e| {
        MindfallError::Runtime(format!(
            "malformed JSON in resident MongrelKV registration response: {e}"
        ))
    })?;
    let stored = parsed.get("stored").and_then(|v| v.as_bool()) == Some(true);
    let ret_handle = parsed
        .get("page_handle")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let ret_sha = parsed.get("sha256").and_then(|v| v.as_str()).unwrap_or("");
    if !stored || ret_handle != handle || ret_sha != expected_sha256 {
        return Err(MindfallError::Runtime(format!(
            "resident MongrelKV registration identity mismatch (stored={stored}, handle={ret_handle} expected={handle}, sha256={ret_sha} expected={expected_sha256})"
        )));
    }
    Ok(MongrelKvRegisterOutcome::Registered)
}

fn register_mongrel_kv_page_binary_http(
    host: &str,
    port: u16,
    handle: &str,
    expected_sha256: &str,
    raw_bytes: &[u8],
    tenant_id: Option<&str>,
    model_name: Option<&str>,
) -> Result<MongrelKvRegisterOutcome> {
    let mut headers: Vec<(&str, &str)> = Vec::with_capacity(3);
    headers.push((
        "X-TriPi-Mkkv-Handle", /* TriPi v1.16.2 wire-protocol literal */
        handle,
    ));
    if let Some(tid) = tenant_id.filter(|s| !s.is_empty()) {
        headers.push(("X-Tenant-Id", tid));
    }
    if let Some(m) = model_name.filter(|s| !s.is_empty()) {
        headers.push(("X-TriPi-Model", m));
    }
    let (status, status_text, resp_bytes) = post_binary_http_raw(
        host,
        port,
        "/v1/mongrelkv/pages",
        "application/octet-stream",
        &headers,
        raw_bytes,
    )?;
    parse_mongrel_kv_register_response(handle, expected_sha256, status, &status_text, &resp_bytes)
}

fn register_mongrel_kv_page_http(
    host: &str,
    port: u16,
    handle: &str,
    expected_sha256: &str,
    b64: &str,
    tenant_id: Option<&str>,
) -> Result<MongrelKvRegisterOutcome> {
    let mut body = serde_json::json!({
        "page_handle": handle,
        "mongrel_kv_v2_b64": b64,
    });
    if let Some(tid) = tenant_id.filter(|s| !s.is_empty()) {
        body["tenant_id"] = serde_json::Value::String(tid.to_string());
    }
    let (status, status_text, resp_bytes) =
        post_json_http_raw(host, port, "/v1/mongrelkv/pages", &body.to_string())?;
    parse_mongrel_kv_register_response(handle, expected_sha256, status, &status_text, &resp_bytes)
}

const MAX_LITERAL_HINTS: usize = 64;
const MAX_LITERAL_HINT_BYTES: usize = 256;

fn is_valid_literal_hint(h: &str) -> bool {
    !h.is_empty()
        && h.len() <= MAX_LITERAL_HINT_BYTES
        && !h.bytes().any(|b| b < 0x20 || b == 0x7F)
        && !h.contains('<')
        && !h.contains('>')
}

fn sanitize_literal_hints(hints: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for h in hints {
        if !is_valid_literal_hint(&h) {
            continue;
        }
        if seen.insert(h.clone()) {
            out.push(h);
            if out.len() >= MAX_LITERAL_HINTS {
                break;
            }
        }
    }
    out
}

/// Append Markdown-escaped underscore variants (`_` -> `\_`) strictly AFTER existing
/// authorized hints so primary hints are never displaced, bounded by `MAX_LITERAL_HINTS`.
/// Helps L2 PLD match identifiers when models emit Markdown-escaped snake_case symbols.
pub fn expand_markdown_escaped_literal_hints(hints: &[String]) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::with_capacity(hints.len().min(MAX_LITERAL_HINTS));
    for h in hints {
        if out.len() >= MAX_LITERAL_HINTS {
            break;
        }
        if is_valid_literal_hint(h) && seen.insert(h.clone()) {
            out.push(h.clone());
        }
    }
    if out.len() < MAX_LITERAL_HINTS {
        let base_len = out.len();
        for i in 0..base_len {
            if out.len() >= MAX_LITERAL_HINTS {
                break;
            }
            let src = &out[i];
            if !src.contains('_') || src.contains(r"\_") {
                continue;
            }
            let escaped = src.replace('_', r"\_");
            if is_valid_literal_hint(&escaped) && seen.insert(escaped.clone()) {
                out.push(escaped);
            }
        }
    }
    out
}

/// Extract deterministic, authorized literal hints (citations, paths, and exact technical
/// identifiers) strictly from the turn-local authorized `TurnEvidenceMap` for L2 PLD
/// speculative decoding on capable backends (`tripi-server`).
pub fn extract_authorized_literal_hints(evidence_map: &TurnEvidenceMap) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut push = |cand: &str| -> bool {
        if out.len() >= MAX_LITERAL_HINTS {
            return false;
        }
        if !is_valid_literal_hint(cand) {
            return true;
        }
        if seen.insert(cand.to_string()) {
            out.push(cand.to_string());
        }
        out.len() < MAX_LITERAL_HINTS
    };

    // 1. Exact [mem:<id>] citation tags first.
    for entry in evidence_map.entries() {
        let cite = format!("[mem:{}]", entry.memory_id);
        if !push(&cite) {
            return out;
        }
    }
    // 2. Authorized symbol_path (and trailing basename/symbol segment if distinct).
    for entry in evidence_map.entries() {
        let sp = entry.symbol_path.trim();
        if !sp.is_empty() {
            if !push(sp) {
                return out;
            }
            if let Some(tail) = sp.rsplit("::").next().filter(|t| *t != sp && !t.is_empty()) {
                if !push(tail) {
                    return out;
                }
            }
            if let Some(file_part) = sp
                .split("::")
                .next()
                .and_then(|p| p.rsplit('/').next())
                .filter(|f| *f != sp && !f.is_empty())
            {
                if !push(file_part) {
                    return out;
                }
            }
        }
    }
    // 3. Exact technical symbols/identifiers from authorized entry content.
    for entry in evidence_map.entries() {
        for raw_tok in entry.content.split_whitespace() {
            // Skip XML/control tags like <mem_result>, </mem_query>.
            if raw_tok.starts_with('<') || raw_tok.ends_with('>') {
                continue;
            }
            let tok = raw_tok.trim_matches(|c: char| {
                !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | ':' | '/' | '.'))
            });
            let tok = tok.trim_end_matches(['.', ':', '-', '/']);
            let tok = tok.trim_start_matches(['.', ':', '-', '/']);
            if tok.len() < 4 || tok.len() > 128 {
                continue;
            }
            let has_alpha = tok.bytes().any(|b| b.is_ascii_alphabetic());
            let has_digit = tok.bytes().any(|b| b.is_ascii_digit());
            let all_digits = tok.bytes().all(|b| b.is_ascii_digit());
            let has_sep =
                tok.contains('_') || tok.contains('-') || tok.contains("::") || tok.contains('/');
            if (has_sep || (has_alpha && has_digit) || (all_digits && tok.len() >= 4)) && !push(tok)
            {
                return out;
            }
        }
    }
    // 4. Markdown-escaped underscore variants strictly after primary hints.
    expand_markdown_escaped_literal_hints(&out)
}

fn encode_base64_rfc4648(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// Opaque `HMAC-SHA256` key authenticating schema-2 composite page manifests.
///
/// `Debug` never prints key bytes so dumping a `RuntimeConfig` cannot leak the key.
#[derive(Clone)]
pub struct PageHmacKey(Vec<u8>);

impl PageHmacKey {
    /// Wrap raw key bytes; `MemoryPageManifest::sign_hmac` rejects an empty key.
    pub fn new(bytes: impl Into<Vec<u8>>) -> Self {
        Self(bytes.into())
    }

    /// Borrow the raw key bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

impl std::fmt::Debug for PageHmacKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PageHmacKey(<redacted>)")
    }
}

/// Configuration for `MindfallRuntime`.
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    pub tenant_id: i64,
    pub default_repo_id: i64,
    /// Explicitly authorized repository IDs. `None` defaults to `{default_repo_id}` (fail-closed).
    pub allowed_repos: Option<HashSet<i64>>,
    pub now_ns: i64,
    /// When `true`, refresh `now_ns` from the system wall clock monotonically on
    /// every memory operation (used by long-running `--repl` and `--serve` sessions).
    pub use_wall_clock: bool,
    pub repo_map: BTreeMap<String, i64>,
    pub max_tokens: usize,
    pub max_memory_ops: usize,
    pub default_query_limit: usize,
    pub candidate_k: usize,
    /// When `true`, protocol/execution errors are formatted as
    /// `<mem_result op="error" .../>` and injected into the KV cache so the LLM
    /// can recover; when `false`, errors abort the turn.
    pub inject_errors_into_kv: bool,
    /// When `true` (opt-in, e.g. when a Stage-2 reranker is configured), launch a
    /// background read-only MongrelDB hybrid lookup on the user prompt while LLM
    /// prefill/first decode runs, fusing those `RowId`s into the Stage-2 reranker
    /// when `<mem_query>` lands. Disabled by default so ordinary queries skip
    /// unused speculation.
    pub speculative_prefetch: bool,
    /// When `true`, expand `#chunkK` hits with adjacent `#chunk(K-1)`/`#chunk(K+1)` siblings
    /// as separate source-attributed neighbor spans.
    pub expand_parent_window: bool,
    /// When `true`, expand non-exact queries with up to 4 authorized 1-hop `memory_edges`
    /// neighbor spans attached to the top primary hit (P2.2).
    pub expand_graph_neighbors: bool,
    /// Opt-in flag to fuse MongrelDB 0.71.0's in-engine BM25 retriever (`memories.bm25_text`)
    /// into live hybrid/`as_of` retrieval alongside dense + sparse. Defaults to `false`
    /// until calibrated/benchmarked on `mindfall_bench_retrieval` / `p1_ladder`.
    pub use_bm25: bool,
    /// Optional per-retriever RRF weights and lexical-query BM25 gate (Sprint 1C).
    pub hybrid_search: crate::protocol::HybridSearchOptions,
    /// Opt-in source-first function-completeness packing (Sprint 1C).
    pub source_first_pack: bool,
    /// Optional total `<mem_result>` character budget used when `source_first_pack` is `true`.
    pub source_first_budget_chars: Option<usize>,
    /// When `true`, execute `<mem_supersede>` through conflict-checked
    /// `commit_guarded_supersede` instead of unconditional `supersede_memory` (P2.8).
    pub guarded_supersede: bool,
    /// Evidence body formatting mode (`Full` by default; `MatchCentered` for compact-evidence experiments).
    pub evidence_format: crate::protocol::EvidenceFormat,
    /// Post-budget hit presentation order (`Forward` by default; `UShape` / `AutoSyntax` for Approach 2 parity).
    pub pack_order: crate::protocol::HitPackOrder,
    /// When `true`, deduplicate exact `<mem_write>` repeats and emit collision hints.
    pub dedup_on_write: bool,
    /// When `false`, model-emitted `<mem_write>` and `<mem_supersede>` ops fail
    /// closed with `authorization_error` while `<mem_query>` and `<mem_noop/>` continue.
    pub allow_mutations: bool,
    /// When `false` (default everywhere), model-emitted `<mem_retire>` ops fail
    /// closed with `authorization_error`. Requires `allow_mutations == true` as well.
    pub allow_retire: bool,
    /// Per-turn cap on model-emitted `<mem_retire>` operations to prevent mass deletion.
    pub max_retires_per_turn: usize,
    /// When `true`, block model-emitted `<mem_write>`, `<mem_supersede>`, and
    /// `<mem_retire>` operations on prompts that lack explicit write intent (default `false`).
    pub strict_write_intent: bool,
    /// When `true`, assign monotonic turn-local ordinal citation aliases `[1]`, `[2]`, ... (P1.6).
    pub enable_ordinal_aliases: bool,
    /// When `true`, run deterministic post-generation evidence verification (P1.5).
    pub verify_post_generation: bool,
    /// When `true`, record citation utility feedback via EMA without double-counting `access_count` (P1.10).
    pub record_utility_feedback: bool,
    /// Optional adaptive multi-hop refresh policy (P5.12).
    pub refresh_policy: Option<RefreshPolicy>,
    /// Optional adaptive latent-vs-explicit routing policy (P6.2).
    pub adaptive_routing_policy: Option<AdaptiveRoutingPolicy>,
    /// When `true`, compile non-exact `<mem_query>` hits through SCIP-guided compact
    /// evidence bundling (`compile_evidence_bundle`), preserving `[mem:<id>]` citations.
    pub scip_compile_evidence: bool,
    /// Token budget used when `scip_compile_evidence` is enabled.
    pub compact_evidence_budget: usize,
    /// Minimum policy generation enforced on runtime latent KV-page authorization.
    pub min_policy_generation: u64,
    /// When `true`, store-based KV auto-injection requires explicit expected model and
    /// tokenizer fingerprints instead of falling back to manifest-declared values.
    pub strict_kv_fingerprints: bool,
    /// Maximum number of retrieved `MongrelKV` v2 pages composed into a single superpage.
    pub kv_max_superpage_pages: usize,
    /// Maximum total token count allowed in a composed `MongrelKV` v2 superpage.
    pub kv_superpage_max_tokens: u32,
    /// Optional hybrid page transport cap forwarded by Milestone 3D CLI wiring.
    pub max_hybrid_page_bytes: Option<usize>,
    /// Optional explicit chunk retrieval limit for ordered hybrid prefix packing
    /// (`1..=protocol::MAX_QUERY_LIMIT`). When `None`, defaults to
    /// `default_query_limit.max(DEFAULT_HYBRID_PREFIX_LIMIT).clamp(1, MAX_QUERY_LIMIT)`
    /// so default behavior (`15`) is preserved while higher `default_query_limit` values
    /// are honored cleanly without a hardcoded `limit: 15` cliff.
    pub hybrid_prefix_limit: Option<usize>,
    /// Optional explicit maximum token budget for ordered hybrid prefix packing (covering
    /// system prompt, packed evidence XML, separator, and question). When `None`, a
    /// conservative budget is derived from the effective `max_hybrid_page_bytes` ceiling
    /// and target `HybridFamily` so large chunks never exceed `MAX_HYBRID_PAGE_BYTES`.
    pub hybrid_prefix_max_tokens: Option<usize>,
    /// Optional explicit maximum UTF-8 byte budget for `PackedHybridPrefix::raw_bytes`
    /// (`1..=MAX_HYBRID_PAGE_BYTES`).
    pub hybrid_prefix_max_bytes: Option<usize>,
    /// Optional exact model-geometry parameters `(fixed_expanded_bytes, expanded_bytes_per_token)`
    /// for bounding hybrid prefix packing strictly inside `max_hybrid_page_bytes` / `256 MiB`.
    pub hybrid_page_budget_geometry: Option<HybridPageBudgetGeometry>,
    /// Disk-only quantization applied to fixed-size FP32 recurrent state matrices when publishing
    /// captured `MHSP`/`CHSP` pages (`Fp32` v1 default; `Int8Group32` or `Bf16` v2 restores to
    /// FP32 once on load so decode never executes low-bit recurrence).
    pub hybrid_disk_recurrent_quant: HybridRecurrentQuant,
    /// Optional evidence/question separator used by the ordered hybrid prefix packer.
    pub hybrid_separator: Option<String>,
    /// Optional 64-hex SHA-256 fingerprint of the multimodal projector GGUF (`mmproj`)
    /// enforced when selecting and publishing `MHSP v3` multimodal pages.
    pub mmproj_fingerprint: Option<String>,
    /// Opt-in cold Text RAG mode over the exact same ordered hybrid-packed prompt messages
    /// without injecting any hybrid state page (default `false`).
    pub hybrid_text_rag: bool,
    /// Optional store HMAC key: schema-2 hybrid pages are signed on publish and every load
    /// fails closed on a missing or tampered signature.
    pub page_hmac_key: Option<PageHmacKey>,
    /// Opt-in `MongrelKV` attention sculpting configuration (e.g. `p10b` zero-router preset).
    /// `None` (default) omits all attention sculpting fields from HTTP payloads cleanly.
    pub kv_attn_sculpt: Option<crate::memory_page::MongrelKvAttnSculptConfig>,
    /// When `false` (default, fail-closed), enabling `kv_attn_sculpt` on a `MongrelKV` turn
    /// against a backend lacking `supports_mongrelkv_attn_sculpt: true` returns a validation error.
    /// Set `true` only to degrade gracefully without attention sculpting.
    pub allow_kv_attn_sculpt_fallback: bool,
    /// Opt-in non-critical-path post-turn asynchronous page compilation (Fix #5 / A1a).
    /// Default `false` preserves 100% existing synchronous behavior.
    pub async_compile_pages: bool,
    /// Bounded pending queue capacity when `async_compile_pages` is enabled (default `16`).
    pub async_compile_max_queue: usize,
    /// When `true`, evict the oldest queued compile request on full queue instead of rejecting.
    pub async_compile_drop_oldest: bool,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            tenant_id: 1,
            default_repo_id: 1,
            allowed_repos: None,
            now_ns: 1_000,
            use_wall_clock: false,
            repo_map: BTreeMap::new(),
            max_tokens: 16_384,
            max_memory_ops: 32,
            default_query_limit: 5,
            candidate_k: 64,
            inject_errors_into_kv: true,
            speculative_prefetch: false,
            expand_parent_window: false,
            expand_graph_neighbors: false,
            use_bm25: false,
            hybrid_search: crate::protocol::HybridSearchOptions::default(),
            source_first_pack: false,
            source_first_budget_chars: None,
            guarded_supersede: false,
            evidence_format: crate::protocol::EvidenceFormat::Full,
            pack_order: crate::protocol::HitPackOrder::Forward,
            dedup_on_write: true,
            allow_mutations: true,
            allow_retire: false,
            max_retires_per_turn: 2,
            strict_write_intent: false,
            enable_ordinal_aliases: false,
            verify_post_generation: false,
            record_utility_feedback: false,
            refresh_policy: None,
            adaptive_routing_policy: None,
            scip_compile_evidence: false,
            compact_evidence_budget: crate::explore::DEFAULT_EVIDENCE_TOKEN_BUDGET,
            min_policy_generation: 1,
            strict_kv_fingerprints: false,
            kv_max_superpage_pages: 8,
            kv_superpage_max_tokens: 2048,
            max_hybrid_page_bytes: None,
            hybrid_prefix_limit: None,
            hybrid_prefix_max_tokens: None,
            hybrid_prefix_max_bytes: None,
            hybrid_page_budget_geometry: None,
            hybrid_disk_recurrent_quant: HybridRecurrentQuant::Fp32,
            hybrid_separator: None,
            mmproj_fingerprint: None,
            hybrid_text_rag: false,
            page_hmac_key: None,
            kv_attn_sculpt: None,
            allow_kv_attn_sculpt_fallback: false,
            async_compile_pages: false,
            async_compile_max_queue: crate::async_page_compile::DEFAULT_ASYNC_COMPILE_QUEUE_CAP,
            async_compile_drop_oldest: false,
        }
    }
}

/// Record of a single intercepted mid-stream memory operation.
#[derive(Debug, Clone)]
pub struct MemoryLoopEvent {
    pub op: MemoryControlOp,
    pub outcome: Option<ProtocolOutcome>,
    pub injected_xml: String,
    pub injected_tokens: usize,
    pub kv_position_after: usize,
}

/// Output of a single `MindfallRuntime::run_turn` execution.
#[derive(Debug, Clone)]
pub struct RuntimeTurnOutput {
    /// Complete interleaved transcript including control spans and injected `<mem_result>` blocks.
    pub full_transcript: String,
    /// User-visible assistant text outside `<mem_*>` control spans.
    pub final_answer: String,
    /// Ordered list of every memory operation executed mid-stream.
    pub events: Vec<MemoryLoopEvent>,
    pub tokens_generated: usize,
    pub kv_tokens_ingested: usize,
    pub final_kv_position: usize,
    /// Optional deterministic post-generation verification report (P1.5).
    pub verification: Option<VerificationReport>,
    /// Optional citation allowlist trie audit (including fail-closed comma-group repairs).
    pub citation_trie_audit: Option<CitationTrieAudit>,
    /// Actually executed route for this turn (P6.2; explicit loop reports `ExplicitAuditPath`).
    pub execution_route: Option<ExecutionRoute>,
    /// Advisory route recommended by `AdaptiveRouter` from turn signals (P6.2).
    pub recommended_route: Option<ExecutionRoute>,
    /// Optional span-level attribution grounding audit report (P5.9).
    pub attribution_audit: Option<AttributionAuditReport>,
    /// Optional retrieval/prefill overlap telemetry from `PipelineScheduler` (P6.1).
    pub pipeline_overlap: Option<OverlapTelemetry>,
    /// Turn-local ordinal alias mapping (`alias -> memory_id`) when populated (P1.6).
    pub alias_map: BTreeMap<u32, i64>,
    /// Optional per-phase latency and server telemetry from `TriPiBackend` HTTP turns.
    pub kv_telemetry: Option<KvTurnTelemetry>,
    /// Optional `MongrelKV` attention sculpting (`p10b`) report when sculpting was requested/active.
    pub kv_attn_sculpt: Option<KvAttnSculptTurnReport>,
    /// Optional post-turn async page compilation telemetry snapshot when a scheduler is attached.
    pub async_page_compile: Option<crate::async_page_compile::AsyncCompileTelemetry>,
    /// Explicit backend confirmation status for latent KV / hybrid-state injection
    /// (`not_attempted`, `confirmed`, `denied`, `unknown`).
    pub backend_injection_confirmation: BackendInjectionConfirmation,
    /// Published page reference staged or restored on this turn, if any.
    pub injected_page_ref: Option<String>,
    /// Wire format label of the staged/restored page (`"mkkv_v2"`, `"mhsp"`, `"chsp"`), if any.
    pub injected_page_format: Option<String>,
    /// Ranked evidence IDs desired by automatic resolution on this turn (empty for explicit/text-only).
    pub desired_evidence_ids: Vec<i64>,
    /// Constituent evidence IDs actually carried by the staged/restored page on this turn.
    pub selected_evidence_ids: Vec<i64>,
    /// True when automatic MKKV resolution staged a partial bundle instead of the exact desired
    /// ordered bundle (post-turn async compilation is NOT suppressed for partial hits).
    pub partial_page_hit: bool,
    /// Backend completion finish reason for the final step of this turn (`"stop"`, `"length"`, etc.).
    pub finish_reason: String,
}

/// Unified single-binary native runtime linking `mongreldb-core` in-process,
/// a pluggable Rust `EmbeddingProvider`, and a `LlamaBackend`.
pub struct MindfallRuntime<B: LlamaBackend> {
    store: Arc<MindfallStore>,
    backend: B,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
    reranker: Option<Arc<dyn Reranker>>,
    turn_ledger: Option<Arc<std::sync::Mutex<TurnLedger>>>,
    kv_page_session: Option<Arc<std::sync::Mutex<crate::memory_page::MongrelKvPageSession>>>,
    kv_page_store: Option<Arc<crate::memory_page::MemoryPageStore>>,
    async_page_compiler: Option<Arc<crate::async_page_compile::AsyncPageCompileScheduler>>,
    active_kv_page: Option<crate::memory_page::PreparedKvPage>,
    kv_page_ref: Option<String>,
    kv_expected_tokenizer_fp: Option<String>,
    kv_expected_model_fp: Option<String>,
    kv_expected_adapter_fp: Option<String>,
    kv_literal_hints: Vec<String>,
    turn_seq: std::sync::atomic::AtomicU64,
    turn_ids: Option<Arc<crate::service::TurnIdAllocator>>,
    config: RuntimeConfig,
}

impl<B: LlamaBackend> MindfallRuntime<B> {
    pub fn new(
        store: Arc<MindfallStore>,
        backend: B,
        embedder: Option<Arc<dyn EmbeddingProvider>>,
        config: RuntimeConfig,
    ) -> Self {
        Self {
            store,
            backend,
            embedder,
            reranker: None,
            turn_ledger: None,
            kv_page_session: None,
            kv_page_store: None,
            async_page_compiler: None,
            active_kv_page: None,
            kv_page_ref: None,
            kv_expected_tokenizer_fp: None,
            kv_expected_model_fp: None,
            kv_expected_adapter_fp: None,
            kv_literal_hints: Vec::new(),
            turn_seq: std::sync::atomic::AtomicU64::new(0),
            turn_ids: None,
            config,
        }
    }

    /// Attach a shared service-wide [`TurnIdAllocator`] so pooled runtimes never
    /// emit colliding ledger turn IDs or transaction generations.
    pub fn with_turn_id_allocator(
        mut self,
        turn_ids: Option<Arc<crate::service::TurnIdAllocator>>,
    ) -> Self {
        self.turn_ids = turn_ids;
        self
    }

    pub fn with_reranker(mut self, reranker: Option<Arc<dyn Reranker>>) -> Self {
        self.reranker = reranker;
        self
    }

    /// Attach an optional hash-chained `TurnLedger` to record succeeded,
    /// authorized mutations inside `run_turn` (P1.3).
    pub fn with_turn_ledger(mut self, ledger: Option<Arc<std::sync::Mutex<TurnLedger>>>) -> Self {
        self.turn_ledger = ledger;
        self
    }

    /// Attach an optional `MongrelKvPageSession` enabling live `MongrelKV` v2 page injection
    /// when paired with a capable `LlamaBackend` (`supports_mongrel_kv_v2() == true`).
    pub fn with_kv_page_session(
        mut self,
        session: Option<Arc<std::sync::Mutex<crate::memory_page::MongrelKvPageSession>>>,
    ) -> Self {
        self.kv_page_session = session;
        self
    }

    /// Attach an opt-in post-turn [`crate::async_page_compile::AsyncPageCompileScheduler`]
    /// for non-critical-path background compilation of novel retrieved evidence bundles.
    pub fn with_async_page_compiler(
        mut self,
        scheduler: Option<Arc<crate::async_page_compile::AsyncPageCompileScheduler>>,
    ) -> Self {
        self.async_page_compiler = scheduler;
        self
    }

    pub fn async_page_compiler(
        &self,
    ) -> Option<&Arc<crate::async_page_compile::AsyncPageCompileScheduler>> {
        self.async_page_compiler.as_ref()
    }

    fn verify_runtime_branch_authority(
        &self,
        scope: &crate::memory_page::BranchAuthScope,
        allow_stale_policy_or_epoch: bool,
    ) -> Result<()> {
        if self.config.tenant_id <= 0 {
            return Err(MindfallError::Authorization(format!(
                "runtime tenant_id ({}) must be > 0 for hybrid branch operations",
                self.config.tenant_id
            )));
        }
        if scope.tenant_id != self.config.tenant_id {
            return Err(MindfallError::Authorization(format!(
                "branch scope tenant {} != runtime tenant {}",
                scope.tenant_id, self.config.tenant_id
            )));
        }
        let repo_ok = match self.config.allowed_repos.as_ref() {
            Some(set) => set.contains(&scope.repo_id),
            None => scope.repo_id == self.config.default_repo_id,
        };
        if !repo_ok {
            return Err(MindfallError::Authorization(format!(
                "branch scope repo {} is not authorized for runtime turn",
                scope.repo_id
            )));
        }
        if !allow_stale_policy_or_epoch {
            if scope.policy_generation < self.config.min_policy_generation {
                return Err(MindfallError::Authorization(format!(
                    "branch scope policy_generation {} is below runtime min_policy_generation {}",
                    scope.policy_generation, self.config.min_policy_generation
                )));
            }
            if scope.snapshot_epoch == 0 {
                return Err(MindfallError::Authorization(
                    "branch scope snapshot_epoch must be > 0".into(),
                ));
            }
        }
        Ok(())
    }

    /// Fork a single-level metadata-only `S_main_pre` hybrid-state branch bookmark on the
    /// attached `MongrelKvPageSession` (`arXiv:2612.12493`, `P1-01`/`P1-02`). Fails closed if
    /// no session is attached, if a branch is already active, or if runtime authority checks
    /// (tenant, repo allowlist, `min_policy_generation`, `snapshot_epoch`, session) fail.
    pub fn fork_hybrid_branch(
        &mut self,
        main_pre_state_ref: impl Into<String>,
        main_pre_state_sha256: impl Into<String>,
        state_bytes: usize,
        scope: crate::memory_page::BranchAuthScope,
    ) -> Result<crate::memory_page::BranchCheckpointHandle> {
        self.verify_runtime_branch_authority(&scope, false)?;
        let session_arc = self.kv_page_session.as_ref().ok_or_else(|| {
            MindfallError::Runtime("fork_hybrid_branch requires an attached kv_page_session".into())
        })?;
        let mut sess = session_arc
            .lock()
            .map_err(|_| MindfallError::Runtime("kv_page_session mutex poisoned".into()))?;
        sess.fork_hybrid_branch(
            main_pre_state_ref,
            main_pre_state_sha256,
            state_bytes,
            scope,
        )
    }

    /// Close and rewind the active metadata-only hybrid-state branch bookmark on the attached
    /// `MongrelKvPageSession`, enforcing current runtime authority (tenant, repo allowlist,
    /// `min_policy_generation`, `snapshot_epoch`) and verified Stage-0 masker provenance.
    pub fn close_and_rewind_hybrid_branch(
        &mut self,
        branch_id: u64,
        req_scope: &crate::memory_page::BranchAuthScope,
        stage0_summary: crate::memory_page::Stage0MaskedBranchSummary,
    ) -> Result<crate::memory_page::BranchCheckpointHandle> {
        self.verify_runtime_branch_authority(req_scope, false)?;
        let session_arc = self.kv_page_session.as_ref().ok_or_else(|| {
            MindfallError::Runtime(
                "close_and_rewind_hybrid_branch requires an attached kv_page_session".into(),
            )
        })?;
        let mut sess = session_arc
            .lock()
            .map_err(|_| MindfallError::Runtime("kv_page_session mutex poisoned".into()))?;
        sess.close_and_rewind_hybrid_branch(branch_id, req_scope, stage0_summary)
    }

    /// Re-verify current runtime authority and branch scope and return a cloned metadata-only
    /// `S_main_pre` branch bookmark handle.
    pub fn restore_hybrid_branch_bookmark(
        &self,
        branch_id: u64,
        req_scope: &crate::memory_page::BranchAuthScope,
    ) -> Result<crate::memory_page::BranchCheckpointHandle> {
        self.verify_runtime_branch_authority(req_scope, false)?;
        let session_arc = self.kv_page_session.as_ref().ok_or_else(|| {
            MindfallError::Runtime(
                "restore_hybrid_branch_bookmark requires an attached kv_page_session".into(),
            )
        })?;
        let sess = session_arc
            .lock()
            .map_err(|_| MindfallError::Runtime("kv_page_session mutex poisoned".into()))?;
        sess.restore_hybrid_branch_bookmark(branch_id, req_scope)
            .cloned()
    }

    /// Abort an active hybrid-state branch on the attached `MongrelKvPageSession` (cleanup-only
    /// path: enforces runtime tenant + repo ownership while permitting cleanup after
    /// `min_policy_generation` or `auth_generation` advances).
    pub fn abort_hybrid_branch(
        &mut self,
        branch_id: u64,
        req_scope: &crate::memory_page::BranchAuthScope,
    ) -> Result<()> {
        self.verify_runtime_branch_authority(req_scope, true)?;
        let session_arc = self.kv_page_session.as_ref().ok_or_else(|| {
            MindfallError::Runtime(
                "abort_hybrid_branch requires an attached kv_page_session".into(),
            )
        })?;
        let mut sess = session_arc
            .lock()
            .map_err(|_| MindfallError::Runtime("kv_page_session mutex poisoned".into()))?;
        sess.abort_hybrid_branch(branch_id, req_scope)
    }

    fn advance_session_hybrid_branch_turn(&self) {
        if let Some(ref session_arc) = self.kv_page_session {
            if let Ok(mut sess) = session_arc.lock() {
                let _ = sess.advance_hybrid_branch_turn();
            }
        }
    }

    /// Attach an optional `MemoryPageStore` for automatic fail-closed `MongrelKV` v2 page
    /// resolution in `run_turn` when no explicit `PreparedKvPage` is passed.
    pub fn with_kv_page_store(
        mut self,
        store: Option<Arc<crate::memory_page::MemoryPageStore>>,
    ) -> Self {
        self.kv_page_store = store;
        self
    }

    /// Bind an optional active `PreparedKvPage` for automatic fail-closed `MongrelKV` v2
    /// validation and injection in `run_turn`.
    pub fn with_active_kv_page(mut self, page: Option<crate::memory_page::PreparedKvPage>) -> Self {
        self.active_kv_page = page;
        self
    }

    /// Restrict automatic `MemoryPageStore` resolution to a specific `payload_reference`.
    pub fn with_kv_page_ref(mut self, page_ref: Option<String>) -> Self {
        self.kv_page_ref = page_ref;
        self
    }

    /// Configure expected tokenizer, model, and optional adapter fingerprints for
    /// automatic `MemoryPageStore` resolution.
    pub fn with_kv_expected_fingerprints(
        mut self,
        tokenizer_fp: Option<String>,
        model_fp: Option<String>,
        adapter_fp: Option<String>,
    ) -> Self {
        self.kv_expected_tokenizer_fp = tokenizer_fp;
        self.kv_expected_model_fp = model_fp;
        self.kv_expected_adapter_fp = adapter_fp;
        self
    }

    /// Configure default literal hints forwarded only when a `PreparedKvPage` is
    /// authorized and staged for latent KV injection.
    pub fn with_kv_literal_hints(mut self, hints: Vec<String>) -> Self {
        self.kv_literal_hints = hints;
        self
    }

    pub fn store(&self) -> &MindfallStore {
        &self.store
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    pub fn config(&self) -> &RuntimeConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut RuntimeConfig {
        &mut self.config
    }

    /// Clear the underlying backend's KV cache / prompt accumulator so the next
    /// `run_turn` starts from a clean slate (required between independent HTTP
    /// requests and before replaying full REPL history).
    pub fn reset_backend(&mut self) -> Result<()> {
        self.backend.reset_kv()
    }

    /// Execute a verified atomic literal-copy handoff strictly scoped to this runtime's
    /// `(tenant_id, default_repo_id)` authority (P5.11).
    pub fn execute_verified_literal_handoff(
        &self,
        prefix_text: &str,
        continuation_delimiter: &str,
        op: &LiteralVmOp,
        sources: &[AuthorizedLiteralSource],
    ) -> LiteralHandoffPlan {
        execute_literal_handoff(
            prefix_text,
            continuation_delimiter,
            op,
            sources,
            self.config.tenant_id,
            self.config.default_repo_id,
        )
    }

    /// Confirm the post-handoff continuation output did not mutate or truncate the committed literal span (P5.11).
    pub fn verify_handoff_continuation(
        &self,
        plan: &LiteralHandoffPlan,
        full_output: &str,
    ) -> Result<()> {
        verify_post_handoff_prefix(plan, full_output)
    }

    /// Evaluate whether the runtime should issue another retrieval/evidence refresh hop (P5.12).
    pub fn evaluate_refresh_step(&self, signals: RefreshSignals) -> RefreshDecision {
        let policy = self.config.refresh_policy.unwrap_or_default();
        decide_multi_hop_refresh(&policy, &signals)
    }

    /// Evaluate the adaptive execution route (Approach 2 latent fast path vs Approach 1
    /// explicit audit path vs hybrid verify) under this runtime's routing policy (P6.2).
    pub fn route_turn(&self, signals: &RoutingSignals) -> ExecutionRoute {
        let policy = self.config.adaptive_routing_policy.unwrap_or_default();
        choose_execution_route(signals, &policy)
    }

    /// Produce an auditable bi-temporal selection trace (and optional side-by-side revision diff)
    /// for `(tenant_id, default_repo_id, symbol_path)` on a single pinned MVCC snapshot (P5.13).
    /// Fails closed when `allowed_repos` excludes `default_repo_id`.
    pub fn explain_as_of(
        &self,
        symbol_path: &str,
        as_of_ts: i64,
        compare_to_ts: Option<i64>,
    ) -> Result<TimeTravelAudit> {
        if let Some(ref allowed) = self.config.allowed_repos {
            if !allowed.contains(&self.config.default_repo_id) {
                return Err(MindfallError::Authorization(format!(
                    "repo_id={} is not authorized in this runtime",
                    self.config.default_repo_id
                )));
            }
        }
        let snap = self.store.begin_turn_snapshot();
        let candidates = query_temporal_candidates(
            &self.store,
            self.config.tenant_id,
            self.config.default_repo_id,
            symbol_path,
            Some(snap.snapshot()),
        )?;
        let decision = explain_temporal_selection(&candidates, as_of_ts);
        let revision_diff = compare_to_ts.map(|ts_b| {
            compare_revisions_from_candidates(symbol_path, &candidates, as_of_ts, ts_b)
        });
        Ok(TimeTravelAudit {
            symbol_path: symbol_path.to_string(),
            tenant_id: self.config.tenant_id,
            repo_id: self.config.default_repo_id,
            decision,
            revision_diff,
        })
    }

    fn next_op_ts(&mut self) -> i64 {
        if self.config.use_wall_clock {
            let wall = current_wall_clock_ns();
            let ts = if wall > self.config.now_ns {
                wall
            } else {
                self.config.now_ns.saturating_add(1)
            };
            self.config.now_ns = ts;
            ts
        } else {
            self.config.now_ns
        }
    }

    /// Execute one full decoding turn with live mid-stream interception of
    /// `<mem_query>`, `<mem_write>`, `<mem_supersede>`, and `<mem_noop/>` spans,
    /// injecting deterministic `<mem_result>` tokens straight into the active
    /// `LlamaBackend` KV cache.
    pub fn run_turn(&mut self, prompt: &str) -> Result<RuntimeTurnOutput> {
        self.run_turn_with_signals(prompt, None)
    }

    /// Execute one full decoding turn with optional latent-reader confidence signals
    /// `(latent_top_span_prob, latent_p_null)` for `AdaptiveRouter` (`P6.2`).
    /// Passing `None` fails closed to `ExecutionRoute::ExplicitAuditPath`.
    pub fn run_turn_with_signals(
        &mut self,
        prompt: &str,
        latent_signals: Option<(f64, f64)>,
    ) -> Result<RuntimeTurnOutput> {
        self.run_turn_with_kv_page(prompt, latent_signals, None)
    }

    /// Execute one full decoding turn with optional latent-reader confidence signals
    /// and optional pre-verified `PreparedKvPage` injection (`MongrelKV` v2).
    /// Reports `ExecutionRoute::LatentKvInjection` ONLY when a `MongrelKvPageSession` is
    /// attached, `prepared_page` is `Some`, `backend.supports_mongrel_kv_v2()` is `true`,
    /// and `backend.inject_mongrel_kv_page(page)` returns `Ok(true)`.
    pub fn run_turn_with_kv_page(
        &mut self,
        prompt: &str,
        latent_signals: Option<(f64, f64)>,
        prepared_page: Option<&crate::memory_page::PreparedKvPage>,
    ) -> Result<RuntimeTurnOutput> {
        self.run_turn_with_kv_page_and_hints(prompt, latent_signals, prepared_page, None)
    }

    /// Execute one full decoding turn with optional latent-reader confidence signals,
    /// optional pre-verified `PreparedKvPage` injection (`MongrelKV` v2), and optional
    /// caller-supplied `literal_hints` for per-request L2 PLD speculation.
    ///
    /// Fails closed: `literal_hints` are only forwarded when a `PreparedKvPage` was
    /// authorized and staged (`injected_latent_kv == true`) and the backend advertises
    /// `supports_literal_hints() == true`.
    pub fn run_turn_with_kv_page_and_hints(
        &mut self,
        prompt: &str,
        latent_signals: Option<(f64, f64)>,
        prepared_page: Option<&crate::memory_page::PreparedKvPage>,
        literal_hints: Option<&[String]>,
    ) -> Result<RuntimeTurnOutput> {
        self.run_turn_with_kv_page_and_hints_with_hybrid_miss(
            prompt,
            latent_signals,
            prepared_page,
            literal_hints,
            None,
        )
    }

    fn run_turn_with_kv_page_and_hints_with_hybrid_miss(
        &mut self,
        prompt: &str,
        latent_signals: Option<(f64, f64)>,
        prepared_page: Option<&crate::memory_page::PreparedKvPage>,
        literal_hints: Option<&[String]>,
        hybrid_miss_ctx: Option<HybridMissCompileContext>,
    ) -> Result<RuntimeTurnOutput> {
        struct TurnBackendGuard<'a, B: LlamaBackend> {
            rt: &'a mut MindfallRuntime<B>,
            prev_budget_state: (Option<usize>, usize),
        }
        impl<B: LlamaBackend> Drop for TurnBackendGuard<'_, B> {
            fn drop(&mut self) {
                // Guarantee pending MongrelKV state, literal hints, and prior (budget, baseline)
                // are restored on EVERY turn exit, including early errors and panics (Codex P1-01).
                self.rt
                    .backend
                    .restore_turn_token_budget_state(self.prev_budget_state);
                self.rt.backend.clear_pending_mongrel_kv_state();
            }
        }
        let prev_budget_state = self.backend.turn_token_budget_state();
        self.backend
            .set_turn_token_budget(Some(self.config.max_tokens));
        let guard = TurnBackendGuard {
            rt: self,
            prev_budget_state,
        };
        guard.rt.run_turn_with_kv_page_and_hints_inner(
            prompt,
            latent_signals,
            prepared_page,
            literal_hints,
            hybrid_miss_ctx,
        )
    }

    fn infer_mongrel_kv_scope_from_layer_set(
        layer_set: &[u16],
    ) -> Option<crate::kv_economics::MongrelKvScope> {
        use crate::kv_economics::MongrelKvScope;
        if let Some(preset) = [
            MongrelKvScope::Fa5To23GlobalOnly,
            MongrelKvScope::Full0To23,
            MongrelKvScope::Top17To23,
            MongrelKvScope::Donor22To23,
            MongrelKvScope::Donor23Only,
            MongrelKvScope::FaPlus22,
            MongrelKvScope::FaPlusTop17,
            MongrelKvScope::Top11To23,
        ]
        .into_iter()
        .find(|scope| scope.layer_ids() == layer_set)
        {
            return Some(preset);
        }
        if !layer_set.is_empty()
            && layer_set.len() <= crate::memory_page::MKKV_MAX_GENERIC_LAYERS
            && layer_set.windows(2).all(|w| w[1] > w[0])
        {
            return Some(MongrelKvScope::GenericGlobal);
        }
        None
    }

    fn rebase_singleton_kv_page_if_needed(
        &self,
        session_arc: &Arc<std::sync::Mutex<crate::memory_page::MongrelKvPageSession>>,
        page: crate::memory_page::PreparedKvPage,
    ) -> Result<crate::memory_page::PreparedKvPage> {
        if page.captured_token_origin() == 0 {
            return Ok(page);
        }
        let rank0_chunk_id = page.resolved_rank0_id();
        let rebased = {
            let sess = session_arc
                .lock()
                .map_err(|_| MindfallError::Runtime("kv_page_session mutex poisoned".into()))?;
            sess.compose_superpage(&[page], self.config.kv_superpage_max_tokens)?
        };
        rebased.with_rank0_chunk_id(rank0_chunk_id)
    }

    fn verify_kv_page_against_snapshot(
        &self,
        page: &crate::memory_page::PreparedKvPage,
        snapshot: mongreldb_core::Snapshot,
        frozen_read_ts: i64,
    ) -> Result<Vec<crate::store::MemoryRecord>> {
        // Codex R16 P0 #2: Bind every source page against the pinned DB snapshot and
        // unacknowledged KV invalidation outbox so superseded/retired rows never inject.
        let sources = page.sources();
        if sources.is_empty() {
            return Err(MindfallError::Authorization(format!(
                "KV page {} missing source provenance entries",
                page.page_ref
            )));
        }
        let invalidated_ids: HashSet<i64> = self
            .store
            .pending_kv_invalidation_receipts(self.config.tenant_id)?
            .into_iter()
            .map(|(_, mid)| mid)
            .collect();
        let mut records = Vec::with_capacity(sources.len());
        let mut verified_ids = HashSet::with_capacity(sources.len());
        for src in sources {
            let repo_ok = match self.config.allowed_repos.as_ref() {
                Some(set) => set.contains(&src.repo_id),
                None => src.repo_id == self.config.default_repo_id,
            };
            if !repo_ok {
                return Err(MindfallError::Authorization(format!(
                    "KV page {} source {} repo {} not authorized for runtime turn",
                    page.page_ref, src.page_ref, src.repo_id
                )));
            }
            let rec = self
                .store
                .get_memory_at(src.memory_id, Some(snapshot))?
                .ok_or_else(|| {
                    MindfallError::Authorization(format!(
                        "KV page {} memory_id={} missing or hidden at turn snapshot",
                        page.page_ref, src.memory_id
                    ))
                })?;
            if rec.state != "active"
                || rec.tenant_id != self.config.tenant_id
                || rec.repo_id != src.repo_id
                || rec.valid_from_ts != src.valid_from_ts
                || rec.valid_to_ts != src.valid_to_ts
                || frozen_read_ts < rec.valid_from_ts
                || frozen_read_ts > rec.valid_to_ts
            {
                return Err(MindfallError::Authorization(format!(
                    "KV page {} memory_id={} stale or mismatched against turn snapshot (state={}, range=[{}, {}], read_ts={frozen_read_ts})",
                    page.page_ref,
                    src.memory_id,
                    rec.state,
                    rec.valid_from_ts,
                    rec.valid_to_ts
                )));
            }
            if invalidated_ids.contains(&src.memory_id) {
                return Err(MindfallError::Authorization(format!(
                    "KV page {} memory_id={} has pending KV invalidation receipt",
                    page.page_ref, src.memory_id
                )));
            }
            verified_ids.insert(rec.id);
            records.push(rec);
        }

        // P0-1: Enforce complete constituent dependency authorization BEFORE injection.
        // Every subordinate memory ID recorded in `constituent_memory_ids` or `chunk_spans`
        // must be active, tenant/repo-authorized, temporally valid, and free of pending
        // invalidation receipts; otherwise the ENTIRE packed page fails closed pre-injection.
        let mut extra_constituents: Vec<i64> = Vec::new();
        for &cid in page.constituent_memory_ids() {
            if cid <= 0 {
                return Err(MindfallError::Authorization(format!(
                    "KV page {} has non-positive constituent memory_id={cid}",
                    page.page_ref
                )));
            }
            if !verified_ids.contains(&cid) && !extra_constituents.contains(&cid) {
                extra_constituents.push(cid);
            }
        }
        for sp in page.chunk_spans() {
            let cid = sp.id.parse::<i64>().map_err(|_| {
                MindfallError::Authorization(format!(
                    "KV page {} chunk span id '{}' is not a valid positive 64-bit memory ID",
                    page.page_ref, sp.id
                ))
            })?;
            if cid <= 0 {
                return Err(MindfallError::Authorization(format!(
                    "KV page {} chunk span id '{}' must be a positive memory ID",
                    page.page_ref, sp.id
                )));
            }
            if !verified_ids.contains(&cid) && !extra_constituents.contains(&cid) {
                extra_constituents.push(cid);
            }
        }
        for cid in extra_constituents {
            if invalidated_ids.contains(&cid) {
                return Err(MindfallError::Authorization(format!(
                    "KV page {} constituent memory_id={cid} has pending KV invalidation receipt",
                    page.page_ref
                )));
            }
            let rec = self
                .store
                .get_memory_at(cid, Some(snapshot))?
                .ok_or_else(|| {
                    MindfallError::Authorization(format!(
                        "KV page {} constituent memory_id={cid} missing or hidden at turn snapshot",
                        page.page_ref
                    ))
                })?;
            let repo_ok = match self.config.allowed_repos.as_ref() {
                Some(set) => set.contains(&rec.repo_id),
                None => rec.repo_id == self.config.default_repo_id,
            };
            if rec.state != "active"
                || rec.tenant_id != self.config.tenant_id
                || !repo_ok
                || frozen_read_ts < rec.valid_from_ts
                || frozen_read_ts > rec.valid_to_ts
            {
                return Err(MindfallError::Authorization(format!(
                    "KV page {} constituent memory_id={cid} unauthorized, inactive, or expired at turn snapshot (tenant={}, repo={}, state={}, range=[{}, {}], read_ts={frozen_read_ts})",
                    page.page_ref,
                    rec.tenant_id,
                    rec.repo_id,
                    rec.state,
                    rec.valid_from_ts,
                    rec.valid_to_ts
                )));
            }
            verified_ids.insert(rec.id);
            records.push(rec);
        }
        Ok(records)
    }

    fn authorize_and_stage_kv_page(
        &mut self,
        page: &crate::memory_page::PreparedKvPage,
        session_arc: &Arc<std::sync::Mutex<crate::memory_page::MongrelKvPageSession>>,
        snapshot: mongreldb_core::Snapshot,
        frozen_read_ts: i64,
    ) -> Result<Vec<crate::store::MemoryRecord>> {
        {
            let sess = session_arc
                .lock()
                .map_err(|_| MindfallError::Runtime("kv_page_session mutex poisoned".into()))?;
            sess.authorize_prepared_page_for_turn(
                page,
                self.config.tenant_id,
                self.config.allowed_repos.as_ref(),
                self.config.default_repo_id,
                self.config.min_policy_generation,
                frozen_read_ts,
                true,
            )?;
        }
        let recs = self.verify_kv_page_against_snapshot(page, snapshot, frozen_read_ts)?;
        if self.backend.inject_mongrel_kv_page(page)? {
            Ok(recs)
        } else {
            Ok(Vec::new())
        }
    }

    fn resolve_kv_page_from_store(
        &self,
        prompt: &str,
        page_store: &crate::memory_page::MemoryPageStore,
        session_arc: &Arc<std::sync::Mutex<crate::memory_page::MongrelKvPageSession>>,
        snapshot: mongreldb_core::Snapshot,
        frozen_read_ts: i64,
    ) -> Result<Option<ResolvedKvPage>> {
        if self.config.strict_kv_fingerprints
            && (self.kv_expected_model_fp.is_none() || self.kv_expected_tokenizer_fp.is_none())
        {
            return Err(MindfallError::Authorization(
                "strict_kv_fingerprints requires explicit expected model and tokenizer fingerprints"
                    .into(),
            ));
        }

        let retrieval_query = extract_last_user_query_for_retrieval(prompt);
        let mut desired_memory_ids: Vec<i64> = Vec::new();
        let mut desired_records: Vec<crate::store::MemoryRecord> = Vec::new();
        let mut inactive_hit_ids: HashSet<i64> = HashSet::new();

        // Explicit `--kv-page <ref>`: O(1) direct validated manifest read without listing or
        // sorting the page directory, preserving missing-page and path-confinement behavior.
        let mut explicit_queue: std::collections::VecDeque<(
            String,
            crate::memory_page::MemoryPageManifest,
        )> = std::collections::VecDeque::new();
        let mut auto_cursor: Option<crate::memory_page::MkkvCandidateCursor> = None;
        let mut auto_batch_queue: std::collections::VecDeque<String> =
            std::collections::VecDeque::new();
        let mut auto_batch_size: usize = 1;
        let mut rank_by_memory_id: Option<std::collections::HashMap<i64, usize>> = None;

        if let Some(ref target_ref) = self.kv_page_ref {
            let Some(manifest) = page_store.try_read_manifest(target_ref)? else {
                return Ok(None);
            };
            if manifest.representation_kind == "mongrel_kv"
                && manifest.quantization == "mixed_v2"
                && manifest.resolve_constituent_memory_ids(&[], &[]).is_ok()
            {
                explicit_queue.push_back((target_ref.clone(), manifest));
            } else {
                return Ok(None);
            }
        } else {
            if prompt.trim().is_empty()
                || self.config.tenant_id <= 0
                || self.config.default_repo_id <= 0
            {
                return Ok(None);
            }
            let repo_filter = match self.config.allowed_repos.as_ref() {
                Some(set) if set.is_empty() => return Ok(None),
                Some(set) if set.len() == 1 => set.iter().next().copied(),
                Some(_) => None,
                None => Some(self.config.default_repo_id),
            };
            let dense = self.embedder.as_ref().and_then(|p| {
                let ctrl = ExecutionControl::new(None);
                p.embed(EmbeddingRequest {
                    texts: &[retrieval_query],
                    control: &ctrl,
                    trace_id: "mindfall-kv-page-resolve",
                })
                .ok()
                .and_then(|r| r.vectors.into_iter().next())
            });
            let sparse = encode_query_sparse_terms(retrieval_query, 2.5);
            let weights = self.config.hybrid_search.resolve_weights(
                self.config.use_bm25,
                retrieval_query,
                &[],
            )?;
            let desired_limit = self
                .config
                .default_query_limit
                .clamp(1, crate::protocol::MAX_QUERY_LIMIT);
            let req = MindfallSearch {
                tenant_id: self.config.tenant_id,
                repo_id: repo_filter,
                as_of_ts: Some(frozen_read_ts),
                symbol_prefix: None,
                use_fm_for_symbol_prefix: false,
                content_contains: None,
                dense_query: dense.clone(),
                sparse_query: Some(sparse),
                bm25_query: (self.config.use_bm25
                    && weights.bm25 > 0.0
                    && !retrieval_query.trim().is_empty())
                .then(|| retrieval_query.to_string()),
                minhash_members: None,
                rerank_exact_vector: dense.is_some(),
                rerank_metric: VectorMetric::Cosine,
                rerank_weight: 1.0,
                fusion_constant: 60,
                limit: desired_limit,
                candidate_k: self.config.candidate_k.max(32).max(desired_limit),
            };
            let hits = self
                .store
                .search_with_records_weighted_at(&req, weights, Some(snapshot))?;
            let mut rank_map = std::collections::HashMap::new();
            let mut rank_idx = 0usize;
            for (rec, _, _) in hits {
                if rec.tenant_id != self.config.tenant_id {
                    continue;
                }
                let repo_ok = match self.config.allowed_repos.as_ref() {
                    Some(set) => set.contains(&rec.repo_id),
                    None => rec.repo_id == self.config.default_repo_id,
                };
                if !repo_ok {
                    continue;
                }
                if rec.state == "active"
                    && frozen_read_ts >= rec.valid_from_ts
                    && frozen_read_ts <= rec.valid_to_ts
                {
                    if let std::collections::hash_map::Entry::Vacant(e) = rank_map.entry(rec.id) {
                        e.insert(rank_idx);
                        rank_idx += 1;
                        desired_memory_ids.push(rec.id);
                        desired_records.push(rec);
                    }
                } else {
                    inactive_hit_ids.insert(rec.id);
                }
            }
            if rank_map.is_empty() && inactive_hit_ids.is_empty() {
                return Ok(None);
            }
            // Automatic resolution via O(1) exact-bundle + branch-and-bound constituent catalog
            // cursor, opening disk manifests lazily only for candidates actually attempted.
            let mut cursor = page_store.open_mkkv_candidate_cursor(
                self.config.tenant_id,
                desired_memory_ids.clone(),
                desired_records.first().map(|r| r.valid_from_ts),
                inactive_hit_ids.clone(),
            )?;
            let initial_batch =
                page_store.next_ranked_mkkv_candidates(&mut cursor, auto_batch_size)?;
            if initial_batch.is_empty() {
                return Ok(None);
            }
            auto_batch_queue.extend(initial_batch);
            auto_batch_size = 2;
            auto_cursor = Some(cursor);
            rank_by_memory_id = Some(rank_map);
        }

        let single_page_mode =
            self.kv_page_ref.is_some() || self.config.kv_max_superpage_pages <= 1;
        let max_pages = if single_page_mode {
            1
        } else {
            self.config.kv_max_superpage_pages
        };
        let mut first_err: Option<MindfallError> = None;
        let mut selected: Vec<crate::memory_page::PreparedKvPage> = Vec::new();
        let mut selected_memory_ids = HashSet::new();
        let mut running_tokens = 0u32;
        let mut running_decoded_bytes = 0usize;
        let mut running_ws_bytes = 0usize;
        // P1-4: Temporarily pin every selected superpage source in `working_set` throughout
        // candidate admission and composition so candidate #2+ can never evict candidate #1
        // even when pre-existing hotter/pinned unrelated entries occupy the working set.
        struct SelectedPinGuard {
            session: Arc<std::sync::Mutex<crate::memory_page::MongrelKvPageSession>>,
            pinned_keys: Vec<String>,
        }
        impl Drop for SelectedPinGuard {
            fn drop(&mut self) {
                if !self.pinned_keys.is_empty() {
                    if let Ok(mut sess) = self.session.lock() {
                        sess.unpin_working_set_keys(&self.pinned_keys);
                    }
                }
            }
        }
        let mut pin_guard = SelectedPinGuard {
            session: Arc::clone(session_arc),
            pinned_keys: Vec::new(),
        };
        let (session_decoded_cap, session_ws_budget) = {
            let sess = session_arc
                .lock()
                .map_err(|_| MindfallError::Runtime("kv_page_session mutex poisoned".into()))?;
            (sess.max_decoded_cache_bytes(), sess.working_set.budget())
        };
        let mut ref_layer_quants: Option<Vec<(u16, crate::memory_page::KvQuantKind)>> = None;
        let mut ref_capture_contract: Option<crate::memory_page::KvCaptureContract> = None;
        let invalidated_ids: HashSet<i64> = self
            .store
            .pending_kv_invalidation_receipts(self.config.tenant_id)?
            .into_iter()
            .map(|(_, mid)| mid)
            .collect();

        let explicit_mode = self.kv_page_ref.is_some();
        let finish_resolved = |page: crate::memory_page::PreparedKvPage,
                               selected_ids: Vec<i64>,
                               expected_selected_ids: &[i64],
                               desired_ids: Vec<i64>,
                               desired_recs: Vec<crate::store::MemoryRecord>|
         -> ResolvedKvPage {
            let is_exact_bundle_hit = explicit_mode
                || (!expected_selected_ids.is_empty() && selected_ids == expected_selected_ids);
            ResolvedKvPage {
                page,
                desired_memory_ids: desired_ids,
                desired_records: desired_recs,
                selected_memory_ids: selected_ids,
                is_exact_bundle_hit,
            }
        };

        loop {
            if selected.len() >= max_pages {
                break;
            }
            let (page_ref, manifest) = if let Some(pair) = explicit_queue.pop_front() {
                pair
            } else if let Some(ref mut cursor) = auto_cursor {
                let next_ref = loop {
                    if let Some(pref) = auto_batch_queue.pop_front() {
                        break Some(pref);
                    }
                    let batch = page_store.next_ranked_mkkv_candidates(cursor, auto_batch_size)?;
                    if batch.is_empty() {
                        break None;
                    }
                    auto_batch_queue.extend(batch);
                    auto_batch_size = (auto_batch_size * 2).min(32);
                };
                let Some(page_ref) = next_ref else {
                    break;
                };
                let Some(manifest) = page_store.try_read_manifest(&page_ref)? else {
                    page_store.evict_missing_catalog_ref(&page_ref);
                    continue;
                };
                if manifest.representation_kind != "mongrel_kv"
                    || manifest.quantization != "mixed_v2"
                {
                    continue;
                }
                let constituents = match manifest.resolve_constituent_memory_ids(&[], &[]) {
                    Ok(ids) => ids,
                    Err(_) => continue,
                };
                if let Some(ref rank_map) = rank_by_memory_id {
                    let hits_any = constituents
                        .iter()
                        .any(|cid| rank_map.contains_key(cid) || inactive_hit_ids.contains(cid));
                    if !hits_any {
                        continue;
                    }
                }
                (page_ref, manifest)
            } else {
                break;
            };
            if !single_page_mode && selected_memory_ids.contains(&manifest.memory_id) {
                continue;
            }
            let Some(mut scope) = Self::infer_mongrel_kv_scope_from_layer_set(&manifest.layer_set)
            else {
                if first_err.is_none() {
                    first_err = Some(MindfallError::Validation(format!(
                        "KV page {page_ref} has unrecognized layer_set {:?}",
                        manifest.layer_set
                    )));
                }
                continue;
            };
            if scope == crate::kv_economics::MongrelKvScope::GenericGlobal {
                if let Ok(lat_meta) = page_store.inspect_latent_metadata(&page_ref) {
                    if lat_meta.scope.is_k_only_mla() {
                        scope = crate::kv_economics::MongrelKvScope::GenericMla;
                    }
                }
            }
            let req_repo = manifest.principal_scope.1;
            let repo_ok = match self.config.allowed_repos.as_ref() {
                Some(set) => set.contains(&req_repo),
                None => req_repo == self.config.default_repo_id,
            };
            if !repo_ok {
                if first_err.is_none() {
                    first_err = Some(MindfallError::Authorization(format!(
                        "KV page {page_ref} repo {req_repo} not authorized for runtime turn"
                    )));
                }
                continue;
            }
            // Pre-check snapshot validity & pending invalidations for primary + all declared
            // manifest constituents BEFORE calling `sess.prepare_page` so superseded/retired/
            // cross-tenant/invalidated pages never pollute `decoded_cache` or evict live entries.
            let declared_constituents = match manifest.resolve_constituent_memory_ids(&[], &[]) {
                Ok(ids) => ids,
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                    continue;
                }
            };
            let mut snap_ok = true;
            for &cid in &declared_constituents {
                if !single_page_mode && selected_memory_ids.contains(&cid) {
                    snap_ok = false;
                    break;
                }
                if invalidated_ids.contains(&cid) {
                    snap_ok = false;
                    break;
                }
                match self.store.get_memory_at(cid, Some(snapshot)) {
                    Ok(Some(rec)) => {
                        let c_repo_ok = if cid == manifest.memory_id {
                            rec.repo_id == req_repo
                                && rec.valid_from_ts == manifest.valid_from_ts
                                && rec.valid_to_ts == manifest.valid_to_ts
                        } else {
                            match self.config.allowed_repos.as_ref() {
                                Some(set) => set.contains(&rec.repo_id),
                                None => rec.repo_id == self.config.default_repo_id,
                            }
                        };
                        if rec.state != "active"
                            || rec.tenant_id != self.config.tenant_id
                            || !c_repo_ok
                            || frozen_read_ts < rec.valid_from_ts
                            || frozen_read_ts > rec.valid_to_ts
                        {
                            snap_ok = false;
                            break;
                        }
                    }
                    _ => {
                        snap_ok = false;
                        break;
                    }
                }
            }
            if !snap_ok {
                if first_err.is_none() {
                    first_err = Some(MindfallError::Authorization(format!(
                        "KV page {page_ref} memory_id={} (or constituent) stale, retired, invalidated, unauthorized, or missing at turn snapshot",
                        manifest.memory_id
                    )));
                }
                continue;
            }
            if !single_page_mode {
                if let Some(ref ref_contract) = ref_capture_contract {
                    if &crate::memory_page::KvCaptureContract::from_manifest(&manifest)
                        != ref_contract
                    {
                        continue;
                    }
                }
            }
            let mut cand_est_decoded_bytes = 0usize;
            let mut cand_blob_bytes = 0usize;
            if !single_page_mode {
                // Pre-filter candidate compatibility, token budget, AND aggregate decoded/working-set
                // byte budgets BEFORE calling `sess.prepare_page` so candidate #2+ can never evict
                // candidate #1 (our top-1 fallback) from `decoded_cache` or `working_set`.
                let (lat_meta, lat_len) =
                    match page_store.inspect_latent_metadata_with_len(&page_ref) {
                        Ok(pair) => pair,
                        Err(e) => {
                            if first_err.is_none() {
                                first_err = Some(e);
                            }
                            continue;
                        }
                    };
                if !lat_meta.is_mixed_v2 {
                    if first_err.is_none() {
                        first_err = Some(MindfallError::Validation(format!(
                            "KV page {page_ref} latent blob is not MongrelKV v2"
                        )));
                    }
                    continue;
                }
                cand_blob_bytes = lat_len;
                cand_est_decoded_bytes = lat_meta.estimate_decoded_cache_bytes(lat_len);
                if let Some(first) = selected.first() {
                    if lat_meta.scope != first.scope
                        || lat_meta.effective_quant_str() != first.quant_label
                    {
                        continue;
                    }
                    let Some(next_total) = running_tokens.checked_add(lat_meta.n_tokens) else {
                        continue;
                    };
                    if next_total > self.config.kv_superpage_max_tokens {
                        continue;
                    }
                    if running_decoded_bytes.saturating_add(cand_est_decoded_bytes)
                        > session_decoded_cap
                        || running_ws_bytes.saturating_add(cand_blob_bytes)
                            > session_ws_budget.max_bytes
                        || selected.len().saturating_add(1) > session_ws_budget.max_entries
                    {
                        continue;
                    }
                    if let Some(ref ref_lqs) = ref_layer_quants {
                        if lat_meta.layer_quants != *ref_lqs {
                            continue;
                        }
                    }
                } else if lat_meta.n_tokens > self.config.kv_superpage_max_tokens {
                    if first_err.is_none() {
                        first_err = Some(MindfallError::Validation(format!(
                            "KV page {page_ref} token count {} exceeds kv_superpage_max_tokens {}",
                            lat_meta.n_tokens, self.config.kv_superpage_max_tokens
                        )));
                    }
                    continue;
                }
            }

            let expected_tok = self
                .kv_expected_tokenizer_fp
                .as_deref()
                .unwrap_or(&manifest.tokenizer_fingerprint);
            let expected_model = self
                .kv_expected_model_fp
                .as_deref()
                .unwrap_or(&manifest.model_fingerprint);
            let expected_adapter = self
                .kv_expected_adapter_fp
                .as_deref()
                .or(manifest.adapter_fingerprint.as_deref());

            let prep_res = {
                let mut sess = session_arc
                    .lock()
                    .map_err(|_| MindfallError::Runtime("kv_page_session mutex poisoned".into()))?;
                sess.prepare_page_wire_only(
                    page_store,
                    &page_ref,
                    self.config.tenant_id,
                    req_repo,
                    manifest.transaction_generation.max(1),
                    self.config.min_policy_generation,
                    frozen_read_ts,
                    expected_tok,
                    expected_model,
                    expected_adapter,
                    scope,
                    crate::memory_page::ExpectedPageQuant::MixedV2,
                    0,
                    0,
                )
            };
            match prep_res {
                Ok(page) => {
                    match self.verify_kv_page_against_snapshot(&page, snapshot, frozen_read_ts) {
                        Ok(_) => {
                            if single_page_mode {
                                let sel_ids =
                                    ordered_selected_memory_ids(std::slice::from_ref(&page));
                                let rebased =
                                    self.rebase_singleton_kv_page_if_needed(session_arc, page)?;
                                let expected = desired_memory_ids.clone();
                                return Ok(Some(finish_resolved(
                                    rebased,
                                    sel_ids,
                                    &expected,
                                    desired_memory_ids,
                                    desired_records,
                                )));
                            }
                            if let Some(first) = selected.first() {
                                if page.scope != first.scope
                                    || page.quant_label != first.quant_label
                                    || page.capture_contract() != first.capture_contract()
                                {
                                    continue;
                                }
                                // Enforce disjoint complete constituent sets across packed/single pages.
                                let overlaps_selected = selected_memory_ids
                                    .contains(&page.memory_id())
                                    || page
                                        .constituent_memory_ids()
                                        .iter()
                                        .any(|cid| selected_memory_ids.contains(cid));
                                if overlaps_selected {
                                    continue;
                                }
                                let Ok(meta_hdr) = crate::memory_page::inspect_mongrel_kv_metadata(
                                    page.raw_mongrel_kv_bytes(),
                                ) else {
                                    continue;
                                };
                                if ref_layer_quants.as_deref()
                                    != Some(meta_hdr.layer_quants.as_slice())
                                {
                                    continue;
                                }
                                let Some(next_total) = running_tokens.checked_add(page.n_tokens)
                                else {
                                    continue;
                                };
                                if next_total > self.config.kv_superpage_max_tokens {
                                    continue;
                                }
                                let pin_res = session_arc
                                    .lock()
                                    .map_err(|_| {
                                        MindfallError::Runtime(
                                            "kv_page_session mutex poisoned".into(),
                                        )
                                    })
                                    .and_then(|mut sess| sess.pin_prepared_page(&page));
                                let Ok(keys) = pin_res else {
                                    continue;
                                };
                                pin_guard.pinned_keys.extend(keys);
                                running_tokens = next_total;
                                running_decoded_bytes =
                                    running_decoded_bytes.saturating_add(cand_est_decoded_bytes);
                                running_ws_bytes = running_ws_bytes.saturating_add(cand_blob_bytes);
                                selected_memory_ids.insert(page.memory_id());
                                for &cid in page.constituent_memory_ids() {
                                    selected_memory_ids.insert(cid);
                                }
                                if let Some(ref mut cursor) = auto_cursor {
                                    cursor.exclude_memory_ids(
                                        std::iter::once(page.memory_id())
                                            .chain(page.constituent_memory_ids().iter().copied()),
                                    );
                                }
                                selected.push(page);
                            } else {
                                if page.n_tokens > self.config.kv_superpage_max_tokens {
                                    if first_err.is_none() {
                                        first_err = Some(MindfallError::Validation(format!(
                                            "KV page {} token count {} exceeds kv_superpage_max_tokens {}",
                                            page.page_ref, page.n_tokens, self.config.kv_superpage_max_tokens
                                        )));
                                    }
                                    continue;
                                }
                                if page.scope.has_local_layers() {
                                    // Local sliding-window scopes stay single-page; fail closed if
                                    // `captured_token_origin > 0` because local SWA layers cannot be rebased.
                                    let sel_ids =
                                        ordered_selected_memory_ids(std::slice::from_ref(&page));
                                    let rebased =
                                        self.rebase_singleton_kv_page_if_needed(session_arc, page)?;
                                    let expected = desired_memory_ids.clone();
                                    return Ok(Some(finish_resolved(
                                        rebased,
                                        sel_ids,
                                        &expected,
                                        desired_memory_ids,
                                        desired_records,
                                    )));
                                }
                                let Ok(meta_hdr) = crate::memory_page::inspect_mongrel_kv_metadata(
                                    page.raw_mongrel_kv_bytes(),
                                ) else {
                                    continue;
                                };
                                let pin_res = session_arc
                                    .lock()
                                    .map_err(|_| {
                                        MindfallError::Runtime(
                                            "kv_page_session mutex poisoned".into(),
                                        )
                                    })
                                    .and_then(|mut sess| sess.pin_prepared_page(&page));
                                let keys = match pin_res {
                                    Ok(k) => k,
                                    Err(e) => {
                                        if first_err.is_none() {
                                            first_err = Some(e);
                                        }
                                        continue;
                                    }
                                };
                                pin_guard.pinned_keys.extend(keys);
                                ref_layer_quants = Some(meta_hdr.layer_quants);
                                ref_capture_contract = Some(page.capture_contract().clone());
                                running_tokens = page.n_tokens;
                                running_decoded_bytes = cand_est_decoded_bytes;
                                running_ws_bytes = cand_blob_bytes;
                                selected_memory_ids.insert(page.memory_id());
                                for &cid in page.constituent_memory_ids() {
                                    selected_memory_ids.insert(cid);
                                }
                                if let Some(ref mut cursor) = auto_cursor {
                                    cursor.exclude_memory_ids(
                                        std::iter::once(page.memory_id())
                                            .chain(page.constituent_memory_ids().iter().copied()),
                                    );
                                }
                                selected.push(page);
                            }
                        }
                        Err(e) => {
                            if let Some(ref sched) = self.async_page_compiler {
                                sched.invalidate_completed_page_ref(&page_ref);
                            }
                            if first_err.is_none() {
                                first_err = Some(e);
                            }
                        }
                    }
                }
                Err(MindfallError::Protocol(msg))
                    if !selected.is_empty() && msg.contains("pinned") =>
                {
                    // Candidate #2+ could not fit alongside pinned selected sources + pre-existing
                    // pinned residents; skip it cleanly while keeping selected sources intact.
                    continue;
                }
                Err(e) => {
                    if let Some(ref sched) = self.async_page_compiler {
                        sched.invalidate_completed_page_ref(&page_ref);
                    }
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        if selected.is_empty() {
            if let Some(err) = first_err {
                return Err(err);
            }
            return Ok(None);
        }
        if selected.len() == 1 {
            let page = selected.remove(0);
            let sel_ids = ordered_selected_memory_ids(std::slice::from_ref(&page));
            let rebased = self.rebase_singleton_kv_page_if_needed(session_arc, page)?;
            let expected = desired_memory_ids.clone();
            return Ok(Some(finish_resolved(
                rebased,
                sel_ids,
                &expected,
                desired_memory_ids,
                desired_records,
            )));
        }
        let rank0_chunk_id = selected[0].resolved_rank0_id();
        let eff_order =
            crate::protocol::resolve_effective_pack_order(self.config.pack_order, retrieval_query);
        let ordered = crate::protocol::reorder_hits(&selected, eff_order);
        let compose_res = {
            let sess = session_arc
                .lock()
                .map_err(|_| MindfallError::Runtime("kv_page_session mutex poisoned".into()))?;
            sess.compose_superpage(&ordered, self.config.kv_superpage_max_tokens)
        };
        match compose_res {
            Ok(superpage) => {
                let tagged = superpage.with_rank0_chunk_id(rank0_chunk_id)?;
                // Derive reported IDs strictly from the actual composed backend order after
                // `reorder_hits()` so telemetry and exact-bundle classification match the
                // physical page layout sent to the server.
                let composed_selected_ids = ordered_selected_memory_ids(&ordered);
                let expected_composed_ids =
                    crate::protocol::reorder_hits(&desired_memory_ids, eff_order);
                Ok(Some(finish_resolved(
                    tagged,
                    composed_selected_ids,
                    &expected_composed_ids,
                    desired_memory_ids,
                    desired_records,
                )))
            }
            Err(MindfallError::Validation(msg))
                if msg.contains("exceeds session decoded cache cap") =>
            {
                eprintln!(
                    "[mindfall] warning: KV superpage exceeds session decoded cache cap; falling back to top-1 page: {msg}"
                );
                let top1 = selected.remove(0);
                let sel_ids = ordered_selected_memory_ids(std::slice::from_ref(&top1));
                let rebased = self.rebase_singleton_kv_page_if_needed(session_arc, top1)?;
                let expected = desired_memory_ids.clone();
                Ok(Some(finish_resolved(
                    rebased,
                    sel_ids,
                    &expected,
                    desired_memory_ids,
                    desired_records,
                )))
            }
            Err(e) => Err(e),
        }
    }

    fn run_turn_with_kv_page_and_hints_inner(
        &mut self,
        prompt: &str,
        latent_signals: Option<(f64, f64)>,
        prepared_page: Option<&crate::memory_page::PreparedKvPage>,
        literal_hints: Option<&[String]>,
        hybrid_miss_ctx: Option<HybridMissCompileContext>,
    ) -> Result<RuntimeTurnOutput> {
        // Launch speculative read-only prompt prefetch (IDs only) with cooperative cancellation
        // on turn exit and non-blocking result consumption.
        struct PrefetchCancelGuard(Option<Arc<AtomicBool>>);
        impl Drop for PrefetchCancelGuard {
            fn drop(&mut self) {
                if let Some(flag) = self.0.as_ref() {
                    flag.store(true, Ordering::Release);
                }
            }
        }
        let turn_start = std::time::Instant::now();
        let mut active_turn_guard = self.async_page_compiler.as_ref().map(|s| s.enter_turn());
        let mut pipeline_scheduler = PipelineScheduler::new(4);
        let mut next_prefetch_task_id = 1u64;
        let mut speculative_task_id: Option<u64> = None;
        let scheduler_scope_ids = u64::try_from(self.config.tenant_id)
            .ok()
            .zip(u64::try_from(self.config.default_repo_id).ok());

        let repo_authorized = self
            .config
            .allowed_repos
            .as_ref()
            .is_none_or(|allowed| allowed.contains(&self.config.default_repo_id));
        let prefetch_allowed = self.config.speculative_prefetch
            && !prompt.trim().is_empty()
            && repo_authorized
            && self.config.tenant_id > 0
            && self.config.default_repo_id > 0;
        let prefetch_cancel = Arc::new(AtomicBool::new(false));
        let _cancel_guard = PrefetchCancelGuard(Some(Arc::clone(&prefetch_cancel)));
        let mut prefetch_rx: Option<mpsc::Receiver<(Vec<mongreldb_core::RowId>, u64, u64)>> =
            if prefetch_allowed {
                let (tx, rx) = mpsc::channel();
                let store_bg = Arc::clone(&self.store);
                let emb_bg = self.embedder.clone();
                let cancel_bg = Arc::clone(&prefetch_cancel);
                let tenant_id = self.config.tenant_id;
                let repo_id = self.config.default_repo_id;
                let prefetch_limit = self
                    .config
                    .default_query_limit
                    .max(DEFAULT_HYBRID_PREFIX_LIMIT)
                    .clamp(1, crate::protocol::MAX_QUERY_LIMIT);
                let candidate_k = self.config.candidate_k.max(32).max(prefetch_limit);
                let use_bm25 = self.config.use_bm25;
                let hybrid_search = self.config.hybrid_search;
                let prompt_bg = prompt.to_string();
                if thread::Builder::new()
                    .name("mindfall-prefetch".into())
                    .spawn(move || {
                        let worker_start_us = turn_start.elapsed().as_micros() as u64;
                        if cancel_bg.load(Ordering::Acquire) {
                            return;
                        }
                        let dense = emb_bg.as_ref().and_then(|p| {
                            let ctrl = ExecutionControl::new(None);
                            p.embed(EmbeddingRequest {
                                texts: &[prompt_bg.as_str()],
                                control: &ctrl,
                                trace_id: "mindfall-speculative-prefetch",
                            })
                            .ok()
                            .and_then(|r| r.vectors.into_iter().next())
                        });
                        if cancel_bg.load(Ordering::Acquire) {
                            return;
                        }
                        let sparse = encode_query_sparse_terms(&prompt_bg, 2.5);
                        let Ok(weights) = hybrid_search.resolve_weights(use_bm25, &prompt_bg, &[])
                        else {
                            return;
                        };
                        let req = MindfallSearch {
                            tenant_id,
                            repo_id: Some(repo_id),
                            as_of_ts: None,
                            symbol_prefix: None,
                            use_fm_for_symbol_prefix: false,
                            content_contains: None,
                            dense_query: dense.clone(),
                            sparse_query: Some(sparse),
                            bm25_query: (use_bm25
                                && weights.bm25 > 0.0
                                && !prompt_bg.trim().is_empty())
                            .then(|| prompt_bg.clone()),
                            minhash_members: None,
                            rerank_exact_vector: dense.is_some(),
                            rerank_metric: VectorMetric::Cosine,
                            rerank_weight: 1.0,
                            fusion_constant: 60,
                            limit: prefetch_limit,
                            candidate_k,
                        };
                        let Ok(hits) = store_bg.search_weighted(&req, weights) else {
                            return;
                        };
                        if cancel_bg.load(Ordering::Acquire) {
                            return;
                        }
                        let row_ids: Vec<mongreldb_core::RowId> =
                            hits.iter().map(|h| h.row_id).collect();
                        let worker_end_us = turn_start.elapsed().as_micros() as u64;
                        let _ = tx.send((row_ids, worker_start_us, worker_end_us));
                    })
                    .is_ok()
                {
                    if let Some((tenant_u64, repo_u64)) = scheduler_scope_ids {
                        let tid = next_prefetch_task_id;
                        next_prefetch_task_id += 1;
                        let now_us = turn_start.elapsed().as_micros() as u64;
                        let spec = PrefetchTaskSpec {
                            task_id: tid,
                            scope_epoch: pipeline_scheduler.telemetry().current_scope_epoch,
                            tenant_id: tenant_u64,
                            repo_id: repo_u64,
                            query_key: "speculative_prompt".to_string(),
                            estimated_cost_us: 50_000,
                        };
                        if pipeline_scheduler.submit(spec, now_us).is_ok() {
                            speculative_task_id = Some(tid);
                        }
                    }
                    Some(rx)
                } else {
                    None
                }
            } else {
                None
            };

        // Fail closed immediately on malformed kv_attn_sculpt knobs before hitting the server.
        if let Some(ref sculpt_cfg) = self.config.kv_attn_sculpt {
            sculpt_cfg.validate()?;
        }

        // P1.2: Pin one consistent MVCC read snapshot and frozen read clock BEFORE latent KV
        // validation/injection so authorization checks use the exact turn timestamp (Codex R15 P1-01).
        let mut turn_snapshot = self.store.begin_turn_snapshot();
        let mut frozen_read_ts = self.next_op_ts();
        let mut compile_scope_epoch = self
            .async_page_compiler
            .as_ref()
            .map(|s| s.scope_epoch(self.config.tenant_id, self.config.default_repo_id));
        // Always clear any unconsumed staged MongrelKV page or confirmation from a prior turn
        // before authorizing and staging the current turn (Codex R21-P1-01).
        self.backend.clear_pending_mongrel_kv_state();
        if self.config.tenant_id > 0 {
            self.backend
                .set_tenant_id(format!("mf_t{}", self.config.tenant_id));
        }
        let mut attempted_latent_kv = false;
        let mut injected_latent_kv = false;
        let mut injected_kv_records: Vec<crate::store::MemoryRecord> = Vec::new();
        let mut staged_page_for_sculpt: Option<crate::memory_page::PreparedKvPage> = None;
        let mut injected_page_ref: Option<String> = None;
        let mut injected_page_format: Option<String> = None;
        let mut desired_evidence_ids: Vec<i64> = Vec::new();
        let mut selected_evidence_ids: Vec<i64> = Vec::new();
        let mut resolved_desired_records: Vec<crate::store::MemoryRecord> = Vec::new();
        let mut partial_page_hit = false;
        if let Some(session_arc) = self.kv_page_session.clone() {
            // Discover capabilities lazily before checking MongrelKV support so a fresh
            // TriPiBackend injects on Turn 1 without manual pre-discovery (Codex R21-P2-01).
            self.backend.ensure_capabilities_discovered();
            if self.backend.supports_mongrel_kv_v2() {
                if let Some(page) = prepared_page {
                    attempted_latent_kv = true;
                    let recs = self.authorize_and_stage_kv_page(
                        page,
                        &session_arc,
                        turn_snapshot.snapshot(),
                        frozen_read_ts,
                    )?;
                    if !recs.is_empty() {
                        injected_latent_kv = true;
                        injected_page_ref = Some(page.page_ref.clone());
                        injected_page_format = Some("mkkv_v2".to_string());
                        selected_evidence_ids =
                            ordered_selected_memory_ids(std::slice::from_ref(page));
                        injected_kv_records = recs;
                        staged_page_for_sculpt = Some(page.clone());
                    }
                } else if let Some(page) = self.active_kv_page.clone() {
                    attempted_latent_kv = true;
                    let recs = self.authorize_and_stage_kv_page(
                        &page,
                        &session_arc,
                        turn_snapshot.snapshot(),
                        frozen_read_ts,
                    )?;
                    if !recs.is_empty() {
                        injected_latent_kv = true;
                        injected_page_ref = Some(page.page_ref.clone());
                        injected_page_format = Some("mkkv_v2".to_string());
                        selected_evidence_ids =
                            ordered_selected_memory_ids(std::slice::from_ref(&page));
                        injected_kv_records = recs;
                        staged_page_for_sculpt = Some(page);
                    }
                } else if let Some(page_store) = self.kv_page_store.clone() {
                    match self.resolve_kv_page_from_store(
                        prompt,
                        &page_store,
                        &session_arc,
                        turn_snapshot.snapshot(),
                        frozen_read_ts,
                    ) {
                        Ok(Some(resolved)) => {
                            attempted_latent_kv = true;
                            let recs = self.authorize_and_stage_kv_page(
                                &resolved.page,
                                &session_arc,
                                turn_snapshot.snapshot(),
                                frozen_read_ts,
                            )?;
                            if !recs.is_empty() {
                                injected_latent_kv = true;
                                injected_page_ref = Some(resolved.page.page_ref.clone());
                                injected_page_format = Some("mkkv_v2".to_string());
                                desired_evidence_ids = resolved.desired_memory_ids;
                                selected_evidence_ids = resolved.selected_memory_ids;
                                resolved_desired_records = resolved.desired_records;
                                partial_page_hit = !resolved.is_exact_bundle_hit;
                                injected_kv_records = recs;
                                staged_page_for_sculpt = Some(resolved.page);
                            }
                        }
                        Ok(None) => {}
                        Err(MindfallError::Validation(msg))
                            if msg.contains("exceeds session decoded cache cap") =>
                        {
                            eprintln!(
                                "[mindfall] warning: skipping oversized KV page auto-injection, falling back to text retrieval: {msg}"
                            );
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
        }
        let mut staged_attn_sculpt: Option<crate::memory_page::MongrelKvAttnSculptRequest> = None;
        let mut attn_sculpt_fallback_report: Option<KvAttnSculptTurnReport> = None;
        // All constituent memory records (primary + packed chunks) were already authorized and
        // collected by `verify_kv_page_against_snapshot` BEFORE `inject_mongrel_kv_page`.
        if injected_latent_kv {
            if let Some(ref sculpt_cfg) = self.config.kv_attn_sculpt {
                if sculpt_cfg.is_active() {
                    let page = staged_page_for_sculpt.take().ok_or_else(|| {
                        MindfallError::Runtime(
                            "missing staged MongrelKV page metadata for kv_attn_sculpt".into(),
                        )
                    })?;
                    let n_doc_tokens = page.n_tokens;
                    let chunk_spans = page.resolved_chunk_spans_for_sculpt()?;
                    let rank0_id = page.resolved_rank0_id();
                    let req =
                        crate::memory_page::MongrelKvAttnSculptRequest::from_config_and_spans(
                            sculpt_cfg,
                            rank0_id,
                            chunk_spans,
                            n_doc_tokens,
                        )?;
                    if self.backend.supports_mongrel_kv_attn_sculpt() {
                        self.backend.set_mongrel_kv_attn_sculpt(Some(req.clone()))?;
                        staged_attn_sculpt = Some(req);
                    } else if self.config.allow_kv_attn_sculpt_fallback {
                        attn_sculpt_fallback_report = Some(KvAttnSculptTurnReport {
                            requested: true,
                            applied: false,
                            fallback_reason: Some(
                                "backend_lacks_supports_mongrelkv_attn_sculpt".into(),
                            ),
                            rank0_span: req.rank0_span(),
                            rank0_id: req.rank0_id,
                            chunk_span_count: req.chunk_spans.len(),
                            decode_pos_shift: 0,
                            cite_lock_triggered: None,
                            cited_chunk_id: None,
                        });
                    } else {
                        return Err(MindfallError::Validation(
                            "kv_attn_sculpt is enabled but connected backend does not advertise supports_mongrelkv_attn_sculpt=true (set allow_kv_attn_sculpt_fallback / --allow-kv-attn-sculpt-fallback to degrade without sculpting)".into(),
                        ));
                    }
                }
            }
        }
        let decode_start_us = turn_start.elapsed().as_micros() as u64;
        self.backend
            .set_memory_context_active(!injected_kv_records.is_empty());
        let prompt_tokens = self.backend.tokenize(prompt, true)?;
        let mut kv_tokens_ingested = prompt_tokens.len();
        self.backend.ingest_tokens(&prompt_tokens)?;
        let turn_id = if let Some(ref alloc) = self.turn_ids {
            alloc.next_turn_id("rt")?
        } else {
            let turn_seq = self.turn_seq.fetch_add(1, Ordering::Relaxed) + 1;
            format!("rt-{}-{}-{}", std::process::id(), turn_seq, frozen_read_ts)
        };
        let turn_op_ordinal = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let mut evidence_map = TurnEvidenceMap::new();
        // Register all verified latent MongrelKV records so citation/attribution/verification
        // recognize `[mem:<id>]` citations and auto-extract literal hints across composed pages.
        if !injected_kv_records.is_empty() {
            let hits: Vec<crate::protocol::CitedHit> = injected_kv_records
                .into_iter()
                .map(|rec| crate::protocol::CitedHit {
                    id: rec.id,
                    repo_id: rec.repo_id,
                    state: rec.state,
                    memory_kind: rec.memory_kind,
                    symbol_path: rec.symbol_path,
                    valid_from_ts: rec.valid_from_ts,
                    valid_to_ts: rec.valid_to_ts,
                    trust_ring: rec.trust_ring,
                    score: 1.0,
                    content: rec.content,
                    neighbors: Vec::new(),
                    graph_summary: None,
                })
                .collect();
            evidence_map.register_hits(&hits);
        }
        let last_user_query = extract_last_user_query_for_retrieval(prompt);
        let has_write_intent =
            !self.config.strict_write_intent || prompt_has_write_intent(last_user_query);
        let prompt_mut_intent = prompt_has_write_intent(last_user_query);
        let prompt_temporal_or_mh = prompt_is_temporal_or_multi_hop(last_user_query);
        self.backend.set_literal_hints(Vec::new());
        if injected_latent_kv && self.backend.supports_literal_hints() {
            let effective_hints = literal_hints.filter(|h| !h.is_empty()).or_else(|| {
                (!self.kv_literal_hints.is_empty()).then_some(self.kv_literal_hints.as_slice())
            });
            if let Some(hints) = effective_hints {
                self.backend.set_literal_hints(hints.to_vec());
            }
        }
        let prompt_audit_req =
            self.config.verify_post_generation || prompt_requires_audit_trail(prompt);
        let (init_top_prob, init_p_null) = match latent_signals {
            Some((top_prob, p_null)) if repo_authorized => {
                let has_active_cache = self
                    .store
                    .count_active_memories_by_repo(
                        self.config.tenant_id,
                        Some(turn_snapshot.snapshot()),
                    )
                    .ok()
                    .and_then(|counts| counts.get(&self.config.default_repo_id).copied())
                    .unwrap_or(0)
                    > 0;
                if has_active_cache {
                    (top_prob, p_null)
                } else {
                    (0.0, 1.0)
                }
            }
            _ => (0.0, 1.0),
        };
        const MAX_STRICT_WRITE_REFUSALS_PER_TURN: usize = 3;

        let mut full_transcript = String::new();
        let mut generated_text = String::new();
        let mut final_answer = String::new();
        let mut pending = String::new();
        let mut events = Vec::new();
        let mut sampled_steps = 0usize;
        let mut retires_this_turn = 0usize;
        let mut refused_write_intent_ops = 0usize;
        let mut saw_mutation_event = false;
        let mut saw_as_of_query = false;
        let mut query_hops = 0usize;
        let prev_completion_tokens = self.backend.last_usage().map(|(_, c)| c).unwrap_or(0);
        let effective_turn_token_budget = self
            .backend
            .raw_max_tokens_per_step_override()
            .map(|ov| ov.min(self.config.max_tokens))
            .unwrap_or(self.config.max_tokens);
        let max_sample_steps =
            max_sample_steps_for_backend(&self.backend, effective_turn_token_budget);

        while sampled_steps < max_sample_steps {
            let Some(tok) = self.backend.sample_next_token()? else {
                break;
            };
            sampled_steps += 1;
            let piece = self.backend.detokenize(tok)?;
            full_transcript.push_str(&piece);
            generated_text.push_str(&piece);
            pending.push_str(&piece);

            match extract_next_control_span(&pending) {
                Ok(Some(span)) => {
                    if events.len() >= self.config.max_memory_ops {
                        return Err(MindfallError::Runtime(format!(
                            "exceeded max_memory_ops ({})",
                            self.config.max_memory_ops
                        )));
                    }
                    if span.start > 0 {
                        final_answer.push_str(&pending[..span.start]);
                    }
                    let trailing = pending[span.end..].to_string();
                    pending = trailing;

                    let remaining_memory_ops =
                        self.config.max_memory_ops.saturating_sub(events.len() + 1);
                    let is_query = matches!(
                        &span.op,
                        MemoryControlOp::Query(_)
                            | MemoryControlOp::Load(_)
                            | MemoryControlOp::Count(_)
                    );
                    match &span.op {
                        MemoryControlOp::Query(q) => {
                            query_hops += 1;
                            if q.mode == QueryMode::AsOf || q.as_of.is_some() {
                                saw_as_of_query = true;
                            }
                        }
                        MemoryControlOp::Load(l) => {
                            if l.as_of.is_some() {
                                saw_as_of_query = true;
                            }
                        }
                        MemoryControlOp::Write(_)
                        | MemoryControlOp::Supersede(_)
                        | MemoryControlOp::Retire(_) => {
                            saw_mutation_event = true;
                        }
                        _ => {}
                    }
                    let op_ts = if is_query {
                        frozen_read_ts
                    } else {
                        self.next_op_ts()
                    };
                    let op_muts = Arc::new(std::sync::atomic::AtomicU32::new(0));
                    let op_rets = Arc::new(std::sync::atomic::AtomicU32::new(0));
                    let op_invalidated_ids = Arc::new(std::sync::Mutex::new(Vec::<i64>::new()));
                    let executor = ProtocolExecutor::new(
                        &self.store,
                        self.embedder.clone(),
                        ProtocolContext {
                            tenant_id: self.config.tenant_id,
                            default_repo_id: self.config.default_repo_id,
                            allowed_repos: self.config.allowed_repos.clone(),
                            now_ns: op_ts,
                            repo_map: self.config.repo_map.clone(),
                            default_limit: self.config.default_query_limit,
                            candidate_k: self.config.candidate_k,
                            // A2 (presentation-aware accounting): MindfallRuntime touches
                            // `memory_stats` ONLY for hits retained and actually presented
                            // after budgeting / compact SCIP compilation (never dropped hits).
                            touch_stats_on_query: false,
                            expand_parent_window: self.config.expand_parent_window,
                            expand_graph_neighbors: self.config.expand_graph_neighbors,
                            use_bm25: self.config.use_bm25,
                            hybrid_search: self.config.hybrid_search,
                            source_first_pack: self.config.source_first_pack,
                            source_first_budget_chars: self.config.source_first_budget_chars,
                            guarded_supersede: self.config.guarded_supersede,
                            evidence_format: self.config.evidence_format,
                            dedup_on_write: self.config.dedup_on_write,
                            remaining_memory_ops,
                            allow_mutations: self.config.allow_mutations,
                            allow_retire: self.config.allow_retire,
                            caller_trust_ring: crate::store::MemoryTrustRing::AssistantDerived,
                            read_snapshot: if is_query {
                                Some(turn_snapshot.snapshot())
                            } else {
                                None
                            },
                        },
                    )
                    .with_reranker(self.reranker.clone())
                    .with_commit_counters(Arc::clone(&op_muts), Arc::clone(&op_rets))
                    .with_invalidated_memory_ids(Arc::clone(&op_invalidated_ids))
                    .with_turn_ledger(
                        if self.config.allow_mutations {
                            self.turn_ledger.clone()
                        } else {
                            None
                        },
                        turn_id.clone(),
                        Arc::clone(&turn_op_ordinal),
                    );

                    let is_strict_write_refusal = self.config.strict_write_intent
                        && !has_write_intent
                        && matches!(
                            &span.op,
                            MemoryControlOp::Write(_)
                                | MemoryControlOp::Supersede(_)
                                | MemoryControlOp::Retire(_)
                        );
                    let exec_res = match &span.op {
                        MemoryControlOp::Write(_) | MemoryControlOp::Supersede(_)
                            if !self.config.allow_mutations =>
                        {
                            Err(MindfallError::Authorization(
                                "memory mutations are disabled in read-only mode".into(),
                            ))
                        }
                        MemoryControlOp::Retire(_)
                            if !self.config.allow_mutations || !self.config.allow_retire =>
                        {
                            Err(MindfallError::Authorization(
                                "memory retirement is disabled in this runtime".into(),
                            ))
                        }
                        _ if is_strict_write_refusal => {
                            refused_write_intent_ops += 1;
                            let op_name = match &span.op {
                                MemoryControlOp::Write(_) => "write",
                                MemoryControlOp::Supersede(_) => "supersede",
                                MemoryControlOp::Retire(_) => "retire",
                                _ => "mutation",
                            };
                            eprintln!(
                                "[mindfall_runtime] refused mutation op={op_name} reason=no_write_intent count={refused_write_intent_ops}"
                            );
                            Err(MindfallError::Authorization(format!(
                                "strict_write_intent blocked {op_name}: prompt lacks explicit write intent; use <mem_query> or answer directly"
                            )))
                        }
                        MemoryControlOp::Retire(_)
                            if retires_this_turn >= self.config.max_retires_per_turn =>
                        {
                            Err(MindfallError::Authorization(format!(
                                "exceeded max_retires_per_turn ({})",
                                self.config.max_retires_per_turn
                            )))
                        }
                        MemoryControlOp::Query(q) if q.mode != QueryMode::Exact => {
                            let pre_recv_us = turn_start.elapsed().as_micros() as u64;
                            let prefetched_rids = match prefetch_rx.take() {
                                Some(rx) => match rx.recv_timeout(Duration::from_millis(50)) {
                                    Ok((rids, worker_start_us, worker_end_us)) => {
                                        if let Some(tid) = speculative_task_id.take() {
                                            let done_us = turn_start.elapsed().as_micros() as u64;
                                            let overlap_us = interval_overlap_us(
                                                worker_start_us,
                                                worker_end_us,
                                                decode_start_us,
                                                pre_recv_us,
                                            );
                                            let _ = pipeline_scheduler
                                                .complete(tid, done_us, overlap_us);
                                        }
                                        rids
                                    }
                                    Err(_) => {
                                        prefetch_cancel.store(true, Ordering::Release);
                                        if let Some(tid) = speculative_task_id.take() {
                                            let cancel_us = turn_start.elapsed().as_micros() as u64;
                                            pipeline_scheduler.cancel(tid, cancel_us);
                                        }
                                        Vec::new()
                                    }
                                },
                                None => Vec::new(),
                            };
                            let q_task_id = scheduler_scope_ids.and_then(|(t_u64, r_u64)| {
                                let tid = next_prefetch_task_id;
                                next_prefetch_task_id += 1;
                                let spec = PrefetchTaskSpec {
                                    task_id: tid,
                                    scope_epoch: pipeline_scheduler.telemetry().current_scope_epoch,
                                    tenant_id: t_u64,
                                    repo_id: r_u64,
                                    query_key: q.query.clone(),
                                    estimated_cost_us: 50_000,
                                };
                                pipeline_scheduler
                                    .submit(spec, turn_start.elapsed().as_micros() as u64)
                                    .ok()
                                    .map(|()| tid)
                            });
                            let res =
                                executor.execute_query_with_prefetched_row_ids(q, &prefetched_rids);
                            if let Some(tid) = q_task_id {
                                let done_us = turn_start.elapsed().as_micros() as u64;
                                if res.is_ok() {
                                    let _ = pipeline_scheduler.complete(tid, done_us, 0);
                                } else {
                                    pipeline_scheduler.cancel(tid, done_us);
                                }
                            }
                            res
                        }
                        MemoryControlOp::Query(q) => {
                            let q_task_id = scheduler_scope_ids.and_then(|(t_u64, r_u64)| {
                                let tid = next_prefetch_task_id;
                                next_prefetch_task_id += 1;
                                let spec = PrefetchTaskSpec {
                                    task_id: tid,
                                    scope_epoch: pipeline_scheduler.telemetry().current_scope_epoch,
                                    tenant_id: t_u64,
                                    repo_id: r_u64,
                                    query_key: q.query.clone(),
                                    estimated_cost_us: 50_000,
                                };
                                pipeline_scheduler
                                    .submit(spec, turn_start.elapsed().as_micros() as u64)
                                    .ok()
                                    .map(|()| tid)
                            });
                            let res = executor.execute(&span.op);
                            if let Some(tid) = q_task_id {
                                let done_us = turn_start.elapsed().as_micros() as u64;
                                if res.is_ok() {
                                    let _ = pipeline_scheduler.complete(tid, done_us, 0);
                                } else {
                                    pipeline_scheduler.cancel(tid, done_us);
                                }
                            }
                            res
                        }
                        _ => executor.execute(&span.op),
                    };

                    // Always account for DB-committed mutations/retires even if post-commit
                    // ledger recording returned Err (Codex R7 P1-01), and immediately propagate
                    // live KV session / active_kv_page / same-turn evidence_map revocations (P1-1).
                    let committed_rets = op_rets.load(Ordering::Relaxed) as usize;
                    if committed_rets > 0 {
                        retires_this_turn = retires_this_turn.saturating_add(committed_rets);
                    }
                    let committed_inv_ids: Vec<i64> = op_invalidated_ids
                        .lock()
                        .map(|mut guard| std::mem::take(&mut *guard))
                        .unwrap_or_default();
                    if !committed_inv_ids.is_empty() {
                        let mut evidence_pruned = false;
                        let mut inv_persist_snap = None;
                        if let Some(ref session_arc) = self.kv_page_session {
                            let on_disk_reconcile = self.kv_page_store.as_ref().and_then(|ps| {
                                let (wid, reconciled_rev) = session_arc.lock().ok().map(|s| {
                                    (
                                        s.prefix_index.writer_id(),
                                        s.prefix_index.reconciled_disk_revision(),
                                    )
                                })?;
                                if ps.prefix_index_may_have_external_tombstones_after(
                                    wid,
                                    reconciled_rev,
                                ) {
                                    crate::memory_page::PrefixKvCacheIndex::load_from_store(ps).ok()
                                } else {
                                    None
                                }
                            });
                            if let Ok(mut sess) = session_arc.lock() {
                                let mut total_evicted = 0usize;
                                if let Some(ref on_disk) = on_disk_reconcile {
                                    let mut ws = std::mem::replace(
                                        &mut sess.working_set,
                                        crate::working_set::WorkingSetController::new(
                                            crate::working_set::WorkingSetBudget::default(),
                                        ),
                                    );
                                    let ext_dropped = sess
                                        .prefix_index
                                        .reconcile_external_tombstones_with_working_set(
                                            on_disk,
                                            Some(&mut ws),
                                        );
                                    sess.working_set = ws;
                                    total_evicted = total_evicted.saturating_add(ext_dropped);
                                }
                                for &inv_id in &committed_inv_ids {
                                    if let Ok(ev) =
                                        sess.invalidate_memory(self.config.tenant_id, inv_id)
                                    {
                                        total_evicted = total_evicted.saturating_add(ev);
                                    }
                                }
                                if total_evicted > 0 {
                                    inv_persist_snap =
                                        Some(sess.prefix_index.snapshot_for_persist());
                                }
                            }
                        }
                        if let Some(snap) = inv_persist_snap {
                            if let Some(sched) = self
                                .async_page_compiler
                                .as_ref()
                                .filter(|s| s.has_persist_writer())
                            {
                                let _ = sched.submit_prefix_index_snapshot(snap);
                            } else if let Some(ref page_store) = self.kv_page_store {
                                if page_store
                                    .root()
                                    .join(crate::memory_page::PREFIX_KV_INDEX_FILENAME)
                                    .is_file()
                                {
                                    if let Err(err) =
                                        crate::memory_page::PrefixKvCacheIndex::save_snapshot_to_store(
                                            &snap, page_store,
                                        )
                                    {
                                        eprintln!(
                                            "[mindfall] warning: failed to persist post-invalidation prefix index: {err}"
                                        );
                                    }
                                }
                            }
                        }
                        if let Some(ref sched) = self.async_page_compiler {
                            if let Err(err) = sched.invalidate_standalone_memories(
                                self.config.tenant_id,
                                &committed_inv_ids,
                            ) {
                                eprintln!(
                                    "[mindfall] warning: failed to invalidate standalone prefix index: {err}"
                                );
                            }
                        }
                        for &inv_id in &committed_inv_ids {
                            if self
                                .active_kv_page
                                .as_ref()
                                .is_some_and(|p| p.references_memory_id(inv_id))
                            {
                                self.active_kv_page = None;
                            }
                            if evidence_map.revoke_memory(inv_id) {
                                evidence_pruned = true;
                            }
                        }
                        if evidence_pruned && self.backend.supports_literal_hints() {
                            self.backend
                                .set_literal_hints(extract_authorized_literal_hints(&evidence_map));
                        }
                    }
                    if op_muts.load(Ordering::Relaxed) > 0 || committed_rets > 0 {
                        turn_snapshot = self.store.begin_turn_snapshot();
                        frozen_read_ts = frozen_read_ts.max(op_ts);
                        // Invalidate pre-mutation speculative prefetch and advance scope epoch.
                        if prefetch_rx.take().is_some() {
                            prefetch_cancel.store(true, Ordering::Release);
                        }
                        let _ = pipeline_scheduler
                            .advance_scope_epoch(turn_start.elapsed().as_micros() as u64);
                        speculative_task_id = None;
                        if let Some(ref sched) = self.async_page_compiler {
                            let new_epoch = if self
                                .config
                                .allowed_repos
                                .as_ref()
                                .is_some_and(|set| set.len() > 1)
                            {
                                sched.bump_tenant_scope_epoch(self.config.tenant_id)
                            } else {
                                sched.bump_scope_epoch(
                                    self.config.tenant_id,
                                    self.config.default_repo_id,
                                )
                            };
                            compile_scope_epoch = Some(new_epoch);
                        }
                    }

                    let (outcome, injected_xml) = match exec_res {
                        Ok(mut out) => {
                            if let (
                                ProtocolOutcome::Query {
                                    ref mut hits,
                                    low_confidence,
                                    ..
                                },
                                MemoryControlOp::Query(ref q),
                            ) = (&mut out, &span.op)
                            {
                                self.backend.ensure_capabilities_discovered();
                                let avail_ctx_opt =
                                    self.backend.effective_context_window().map(|ctx_win| {
                                        let used =
                                            self.backend.latest_context_tokens().unwrap_or_else(
                                                || crate::protocol::estimate_model_tokens(prompt),
                                            );
                                        let reserve_gen = self
                                            .backend
                                            .remaining_generation_budget()
                                            .unwrap_or(self.config.max_tokens.min(512))
                                            .min(ctx_win / 2);
                                        let safety_margin = (ctx_win / 16).clamp(64, 256);
                                        ctx_win
                                            .saturating_sub(used)
                                            .saturating_sub(reserve_gen)
                                            .saturating_sub(safety_margin)
                                    });
                                let mut compact_xml_override: Option<String> = None;
                                if self.config.scip_compile_evidence
                                    && q.mode != QueryMode::Exact
                                    && !hits.is_empty()
                                {
                                    let resolved_repo = match q.repo.as_deref() {
                                        Some(r) => self
                                            .config
                                            .repo_map
                                            .get(r)
                                            .copied()
                                            .or_else(|| r.parse::<i64>().ok()),
                                        None => None,
                                    };
                                    let repo_resolvable =
                                        q.repo.is_none() || resolved_repo.is_some();
                                    if repo_resolvable {
                                        let budget = match avail_ctx_opt {
                                            Some(avail) => {
                                                self.config.compact_evidence_budget.min(avail)
                                            }
                                            None => self.config.compact_evidence_budget,
                                        };
                                        if budget > 0 {
                                            let req = crate::explore::EvidenceCompileRequest {
                                                query: q.query.clone(),
                                                symbols: q.symbols.clone(),
                                                tenant_id: self.config.tenant_id,
                                                allowed_repos: self.config.allowed_repos.clone(),
                                                repo_id: resolved_repo,
                                                prefix: q.prefix.clone(),
                                                as_of_ts: q.as_of,
                                                now_ns: op_ts,
                                                max_entries: hits.len().clamp(1, 20),
                                                token_budget: budget,
                                                read_snapshot: Some(turn_snapshot.snapshot()),
                                                candidate_ids: Some(
                                                    hits.iter().map(|h| h.id).collect(),
                                                ),
                                                use_bm25: self.config.use_bm25,
                                                ..Default::default()
                                            };
                                            match crate::explore::compile_evidence_bundle(
                                                &self.store,
                                                self.embedder.clone(),
                                                &req,
                                            ) {
                                                Ok(bundle) if !bundle.blocks.is_empty() => {
                                                    let hit_by_id: BTreeMap<i64, _> = hits
                                                        .iter()
                                                        .map(|h| (h.id, h.clone()))
                                                        .collect();
                                                    let mut presented_hits = Vec::new();
                                                    for block in &bundle.blocks {
                                                        if let Some(orig) =
                                                            hit_by_id.get(&block.memory_id)
                                                        {
                                                            let presented_body =
                                                                render_scip_block_presented_body(
                                                                    block,
                                                                );
                                                            if presented_body.is_empty() {
                                                                continue;
                                                            }
                                                            let mut h = orig.clone();
                                                            h.symbol_path =
                                                                block.symbol_path.clone();
                                                            h.memory_kind =
                                                                block.memory_kind.clone();
                                                            h.content = presented_body;
                                                            h.neighbors.clear();
                                                            h.graph_summary = None;
                                                            presented_hits.push(h);
                                                        }
                                                    }
                                                    if !presented_hits.is_empty() {
                                                        // Codex P1-03: enforce source-first Unicode-character
                                                        // ceiling (including ordinal aliases) on compact SCIP
                                                        // XML BEFORE registering evidence or touching stats.
                                                        if self.config.source_first_pack {
                                                            let sf_budget = self
                                                                .config
                                                                .source_first_budget_chars
                                                                .unwrap_or(
                                                                    crate::protocol::DEFAULT_SOURCE_FIRST_BUDGET_CHARS,
                                                                );
                                                            while !presented_hits.is_empty() {
                                                                let rendered_ids: HashSet<i64> =
                                                                    presented_hits
                                                                        .iter()
                                                                        .map(|h| h.id)
                                                                        .collect();
                                                                let aliases = if self
                                                                    .config
                                                                    .enable_ordinal_aliases
                                                                {
                                                                    let mut probe_map =
                                                                        evidence_map.clone();
                                                                    probe_map.register_hits(
                                                                        &presented_hits,
                                                                    );
                                                                    Some(
                                                                        probe_map
                                                                            .id_to_alias()
                                                                            .clone(),
                                                                    )
                                                                } else {
                                                                    None
                                                                };
                                                                let candidate_xml =
                                                                    render_scip_mem_result_xml(
                                                                        &bundle.blocks,
                                                                        &rendered_ids,
                                                                        aliases.as_ref(),
                                                                    );
                                                                if candidate_xml.chars().count()
                                                                    <= sf_budget
                                                                {
                                                                    break;
                                                                }
                                                                presented_hits.pop();
                                                            }
                                                        }
                                                    }
                                                    if !presented_hits.is_empty() {
                                                        *hits = presented_hits;
                                                        evidence_map.register_hits(hits);
                                                        let rendered_ids: HashSet<i64> =
                                                            hits.iter().map(|h| h.id).collect();
                                                        let aliases =
                                                            if self.config.enable_ordinal_aliases {
                                                                Some(evidence_map.id_to_alias())
                                                            } else {
                                                                None
                                                            };
                                                        compact_xml_override =
                                                            Some(render_scip_mem_result_xml(
                                                                &bundle.blocks,
                                                                &rendered_ids,
                                                                aliases,
                                                            ));
                                                    } else {
                                                        // A3 fail-closed: never fall back to full bodies
                                                        // when compact SCIP compilation yields no overlap.
                                                        hits.clear();
                                                        compact_xml_override = Some(
                                                            ProtocolOutcome::Query {
                                                                mode: q.mode,
                                                                hits: Vec::new(),
                                                                low_confidence: *low_confidence,
                                                            }
                                                            .to_xml(),
                                                        );
                                                    }
                                                }
                                                Ok(_) | Err(_) => {
                                                    // A3 fail-closed: empty bundle or compile error
                                                    // must not silently degrade to uncompacted full bodies.
                                                    hits.clear();
                                                    compact_xml_override = Some(
                                                        ProtocolOutcome::Query {
                                                            mode: q.mode,
                                                            hits: Vec::new(),
                                                            low_confidence: *low_confidence,
                                                        }
                                                        .to_xml(),
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                                if compact_xml_override.is_none() {
                                    let apply_compact_cap = self.config.scip_compile_evidence
                                        && q.mode != QueryMode::Exact;
                                    let effective_budget = if apply_compact_cap {
                                        Some(match avail_ctx_opt {
                                            Some(avail) => {
                                                avail.min(self.config.compact_evidence_budget)
                                            }
                                            None => self.config.compact_evidence_budget,
                                        })
                                    } else {
                                        avail_ctx_opt
                                    };
                                    if let Some(avail) = effective_budget {
                                        crate::protocol::budget_query_hits(
                                            hits, &q.query, &q.symbols, avail,
                                        );
                                    }
                                    if apply_compact_cap {
                                        let probe = ProtocolOutcome::Query {
                                            mode: q.mode,
                                            hits: hits.clone(),
                                            low_confidence: *low_confidence,
                                        };
                                        let probe_xml = if self.config.enable_ordinal_aliases {
                                            let mut probe_map = evidence_map.clone();
                                            probe_map.register_hits(hits);
                                            probe.to_xml_with_aliases(probe_map.id_to_alias())
                                        } else {
                                            probe.to_xml()
                                        };
                                        let est_toks =
                                            crate::protocol::estimate_model_tokens(&probe_xml);
                                        let budget = effective_budget.unwrap_or(usize::MAX);
                                        if est_toks > budget {
                                            // Codex R15B/R15C P2-01: Clear ONLY this query's hits
                                            // BEFORE registering them so prior evidence/aliases stay intact.
                                            hits.clear();
                                        }
                                    }
                                    if self.config.source_first_pack && !hits.is_empty() {
                                        let sf_budget =
                                            self.config.source_first_budget_chars.unwrap_or(
                                                crate::protocol::DEFAULT_SOURCE_FIRST_BUDGET_CHARS,
                                            );
                                        let max_hits =
                                            q.limit.unwrap_or(self.config.default_query_limit);
                                        if self.config.enable_ordinal_aliases {
                                            // P1-03: include ordinal alias `[N] ` overhead BEFORE
                                            // registering hits so dropped hits never pollute aliases.
                                            let mut probe_map = evidence_map.clone();
                                            probe_map.register_hits(hits);
                                            crate::protocol::pack_hits_source_first_with_aliases(
                                                hits,
                                                q.mode,
                                                *low_confidence,
                                                sf_budget,
                                                max_hits,
                                                Some(probe_map.id_to_alias()),
                                            );
                                        } else {
                                            crate::protocol::pack_hits_source_first(
                                                hits,
                                                q.mode,
                                                *low_confidence,
                                                sf_budget,
                                                max_hits,
                                            );
                                        }
                                    }
                                    evidence_map.register_hits(hits);
                                }
                                // A2: Record access updates in a single batch transaction
                                // only for primary hits actually presented after budgeting,
                                // compact SCIP selection, or empty fallback (zero re-embedding).
                                if !hits.is_empty() {
                                    let mut presented_ids: Vec<i64> =
                                        Vec::with_capacity(hits.len());
                                    let mut seen_pres: HashSet<i64> =
                                        HashSet::with_capacity(hits.len());
                                    for h in hits.iter() {
                                        if seen_pres.insert(h.id) {
                                            presented_ids.push(h.id);
                                        }
                                        for nb in &h.neighbors {
                                            if crate::protocol::is_same_symbol_constituent_neighbor(
                                                h, nb,
                                            ) && seen_pres.insert(nb.id)
                                            {
                                                presented_ids.push(nb.id);
                                            }
                                        }
                                    }
                                    if let Err(e) =
                                        self.store.touch_memory_stats_batch(&presented_ids, op_ts)
                                    {
                                        eprintln!(
                                            "[mindfall] warning: touch_memory_stats_batch skipped: {e}"
                                        );
                                    }
                                }
                                if self.backend.supports_literal_hints() {
                                    self.backend.set_literal_hints(
                                        extract_authorized_literal_hints(&evidence_map),
                                    );
                                }
                                let xml = compact_xml_override.unwrap_or_else(|| {
                                    // Reorder only the serialized presentation after budget fitting,
                                    // access stats, alias registration, and literal-hint extraction.
                                    let ordered_hits = if self.config.pack_order
                                        != crate::protocol::HitPackOrder::Forward
                                        && hits.len() > 1
                                    {
                                        crate::protocol::reorder_cited_hits_for_presentation(
                                            hits,
                                            self.config.pack_order,
                                            &q.query,
                                        )
                                    } else {
                                        hits.clone()
                                    };
                                    let presentation_outcome = ProtocolOutcome::Query {
                                        mode: q.mode,
                                        hits: ordered_hits,
                                        low_confidence: *low_confidence,
                                    };
                                    if self.config.enable_ordinal_aliases {
                                        presentation_outcome
                                            .to_xml_with_aliases(evidence_map.id_to_alias())
                                    } else {
                                        presentation_outcome.to_xml()
                                    }
                                });
                                (Some(out), xml)
                            } else if let ProtocolOutcome::Load { ref hits, .. } = out {
                                if !hits.is_empty() {
                                    evidence_map.register_hits(hits);
                                    let presented_ids: Vec<i64> =
                                        hits.iter().map(|h| h.id).collect();
                                    if let Err(e) =
                                        self.store.touch_memory_stats_batch(&presented_ids, op_ts)
                                    {
                                        eprintln!(
                                            "[mindfall] warning: touch_memory_stats_batch skipped: {e}"
                                        );
                                    }
                                    if self.backend.supports_literal_hints() {
                                        self.backend.set_literal_hints(
                                            extract_authorized_literal_hints(&evidence_map),
                                        );
                                    }
                                }
                                let xml = if self.config.enable_ordinal_aliases {
                                    out.to_xml_with_aliases(evidence_map.id_to_alias())
                                } else {
                                    out.to_xml()
                                };
                                (Some(out), xml)
                            } else {
                                let xml = if self.config.enable_ordinal_aliases {
                                    out.to_xml_with_aliases(evidence_map.id_to_alias())
                                } else {
                                    out.to_xml()
                                };
                                (Some(out), xml)
                            }
                        }
                        Err(err) if self.config.inject_errors_into_kv => {
                            let code = match &err {
                                MindfallError::Authorization(_) => "unauthorized",
                                MindfallError::NotFound(_) => "not_found",
                                MindfallError::Protocol(_) => "protocol_error",
                                _ => "execution_error",
                            };
                            (None, format_error_result(code, &err.to_string()))
                        }
                        Err(err) => return Err(err),
                    };

                    // Inject `<mem_result>` tokens straight into the active KV cache.
                    let result_tokens = self.backend.tokenize(&injected_xml, false)?;
                    let injected_count = result_tokens.len();
                    self.backend.set_memory_context_active(true);
                    self.backend.ingest_tokens(&result_tokens)?;
                    kv_tokens_ingested += injected_count;

                    full_transcript.push_str(&injected_xml);
                    events.push(MemoryLoopEvent {
                        op: span.op,
                        outcome,
                        injected_xml,
                        injected_tokens: injected_count,
                        kv_position_after: self.backend.kv_position(),
                    });
                    if is_strict_write_refusal
                        && refused_write_intent_ops >= MAX_STRICT_WRITE_REFUSALS_PER_TURN
                    {
                        break;
                    }
                }
                Ok(None) => {
                    if !has_partial_control_tag(&pending) && !pending.is_empty() {
                        final_answer.push_str(&pending);
                        pending.clear();
                    }
                }
                Err(err) if self.config.inject_errors_into_kv => {
                    let injected_xml = format_error_result("protocol_error", &err.to_string());
                    let result_tokens = self.backend.tokenize(&injected_xml, false)?;
                    let injected_count = result_tokens.len();
                    self.backend.ingest_tokens(&result_tokens)?;
                    kv_tokens_ingested += injected_count;
                    full_transcript.push_str(&injected_xml);
                    pending.clear();
                    events.push(MemoryLoopEvent {
                        op: MemoryControlOp::Noop,
                        outcome: None,
                        injected_xml,
                        injected_tokens: injected_count,
                        kv_position_after: self.backend.kv_position(),
                    });
                }
                Err(err) => return Err(err),
            }
        }

        if !pending.is_empty() {
            final_answer.push_str(&pending);
        }
        let backend_injection_confirmation = if !attempted_latent_kv {
            BackendInjectionConfirmation::NotAttempted
        } else if !injected_latent_kv {
            BackendInjectionConfirmation::Denied
        } else {
            match self.backend.confirmed_mongrel_kv_injection() {
                Some(true) => BackendInjectionConfirmation::Confirmed,
                Some(false) => BackendInjectionConfirmation::Denied,
                None => BackendInjectionConfirmation::Unknown,
            }
        };
        let latent_kv_confirmed =
            backend_injection_confirmation == BackendInjectionConfirmation::Confirmed;
        let mut final_answer = if injected_latent_kv && latent_kv_confirmed {
            let (sanitized, _hygiene) =
                crate::literal_handoff::sanitize_kv_turn_output(&final_answer);
            sanitize_final_answer(&sanitized)
        } else {
            sanitize_final_answer(&final_answer)
        };
        let audit_triggered = self.config.verify_post_generation
            || !evidence_map.is_empty()
            || final_answer.contains("[mem:");
        let citation_trie_audit = if audit_triggered {
            let retained_ids: Vec<i64> = evidence_map.entries().map(|e| e.memory_id).collect();
            let trie = CitationAllowlistTrie::from_retained_ids(&retained_ids);
            let (repaired_answer, audit) = trie.audit_and_repair_citations(&final_answer);
            if !audit.repaired_groups.is_empty() {
                final_answer = repaired_answer;
            }
            Some(audit)
        } else {
            None
        };
        let attribution_audit = citation_trie_audit.as_ref().map(|trie_audit| {
            build_turn_attribution_audit(trie_audit, &evidence_map, self.config.tenant_id)
        });
        let recommended_route = Some(self.route_turn(&RoutingSignals {
            has_mutation_intent: prompt_mut_intent || saw_mutation_event,
            requires_audit_trail: prompt_audit_req,
            is_multi_hop_or_temporal: prompt_temporal_or_mh || saw_as_of_query || query_hops > 1,
            latent_p_null: init_p_null,
            latent_top_span_prob: init_top_prob,
            literal_slots_detected: evidence_map.len(),
        }));
        let execution_route = Some(if injected_latent_kv && latent_kv_confirmed {
            ExecutionRoute::LatentKvInjection
        } else {
            ExecutionRoute::ExplicitAuditPath
        });
        let kv_telemetry = self.backend.last_kv_turn_telemetry();
        let kv_attn_sculpt = if let Some(req) = staged_attn_sculpt {
            let applied = injected_latent_kv
                && latent_kv_confirmed
                && kv_telemetry
                    .as_ref()
                    .is_none_or(|t| t.mongrel_kv_attn_sculpt == Some(true));
            Some(KvAttnSculptTurnReport {
                requested: true,
                applied,
                fallback_reason: None,
                rank0_span: req.rank0_span(),
                rank0_id: req.rank0_id,
                chunk_span_count: req.chunk_spans.len(),
                decode_pos_shift: if !applied {
                    0
                } else if let Some(ref tel) = kv_telemetry {
                    tel.mongrel_kv_decode_pos_shift.unwrap_or(0)
                } else {
                    req.decode_pos_shift
                },
                cite_lock_triggered: kv_telemetry
                    .as_ref()
                    .and_then(|t| t.mongrel_kv_cite_lock_triggered),
                cited_chunk_id: kv_telemetry
                    .as_ref()
                    .and_then(|t| t.mongrel_kv_cited_chunk_id.clone()),
            })
        } else {
            attn_sculpt_fallback_report
        };
        // Ensure any unconsumed staged page (e.g., zero generation budget) cannot leak into
        // subsequent turns or direct backend calls (Codex R21-P1-01).
        self.backend.clear_pending_mongrel_kv_state();
        self.backend.set_literal_hints(Vec::new());
        let verification = if self.config.verify_post_generation {
            Some(verify_answer(
                &final_answer,
                &evidence_map,
                &VerifierPolicy::default(),
            ))
        } else {
            None
        };
        if self.config.record_utility_feedback && !evidence_map.is_empty() {
            let report = verification.clone().unwrap_or_else(|| {
                verify_answer(&final_answer, &evidence_map, &VerifierPolicy::default())
            });
            if !matches!(
                report.outcome,
                crate::verifier::VerificationOutcome::Unsupported { .. }
            ) {
                for cid in &report.resolved_citations {
                    let _ = self
                        .store
                        .record_citation_feedback(*cid, frozen_read_ts, 1.0);
                }
            }
        }
        let alias_map = if self.config.enable_ordinal_aliases {
            evidence_map.alias_to_id_map()
        } else {
            BTreeMap::new()
        };

        if let Some(tid) = speculative_task_id.take() {
            pipeline_scheduler.cancel(tid, turn_start.elapsed().as_micros() as u64);
        }
        let pipeline_overlap = if query_hops > 0 {
            Some(pipeline_scheduler.telemetry())
        } else {
            None
        };

        let truncated_by_safety_cap = max_sample_steps > 0
            && sampled_steps >= max_sample_steps
            && self.backend.has_buffered_tokens();
        let finish_reason = if truncated_by_safety_cap {
            "length".to_string()
        } else {
            self.backend
                .last_finish_reason()
                .unwrap_or("stop")
                .to_string()
        };
        self.advance_session_hybrid_branch_turn();

        // Release active-turn guard BEFORE enqueueing post-turn async compilation (A1a pattern:
        // zero Turn-0 blocking, zero same-GPU decode/compile contention).
        let _ = active_turn_guard.take();
        if desired_evidence_ids.is_empty() {
            if let Some(ref hctx) = hybrid_miss_ctx {
                desired_evidence_ids = hctx
                    .packed
                    .ordered_revisions
                    .iter()
                    .map(|r| r.memory_id)
                    .collect();
            } else if !evidence_map.is_empty() {
                desired_evidence_ids = evidence_map.entries().map(|e| e.memory_id).collect();
            }
        }
        let async_page_compile = if let Some(ref sched) = self.async_page_compiler {
            let should_compile_hybrid =
                !injected_latent_kv && hybrid_miss_ctx.is_some() && self.config.tenant_id > 0;
            let should_compile_partial = injected_latent_kv
                && partial_page_hit
                && !resolved_desired_records.is_empty()
                && self.config.tenant_id > 0;
            let should_compile_miss =
                !injected_latent_kv && !evidence_map.is_empty() && self.config.tenant_id > 0;
            if self.config.async_compile_pages
                && sched.is_enabled()
                && (should_compile_hybrid || should_compile_partial || should_compile_miss)
            {
                if let Some(ref hctx) = hybrid_miss_ctx.filter(|_| should_compile_hybrid) {
                    // Fail closed: require exact, ordered, complete revalidation of EVERY
                    // constituent in `hctx.packed.ordered_revisions` (single-repo consistent,
                    // active, authorized, temporally valid, unchanged content/bounds, and no
                    // pending invalidations). Never drop a retired/revoked record or mask an
                    // invalidation lookup error as empty!
                    let pending_inv: Option<HashSet<i64>> = match self
                        .store
                        .pending_kv_invalidation_receipts(self.config.tenant_id)
                    {
                        Ok(receipts) => Some(receipts.into_iter().map(|(_, mid)| mid).collect()),
                        Err(err) => {
                            sched.record_enqueue_rejection(format!(
                                "hybrid post-turn compile skipped: invalidation lookup failed: {err}"
                            ));
                            None
                        }
                    };
                    if let Some(pending_inv) = pending_inv {
                        let mut compile_records: Vec<crate::store::MemoryRecord> =
                            Vec::with_capacity(hctx.packed.ordered_revisions.len());
                        let mut seen_ids =
                            HashSet::with_capacity(hctx.packed.ordered_revisions.len());
                        let target_repo_opt =
                            hctx.packed.ordered_revisions.first().map(|r| r.repo_id);
                        let mut all_revisions_valid = !hctx.packed.ordered_revisions.is_empty();
                        for rev in &hctx.packed.ordered_revisions {
                            if !seen_ids.insert(rev.memory_id)
                                || pending_inv.contains(&rev.memory_id)
                            {
                                all_revisions_valid = false;
                                break;
                            }
                            let Some(target_repo) = target_repo_opt else {
                                all_revisions_valid = false;
                                break;
                            };
                            match self
                                .store
                                .get_memory_at(rev.memory_id, Some(turn_snapshot.snapshot()))
                            {
                                Ok(Some(rec)) => {
                                    let repo_ok = match self.config.allowed_repos.as_ref() {
                                        Some(set) => set.contains(&rec.repo_id),
                                        None => rec.repo_id == self.config.default_repo_id,
                                    };
                                    let exact_match = rec.state == "active"
                                        && rec.tenant_id == self.config.tenant_id
                                        && repo_ok
                                        && rec.repo_id == rev.repo_id
                                        && rec.repo_id == target_repo
                                        && frozen_read_ts >= rec.valid_from_ts
                                        && frozen_read_ts <= rec.valid_to_ts
                                        && rec.valid_from_ts == rev.valid_from_ts
                                        && rec.valid_to_ts == rev.valid_to_ts
                                        && crate::memory_page::sha256_bytes_hex(
                                            rec.content.as_bytes(),
                                        ) == rev.content_hash;
                                    if exact_match {
                                        compile_records.push(rec);
                                    } else {
                                        all_revisions_valid = false;
                                        break;
                                    }
                                }
                                _ => {
                                    all_revisions_valid = false;
                                    break;
                                }
                            }
                        }
                        if all_revisions_valid
                            && compile_records.len() == hctx.packed.ordered_revisions.len()
                        {
                            let target_repo = compile_records[0].repo_id;
                            let req_epoch = if target_repo == self.config.default_repo_id {
                                compile_scope_epoch.unwrap_or_else(|| {
                                    sched.scope_epoch(self.config.tenant_id, target_repo)
                                })
                            } else {
                                sched.scope_epoch(self.config.tenant_id, target_repo)
                            };
                            if let Ok(base_req) =
                                crate::async_page_compile::AsyncPageCompileRequest::from_evidence_records(
                                    self.config.tenant_id,
                                    target_repo,
                                    req_epoch,
                                    self.config.min_policy_generation.max(1),
                                    &compile_records,
                                    Some(hctx.model_fingerprint.clone()),
                                    Some(hctx.tokenizer_fingerprint.clone()),
                                    hctx.adapter_fingerprint.clone(),
                                )
                            {
                                if let Ok(req) = base_req
                                    .with_hybrid_context(
                                        hctx.family,
                                        hctx.packed.system_prompt.clone(),
                                        hctx.packed.system_prompt_sha256.clone(),
                                        hctx.packed.separator.clone(),
                                        Some(hctx.packed.question.clone()),
                                        Some(hctx.packed.question_sha256.clone()),
                                        Some(hctx.packed.packed_evidence.clone()),
                                        Some(hctx.tmax),
                                    )
                                    .and_then(|r| {
                                        r.with_hybrid_max_prefix_tokens(hctx.max_prefix_tokens)
                                    })
                                    .and_then(|r| r.with_hybrid_max_page_bytes(hctx.max_page_bytes))
                                {
                                    let _ = sched.enqueue(req);
                                }
                            }
                        }
                    }
                } else {
                    let mut compile_records: Vec<crate::store::MemoryRecord> = Vec::new();
                    let mut seen_ids = HashSet::new();
                    if should_compile_partial {
                        for rec in &resolved_desired_records {
                            if !seen_ids.insert(rec.id) {
                                continue;
                            }
                            if let Ok(Some(live)) = self
                                .store
                                .get_memory_at(rec.id, Some(turn_snapshot.snapshot()))
                            {
                                let repo_ok = match self.config.allowed_repos.as_ref() {
                                    Some(set) => set.contains(&live.repo_id),
                                    None => live.repo_id == self.config.default_repo_id,
                                };
                                if live.state == "active"
                                    && live.tenant_id == self.config.tenant_id
                                    && repo_ok
                                    && frozen_read_ts >= live.valid_from_ts
                                    && frozen_read_ts <= live.valid_to_ts
                                {
                                    compile_records.push(live);
                                }
                            }
                        }
                    } else {
                        for entry in evidence_map.entries() {
                            if !seen_ids.insert(entry.memory_id) {
                                continue;
                            }
                            if let Ok(Some(rec)) = self
                                .store
                                .get_memory_at(entry.memory_id, Some(turn_snapshot.snapshot()))
                            {
                                let repo_ok = match self.config.allowed_repos.as_ref() {
                                    Some(set) => set.contains(&rec.repo_id),
                                    None => rec.repo_id == self.config.default_repo_id,
                                };
                                if rec.state == "active"
                                    && rec.tenant_id == self.config.tenant_id
                                    && repo_ok
                                    && frozen_read_ts >= rec.valid_from_ts
                                    && frozen_read_ts <= rec.valid_to_ts
                                {
                                    compile_records.push(rec);
                                }
                            }
                        }
                    }
                    if !compile_records.is_empty() {
                        let target_repo = compile_records[0].repo_id;
                        let single_repo_records: Vec<crate::store::MemoryRecord> = compile_records
                            .into_iter()
                            .filter(|r| r.repo_id == target_repo)
                            .collect();
                        let req_epoch = if target_repo == self.config.default_repo_id {
                            compile_scope_epoch.unwrap_or_else(|| {
                                sched.scope_epoch(self.config.tenant_id, target_repo)
                            })
                        } else {
                            sched.scope_epoch(self.config.tenant_id, target_repo)
                        };
                        let hybrid_contract_cap = self
                            .backend
                            .hybrid_serving_contract()
                            .map(|c| c.max_hybrid_page_bytes);
                        let hybrid_family = self.backend.hybrid_state_family();
                        let hybrid_geom = self
                            .backend
                            .hybrid_serving_contract()
                            .and_then(|c| self.resolve_hybrid_budget_geometry(c))
                            .or(self.config.hybrid_page_budget_geometry)
                            .or_else(|| self.backend.hybrid_page_budget_geometry())
                            .or_else(|| self.backend.discovered_hybrid_page_budget_geometry());
                        let enforce_hybrid_caps = hybrid_family.is_some()
                            || hybrid_contract_cap.is_some()
                            || self.config.max_hybrid_page_bytes.is_some()
                            || self.config.hybrid_prefix_max_tokens.is_some()
                            || hybrid_geom.is_some();
                        let (generic_max_tok, generic_max_bytes, skip_generic_enqueue) =
                            if enforce_hybrid_caps {
                                if hybrid_contract_cap == Some(0) {
                                    (None, None, true)
                                } else {
                                    let eff_cap = effective_hybrid_page_byte_cap(
                                        &self.config,
                                        hybrid_contract_cap,
                                    );
                                    let eff_tok =
                                        effective_hybrid_prefix_token_budget_with_geometry(
                                            &self.config,
                                            hybrid_family,
                                            hybrid_contract_cap,
                                            hybrid_geom,
                                        );
                                    if eff_tok == 0 {
                                        (None, None, true)
                                    } else {
                                        (u32::try_from(eff_tok).ok(), Some(eff_cap as u64), false)
                                    }
                                }
                            } else {
                                (None, None, false)
                            };
                        if !skip_generic_enqueue {
                            if let Ok(req) =
                                crate::async_page_compile::AsyncPageCompileRequest::from_evidence_records(
                                    self.config.tenant_id,
                                    target_repo,
                                    req_epoch,
                                    self.config.min_policy_generation.max(1),
                                    &single_repo_records,
                                    self.kv_expected_model_fp.clone(),
                                    self.kv_expected_tokenizer_fp.clone(),
                                    self.kv_expected_adapter_fp.clone(),
                                )
                                .and_then(|r| r.with_hybrid_max_prefix_tokens(generic_max_tok))
                                .and_then(|r| r.with_hybrid_max_page_bytes(generic_max_bytes))
                            {
                                let _ = sched.enqueue(req);
                            }
                        }
                    }
                }
            }
            Some(sched.telemetry())
        } else {
            None
        };

        // Prefer authoritative server completion token count over char-stream steps when available.
        let tokens_generated = resolved_tokens_generated(
            &self.backend,
            max_sample_steps,
            sampled_steps,
            prev_completion_tokens,
            &generated_text,
        );

        Ok(RuntimeTurnOutput {
            full_transcript,
            final_answer,
            events,
            tokens_generated,
            kv_tokens_ingested,
            final_kv_position: self.backend.kv_position(),
            verification,
            citation_trie_audit,
            execution_route,
            recommended_route,
            attribution_audit,
            pipeline_overlap,
            alias_map,
            kv_telemetry,
            kv_attn_sculpt,
            async_page_compile,
            backend_injection_confirmation,
            injected_page_ref,
            injected_page_format,
            desired_evidence_ids,
            selected_evidence_ids,
            partial_page_hit,
            finish_reason,
        })
    }
}

struct ResolvedKvPage {
    page: crate::memory_page::PreparedKvPage,
    desired_memory_ids: Vec<i64>,
    desired_records: Vec<crate::store::MemoryRecord>,
    selected_memory_ids: Vec<i64>,
    is_exact_bundle_hit: bool,
}

struct HybridMissCompileContext {
    family: HybridFamily,
    packed: PackedHybridPrefix,
    model_fingerprint: String,
    tokenizer_fingerprint: String,
    adapter_fingerprint: Option<String>,
    tmax: u32,
    max_prefix_tokens: Option<u32>,
    max_page_bytes: Option<u64>,
}

fn ordered_selected_memory_ids(pages: &[crate::memory_page::PreparedKvPage]) -> Vec<i64> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for p in pages {
        let primary = p.memory_id();
        if primary > 0 && seen.insert(primary) {
            out.push(primary);
        }
        for &cid in p.constituent_memory_ids() {
            if cid > 0 && seen.insert(cid) {
                out.push(cid);
            }
        }
    }
    out
}

fn render_scip_block_presented_body(block: &crate::explore::CompiledEvidenceBlock) -> String {
    let mut lines: Vec<String> = Vec::new();
    if !block.declaration.is_empty() {
        lines.push(format!(
            "decl: {}",
            crate::protocol::sanitize_evidence_body(&block.declaration)
        ));
    }
    let mut rels = Vec::new();
    if !block.callers.is_empty() {
        let cs: Vec<String> = block
            .callers
            .iter()
            .map(|r| format!("id={}({}:{})", r.memory_id, r.edge_kind, r.symbol_path))
            .collect();
        rels.push(format!("callers={}", cs.join(",")));
    }
    if !block.callees.is_empty() {
        let cs: Vec<String> = block
            .callees
            .iter()
            .map(|r| format!("id={}({}:{})", r.memory_id, r.edge_kind, r.symbol_path))
            .collect();
        rels.push(format!("callees={}", cs.join(",")));
    }
    if !rels.is_empty() {
        lines.push(format!(
            "graph: {}",
            crate::protocol::sanitize_evidence_body(&rels.join(" | "))
        ));
    }
    lines.join("\n")
}

fn render_scip_mem_result_xml(
    blocks: &[crate::explore::CompiledEvidenceBlock],
    retained_ids: &HashSet<i64>,
    aliases: Option<&std::collections::HashMap<i64, u32>>,
) -> String {
    use std::fmt::Write as _;
    let selected: Vec<&crate::explore::CompiledEvidenceBlock> = blocks
        .iter()
        .filter(|b| retained_ids.contains(&b.memory_id))
        .collect();
    let mut out = String::new();
    let _ = writeln!(
        out,
        "<mem_result count=\"{}\" compact=\"scip\">",
        selected.len()
    );
    for b in selected {
        if let Some(&alias) = aliases.and_then(|m| m.get(&b.memory_id)) {
            let _ = write!(out, "[{alias}] ");
        }
        let _ = writeln!(
            out,
            "[mem:{} kind=\"{}\" symbol=\"{}\" prov=\"{}\"]",
            b.memory_id,
            crate::protocol::sanitize_evidence_body(&b.memory_kind),
            crate::protocol::sanitize_evidence_body(&b.symbol_path),
            crate::protocol::sanitize_evidence_body(&b.provenance),
        );
        let body = render_scip_block_presented_body(b);
        if !body.is_empty() {
            let _ = writeln!(out, "{body}");
        }
        let _ = writeln!(out, "[/mem:{}]", b.memory_id);
    }
    out.push_str("</mem_result>");
    out
}

fn build_turn_attribution_audit(
    trie_audit: &CitationTrieAudit,
    evidence_map: &TurnEvidenceMap,
    tenant_id: i64,
) -> AttributionAuditReport {
    // Derive eligibility strictly from `CitationAllowlistTrie` output rather than
    // reparsing `final_answer`, so leading-zero (`[mem:007]`), malformed, and unclosed
    // spans can never pass grounding.
    let authorized_ids: HashSet<i64> = evidence_map.entries().map(|e| e.memory_id).collect();
    let mut raw_entries: Vec<(String, i64, i64, (usize, usize))> = Vec::new();
    let mut colliding_non_canonical = 0usize;

    for &id in &trie_audit.valid_citations {
        if let Some(entry) = evidence_map.lookup_memory_id(id) {
            raw_entries.push((
                format!("[mem:{id}]"),
                id,
                entry.revision_ts,
                (0, entry.content.len()),
            ));
        } else {
            raw_entries.push((format!("[mem:{id}]"), id, 0, (0, 0)));
        }
    }

    for &id in &trie_audit.unauthorized_citations {
        if authorized_ids.contains(&id) {
            // Numerically matches an authorized ID but failed canonical trie matching
            // (e.g. leading zero `[mem:007]`); pass empty span so grounding fails closed.
            colliding_non_canonical += 1;
            raw_entries.push((String::new(), id, 0, (0, 0)));
        } else {
            raw_entries.push((format!("[mem:{id}]"), id, 0, (0, 0)));
        }
    }

    let extra_malformed = if trie_audit.malformed_count > 0
        && trie_audit.unauthorized_citations.is_empty()
        && colliding_non_canonical == 0
    {
        trie_audit.malformed_count
    } else {
        trie_audit
            .malformed_count
            .saturating_sub(trie_audit.rejected_groups.len())
    };

    let total = raw_entries.len();
    let mass = if total == 0 {
        0.0
    } else {
        1.0 / (total as f64)
    };
    let raw_weights: Vec<RawAttributionWeight> = raw_entries
        .into_iter()
        .map(|(span, id, rev_ts, range)| (span, id, rev_ts, range, mass, tenant_id))
        .collect();
    let exported = export_span_attributions(&raw_weights, 0.0);
    let mut report = verify_attribution_grounding(&exported, &authorized_ids, tenant_id, 0.0);
    if extra_malformed > 0 {
        report.ungrounded_spans = report.ungrounded_spans.saturating_add(extra_malformed);
        report.total_spans = report.total_spans.saturating_add(extra_malformed);
        report.grounding_rate = if report.total_spans == 0 {
            1.0
        } else {
            report.grounded_spans as f64 / report.total_spans as f64
        };
        report.passed = false;
    }
    report
}

/// Return the exact intersection length (in microseconds) of two monotonic
/// intervals `[a_start, a_end]` and `[b_start, b_end]`, returning `0` when disjoint.
pub fn interval_overlap_us(a_start: u64, a_end: u64, b_start: u64, b_end: u64) -> u64 {
    a_end.min(b_end).saturating_sub(a_start.max(b_start))
}

/// Conservative word-boundary detector for explicit memory-mutation intent in a user prompt.
/// Used by `RuntimeConfig::strict_write_intent` to block spurious `<mem_write>`,
/// `<mem_supersede>`, and `<mem_retire>` emissions on pure read/lookup prompts.
fn split_intent_clauses(prompt: &str) -> Vec<&str> {
    let mut clauses = Vec::new();
    let bytes = prompt.as_bytes();
    let mut start = 0usize;
    for (idx, ch) in prompt.char_indices() {
        let is_split = match ch {
            '?' | '!' | '\n' | ';' => true,
            '.' => match bytes.get(idx + 1) {
                None => true,
                Some(&b) if b.is_ascii_whitespace() => true,
                Some(b')' | b']' | b'"' | b'\'') => {
                    bytes.get(idx + 2).is_none_or(|b2| b2.is_ascii_whitespace())
                }
                _ => false,
            },
            _ => false,
        };
        if is_split {
            clauses.push(&prompt[start..idx]);
            start = idx + ch.len_utf8();
        }
    }
    if start < prompt.len() {
        clauses.push(&prompt[start..]);
    }
    clauses
}

pub fn prompt_has_write_intent(prompt: &str) -> bool {
    const NEGATIONS: &[&str] = &["not", "don't", "dont", "never", "without", "no", "avoid"];
    const NOUN_MODIFIERS: &[&str] = &[
        "the", "a", "an", "any", "this", "that", "old", "previous", "prior", "stored", "saved",
        "latest", "active", "existing", "last", "new",
    ];
    const INFO_STARTERS: &[&str] = &[
        "what", "how", "why", "when", "where", "which", "who", "did", "does", "do", "is", "are",
        "was", "were", "can", "could", "would", "will", "should", "have", "has", "show", "explain",
        "describe", "list", "tell", "find", "search", "read",
    ];
    const POLITE_AUX: &[&str] = &["can", "could", "would", "will"];
    const POLITE_MUT_VERBS: &[&str] = &[
        "remember",
        "save",
        "store",
        "persist",
        "memorize",
        "write",
        "update",
        "supersede",
        "replace",
        "overwrite",
        "forget",
        "retire",
        "delete",
        "record",
        "correct",
        "change",
        "switch",
        "deprecate",
        "modify",
        "set",
        "add",
        "keep",
        "note",
    ];
    const DIRECT_MUT_VERBS: &[&str] = &[
        "remember",
        "save",
        "store",
        "persist",
        "memorize",
        "write",
        "update",
        "supersede",
        "replace",
        "overwrite",
        "forget",
        "retire",
        "delete",
        "record",
        "correct",
        "correction",
        "change",
        "switch",
        "deprecate",
        "modify",
    ];
    const PAST_CHANGE_VERBS: &[&str] = &[
        "changed",
        "moved",
        "switched",
        "updated",
        "replaced",
        "renamed",
        "modified",
        "corrected",
        "superseded",
    ];

    let norm_prompt = prompt.replace('\u{2019}', "'");
    for raw_seg in split_intent_clauses(&norm_prompt) {
        let words: Vec<String> = raw_seg
            .split(|c: char| {
                !(c.is_ascii_alphanumeric()
                    || c == '_'
                    || c == '\''
                    || c == '/'
                    || c == '.'
                    || c == '-')
            })
            .map(|s| s.trim_matches('.'))
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase())
            .collect();
        if words.is_empty() {
            continue;
        }

        // Unwrap leading "please" when inspecting the clause starter.
        let eff_start = if words[0] == "please" && words.len() > 1 {
            1
        } else {
            0
        };
        let eff_words = &words[eff_start..];
        let mut is_polite_request = false;
        let mut scan_start = 0usize;
        if eff_words.len() >= 3
            && POLITE_AUX.contains(&eff_words[0].as_str())
            && eff_words[1] == "you"
        {
            let verb_idx = if eff_words[2] == "please" && eff_words.len() >= 4 {
                3
            } else {
                2
            };
            if POLITE_MUT_VERBS.contains(&eff_words[verb_idx].as_str()) {
                is_polite_request = true;
                scan_start = eff_start + verb_idx;
            }
        }

        if !is_polite_request && INFO_STARTERS.contains(&eff_words[0].as_str()) {
            continue;
        }

        let has_mem_framing = words.iter().any(|w| {
            matches!(
                w.as_str(),
                "correction" | "stored" | "saved" | "preference" | "note" | "supersede" | "commit"
            )
        }) || words.windows(2).any(|w| w[0] == "in" && w[1] == "memory");

        for (i, word) in words.iter().enumerate().skip(scan_start) {
            let is_direct = DIRECT_MUT_VERBS.contains(&word.as_str());
            let is_past_change = PAST_CHANGE_VERBS.contains(&word.as_str());
            let is_set_to = word == "set" && words.get(i + 2).map(String::as_str) == Some("to");
            let is_note_phrase = word == "note"
                && words
                    .get(i + 1)
                    .is_some_and(|next| matches!(next.as_str(), "that" | "this"));
            let is_keep_in_mind = word == "keep"
                && words.get(i + 1).map(String::as_str) == Some("in")
                && words.get(i + 2).map(String::as_str) == Some("mind");
            let is_add_memory = word == "add"
                && words
                    .get(i + 1)
                    .is_some_and(|n| matches!(n.as_str(), "a" | "to" | "this"))
                && words
                    .get(i + 2)
                    .is_some_and(|n| matches!(n.as_str(), "memory" | "note" | "fact"));

            if !(is_direct
                || is_past_change
                || is_set_to
                || is_note_phrase
                || is_keep_in_mind
                || is_add_memory)
            {
                continue;
            }

            // Skip discussion/copula subjects (e.g., "Delete is a dangerous operation.", "Overwrite is a dangerous operation.").
            const COPULA_FOLLOWERS: &[&str] = &[
                "is", "are", "was", "were", "can", "could", "would", "should", "may", "might",
                "means", "causes",
            ];
            if is_direct
                && words
                    .get(i + 1)
                    .is_some_and(|nxt| COPULA_FOLLOWERS.contains(&nxt.as_str()))
            {
                continue;
            }

            // Clause-wide negation scope (unless separated by a contrastive pivot like "but"/"instead").
            const CONTRAST_PIVOTS: &[&str] = &["but", "instead", "rather"];
            let mut negated = false;
            for prev_w in &words[..i] {
                if CONTRAST_PIVOTS.contains(&prev_w.as_str()) {
                    negated = false;
                } else if NEGATIONS.contains(&prev_w.as_str()) {
                    negated = true;
                }
            }
            if negated {
                continue;
            }

            // Skip "how to <verb>" / "how do i <verb>" instructional questions.
            if i >= 2 && words[i - 2] == "how" && matches!(words[i - 1].as_str(), "to" | "do") {
                continue;
            }
            if i >= 3 && words[i - 3] == "how" && words[i - 2] == "do" && words[i - 1] == "i" {
                continue;
            }

            // Past-tense state changes require explicit memory/correction framing in the same clause.
            if is_past_change && !is_direct && !has_mem_framing {
                continue;
            }

            // Skip noun uses preceded by articles/modifiers (e.g., "the latest record", "the latest change").
            if matches!(
                word.as_str(),
                "record" | "update" | "write" | "store" | "change" | "correction" | "switch"
            ) && i > 0
                && NOUN_MODIFIERS.contains(&words[i - 1].as_str())
            {
                continue;
            }

            return true;
        }
    }
    false
}

/// Strip model-emitted `<mem_result>...</mem_result>`, `<mem_result/>`, and any
/// unterminated recognized memory-control tag spans from clean user-facing output
/// (while `full_transcript` retains the exact unmodified stream).
fn sanitize_final_answer(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while !rest.is_empty() {
        let Some(lt) = rest.find('<') else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..lt]);
        let after = &rest[lt..];
        if after.starts_with("<mem_result") && has_tag_boundary(after, "<mem_result".len()) {
            let Some(gt) = find_tag_close_gt(after) else {
                // Unterminated `<mem_result...` opening tag — drop remainder.
                break;
            };
            if after[..gt].trim_end().ends_with('/') {
                // Self-closing `<mem_result .../>` — skip tag and preserve subsequent prose.
                rest = &after[gt + 1..];
                continue;
            }
            if let Some(rel_close) = after[gt + 1..].find("</mem_result>") {
                rest = &after[gt + 1 + rel_close + "</mem_result>".len()..];
                continue;
            }
            // Unterminated `<mem_result>...</mem_result>` — drop remainder.
            break;
        }
        const CONTROL_PREFIXES: [&str; 6] = [
            "<mem_query",
            "<mem_count",
            "<mem_write",
            "<mem_supersede",
            "<mem_retire",
            "<mem_noop",
        ];
        if CONTROL_PREFIXES
            .iter()
            .any(|p| after.starts_with(p) && has_tag_boundary(after, p.len()))
        {
            // Any recognized control tag reaching final_answer was unterminated — drop it.
            break;
        }
        out.push('<');
        rest = &after[1..];
    }
    out.trim().to_string()
}

/// Build a compact (~15 token) grounded provenance trailer summarizing IDs retrieved/cited,
/// written, superseded, or retired during a turn so multi-turn REPL history preserves
/// memory provenance without replaying bloated `<mem_result>` XML or breaking KV prefix pinning.
pub fn format_turn_provenance(out: &RuntimeTurnOutput) -> Option<String> {
    let mut retrieved_ids: HashSet<i64> = HashSet::new();
    let mut written: Vec<i64> = Vec::new();
    let mut superseded: Vec<String> = Vec::new();
    let mut retired: Vec<i64> = Vec::new();

    for ev in &out.events {
        let Some(outcome) = &ev.outcome else {
            continue;
        };
        match outcome {
            ProtocolOutcome::Query { hits, .. } | ProtocolOutcome::Load { hits, .. } => {
                for h in hits {
                    retrieved_ids.insert(h.id);
                    for nb in &h.neighbors {
                        retrieved_ids.insert(nb.id);
                    }
                }
            }
            ProtocolOutcome::Write { id, dedup_of, .. } => {
                if dedup_of.is_none() && !written.contains(id) {
                    written.push(*id);
                }
            }
            ProtocolOutcome::Supersede { old_id, new_id } => {
                let entry = format!("{old_id}->{new_id}");
                if !superseded.contains(&entry) {
                    superseded.push(entry);
                }
            }
            ProtocolOutcome::Retire { retired_id, .. } => {
                if !retired.contains(retired_id) {
                    retired.push(*retired_id);
                }
            }
            ProtocolOutcome::Count { .. } | ProtocolOutcome::Noop => {}
        }
    }

    let mut cited: Vec<i64> = Vec::new();
    let mut rest = out.final_answer.as_str();
    while let Some(idx) = rest.find("[mem:") {
        let after = &rest[idx + 5..];
        let num_len = after.bytes().take_while(|b| b.is_ascii_digit()).count();
        if num_len > 0 && after.as_bytes().get(num_len) == Some(&b']') {
            if let Ok(cid) = after[..num_len].parse::<i64>() {
                if retrieved_ids.contains(&cid) && !cited.contains(&cid) {
                    cited.push(cid);
                }
            }
            rest = &after[num_len + 1..];
        } else {
            rest = after;
        }
    }

    const MAX_ENTRIES: usize = 16;
    let mut budget = MAX_ENTRIES;
    let take_slice = |len: usize, b: &mut usize| -> usize {
        let n = len.min(*b);
        *b = b.saturating_sub(n);
        n
    };
    let mut parts: Vec<String> = Vec::new();
    // Budget mutations first so 16+ citations can never starve mutation provenance.
    let n_w = take_slice(written.len(), &mut budget);
    let n_s = take_slice(superseded.len(), &mut budget);
    let n_r = take_slice(retired.len(), &mut budget);
    let n_c = take_slice(cited.len(), &mut budget);
    if n_c > 0 {
        let s: Vec<String> = cited[..n_c].iter().map(ToString::to_string).collect();
        parts.push(format!("cited={}", s.join(",")));
    }
    if n_w > 0 {
        let s: Vec<String> = written[..n_w].iter().map(ToString::to_string).collect();
        parts.push(format!("written={}", s.join(",")));
    }
    if n_s > 0 {
        parts.push(format!("superseded={}", superseded[..n_s].join(",")));
    }
    if n_r > 0 {
        let s: Vec<String> = retired[..n_r].iter().map(ToString::to_string).collect();
        parts.push(format!("retired={}", s.join(",")));
    }
    if parts.is_empty() {
        None
    } else {
        Some(format!("[turn_provenance {}]", parts.join(" ")))
    }
}

// ============================================================================
// Feature-gated in-process `llama.cpp` C API (`llama.h`) FFI backend
// ============================================================================

#[cfg(feature = "llama-ffi")]
pub mod llama_ffi {
    use std::ffi::{c_char, c_float, c_int, c_void, CString};
    use std::path::Path;
    use std::ptr;

    use crate::error::{MindfallError, Result};
    use crate::runtime::{LlamaBackend, LlamaToken};

    #[repr(C)]
    struct LlamaModel {
        _private: [u8; 0],
    }

    #[repr(C)]
    struct LlamaContext {
        _private: [u8; 0],
    }

    #[repr(C)]
    struct LlamaVocab {
        _private: [u8; 0],
    }

    #[repr(C)]
    struct LlamaMemory {
        _private: [u8; 0],
    }

    #[repr(C)]
    struct LlamaBatch {
        n_tokens: i32,
        token: *mut LlamaToken,
        embd: *mut c_float,
        pos: *mut i32,
        n_seq_id: *mut i32,
        seq_id: *mut *mut i32,
        logits: *mut i8,
    }

    /// Opaque C ABI parameter buffers populated by `llama_model_default_params`
    /// and `llama_context_default_params`. Exact field overrides can be extended
    /// to match the pinned `llama.h` header when building with `--features llama-ffi`.
    #[repr(C)]
    struct LlamaModelParams {
        devices: *mut c_void,
        tensor_buft_overrides: *const c_void,
        n_gpu_layers: i32,
        split_mode: i32,
        main_gpu: i32,
        tensor_split: *const c_float,
        progress_callback: Option<extern "C" fn(c_float, *mut c_void) -> bool>,
        progress_callback_user_data: *mut c_void,
        kv_overrides: *const c_void,
        vocab_only: bool,
        use_mmap: bool,
        use_mlock: bool,
        check_tensors: bool,
    }

    #[repr(C)]
    struct LlamaContextParams {
        n_ctx: u32,
        n_batch: u32,
        n_ubatch: u32,
        n_seq_max: u32,
        n_threads: i32,
        n_threads_batch: i32,
        rope_scaling_type: i32,
        pooling_type: i32,
        attention_type: i32,
        rope_freq_base: c_float,
        rope_freq_scale: c_float,
        yarn_ext_factor: c_float,
        yarn_attn_factor: c_float,
        yarn_beta_fast: c_float,
        yarn_beta_slow: c_float,
        yarn_orig_ctx: u32,
        defrag_thold: c_float,
        cb_eval: *const c_void,
        cb_eval_user_data: *mut c_void,
        type_k: i32,
        type_v: i32,
        abort_callback: *const c_void,
        abort_callback_data: *mut c_void,
        embeddings: bool,
        offload_kqv: bool,
        flash_attn: bool,
        no_perf: bool,
    }

    extern "C" {
        fn llama_backend_init();
        fn llama_model_default_params() -> LlamaModelParams;
        fn llama_model_load_from_file(
            path_model: *const c_char,
            params: LlamaModelParams,
        ) -> *mut LlamaModel;
        fn llama_model_free(model: *mut LlamaModel);
        fn llama_model_get_vocab(model: *const LlamaModel) -> *const LlamaVocab;

        fn llama_context_default_params() -> LlamaContextParams;
        fn llama_init_from_model(
            model: *mut LlamaModel,
            params: LlamaContextParams,
        ) -> *mut LlamaContext;
        fn llama_free(ctx: *mut LlamaContext);
        fn llama_get_memory(ctx: *const LlamaContext) -> *mut LlamaMemory;
        fn llama_memory_clear(mem: *mut LlamaMemory, data: bool);

        fn llama_vocab_n_tokens(vocab: *const LlamaVocab) -> i32;
        fn llama_vocab_eos(vocab: *const LlamaVocab) -> LlamaToken;
        fn llama_tokenize(
            vocab: *const LlamaVocab,
            text: *const c_char,
            text_len: i32,
            tokens: *mut LlamaToken,
            n_tokens_max: i32,
            add_special: bool,
            parse_special: bool,
        ) -> i32;
        fn llama_token_to_piece(
            vocab: *const LlamaVocab,
            token: LlamaToken,
            buf: *mut c_char,
            length: i32,
            lstrip: i32,
            special: bool,
        ) -> i32;

        fn llama_batch_get_one(tokens: *mut LlamaToken, n_tokens: i32) -> LlamaBatch;
        fn llama_decode(ctx: *mut LlamaContext, batch: LlamaBatch) -> c_int;
        fn llama_get_logits_ith(ctx: *mut LlamaContext, i: i32) -> *const c_float;
    }

    /// Load options for `LlamaCppBackend`, including optional companion
    /// speculative draft model (`--draft-model`) and multimodal projector
    /// (`--mmproj`) GGUF paths.
    #[derive(Debug, Clone)]
    pub struct LlamaLoadOptions {
        pub model_path: std::path::PathBuf,
        pub draft_model_path: Option<std::path::PathBuf>,
        pub mmproj_path: Option<std::path::PathBuf>,
        pub n_ctx: u32,
        pub n_gpu_layers: i32,
    }

    /// In-process `llama.cpp` C API (`llama.h`) backend implementing `LlamaBackend`.
    pub struct LlamaCppBackend {
        model: *mut LlamaModel,
        draft_model: *mut LlamaModel,
        ctx: *mut LlamaContext,
        vocab: *const LlamaVocab,
        mmproj_path: Option<std::path::PathBuf>,
        kv_pos: usize,
        last_batch_len: i32,
    }

    // SAFETY: `LlamaCppBackend` owns its `llama_model` and `llama_context`
    // exclusively and is accessed via `&mut self` for all mutations.
    unsafe impl Send for LlamaCppBackend {}

    impl LlamaCppBackend {
        pub fn load(model_path: impl AsRef<Path>, n_ctx: u32, n_gpu_layers: i32) -> Result<Self> {
            Self::load_with_options(LlamaLoadOptions {
                model_path: model_path.as_ref().to_path_buf(),
                draft_model_path: None,
                mmproj_path: None,
                n_ctx,
                n_gpu_layers,
            })
        }

        pub fn load_with_options(opts: LlamaLoadOptions) -> Result<Self> {
            let path_str = opts
                .model_path
                .to_str()
                .ok_or_else(|| MindfallError::Runtime("model path must be valid UTF-8".into()))?;
            let c_path = CString::new(path_str)
                .map_err(|_| MindfallError::Runtime("model path contains NUL byte".into()))?;

            if let Some(ref mm) = opts.mmproj_path {
                if !mm.exists() {
                    return Err(MindfallError::Runtime(format!(
                        "mmproj path does not exist: '{}'",
                        mm.display()
                    )));
                }
            }

            unsafe {
                llama_backend_init();
                let mut mparams = llama_model_default_params();
                mparams.n_gpu_layers = opts.n_gpu_layers;
                let model = llama_model_load_from_file(c_path.as_ptr(), mparams);
                if model.is_null() {
                    return Err(MindfallError::Runtime(format!(
                        "llama_model_load_from_file failed for '{path_str}'"
                    )));
                }

                let draft_model = if let Some(ref dp) = opts.draft_model_path {
                    let dp_str = dp.to_str().ok_or_else(|| {
                        llama_model_free(model);
                        MindfallError::Runtime("draft model path must be valid UTF-8".into())
                    })?;
                    let c_dp = CString::new(dp_str).map_err(|_| {
                        llama_model_free(model);
                        MindfallError::Runtime("draft model path contains NUL byte".into())
                    })?;
                    let mut dparams = llama_model_default_params();
                    dparams.n_gpu_layers = opts.n_gpu_layers;
                    let dm = llama_model_load_from_file(c_dp.as_ptr(), dparams);
                    if dm.is_null() {
                        llama_model_free(model);
                        return Err(MindfallError::Runtime(format!(
                            "llama_model_load_from_file failed for draft model '{dp_str}'"
                        )));
                    }
                    dm
                } else {
                    ptr::null_mut()
                };

                let mut cparams = llama_context_default_params();
                cparams.n_ctx = opts.n_ctx;
                let ctx = llama_init_from_model(model, cparams);
                if ctx.is_null() {
                    if !draft_model.is_null() {
                        llama_model_free(draft_model);
                    }
                    llama_model_free(model);
                    return Err(MindfallError::Runtime(
                        "llama_init_from_model returned null".into(),
                    ));
                }
                let vocab = llama_model_get_vocab(model);
                Ok(Self {
                    model,
                    draft_model,
                    ctx,
                    vocab,
                    mmproj_path: opts.mmproj_path,
                    kv_pos: 0,
                    last_batch_len: 0,
                })
            }
        }

        pub fn has_draft_model(&self) -> bool {
            !self.draft_model.is_null()
        }

        pub fn mmproj_path(&self) -> Option<&Path> {
            self.mmproj_path.as_deref()
        }
    }

    impl Drop for LlamaCppBackend {
        fn drop(&mut self) {
            unsafe {
                if !self.ctx.is_null() {
                    llama_free(self.ctx);
                    self.ctx = ptr::null_mut();
                }
                if !self.draft_model.is_null() {
                    llama_model_free(self.draft_model);
                    self.draft_model = ptr::null_mut();
                }
                if !self.model.is_null() {
                    llama_model_free(self.model);
                    self.model = ptr::null_mut();
                }
            }
        }
    }

    impl LlamaBackend for LlamaCppBackend {
        fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<LlamaToken>> {
            let bytes = text.as_bytes();
            let text_len = i32::try_from(bytes.len())
                .map_err(|_| MindfallError::Runtime("text exceeds i32 length".into()))?;
            let mut cap = bytes.len().saturating_add(16).max(32);
            loop {
                let cap_i32 = i32::try_from(cap).map_err(|_| {
                    MindfallError::Runtime("tokenize buffer exceeds i32::MAX".into())
                })?;
                let mut buf = vec![0 as LlamaToken; cap];
                let n = unsafe {
                    llama_tokenize(
                        self.vocab,
                        bytes.as_ptr().cast::<c_char>(),
                        text_len,
                        buf.as_mut_ptr(),
                        cap_i32,
                        add_special,
                        true,
                    )
                };
                if n >= 0 {
                    let n_usize = n as usize;
                    if n_usize > buf.len() {
                        cap = n_usize.checked_add(8).ok_or_else(|| {
                            MindfallError::Runtime("tokenize buffer capacity overflow".into())
                        })?;
                        continue;
                    }
                    buf.truncate(n_usize);
                    return Ok(buf);
                }
                let need = n
                    .checked_neg()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| {
                        MindfallError::Runtime(
                            "llama_tokenize returned invalid negative length".into(),
                        )
                    })?;
                cap = need.checked_add(8).ok_or_else(|| {
                    MindfallError::Runtime("tokenize buffer capacity overflow".into())
                })?;
            }
        }

        fn detokenize(&self, token: LlamaToken) -> Result<String> {
            let mut buf = vec![0u8; 128];
            let buf_len_i32 = i32::try_from(buf.len())
                .map_err(|_| MindfallError::Runtime("detokenize buffer exceeds i32::MAX".into()))?;
            let n = unsafe {
                llama_token_to_piece(
                    self.vocab,
                    token,
                    buf.as_mut_ptr().cast::<c_char>(),
                    buf_len_i32,
                    0,
                    true,
                )
            };
            if n < 0 {
                let need = n
                    .checked_neg()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| {
                        MindfallError::Runtime(format!(
                            "llama_token_to_piece failed for token {token}"
                        ))
                    })?;
                buf.resize(need, 0);
                let need_i32 = i32::try_from(buf.len()).map_err(|_| {
                    MindfallError::Runtime("detokenize buffer exceeds i32::MAX".into())
                })?;
                let n2 = unsafe {
                    llama_token_to_piece(
                        self.vocab,
                        token,
                        buf.as_mut_ptr().cast::<c_char>(),
                        need_i32,
                        0,
                        true,
                    )
                };
                if n2 < 0 || (n2 as usize) > buf.len() {
                    return Err(MindfallError::Runtime(format!(
                        "llama_token_to_piece failed for token {token}"
                    )));
                }
                buf.truncate(n2 as usize);
            } else {
                let n_usize = n as usize;
                if n_usize > buf.len() {
                    return Err(MindfallError::Runtime(format!(
                        "llama_token_to_piece overflow for token {token}"
                    )));
                }
                buf.truncate(n_usize);
            }
            Ok(String::from_utf8_lossy(&buf).into_owned())
        }

        fn exact_model_token_count(&self, text: &str, add_special: bool) -> Option<usize> {
            self.tokenize(text, add_special).ok().map(|toks| toks.len())
        }

        fn ingest_tokens(&mut self, tokens: &[LlamaToken]) -> Result<()> {
            if tokens.is_empty() {
                return Ok(());
            }
            let mut owned = tokens.to_vec();
            let n = i32::try_from(owned.len())
                .map_err(|_| MindfallError::Runtime("batch exceeds i32 length".into()))?;
            let rc = unsafe {
                let batch = llama_batch_get_one(owned.as_mut_ptr(), n);
                llama_decode(self.ctx, batch)
            };
            if rc != 0 {
                return Err(MindfallError::Runtime(format!(
                    "llama_decode failed during KV injection with rc={rc}"
                )));
            }
            self.kv_pos += owned.len();
            self.last_batch_len = n;
            Ok(())
        }

        fn sample_next_token(&mut self) -> Result<Option<LlamaToken>> {
            if self.last_batch_len <= 0 {
                return Err(MindfallError::Runtime(
                    "sample_next_token called before ingest_tokens".into(),
                ));
            }
            let next_tok = unsafe {
                let n_vocab = llama_vocab_n_tokens(self.vocab) as usize;
                let logits_ptr = llama_get_logits_ith(self.ctx, self.last_batch_len - 1);
                if logits_ptr.is_null() || n_vocab == 0 {
                    return Err(MindfallError::Runtime("null logits from llama.cpp".into()));
                }
                let logits = std::slice::from_raw_parts(logits_ptr, n_vocab);
                let mut best_id = 0usize;
                let mut best_val = f32::NEG_INFINITY;
                for (id, &val) in logits.iter().enumerate() {
                    if val > best_val {
                        best_val = val;
                        best_id = id;
                    }
                }
                let tok = best_id as LlamaToken;
                if tok == llama_vocab_eos(self.vocab) {
                    return Ok(None);
                }
                tok
            };

            // Feed the sampled token back into the active KV cache for next step.
            self.ingest_tokens(&[next_tok])?;
            Ok(Some(next_tok))
        }

        fn kv_position(&self) -> usize {
            self.kv_pos
        }

        fn reset_kv(&mut self) -> Result<()> {
            unsafe {
                let mem = llama_get_memory(self.ctx);
                if !mem.is_null() {
                    llama_memory_clear(mem, true);
                }
            }
            self.kv_pos = 0;
            self.last_batch_len = 0;
            Ok(())
        }
    }
}

/// Extract the newest user turn from a flattened multi-turn transcript for page
/// retrieval so dense embedder truncation never drops the latest question (X2).
fn extract_last_user_query_for_retrieval(prompt: &str) -> &str {
    const MARKERS: [&str; 3] = ["<|turn>user\n", "\nUser:", "\nuser:"];
    let mut best_start: Option<usize> = None;
    for marker in MARKERS {
        if let Some(idx) = prompt.rfind(marker) {
            let content_start = idx + marker.len();
            if best_start.is_none_or(|prev| content_start > prev) {
                best_start = Some(content_start);
            }
        }
    }
    let Some(start) = best_start else {
        return prompt;
    };
    let mut slice = &prompt[start..];
    for stop in ["<|turn>model", "<turn|>", "\nAssistant:", "\nassistant:"] {
        if let Some(end) = slice.find(stop) {
            slice = &slice[..end];
        }
    }
    let trimmed = slice.trim();
    if trimmed.is_empty() {
        prompt
    } else {
        trimmed
    }
}

#[cfg(test)]
mod tests {
    use super::{extract_last_user_query_for_retrieval, parse_http_status_line};

    #[test]
    fn extract_last_user_query_handles_single_and_multiturn_transcripts() {
        assert_eq!(
            extract_last_user_query_for_retrieval("Where is foo defined?"),
            "Where is foo defined?"
        );
        let flat = "System: rules\nUser: First question about alpha\nAssistant: Alpha is 1.\nUser: Latest question about beta?\nAssistant:";
        assert_eq!(
            extract_last_user_query_for_retrieval(flat),
            "Latest question about beta?"
        );
        let chat_tpl = "<|turn>system\nSys<turn|>\n<|turn>user\nTurn 1<turn|>\n<|turn>model\nResp 1<turn|>\n<|turn>user\nTurn 2 question?<turn|>\n<|turn>model\n";
        assert_eq!(
            extract_last_user_query_for_retrieval(chat_tpl),
            "Turn 2 question?"
        );
    }

    #[test]
    fn parse_http_status_line_strict_ascii_delimiters_and_reason_preservation() {
        assert_eq!(
            parse_http_status_line(b"HTTP/1.1 200 OK\r\n\r\n").unwrap(),
            (200, "200 OK".to_string())
        );
        assert_eq!(
            parse_http_status_line(b"HTTP/1.0 200\r\n\r\n").unwrap(),
            (200, "200".to_string())
        );
        assert_eq!(
            parse_http_status_line(b"HTTP/1.1 400 Bad   Request\r\n\r\n").unwrap(),
            (400, "400 Bad   Request".to_string())
        );
        assert!(parse_http_status_line(b"INVALID 200 OK\r\n\r\n").is_err());
        assert!(parse_http_status_line(b"HTTP/1.1 0200 OK\r\n\r\n").is_err());
        assert!(parse_http_status_line(b"HTTP/1.1 20 OK\r\n\r\n").is_err());
        assert!(parse_http_status_line(b"HTTP/1.1 20A OK\r\n\r\n").is_err());
        assert!(parse_http_status_line(b"HTTP/1.1\n507 Insufficient Storage\r\n\r\n").is_err());
        assert!(parse_http_status_line(b"HTTP/1.1\t200 OK\r\n\r\n").is_err());
        assert!(parse_http_status_line(b" HTTP/1.1 200 OK\r\n\r\n").is_err());
        assert!(parse_http_status_line("HTTP/1.1\u{00a0}200 OK\r\n\r\n".as_bytes()).is_err());
    }

    #[test]
    fn inline_arch_allowlist_excludes_cascade_and_qwen4() {
        use super::is_supported_inline_arch;
        assert!(is_supported_inline_arch("gemma4"));
        for arch in ["qwen4exp", "qwen4", "nemotron_h", "nemotron_h_moe"] {
            assert!(
                !is_supported_inline_arch(arch),
                "arch '{arch}' must stay off the inline continuation allowlist"
            );
        }
    }

    #[test]
    fn tripi_backend_clears_pending_raw_mongrel_kv_state_lazily() {
        use super::{LlamaBackend, TriPiBackend, TriPiConfig};
        let mut backend = TriPiBackend::new(TriPiConfig::nemotron_bolt_e4b_accel_spec(
            "tripi-cli",
            "model.gguf",
            "drafter.gguf",
            None,
        ));
        backend.pending_mongrel_kv_v2_raw = Some(std::sync::Arc::new(vec![1u8, 2, 3, 4]));
        backend.pending_mongrel_kv_page_handle = Some("h_test".into());
        backend.pending_mongrel_kv_sha256 = Some("sha_test".into());
        backend.clear_pending_mongrel_kv_state();
        assert!(backend.pending_mongrel_kv_v2_raw.is_none());
        assert!(backend.pending_mongrel_kv_page_handle.is_none());
        assert!(backend.pending_mongrel_kv_sha256.is_none());
    }
}

// ---------------------------------------------------------------------------
// S3.4 hybrid-state transport: `/v1/hybridstate/{cascade|qwen4}/...`
// Never routed through `/v1/mongrelkv/pages` or the 16 MiB reader.
// ---------------------------------------------------------------------------

/// Header slack read on top of the configured hybrid page cap.
const HYBRID_RESPONSE_HEADER_SLACK: usize = 64 * 1024;

/// Read timeout for hybrid capture / load round trips.
const HYBRID_HTTP_TIMEOUT_SECS: u64 = 300;

/// Required `X-TriPi-Hybrid-*` response headers on a capture response.
const HYBRID_CAPTURE_REQUIRED_HEADERS: [&str; 5] = [
    "x-tripi-hybrid-family",
    "x-tripi-hybrid-model",
    "x-tripi-hybrid-sha256",
    "x-tripi-hybrid-n-pos",
    "x-tripi-hybrid-prefix-sha256",
];

/// One hybrid capture request (`POST /v1/hybridstate/{family}/capture`).
#[derive(Debug, Clone, Copy)]
pub struct HybridCaptureRequest<'a> {
    pub family: HybridFamily,
    pub model: Option<&'a str>,
    /// Tenant in `mf_t<tenant>` form.
    pub tenant_id: &'a str,
    pub system_prompt: Option<&'a str>,
    pub packed_evidence: &'a str,
    pub separator: &'a str,
    pub question: &'a str,
    pub tmax: u32,
    pub generation_budget: Option<u64>,
}

/// One ordered image attachment bound to an archived `multimodal_evidence` memory record
/// for `MHSP v3` multimodal prefix capture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HybridMultimodalImageInput {
    /// Active `multimodal_evidence` `memories.id` in `MindfallStore`.
    pub memory_id: i64,
    /// Image MIME type (e.g. `"image/png"`, `"image/jpeg"`, `"image/webp"`).
    pub mime_type: String,
    /// Exact raw encoded image bytes whose SHA-256 must match the archived `media_sha256`.
    pub media_bytes: Vec<u8>,
}

/// One multimodal prefix capture request (`POST /v1/hybridstate/qwen4/capture` with
/// `capture_mode = "multimodal_prefix"`).
#[derive(Debug, Clone)]
pub struct HybridMultimodalCaptureRequest<'a> {
    pub family: HybridFamily,
    pub model: Option<&'a str>,
    /// Tenant in `mf_t<tenant>` form.
    pub tenant_id: &'a str,
    pub system_prompt: Option<&'a str>,
    /// Ordered `data:<mime>;base64,...` image URLs encoded into the reusable prefix.
    pub image_data_urls: Vec<String>,
    pub recurrent_quant: HybridRecurrentQuant,
    pub tmax: u32,
    pub generation_budget: Option<u64>,
}

/// Outcome of one Arm E multimodal hybrid-state turn.
#[derive(Debug, Clone)]
pub enum MultimodalHybridTurnOutcome {
    /// Restored a verified `MHSP v3` page and ran suffix-only generation against TriPi.
    Restored(Box<RuntimeTurnOutput>),
    /// Deterministic cache miss (no matching valid `MHSP v3` page, or constituent image
    /// was changed/superseded/invalidated). Never reuses stale state.
    CacheMiss {
        desired_evidence_ids: Vec<i64>,
        retrieval_ms: f64,
        page_resolution_ms: f64,
        reason: String,
    },
}

/// One verified hybrid page returned by the family capture route.
#[derive(Debug, Clone)]
pub struct CapturedHybridPage {
    pub family: HybridFamily,
    pub model: String,
    pub sha256: String,
    pub n_pos: u32,
    pub prefix_token_sha256: String,
    pub envelope: HybridEnvelope,
    pub multimodal_ext: Option<MhspMultimodalExt>,
    pub bytes: Vec<u8>,
}

/// Result of registering one hybrid page in the tenant-scoped TriPi hybrid cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HybridLoadOutcome {
    /// The page is cached under `(tenant_id, handle)`; restore happens in the chat request.
    Stored { n_pos: u32 },
    /// HTTP 507: cache full. Callers fall back to the Approach 1 text path.
    CacheFull,
}

/// One parsed hybrid HTTP response with its headers preserved.
#[derive(Debug, Clone)]
pub struct HybridHttpResponse {
    pub status: u16,
    pub status_text: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn hex_decode_32(value: &str) -> Option<[u8; 32]> {
    if value.len() != 64 || !value.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0u8; 32];
    for (idx, pair) in value.as_bytes().chunks(2).enumerate() {
        let hi = (pair[0] as char).to_digit(16)?;
        let lo = (pair[1] as char).to_digit(16)?;
        out[idx] = ((hi << 4) | lo) as u8;
    }
    Some(out)
}

fn sha256_bytes(bytes: &[u8]) -> Vec<u8> {
    use sha2::{Digest as _, Sha256};
    Sha256::digest(bytes).to_vec()
}

/// Map a served `/health` arch onto its hybrid-state family route.
///
/// Arch strings are compared case-insensitively after trimming so a served `"Nemotron_H"`
/// or `" qwen4exp "` cannot silently lose its family-scoped route.
pub fn hybrid_family_for_arch(arch: &str) -> Option<HybridFamily> {
    match arch.trim().to_ascii_lowercase().as_str() {
        "nemotron_h" | "nemotron_h_moe" => Some(HybridFamily::Cascade),
        "qwen4exp" | "qwen4_moe" | "qwen35" | "qwen35moe" => Some(HybridFamily::Qwen4),
        _ => None,
    }
}

/// Mindfall hybrid cache handle: `hs_<sha256(lat)[:32]>`.
pub fn hybrid_page_handle(lat: &[u8]) -> String {
    let sha = hex_encode(&sha256_bytes(lat));
    format!("hs_{}", &sha[..32])
}

/// Validate the wire handle alphabet: 1..=64 ASCII `[A-Za-z0-9._:-]`.
pub fn validate_hybrid_handle(handle: &str) -> Result<()> {
    let ok = !handle.is_empty()
        && handle.len() <= 64
        && handle
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'));
    if ok {
        Ok(())
    } else {
        Err(MindfallError::Validation(format!(
            "hybrid-state handle '{handle}' must be 1..=64 ASCII [A-Za-z0-9._:-] characters"
        )))
    }
}

/// Validate the `mf_t<tenant>` tenant form required by every hybrid route.
pub fn validate_hybrid_tenant(tenant_id: &str) -> Result<()> {
    let ok = tenant_id.starts_with("mf_t")
        && tenant_id.len() > 4
        && tenant_id.len() <= 63
        && tenant_id.bytes().all(|b| b.is_ascii_graphic());
    if ok {
        Ok(())
    } else {
        Err(MindfallError::Authorization(format!(
            "hybrid-state tenant id '{tenant_id}' must use the mf_t<tenant> form"
        )))
    }
}

/// Fail closed on an empty separator, on `"\n\n"`, and on any separator collision.
pub fn validate_hybrid_separator(
    separator: &str,
    packed_evidence: &str,
    question: &str,
) -> Result<()> {
    if separator.is_empty() {
        return Err(MindfallError::Validation(
            "hybrid-state separator must not be empty".into(),
        ));
    }
    if separator == "\n\n" {
        return Err(MindfallError::Validation(
            "hybrid-state separator \"\\n\\n\" is not legal: sanitize_evidence_body leaves blank lines unchanged".into(),
        ));
    }
    if packed_evidence.contains(separator) {
        return Err(MindfallError::Validation(
            "packed evidence contains the hybrid-state separator".into(),
        ));
    }
    if question.contains(separator) {
        return Err(MindfallError::Validation(
            "question contains the hybrid-state separator".into(),
        ));
    }
    Ok(())
}

/// Effective hybrid page cap: requested cap, serving-contract cap, and the 256 MiB ceiling.
fn effective_hybrid_cap(requested: usize, contract_cap: u64) -> Result<usize> {
    if requested == 0 {
        return Err(MindfallError::Validation(
            "hybrid-state transport cap must be >= 1 byte".into(),
        ));
    }
    let contract = usize::try_from(contract_cap).map_err(|_| {
        MindfallError::Validation("serving-contract max_hybrid_page_bytes overflows usize".into())
    })?;
    let cap = requested.min(contract).min(MAX_HYBRID_PAGE_BYTES);
    if cap == 0 {
        return Err(MindfallError::Validation(
            "serving contract max_hybrid_page_bytes is 0: refusing hybrid-state transport".into(),
        ));
    }
    Ok(cap)
}

/// Read one HTTP response with a configurable cap (<= `MAX_HYBRID_PAGE_BYTES`).
///
/// Header bytes are tolerated through `HYBRID_RESPONSE_HEADER_SLACK`; the body cap itself is
/// enforced by the hybrid response parsers.
pub fn read_bounded_hybrid_http_response(
    stream: &mut impl std::io::Read,
    cap: usize,
) -> std::io::Result<Vec<u8>> {
    let cap = cap.min(MAX_HYBRID_PAGE_BYTES);
    let limit = cap as u64 + HYBRID_RESPONSE_HEADER_SLACK as u64;
    let mut raw = Vec::new();
    let mut limited = stream.take(limit + 1);
    limited.read_to_end(&mut raw)?;
    if raw.len() as u64 > limit {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("hybrid-state HTTP response exceeded the {cap} byte page cap"),
        ));
    }
    Ok(raw)
}

/// One hybrid-route HTTP request descriptor (method, target, headers, body, and page cap).
#[derive(Debug, Clone, Copy)]
pub struct HybridHttpRequest<'a> {
    pub method: &'a str,
    pub host: &'a str,
    pub port: u16,
    pub path: &'a str,
    pub content_type: Option<&'a str>,
    pub extra_headers: &'a [(&'a str, &'a str)],
    pub body: &'a [u8],
    pub cap: usize,
}

/// Perform one hybrid-route HTTP request and return status, headers, and body.
pub fn hybrid_http_request(req: &HybridHttpRequest<'_>) -> Result<HybridHttpResponse> {
    let HybridHttpRequest {
        method,
        host,
        port,
        path,
        content_type,
        extra_headers,
        body,
        cap,
    } = *req;
    if cap == 0 || cap > MAX_HYBRID_PAGE_BYTES {
        return Err(MindfallError::Validation(format!(
            "hybrid-state transport cap {cap} must be within 1..={MAX_HYBRID_PAGE_BYTES} bytes"
        )));
    }
    let addr = format!("{host}:{port}");
    let mut stream = connect_with_timeout(host, port, Duration::from_secs(10)).map_err(|e| {
        MindfallError::Runtime(format!("failed to connect to tripi-server {addr}: {e}"))
    })?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(HYBRID_HTTP_TIMEOUT_SECS)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(HYBRID_HTTP_TIMEOUT_SECS)));
    let mut head = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\n");
    if let Some(ct) = content_type {
        head.push_str(&format!("Content-Type: {ct}\r\n"));
    }
    head.push_str(&format!("Content-Length: {}\r\n", body.len()));
    for (k, v) in extra_headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("Connection: close\r\n\r\n");
    stream
        .write_all(head.as_bytes())
        .and_then(|_| stream.write_all(body))
        .map_err(|e| MindfallError::Runtime(format!("tripi-server write failed: {e}")))?;
    let raw = read_bounded_hybrid_http_response(&mut stream, cap)
        .map_err(|e| MindfallError::Runtime(format!("hybrid-state read failed: {e}")))?;
    let (status, status_text) = parse_http_status_line(&raw)?;
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| {
            MindfallError::Runtime("malformed HTTP response from tripi-server".into())
        })?;
    let header_text = std::str::from_utf8(&raw[..sep])
        .map_err(|_| MindfallError::Runtime("non-UTF-8 HTTP headers from tripi-server".into()))?;
    let mut headers = Vec::new();
    for line in header_text.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }
    Ok(HybridHttpResponse {
        status,
        status_text,
        headers,
        body: raw[sep + 4..].to_vec(),
    })
}

fn hybrid_header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

/// Verify one hybrid capture response: cap, `Content-Length`, every required header, body
/// SHA-256, and the parsed CHSP/MHSP envelope. Fails closed on any disagreement.
pub fn parse_hybrid_capture_response(
    family: HybridFamily,
    status: u16,
    status_text: &str,
    headers: &[(String, String)],
    body: &[u8],
    cap: usize,
) -> Result<CapturedHybridPage> {
    if !(200..300).contains(&status) {
        return Err(MindfallError::Runtime(format!(
            "hybrid-state capture failed HTTP {status_text}: {}",
            String::from_utf8_lossy(body)
        )));
    }
    if body.is_empty() {
        return Err(MindfallError::Validation(
            "hybrid-state capture response body is empty".into(),
        ));
    }
    if body.len() > cap {
        return Err(MindfallError::Validation(format!(
            "hybrid-state capture body {} bytes exceeds the configured {cap} byte cap",
            body.len()
        )));
    }
    let declared = hybrid_header(headers, "content-length").ok_or_else(|| {
        MindfallError::Validation("hybrid-state capture response is missing Content-Length".into())
    })?;
    let declared_len = declared.parse::<u64>().map_err(|_| {
        MindfallError::Validation(format!(
            "hybrid-state capture Content-Length '{declared}' is not a byte count"
        ))
    })?;
    if declared_len != body.len() as u64 {
        return Err(MindfallError::Validation(format!(
            "hybrid-state capture Content-Length {declared_len} disagrees with the {} byte body",
            body.len()
        )));
    }
    for required in HYBRID_CAPTURE_REQUIRED_HEADERS {
        let value = hybrid_header(headers, required).unwrap_or("");
        if value.is_empty() {
            return Err(MindfallError::Validation(format!(
                "hybrid-state capture response is missing required header '{required}'"
            )));
        }
    }
    let header_family = hybrid_header(headers, "x-tripi-hybrid-family").unwrap_or("");
    if !header_family.eq_ignore_ascii_case(family.route_segment()) {
        return Err(MindfallError::Validation(format!(
            "hybrid-state capture family header '{header_family}' does not match the '{}' route",
            family.route_segment()
        )));
    }
    let model = hybrid_header(headers, "x-tripi-hybrid-model")
        .unwrap_or("")
        .to_string();
    let header_sha = hybrid_header(headers, "x-tripi-hybrid-sha256").unwrap_or("");
    let sha256 = hex_encode(&sha256_bytes(body));
    if !header_sha.eq_ignore_ascii_case(&sha256) {
        return Err(MindfallError::Validation(format!(
            "hybrid-state capture SHA-256 header '{header_sha}' does not match the body digest '{sha256}'"
        )));
    }
    let n_pos = hybrid_header(headers, "x-tripi-hybrid-n-pos")
        .unwrap_or("")
        .parse::<u32>()
        .map_err(|_| {
            MindfallError::Validation(
                "hybrid-state capture X-TriPi-Hybrid-N-Pos is not a u32 token count".into(),
            )
        })?;
    let prefix_hex = hybrid_header(headers, "x-tripi-hybrid-prefix-sha256").unwrap_or("");
    let prefix = hex_decode_32(prefix_hex).ok_or_else(|| {
        MindfallError::Validation(
            "hybrid-state capture X-TriPi-Hybrid-Prefix-Sha256 is not a 64-character hex digest"
                .into(),
        )
    })?;
    let envelope = HybridEnvelope::decode(body)?;
    if envelope.family()? != family {
        return Err(MindfallError::Validation(format!(
            "hybrid-state capture page family does not match the '{}' route",
            family.route_segment()
        )));
    }
    if envelope.n_pos != n_pos {
        return Err(MindfallError::Validation(format!(
            "hybrid-state capture n_pos header {n_pos} disagrees with envelope n_pos {}",
            envelope.n_pos
        )));
    }
    if envelope.prefix_token_sha256 != prefix {
        return Err(MindfallError::Validation(
            "hybrid-state capture prefix hash header disagrees with the page envelope".into(),
        ));
    }
    let multimodal_ext = if envelope.version == HYBRID_STATE_PAGE_VERSION_V3 {
        let header_end = HYBRID_ENVELOPE_BYTES + MHSP_FIXED_HEADER_BYTES;
        let ext_end = header_end + MHSP_MM_EXT_BYTES;
        let family_hdr_bytes = body.get(HYBRID_ENVELOPE_BYTES..header_end).ok_or_else(|| {
            MindfallError::Validation("hybrid-state capture MHSP v3 family header truncated".into())
        })?;
        let mm_ext_bytes = body.get(header_end..ext_end).ok_or_else(|| {
            MindfallError::Validation(
                "hybrid-state capture MHSP v3 multimodal extension truncated".into(),
            )
        })?;
        let q4_hdr = Qwen4Header::decode(family_hdr_bytes)?;
        let ext = MhspMultimodalExt::decode(
            mm_ext_bytes,
            envelope.n_pos,
            envelope.tmax,
            q4_hdr.head_dim,
        )?;
        if let Some(delta_hdr) = hybrid_header(headers, "x-tripi-hybrid-mrope-delta") {
            let parsed_delta = delta_hdr.parse::<i32>().map_err(|_| {
                MindfallError::Validation(
                    "hybrid-state capture X-TriPi-Hybrid-Mrope-Delta is not an i32".into(),
                )
            })?;
            if parsed_delta != ext.mrope_delta {
                return Err(MindfallError::Validation(format!(
                    "hybrid-state capture X-TriPi-Hybrid-Mrope-Delta {parsed_delta} disagrees with MHSP v3 header {}",
                    ext.mrope_delta
                )));
            }
        }
        if let Some(digest_hdr) = hybrid_header(headers, "x-tripi-hybrid-media-digest") {
            let parsed_digest = hex_decode_32(digest_hdr).ok_or_else(|| {
                MindfallError::Validation(
                    "hybrid-state capture X-TriPi-Hybrid-Media-Digest is not a 64-character hex digest"
                        .into(),
                )
            })?;
            if !crate::ledger::constant_time_eq(&parsed_digest, &ext.media_digest) {
                return Err(MindfallError::Validation(
                    "hybrid-state capture X-TriPi-Hybrid-Media-Digest disagrees with MHSP v3 header"
                        .into(),
                ));
            }
        }
        if let Some(idx_hdr) = hybrid_header(headers, "x-tripi-hybrid-next-image-idx") {
            let parsed_idx = idx_hdr.parse::<u8>().map_err(|_| {
                MindfallError::Validation(
                    "hybrid-state capture X-TriPi-Hybrid-Next-Image-Idx is not a u8".into(),
                )
            })?;
            if parsed_idx != ext.next_image_idx {
                return Err(MindfallError::Validation(format!(
                    "hybrid-state capture X-TriPi-Hybrid-Next-Image-Idx {parsed_idx} disagrees with MHSP v3 header {}",
                    ext.next_image_idx
                )));
            }
        }
        Some(ext)
    } else {
        None
    };
    Ok(CapturedHybridPage {
        family,
        model,
        sha256,
        n_pos,
        prefix_token_sha256: prefix_hex.to_ascii_lowercase(),
        envelope,
        multimodal_ext,
        bytes: body.to_vec(),
    })
}

/// Verify one hybrid load response. HTTP 507 maps to the typed cache-full outcome; HTTP 400 and
/// HTTP 409 fail closed.
pub fn parse_hybrid_load_response(
    handle: &str,
    expected_sha256: &str,
    status: u16,
    status_text: &str,
    body: &[u8],
) -> Result<HybridLoadOutcome> {
    let snippet: String = String::from_utf8_lossy(body)
        .trim()
        .chars()
        .take(512)
        .collect();
    if status == 507 {
        return Ok(HybridLoadOutcome::CacheFull);
    }
    if status == 409 {
        return Err(MindfallError::Runtime(format!(
            "hybrid-state load rejected HTTP {status_text}: handle '{handle}' already holds different page bytes: {snippet}"
        )));
    }
    if status == 400 {
        return Err(MindfallError::Validation(format!(
            "hybrid-state load rejected HTTP {status_text}: cross-family, shape, fingerprint, tenant, or tmax mismatch: {snippet}"
        )));
    }
    if !(200..300).contains(&status) {
        return Err(MindfallError::Runtime(format!(
            "hybrid-state load failed HTTP {status_text}: {snippet}"
        )));
    }
    let parsed: serde_json::Value = serde_json::from_slice(body).map_err(|e| {
        MindfallError::Runtime(format!("malformed JSON in hybrid-state load response: {e}"))
    })?;
    let stored = parsed.get("stored").and_then(|v| v.as_bool()) == Some(true);
    let ret_handle = parsed
        .get("page_handle")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let ret_sha = parsed.get("sha256").and_then(|v| v.as_str()).unwrap_or("");
    let n_pos = parsed
        .get("n_pos")
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok())
        .filter(|v| *v >= 1);
    if stored
        && ret_handle == handle
        && ret_sha.eq_ignore_ascii_case(expected_sha256)
        && n_pos.is_some()
    {
        Ok(HybridLoadOutcome::Stored {
            n_pos: n_pos.unwrap_or(0),
        })
    } else {
        Err(MindfallError::Runtime(format!(
            "hybrid-state load identity mismatch (stored={stored}, page_handle='{ret_handle}' expected '{handle}', sha256='{ret_sha}' expected '{expected_sha256}')"
        )))
    }
}

impl TriPiBackend {
    /// Configure the hybrid page transport cap (hard ceiling 256 MiB).
    pub fn with_max_hybrid_page_bytes(mut self, cap: usize) -> Self {
        self.max_hybrid_page_bytes = cap.min(MAX_HYBRID_PAGE_BYTES);
        self
    }

    /// Bind the adapter fingerprint every hybrid page envelope must carry.
    pub fn with_expected_hybrid_adapter_fp(
        mut self,
        fp: Option<[u8; HYBRID_FINGERPRINT_BYTES]>,
    ) -> Self {
        self.expected_hybrid_adapter_fp = fp;
        self
    }

    /// Enable or disable resident hybrid page lease reuse across turns (`--hybrid-keep-resident`).
    pub fn with_keep_hybrid_resident(mut self, keep: bool) -> Self {
        self.keep_hybrid_resident = keep;
        self
    }

    /// Adapter fingerprint enforced on capture and load (all-zero when unset).
    fn enforced_hybrid_adapter_fp(&self) -> [u8; HYBRID_FINGERPRINT_BYTES] {
        self.expected_hybrid_adapter_fp
            .unwrap_or([0u8; HYBRID_FINGERPRINT_BYTES])
    }

    /// Currently registered hybrid handle, if a load succeeded in this turn.
    pub fn pending_hybrid_handle(&self) -> Option<&str> {
        self.pending_hybrid_page_handle.as_deref()
    }

    /// Number of resident hybrid leases currently tracked in this backend's local LRU map.
    pub fn resident_hybrid_lease_count(&self) -> usize {
        self.resident_hybrid_leases.len()
    }

    /// Total wire bytes of unique resident hybrid handles currently tracked locally.
    pub fn resident_hybrid_tracked_bytes(&self) -> usize {
        let mut seen: HashSet<(&str, HybridFamily, &str)> = HashSet::new();
        let mut total = 0usize;
        for (k, v) in &self.resident_hybrid_leases {
            if seen.insert((k.0.as_str(), k.1, v.handle.as_str())) {
                total = total.saturating_add(v.wire_bytes);
            }
        }
        total
    }

    /// Total number of resident hybrid handles evicted via `X-TriPi-Hybrid-Revoke: true`.
    pub fn resident_hybrid_evictions(&self) -> u64 {
        self.resident_hybrid_evictions
    }

    fn clear_pending_hybrid_fields(&mut self) {
        self.pending_hybrid_family = None;
        self.pending_hybrid_page_handle = None;
        self.pending_hybrid_sha256 = None;
        self.pending_hybrid_n_pos = None;
        self.pending_hybrid_messages = None;
        self.pending_hybrid_tenant = None;
        self.pending_hybrid_suffix_mode = false;
        self.pending_hybrid_media_digest = None;
        self.pending_hybrid_fallback_occurred = false;
        self.confirmed_hybrid_state_restored = None;
        self.pending_hybrid_stage_hash_ms = 0.0;
        self.pending_hybrid_register_ms = 0.0;
        self.pending_hybrid_used_resident = false;
        self.pending_hybrid_wire_bytes = 0;
    }

    fn hybrid_family(&self) -> Result<HybridFamily> {
        let arch = self.discovered_arch.as_deref().ok_or_else(|| {
            MindfallError::Validation(
                "hybrid state requires a discovered /health architecture".into(),
            )
        })?;
        let family = hybrid_family_for_arch(arch).ok_or_else(|| {
            MindfallError::Validation(format!(
                "arch '{arch}' has no family-scoped hybrid-state route"
            ))
        })?;
        let advertised = match family {
            HybridFamily::Cascade => self.discovered_supports_cascade_hybrid_state == Some(true),
            HybridFamily::Qwen4 => self.discovered_supports_qwen4_hybrid_state == Some(true),
        };
        if !advertised {
            return Err(MindfallError::Validation(format!(
                "/health does not advertise hybrid-state support for family '{}'",
                family.as_str()
            )));
        }
        Ok(family)
    }

    fn hybrid_server(&self) -> Result<(String, u16)> {
        match &self.config.mode {
            TriPiMode::Server { host, port, .. } => Ok((host.clone(), *port)),
            _ => Err(MindfallError::Validation(
                "hybrid state requires --tripi-server HTTP mode".into(),
            )),
        }
    }

    fn hybrid_contract_fingerprints(&self) -> Result<([u8; 32], [u8; 32], u64)> {
        let contract = self.family_contract.as_ref().ok_or_else(|| {
            MindfallError::Validation(
                "hybrid state requires a loaded --family-contract serving contract".into(),
            )
        })?;
        let model = hex_decode_32(&contract.model_fingerprint).ok_or_else(|| {
            MindfallError::Validation(
                "serving-contract model_fingerprint must be a 64-character hex SHA-256".into(),
            )
        })?;
        let tokenizer = hex_decode_32(&contract.tokenizer_fingerprint).ok_or_else(|| {
            MindfallError::Validation(
                "serving-contract tokenizer_fingerprint must be a 64-character hex SHA-256".into(),
            )
        })?;
        Ok((model, tokenizer, contract.max_hybrid_page_bytes))
    }

    fn capture_hybrid_state_impl(
        &mut self,
        request: &HybridCaptureRequest<'_>,
        max_page_bytes: usize,
    ) -> Result<CapturedHybridPage> {
        self.clear_pending_hybrid_fields();
        let family = self.hybrid_family()?;
        if family != request.family {
            return Err(MindfallError::Validation(format!(
                "hybrid capture family mismatch: backend serves '{}' but the request asked for '{}'",
                family.as_str(),
                request.family.as_str()
            )));
        }
        let (model_fp, tokenizer_fp, contract_cap) = self.hybrid_contract_fingerprints()?;
        if contract_cap == 0 {
            return Err(MindfallError::Validation(
                "serving contract max_hybrid_page_bytes is 0: refusing to start hybrid capture"
                    .into(),
            ));
        }
        validate_hybrid_separator(request.separator, request.packed_evidence, request.question)?;
        validate_hybrid_tenant(request.tenant_id)?;
        let cap = effective_hybrid_cap(max_page_bytes, contract_cap)?;
        let (host, port) = self.hybrid_server()?;

        let mut messages = Vec::with_capacity(2);
        if let Some(system) = request.system_prompt {
            messages.push(serde_json::json!({"role": "system", "content": system}));
        }
        messages.push(serde_json::json!({
            "role": "user",
            "content": format!(
                "{}{}{}",
                request.packed_evidence, request.separator, request.question
            ),
        }));
        let mut body = serde_json::json!({
            "tenant_id": request.tenant_id,
            "messages": messages,
            "packed_evidence": request.packed_evidence,
            "separator": request.separator,
            "question": request.question,
            "enable_thinking": false,
            "speculation": false,
            "tmax": request.tmax,
        });
        if let Some(model) = request.model.filter(|m| !m.is_empty()) {
            body["model"] = serde_json::Value::String(model.to_string());
        }
        if let Some(gb) = request.generation_budget {
            body["generation_budget"] = serde_json::json!(gb);
        }
        let payload = body.to_string();
        let path = format!("/v1/hybridstate/{}/capture", family.route_segment());
        let response = hybrid_http_request(&HybridHttpRequest {
            method: "POST",
            host: host.as_str(),
            port,
            path: path.as_str(),
            content_type: Some("application/json"),
            extra_headers: &[],
            body: payload.as_bytes(),
            cap,
        })?;
        let page = parse_hybrid_capture_response(
            family,
            response.status,
            &response.status_text,
            &response.headers,
            &response.body,
            cap,
        )?;
        let expected_adapter = self.enforced_hybrid_adapter_fp();
        page.envelope.verify_fingerprints(
            Some(&model_fp),
            Some(&tokenizer_fp),
            Some(&expected_adapter),
        )?;
        if let Some(resolved) = self
            .resolved_model_name
            .as_deref()
            .filter(|s| !s.is_empty())
        {
            if !page.model.eq_ignore_ascii_case(resolved) {
                return Err(MindfallError::Validation(format!(
                    "hybrid-state capture X-TriPi-Hybrid-Model '{}' does not match the resolved model '{resolved}'",
                    page.model
                )));
            }
        }
        Ok(page)
    }

    fn capture_multimodal_hybrid_state_impl(
        &mut self,
        request: &HybridMultimodalCaptureRequest<'_>,
        max_page_bytes: usize,
    ) -> Result<CapturedHybridPage> {
        self.clear_pending_hybrid_fields();
        if request.family != HybridFamily::Qwen4 {
            return Err(MindfallError::Validation(
                "multimodal MHSP v3 capture is only supported for family 'qwen4'".into(),
            ));
        }
        let family = self.hybrid_family()?;
        if family != request.family {
            return Err(MindfallError::Validation(format!(
                "hybrid capture family mismatch: backend serves '{}' but the request asked for '{}'",
                family.as_str(),
                request.family.as_str()
            )));
        }
        if request.image_data_urls.is_empty()
            || request.image_data_urls.len() > MHSP_MAX_NEXT_IMAGE_IDX as usize
        {
            return Err(MindfallError::Validation(format!(
                "multimodal hybrid capture requires 1..={MHSP_MAX_NEXT_IMAGE_IDX} images (got {})",
                request.image_data_urls.len()
            )));
        }
        if request.image_data_urls.iter().any(|u| u.trim().is_empty()) {
            return Err(MindfallError::Validation(
                "multimodal hybrid capture image_data_urls must be non-empty".into(),
            ));
        }
        let (model_fp, tokenizer_fp, contract_cap) = self.hybrid_contract_fingerprints()?;
        if contract_cap == 0 {
            return Err(MindfallError::Validation(
                "serving contract max_hybrid_page_bytes is 0: refusing to start hybrid capture"
                    .into(),
            ));
        }
        validate_hybrid_tenant(request.tenant_id)?;
        let cap = effective_hybrid_cap(max_page_bytes, contract_cap)?;
        let (host, port) = self.hybrid_server()?;

        // `system_prompt_sha256` hashes `system_prompt.unwrap_or("")`, so an empty system
        // prompt and an absent one must render the same pre-user prefix; the suffix-only
        // restore in `run_multimodal_turn_with_hybrid_state_inner` applies the same rule.
        let mut messages = Vec::with_capacity(2);
        if let Some(system) = request.system_prompt.filter(|s| !s.is_empty()) {
            messages.push(serde_json::json!({"role": "system", "content": system}));
        }
        let content_parts: Vec<serde_json::Value> = request
            .image_data_urls
            .iter()
            .map(|url| {
                serde_json::json!({
                    "type": "image_url",
                    "image_url": { "url": url }
                })
            })
            .collect();
        messages.push(serde_json::json!({
            "role": "user",
            "content": content_parts,
        }));
        let mut body = serde_json::json!({
            "capture_mode": "multimodal_prefix",
            "tenant_id": request.tenant_id,
            "messages": messages,
            "recurrent_quant": request.recurrent_quant.as_str(),
            "enable_thinking": false,
            "speculation": false,
            "tmax": request.tmax,
        });
        if let Some(model) = request.model.filter(|m| !m.is_empty()) {
            body["model"] = serde_json::Value::String(model.to_string());
        }
        if let Some(gb) = request.generation_budget {
            body["generation_budget"] = serde_json::json!(gb);
        }
        let payload = body.to_string();
        let path = format!("/v1/hybridstate/{}/capture", family.route_segment());
        let response = hybrid_http_request(&HybridHttpRequest {
            method: "POST",
            host: host.as_str(),
            port,
            path: path.as_str(),
            content_type: Some("application/json"),
            extra_headers: &[],
            body: payload.as_bytes(),
            cap,
        })?;
        let page = parse_hybrid_capture_response(
            family,
            response.status,
            &response.status_text,
            &response.headers,
            &response.body,
            cap,
        )?;
        if page.envelope.version != HYBRID_STATE_PAGE_VERSION_V3 {
            return Err(MindfallError::Validation(format!(
                "multimodal hybrid capture must return MHSP v3 (got version {})",
                page.envelope.version
            )));
        }
        let ext = page.multimodal_ext.ok_or_else(|| {
            MindfallError::Validation(
                "multimodal hybrid capture returned MHSP v3 without multimodal extension".into(),
            )
        })?;
        if !ext.has_media() {
            return Err(MindfallError::Validation(
                "multimodal hybrid capture MHSP v3 must set HAS_MEDIA".into(),
            ));
        }
        let expected_img_idx = request.image_data_urls.len() as u8;
        if ext.next_image_idx != expected_img_idx {
            return Err(MindfallError::Validation(format!(
                "multimodal hybrid capture next_image_idx {} != requested image count {expected_img_idx}",
                ext.next_image_idx
            )));
        }
        if hybrid_header(&response.headers, "x-tripi-hybrid-media-digest").is_none() {
            return Err(MindfallError::Validation(
                "multimodal hybrid capture response is missing required header 'x-tripi-hybrid-media-digest'"
                    .into(),
            ));
        }
        if hybrid_header(&response.headers, "x-tripi-hybrid-next-image-idx").is_none() {
            return Err(MindfallError::Validation(
                "multimodal hybrid capture response is missing required header 'x-tripi-hybrid-next-image-idx'"
                    .into(),
            ));
        }
        if ext.has_canvas_mrope()
            && hybrid_header(&response.headers, "x-tripi-hybrid-mrope-delta").is_none()
        {
            return Err(MindfallError::Validation(
                "multimodal hybrid capture response with HAS_CANVAS_MROPE is missing required header 'x-tripi-hybrid-mrope-delta'"
                    .into(),
            ));
        }
        // Full codec validation ensures no truncated or non-finite tensor slips through capture.
        let _decoded = Qwen4StatePage::decode(&page.bytes)?;
        let expected_adapter = self.enforced_hybrid_adapter_fp();
        page.envelope.verify_fingerprints(
            Some(&model_fp),
            Some(&tokenizer_fp),
            Some(&expected_adapter),
        )?;
        if let Some(resolved) = self
            .resolved_model_name
            .as_deref()
            .filter(|s| !s.is_empty())
        {
            if !page.model.eq_ignore_ascii_case(resolved) {
                return Err(MindfallError::Validation(format!(
                    "hybrid-state capture X-TriPi-Hybrid-Model '{}' does not match the resolved model '{resolved}'",
                    page.model
                )));
            }
        }
        Ok(page)
    }

    fn revoke_resident_hybrid_handle(
        &self,
        tenant_id: &str,
        family: HybridFamily,
        handle: &str,
    ) -> bool {
        let Ok((host, port)) = self.hybrid_server() else {
            return false;
        };
        let path = format!("/v1/hybridstate/{}/pages/{handle}", family.route_segment());
        let cap = self.max_hybrid_page_bytes.clamp(1, MAX_HYBRID_PAGE_BYTES);
        match hybrid_http_request(&HybridHttpRequest {
            method: "DELETE",
            host: host.as_str(),
            port,
            path: path.as_str(),
            content_type: None,
            extra_headers: &[
                ("X-Tenant-Id", tenant_id),
                ("X-TriPi-Hybrid-Revoke", "true"),
            ],
            body: &[],
            cap,
        }) {
            Ok(resp) => (200..300).contains(&resp.status) || resp.status == 404,
            Err(_) => false,
        }
    }

    /// Evict and revoke LRU resident lease(s) strictly belonging to `tenant_id` until at least
    /// `min_bytes` of tracked wire bytes are freed, returning total tracked wire bytes freed
    /// (or `0` when no revocable leases for `tenant_id` exist).
    ///
    /// Never evicts another tenant's resident leases. Only removes local tracking entries,
    /// credits freed bytes, and increments `resident_hybrid_evictions` when the server confirms
    /// revocation (`2xx`/`404`); victims whose `DELETE` fails are skipped cleanly so eviction
    /// neither loops infinitely nor loses track of live server leases.
    fn evict_lru_resident_hybrid_bytes(
        &mut self,
        tenant_id: &str,
        exclude_handle: &str,
        min_bytes: usize,
    ) -> usize {
        let target_bytes = min_bytes.max(1);
        let mut freed_bytes = 0usize;
        let mut failed_victims: HashSet<(HybridFamily, String)> = HashSet::new();
        while freed_bytes < target_bytes {
            let candidate = self
                .resident_hybrid_leases
                .iter()
                .filter(|(k, v)| {
                    k.0 == tenant_id
                        && v.handle != exclude_handle
                        && !failed_victims.contains(&(k.1, v.handle.clone()))
                })
                .min_by_key(|(_, v)| v.seq)
                .map(|(k, v)| (k.0.clone(), k.1, v.handle.clone(), v.wire_bytes));
            let Some((ev_tenant, ev_family, ev_handle, ev_bytes)) = candidate else {
                break;
            };
            if self.revoke_resident_hybrid_handle(&ev_tenant, ev_family, &ev_handle) {
                // Drop every local manifest key sharing this exact server-side handle only
                // after verified server revocation, crediting freed bytes once per unique handle.
                self.resident_hybrid_leases.retain(|k, v| {
                    !(k.0 == ev_tenant && k.1 == ev_family && v.handle == ev_handle)
                });
                self.resident_hybrid_evictions = self.resident_hybrid_evictions.saturating_add(1);
                freed_bytes = freed_bytes.saturating_add(ev_bytes.max(1));
            } else {
                failed_victims.insert((ev_family, ev_handle));
            }
        }
        freed_bytes
    }

    fn load_hybrid_state_impl(
        &mut self,
        family: HybridFamily,
        page_bytes: &[u8],
        tenant_id: &str,
        model: Option<&str>,
    ) -> Result<HybridLoadOutcome> {
        self.clear_pending_hybrid_fields();
        let served = self.hybrid_family()?;
        if served != family {
            return Err(MindfallError::Validation(format!(
                "cross-family hybrid load: backend serves '{}' but the page is '{}'",
                served.as_str(),
                family.as_str()
            )));
        }
        validate_hybrid_tenant(tenant_id)?;
        let page_family = crate::hybrid_state_page::detect_hybrid_family(page_bytes)?;
        if page_family != family {
            return Err(MindfallError::Validation(format!(
                "cross-family hybrid page: '{}' bytes on the '{}' route",
                page_family.as_str(),
                family.route_segment()
            )));
        }
        let (model_fp, tokenizer_fp, contract_cap) = self.hybrid_contract_fingerprints()?;
        let cap = effective_hybrid_cap(self.max_hybrid_page_bytes, contract_cap)?;
        if page_bytes.len() > cap {
            return Err(MindfallError::Validation(format!(
                "hybrid page {} bytes exceeds the configured {cap} byte cap",
                page_bytes.len()
            )));
        }
        let t_stage = std::time::Instant::now();
        // Validate complete wire structure (envelope, family header, v3 multimodal ext,
        // per-layer row table topology, exact payload length, and materialized FP32 ceiling)
        // in O(n_layers) without allocating tensor payloads or expanding to FP32.
        let (envelope, expanded_fp32_bytes) = match family {
            HybridFamily::Cascade => {
                crate::cascade_state_page::CascadeStatePage::validate_wire_structure(page_bytes)?
            }
            HybridFamily::Qwen4 => {
                let (env, sizes, _ext) =
                    crate::qwen4_state_page::Qwen4StatePage::validate_wire_structure(page_bytes)?;
                (env, sizes.expanded_total_bytes)
            }
        };
        if expanded_fp32_bytes > cap as u64 {
            return Err(MindfallError::Validation(format!(
                "hybrid page expanded FP32 size {expanded_fp32_bytes} bytes exceeds the configured {cap} byte cap"
            )));
        }
        let expected_adapter = self.enforced_hybrid_adapter_fp();
        envelope.verify_fingerprints(
            Some(&model_fp),
            Some(&tokenizer_fp),
            Some(&expected_adapter),
        )?;
        // Send native v1/v2/v3 wire bytes directly (zero client-side v2->v1 FP32 expansion bloat!)
        // and derive both `handle` and `expected_sha` from a single SHA-256 pass.
        let expected_sha = hex_encode(&sha256_bytes(page_bytes));
        let handle = format!("hs_{}", &expected_sha[..32]);
        validate_hybrid_handle(&handle)?;
        let stage_hash_ms = t_stage.elapsed().as_secs_f64() * 1000.0;
        let (host, port) = self.hybrid_server()?;
        let mut headers: Vec<(&str, &str)> = vec![
            ("X-TriPi-Hybrid-Handle", handle.as_str()),
            ("X-Tenant-Id", tenant_id),
        ];
        if self.keep_hybrid_resident {
            headers.push(("X-TriPi-Hybrid-Lease", "true"));
        }
        if let Some(model) = model.filter(|m| !m.is_empty()) {
            headers.push(("X-TriPi-Model", model));
        }
        let path = format!("/v1/hybridstate/{}/load", family.route_segment());
        let t_reg = std::time::Instant::now();
        let mut outcome = {
            let response = hybrid_http_request(&HybridHttpRequest {
                method: "POST",
                host: host.as_str(),
                port,
                path: path.as_str(),
                content_type: Some("application/octet-stream"),
                extra_headers: &headers,
                body: page_bytes,
                cap,
            })?;
            match parse_hybrid_load_response(
                &handle,
                &expected_sha,
                response.status,
                &response.status_text,
                &response.body,
            ) {
                Ok(out) => out,
                Err(err) => {
                    if (200..300).contains(&response.status) {
                        // Server returned 2xx (may have admitted the page) before response
                        // verification failed: revoke unconditionally and drop local tracking
                        // ONLY when remote revocation succeeds (2xx/404).
                        if self.revoke_resident_hybrid_handle(tenant_id, family, &handle) {
                            self.resident_hybrid_leases.retain(|k, v| {
                                !(k.0 == tenant_id && k.1 == family && v.handle == handle)
                            });
                        }
                    }
                    return Err(err);
                }
            }
        };
        // On HTTP 507 (CacheFull), proactively revoke LRU resident lease(s) of `tenant_id` until
        // enough wire-byte headroom is freed and retry cleanly instead of falling back cold.
        while matches!(outcome, HybridLoadOutcome::CacheFull) {
            let freed = self.evict_lru_resident_hybrid_bytes(tenant_id, &handle, page_bytes.len());
            if freed == 0 {
                break;
            }
            let response = hybrid_http_request(&HybridHttpRequest {
                method: "POST",
                host: host.as_str(),
                port,
                path: path.as_str(),
                content_type: Some("application/octet-stream"),
                extra_headers: &headers,
                body: page_bytes,
                cap,
            })?;
            outcome = match parse_hybrid_load_response(
                &handle,
                &expected_sha,
                response.status,
                &response.status_text,
                &response.body,
            ) {
                Ok(out) => out,
                Err(err) => {
                    if (200..300).contains(&response.status)
                        && self.revoke_resident_hybrid_handle(tenant_id, family, &handle)
                    {
                        self.resident_hybrid_leases.retain(|k, v| {
                            !(k.0 == tenant_id && k.1 == family && v.handle == handle)
                        });
                    }
                    return Err(err);
                }
            };
        }
        let register_ms = t_reg.elapsed().as_secs_f64() * 1000.0;
        if let HybridLoadOutcome::Stored { n_pos } = outcome {
            if n_pos != envelope.n_pos {
                // Always revoke regardless of `keep_hybrid_resident` because `pending_hybrid_*`
                // will remain unset on this error exit; drop local tracking only on verified revoke.
                if self.revoke_resident_hybrid_handle(tenant_id, family, &handle) {
                    self.resident_hybrid_leases
                        .retain(|k, v| !(k.0 == tenant_id && k.1 == family && v.handle == handle));
                }
                return Err(MindfallError::Validation(format!(
                    "hybrid load n_pos {n_pos} disagrees with page envelope n_pos {}",
                    envelope.n_pos
                )));
            }
            self.pending_hybrid_family = Some(family);
            self.pending_hybrid_page_handle = Some(handle);
            self.pending_hybrid_tenant = Some(tenant_id.to_string());
            self.pending_hybrid_sha256 = Some(expected_sha);
            self.pending_hybrid_n_pos = Some(n_pos);
            self.pending_hybrid_stage_hash_ms = stage_hash_ms;
            self.pending_hybrid_register_ms = register_ms;
            self.pending_hybrid_used_resident = false;
            self.pending_hybrid_wire_bytes = page_bytes.len();
        }
        Ok(outcome)
    }

    fn resident_hybrid_lease_key(
        &self,
        family: HybridFamily,
        page_ref: &str,
        manifest_digest: &[u8; 32],
        tenant_id: &str,
    ) -> Result<ResidentHybridLeaseKey> {
        let (model_fp, tokenizer_fp, _) = self.hybrid_contract_fingerprints()?;
        let adapter_fp = self.enforced_hybrid_adapter_fp();
        Ok((
            tenant_id.to_string(),
            family,
            page_ref.to_string(),
            *manifest_digest,
            model_fp,
            tokenizer_fp,
            adapter_fp,
        ))
    }

    fn probe_resident_hybrid_state_impl(
        &mut self,
        family: HybridFamily,
        page_ref: &str,
        manifest_digest: &[u8; 32],
        tenant_id: &str,
        model: Option<&str>,
    ) -> Result<Option<HybridLoadOutcome>> {
        if !self.keep_hybrid_resident {
            return Ok(None);
        }
        self.clear_pending_hybrid_fields();
        let served = self.hybrid_family()?;
        if served != family {
            return Err(MindfallError::Validation(format!(
                "cross-family hybrid lease probe: backend serves '{}' but the page is '{}'",
                served.as_str(),
                family.as_str()
            )));
        }
        validate_hybrid_tenant(tenant_id)?;
        let key = self.resident_hybrid_lease_key(family, page_ref, manifest_digest, tenant_id)?;
        let Some(cached) = self.resident_hybrid_leases.get(&key).cloned() else {
            return Ok(None);
        };
        let (_, _, contract_cap) = self.hybrid_contract_fingerprints()?;
        let cap = effective_hybrid_cap(self.max_hybrid_page_bytes, contract_cap)?;
        let (host, port) = self.hybrid_server()?;
        let mut headers: Vec<(&str, &str)> = vec![
            ("X-TriPi-Hybrid-Handle", cached.handle.as_str()),
            ("X-Tenant-Id", tenant_id),
            ("X-TriPi-Hybrid-Lease", "true"),
            ("X-TriPi-Hybrid-Renew", "true"),
        ];
        if let Some(model) = model.filter(|m| !m.is_empty()) {
            headers.push(("X-TriPi-Model", model));
        }
        let path = format!("/v1/hybridstate/{}/load", family.route_segment());
        let t_reg = std::time::Instant::now();
        let response = hybrid_http_request(&HybridHttpRequest {
            method: "POST",
            host: host.as_str(),
            port,
            path: path.as_str(),
            content_type: Some("application/octet-stream"),
            extra_headers: &headers,
            body: &[],
            cap,
        })?;
        let register_ms = t_reg.elapsed().as_secs_f64() * 1000.0;
        if response.status == 404 {
            let ev_handle = cached.handle.clone();
            self.resident_hybrid_leases
                .retain(|k, v| !(k.0 == tenant_id && k.1 == family && v.handle == ev_handle));
            return Ok(None);
        }
        let outcome = parse_hybrid_load_response(
            &cached.handle,
            &cached.wire_sha256,
            response.status,
            &response.status_text,
            &response.body,
        )?;
        if let HybridLoadOutcome::Stored { n_pos } = outcome {
            if n_pos != cached.n_pos {
                self.resident_hybrid_leases.remove(&key);
                return Err(MindfallError::Validation(format!(
                    "hybrid lease probe n_pos {n_pos} disagrees with cached n_pos {}",
                    cached.n_pos
                )));
            }
            // Refresh LRU order across EVERY local alias key sharing this resident handle so
            // handle-level eviction always reflects true recency.
            self.resident_hybrid_lease_seq = self.resident_hybrid_lease_seq.wrapping_add(1);
            let seq = self.resident_hybrid_lease_seq;
            for (k, entry) in self.resident_hybrid_leases.iter_mut() {
                if k.0 == tenant_id && k.1 == family && entry.handle == cached.handle {
                    entry.seq = seq;
                }
            }
            self.pending_hybrid_family = Some(family);
            self.pending_hybrid_page_handle = Some(cached.handle);
            self.pending_hybrid_tenant = Some(tenant_id.to_string());
            self.pending_hybrid_sha256 = Some(cached.wire_sha256);
            self.pending_hybrid_n_pos = Some(n_pos);
            self.pending_hybrid_stage_hash_ms = 0.0;
            self.pending_hybrid_register_ms = register_ms;
            self.pending_hybrid_used_resident = true;
            self.pending_hybrid_wire_bytes = cached.wire_bytes;
        }
        Ok(Some(outcome))
    }

    fn record_resident_hybrid_page_impl(
        &mut self,
        family: HybridFamily,
        page_ref: &str,
        manifest_digest: &[u8; 32],
        tenant_id: &str,
    ) {
        if !self.keep_hybrid_resident {
            return;
        }
        if self.pending_hybrid_tenant.as_deref() != Some(tenant_id) {
            return;
        }
        let (Some(handle), Some(wire_sha256), Some(n_pos)) = (
            self.pending_hybrid_page_handle.clone(),
            self.pending_hybrid_sha256.clone(),
            self.pending_hybrid_n_pos,
        ) else {
            return;
        };
        let Ok(key) = self.resident_hybrid_lease_key(family, page_ref, manifest_digest, tenant_id)
        else {
            return;
        };
        while self.resident_hybrid_leases.len() >= MAX_RESIDENT_HYBRID_LEASES
            && !self.resident_hybrid_leases.contains_key(&key)
        {
            let freed = self.evict_lru_resident_hybrid_bytes(tenant_id, &handle, 1);
            if freed > 0 {
                continue;
            }
            // Enforce the local 64-entry cap strictly without ever sending a cross-tenant remote
            // DELETE: prefer dropping an oldest local entry with a different handle (same tenant
            // first, then any tenant locally without remote revoke), and only drop an alias of
            // `handle` when every remaining entry shares `handle`.
            let local_victim = self
                .resident_hybrid_leases
                .iter()
                .filter(|(k, v)| k.0 == tenant_id && v.handle != handle)
                .min_by_key(|(_, v)| v.seq)
                .or_else(|| {
                    self.resident_hybrid_leases
                        .iter()
                        .filter(|(_, v)| v.handle != handle)
                        .min_by_key(|(_, v)| v.seq)
                })
                .or_else(|| {
                    self.resident_hybrid_leases
                        .iter()
                        .filter(|(k, _)| k.0 == tenant_id)
                        .min_by_key(|(_, v)| v.seq)
                })
                .or_else(|| {
                    self.resident_hybrid_leases
                        .iter()
                        .min_by_key(|(_, v)| v.seq)
                })
                .map(|(k, _)| k.clone());
            let Some(victim_key) = local_victim else {
                break;
            };
            self.resident_hybrid_leases.remove(&victim_key);
        }
        self.resident_hybrid_lease_seq = self.resident_hybrid_lease_seq.wrapping_add(1);
        let seq = self.resident_hybrid_lease_seq;
        // Refresh LRU recency across all existing aliases sharing `(tenant_id, family, handle)`.
        for (k, entry) in self.resident_hybrid_leases.iter_mut() {
            if k.0 == tenant_id && k.1 == family && entry.handle == handle {
                entry.seq = seq;
            }
        }
        self.resident_hybrid_leases.insert(
            key,
            ResidentHybridLeaseVal {
                handle,
                wire_sha256,
                n_pos,
                wire_bytes: self.pending_hybrid_wire_bytes,
                seq,
            },
        );
    }

    fn clear_hybrid_state_impl(&mut self) {
        if !self.keep_hybrid_resident {
            if let (Some(family), Some(handle), Some(tenant)) = (
                self.pending_hybrid_family,
                self.pending_hybrid_page_handle.clone(),
                self.pending_hybrid_tenant.clone(),
            ) {
                if let Ok((host, port)) = self.hybrid_server() {
                    let path = format!("/v1/hybridstate/{}/pages/{handle}", family.route_segment());
                    let cap = self.max_hybrid_page_bytes.clamp(1, MAX_HYBRID_PAGE_BYTES);
                    let _ = hybrid_http_request(&HybridHttpRequest {
                        method: "DELETE",
                        host: host.as_str(),
                        port,
                        path: path.as_str(),
                        content_type: None,
                        extra_headers: &[
                            ("X-Tenant-Id", tenant.as_str()),
                            ("X-TriPi-Hybrid-Revoke", "true"),
                        ],
                        body: &[],
                        cap,
                    });
                }
            }
        }
        // Always clear locally, including on error exits, so a leftover handle can never
        // affect the next turn.
        self.clear_pending_hybrid_fields();
    }
}

/// Stable marker embedded in the error returned when the server rejects a hybrid restore
/// request (HTTP 400) before generation starts.
pub const HYBRID_RESTORE_REJECTED: &str = "hybrid_restore_rejected";

impl TriPiBackend {
    /// Execute one chat-restore generation request against a loaded hybrid page handle.
    ///
    /// Never reuses `mongrel_kv_page_handle`: the restored prefix travels on
    /// `hybrid_state_page_handle` with `pin_prefix: false`.
    fn fetch_hybrid_restore_chunk(
        &mut self,
        host: &str,
        port: u16,
        effective_max_tokens: usize,
        handle: String,
        messages: Vec<serde_json::Value>,
        model: Option<String>,
    ) -> Result<String> {
        // Never inherit a digest from an earlier step or turn, and re-check the fail-closed
        // family gate before any POST leaves this process.
        self.last_renderer_digest = None;
        self.last_prompt_sha256 = None;
        self.enforce_family_gate()?;
        let tenant = self.pending_hybrid_tenant.clone().unwrap_or_default();
        if tenant.is_empty() {
            return Err(MindfallError::Authorization(
                "hybrid-state restore requires a bound tenant id".into(),
            ));
        }
        let mut payload = serde_json::json!({
            "messages": messages,
            "hybrid_state_page_handle": handle,
            "tenant_id": tenant,
            "pin_prefix": false,
            "max_tokens": effective_max_tokens,
            "temperature": 0.0,
            "stream": false,
            "enable_thinking": false,
            "include_tripi_stats": true,
            "conversation_id": self.session_conversation_id,
            "stop": self.chat_stop_sequences(),
        });
        if let Some(m) = model.as_deref().filter(|s| !s.is_empty()) {
            payload["model"] = serde_json::Value::String(m.to_string());
        }
        if self.pending_hybrid_suffix_mode {
            let digest = self.pending_hybrid_media_digest.as_deref().ok_or_else(|| {
                MindfallError::Validation(
                    "multimodal hybrid suffix restore requires a pinned hybrid_state_media_digest"
                        .into(),
                )
            })?;
            payload["hybrid_state_suffix_mode"] = serde_json::Value::Bool(true);
            payload["hybrid_state_media_digest"] = serde_json::Value::String(digest.to_string());
        }
        let t_http = std::time::Instant::now();
        let (status_code, status_text, body_bytes) =
            post_json_http_raw(host, port, "/v1/chat/completions", &payload.to_string())?;
        let http_roundtrip_ms = t_http.elapsed().as_secs_f64() * 1000.0;
        if status_code == 400 {
            self.pending_hybrid_fallback_occurred = true;
            return Err(MindfallError::Validation(format!(
                "{HYBRID_RESTORE_REJECTED}: hybrid-state restore rejected HTTP {status_text}: {}",
                String::from_utf8_lossy(&body_bytes)
            )));
        }
        if !(200..300).contains(&status_code) {
            return Err(MindfallError::Runtime(format!(
                "hybrid-state restore failed HTTP {status_text}: {}",
                String::from_utf8_lossy(&body_bytes)
            )));
        }
        let parsed: serde_json::Value = serde_json::from_slice(&body_bytes)?;
        let ts_stats = parsed.get("tripi_stats");
        self.confirmed_hybrid_state_restored = parsed
            .get("hybrid_state_restored")
            .and_then(|v| v.as_bool())
            .or_else(|| {
                ts_stats
                    .and_then(|t| t.get("hybrid_state_restored"))
                    .and_then(|v| v.as_bool())
            });
        self.last_renderer_digest = ts_stats
            .and_then(|t| t.get("renderer_digest"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        self.last_prompt_sha256 = ts_stats
            .and_then(|t| t.get("prompt_sha256"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        self.enforce_renderer_digest()?;
        let num_opt = |k: &str| {
            ts_stats
                .and_then(|t| t.get(k))
                .and_then(|v| v.as_f64())
                .or_else(|| parsed.get(k).and_then(|v| v.as_f64()))
        };
        let bool_opt = |k: &str| {
            ts_stats
                .and_then(|t| t.get(k))
                .and_then(|v| v.as_bool())
                .or_else(|| parsed.get(k).and_then(|v| v.as_bool()))
        };
        self.last_kv_telemetry = Some(KvTurnTelemetry {
            stage_hash_ms: self.pending_hybrid_stage_hash_ms,
            b64_encode_ms: 0.0,
            register_ms: self.pending_hybrid_register_ms,
            http_roundtrip_ms,
            used_resident_handle: self.pending_hybrid_used_resident,
            used_inline_fallback: false,
            mongrel_kv_injected: self.confirmed_hybrid_state_restored == Some(true),
            raw_mongrel_kv_bytes: self.pending_hybrid_wire_bytes,
            ttft_ms: num_opt("ttft_ms"),
            decode_tps: num_opt("decode_tps"),
            pp_tps: num_opt("pp_tps"),
            toks_per_pass: num_opt("toks_per_pass"),
            mongrel_kv_dequant_ms: None,
            mongrel_kv_inject_ms: num_opt("hybrid_state_inject_ms"),
            pld_l2_accepted: ts_stats
                .and_then(|t| t.get("pld_l2_accepted"))
                .and_then(|v| v.as_u64()),
            prefix_hit: bool_opt("prefix_hit"),
            mongrel_kv_attn_sculpt: None,
            mongrel_kv_decode_pos_shift: None,
            mongrel_kv_cite_lock_triggered: None,
            mongrel_kv_cited_chunk_id: None,
            hybrid_state_inject_ms: num_opt("hybrid_state_inject_ms"),
            retrieval_ms: None,
            page_resolution_ms: None,
        });
        let step_usage = parsed.get("usage").and_then(|usage| {
            let pt = usize::try_from(usage.get("prompt_tokens")?.as_u64()?).ok()?;
            let ct = usize::try_from(usage.get("completion_tokens")?.as_u64()?).ok()?;
            Some((pt, ct))
        });
        if let Some((p, c)) = step_usage {
            self.accum_prompt_tokens = self.accum_prompt_tokens.saturating_add(p);
            self.accum_completion_tokens = self.accum_completion_tokens.saturating_add(c);
            self.latest_prompt_tokens = Some(p);
            self.latest_completion_tokens = Some(c);
            self.usage_steps += 1;
        } else {
            self.latest_prompt_tokens = None;
            self.latest_completion_tokens = None;
            self.usage_complete = false;
        }
        let choice = parsed
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
            .ok_or_else(|| {
                MindfallError::Runtime("hybrid-state restore response missing choices[0]".into())
            })?;
        let finish_reason = choice
            .get("finish_reason")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        self.last_finish_reason = (!finish_reason.is_empty()).then(|| finish_reason.to_string());
        let content_val = choice
            .get("message")
            .and_then(|m| m.get("content"))
            .or_else(|| choice.get("text"));
        let out_text = match content_val {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Null) => String::new(),
            _ => {
                return Err(MindfallError::Runtime(
                    "hybrid-state restore response missing choices[0].message.content".into(),
                ))
            }
        };
        self.charge_budget_tokens(step_usage.map(|(_, c)| c), &out_text);
        Ok(out_text)
    }

    fn run_hybrid_text_rag_messages_impl(
        &mut self,
        messages: Vec<serde_json::Value>,
        effective_max_tokens: usize,
        model: Option<&str>,
    ) -> Result<String> {
        self.last_renderer_digest = None;
        self.last_prompt_sha256 = None;
        self.last_kv_telemetry = None;
        self.enforce_family_gate()?;
        let (host, port) = self.hybrid_server()?;
        let mut payload = serde_json::json!({
            "messages": messages,
            "pin_prefix": false,
            "max_tokens": effective_max_tokens,
            "temperature": 0.0,
            "stream": false,
            "enable_thinking": false,
            "include_tripi_stats": true,
            "conversation_id": self.session_conversation_id,
            "stop": self.chat_stop_sequences(),
        });
        let eff_model = model.filter(|s| !s.is_empty()).or_else(|| {
            self.resolved_model_name
                .as_deref()
                .filter(|s| !s.is_empty())
        });
        if let Some(m) = eff_model {
            payload["model"] = serde_json::Value::String(m.to_string());
        }
        let t_http = std::time::Instant::now();
        let (status_code, status_text, body_bytes) =
            post_json_http_raw(&host, port, "/v1/chat/completions", &payload.to_string())?;
        let http_roundtrip_ms = t_http.elapsed().as_secs_f64() * 1000.0;
        if !(200..300).contains(&status_code) {
            return Err(MindfallError::Runtime(format!(
                "hybrid text RAG failed HTTP {status_text}: {}",
                String::from_utf8_lossy(&body_bytes)
            )));
        }
        let parsed: serde_json::Value = serde_json::from_slice(&body_bytes)?;
        let ts_stats = parsed.get("tripi_stats");
        self.last_renderer_digest = ts_stats
            .and_then(|t| t.get("renderer_digest"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        self.last_prompt_sha256 = ts_stats
            .and_then(|t| t.get("prompt_sha256"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        self.enforce_renderer_digest()?;
        let num_opt = |k: &str| {
            ts_stats
                .and_then(|t| t.get(k))
                .and_then(|v| v.as_f64())
                .or_else(|| parsed.get(k).and_then(|v| v.as_f64()))
        };
        let bool_opt = |k: &str| {
            ts_stats
                .and_then(|t| t.get(k))
                .and_then(|v| v.as_bool())
                .or_else(|| parsed.get(k).and_then(|v| v.as_bool()))
        };
        self.last_kv_telemetry = Some(KvTurnTelemetry {
            stage_hash_ms: 0.0,
            b64_encode_ms: 0.0,
            register_ms: 0.0,
            http_roundtrip_ms,
            used_resident_handle: false,
            used_inline_fallback: false,
            mongrel_kv_injected: false,
            raw_mongrel_kv_bytes: 0,
            ttft_ms: num_opt("ttft_ms"),
            decode_tps: num_opt("decode_tps"),
            pp_tps: num_opt("pp_tps"),
            toks_per_pass: num_opt("toks_per_pass"),
            mongrel_kv_dequant_ms: None,
            mongrel_kv_inject_ms: None,
            pld_l2_accepted: ts_stats
                .and_then(|t| t.get("pld_l2_accepted"))
                .and_then(|v| v.as_u64()),
            prefix_hit: bool_opt("prefix_hit"),
            mongrel_kv_attn_sculpt: None,
            mongrel_kv_decode_pos_shift: None,
            mongrel_kv_cite_lock_triggered: None,
            mongrel_kv_cited_chunk_id: None,
            hybrid_state_inject_ms: None,
            retrieval_ms: None,
            page_resolution_ms: None,
        });
        self.accum_prompt_tokens = 0;
        self.accum_completion_tokens = 0;
        self.accum_budget_tokens = 0;
        self.runtime_turn_budget_baseline = 0;
        self.latest_prompt_tokens = None;
        self.latest_completion_tokens = None;
        self.usage_steps = 0;
        self.usage_complete = false;
        let step_usage = parsed.get("usage").and_then(|usage| {
            let pt = usize::try_from(usage.get("prompt_tokens")?.as_u64()?).ok()?;
            let ct = usize::try_from(usage.get("completion_tokens")?.as_u64()?).ok()?;
            Some((pt, ct))
        });
        if let Some((p, c)) = step_usage {
            self.accum_prompt_tokens = p;
            self.accum_completion_tokens = c;
            self.latest_prompt_tokens = Some(p);
            self.latest_completion_tokens = Some(c);
            self.usage_steps = 1;
            self.usage_complete = true;
        }
        let choice = parsed
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
            .ok_or_else(|| {
                MindfallError::Runtime("hybrid text RAG response missing choices[0]".into())
            })?;
        let finish_reason = choice
            .get("finish_reason")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        self.last_finish_reason = (!finish_reason.is_empty()).then(|| finish_reason.to_string());
        let content_val = choice
            .get("message")
            .and_then(|m| m.get("content"))
            .or_else(|| choice.get("text"));
        let out_text = match content_val {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Null) => String::new(),
            _ => {
                return Err(MindfallError::Runtime(
                    "hybrid text RAG response missing choices[0].message.content".into(),
                ))
            }
        };
        self.charge_budget_tokens(step_usage.map(|(_, c)| c), &out_text);
        Ok(out_text)
    }
}

/// One authorized retrieval hit bound into the ordered hybrid prefix.
struct HybridPrefixHit {
    id: i64,
    kind: String,
    symbol: String,
    repo_id: i64,
    valid_from_ts: i64,
    valid_to_ts: i64,
    state: String,
    content: String,
    score: f64,
    lineage_id: i64,
}

/// Ordered prefix packed for one hybrid-state capture / restore turn (S3.3).
#[derive(Debug, Clone)]
pub struct PackedHybridPrefix {
    pub packed_evidence: String,
    pub ordered_revisions: Vec<crate::memory_page::OrderedRevision>,
    pub raw_bytes: Vec<u8>,
    pub question: String,
    pub system_prompt: Option<String>,
    pub system_prompt_sha256: String,
    pub question_sha256: String,
    pub messages: Vec<serde_json::Value>,
    pub separator: String,
}

fn hybrid_xml_escape_attr(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

/// Default chunk count limit for ordered hybrid prefix packing when neither
/// `RuntimeConfig::hybrid_prefix_limit` nor a higher `RuntimeConfig::default_query_limit` is set.
pub const DEFAULT_HYBRID_PREFIX_LIMIT: usize = 15;

/// Minimum auto-derived token budget floor applied ONLY when no geometry and no explicit
/// `RuntimeConfig::hybrid_prefix_max_tokens` override is configured and the effective byte cap
/// is at least 8 MiB (preserving compatibility with legacy 8 MiB synthetic contracts while never
/// inflating tiny `< 8 MiB` byte caps or explicit `hybrid_prefix_max_tokens` overrides).
const AUTO_HYBRID_PREFIX_TOKEN_BUDGET_FLOOR: usize = 256;
const AUTO_HYBRID_PREFIX_FLOOR_MIN_CAP_BYTES: usize = 8 * 1024 * 1024;
/// Conservative fixed expanded-FP32 state overhead reserved for Qwen4-35B-class hybrid pages (80 MiB).
const QWEN4_DEFAULT_FIXED_EXPANDED_BYTES: usize = 80 * 1024 * 1024;
/// Conservative per-token expanded-FP32 KV fallback for Qwen4-class hybrid pages when exact model
/// geometry is omitted (96 KiB/tok -> covers wide `n_kv_heads = 4` Qwen4 <= 256 MiB).
const QWEN4_DEFAULT_EXPANDED_BYTES_PER_TOKEN: usize = 96 * 1024;
/// Conservative fixed expanded-FP32 state overhead reserved for Cascade Mamba-2 hybrid pages (32 MiB).
const CASCADE_DEFAULT_FIXED_EXPANDED_BYTES: usize = 32 * 1024 * 1024;
/// Conservative per-token expanded-FP32 KV fallback for Cascade-class hybrid pages when exact model
/// geometry is omitted (256 KiB/tok -> covers wide `n_kv_heads = 16` Cascade <= 256 MiB).
const CASCADE_DEFAULT_EXPANDED_BYTES_PER_TOKEN: usize = 256 * 1024;

/// Resolve the effective chunk retrieval limit for ordered hybrid prefix packing.
///
/// Preserves the legacy default of `15` when `RuntimeConfig::default()` (`default_query_limit = 5`,
/// `hybrid_prefix_limit = None`) is used, while honoring higher `default_query_limit` values and
/// explicit `hybrid_prefix_limit` overrides up to `protocol::MAX_QUERY_LIMIT` (`50`).
pub fn effective_hybrid_prefix_limit(config: &RuntimeConfig) -> usize {
    config
        .hybrid_prefix_limit
        .unwrap_or_else(|| config.default_query_limit.max(DEFAULT_HYBRID_PREFIX_LIMIT))
        .clamp(1, crate::protocol::MAX_QUERY_LIMIT)
}

/// Resolve the effective prompt token budget for ordered hybrid prefix packing against
/// `MAX_HYBRID_PAGE_BYTES` (`256 MiB`) and the target `HybridFamily`.
///
/// Uses `config.hybrid_page_budget_geometry` when supplied; otherwise falls back to conservative
/// family defaults (`Qwen4`: 80 MiB fixed + 64 KiB/tok; `Cascade`: 32 MiB fixed + 128 KiB/tok).
/// Callers serving wider-KV-head models (e.g. `n_kv_heads >= 4` Qwen4 or `n_kv_heads >= 16`
/// Cascade) should supply exact geometry via `FamilyContract::{hybrid_fixed_expanded_bytes,
/// hybrid_expanded_bytes_per_token}` or `RuntimeConfig::hybrid_page_budget_geometry`.
/// Explicit `RuntimeConfig::hybrid_prefix_max_tokens` is always clamped against the effective
/// byte-cap-derived ceiling so it cannot bypass the `256 MiB` limit.
pub fn effective_hybrid_prefix_token_budget(
    config: &RuntimeConfig,
    family: Option<HybridFamily>,
    contract_max_hybrid_page_bytes: Option<u64>,
) -> usize {
    effective_hybrid_prefix_token_budget_with_geometry(
        config,
        family,
        contract_max_hybrid_page_bytes,
        config.hybrid_page_budget_geometry,
    )
}

/// Effective hybrid page byte ceiling resolved from `RuntimeConfig::max_hybrid_page_bytes`,
/// `FamilyContract::max_hybrid_page_bytes`, and `MAX_HYBRID_PAGE_BYTES`.
pub fn effective_hybrid_page_byte_cap(
    config: &RuntimeConfig,
    contract_max_hybrid_page_bytes: Option<u64>,
) -> usize {
    let contract_cap = contract_max_hybrid_page_bytes
        .filter(|&b| b > 0)
        .map(|b| b.min(MAX_HYBRID_PAGE_BYTES as u64) as usize);
    match (config.max_hybrid_page_bytes, contract_cap) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => MAX_HYBRID_PAGE_BYTES,
    }
    .clamp(1, MAX_HYBRID_PAGE_BYTES)
}

/// Geometry-aware variant of [`effective_hybrid_prefix_token_budget`].
pub fn effective_hybrid_prefix_token_budget_with_geometry(
    config: &RuntimeConfig,
    family: Option<HybridFamily>,
    contract_max_hybrid_page_bytes: Option<u64>,
    geometry: Option<HybridPageBudgetGeometry>,
) -> usize {
    let eff_cap = effective_hybrid_page_byte_cap(config, contract_max_hybrid_page_bytes);
    let auto_ceiling = if let Some(geom) = geometry {
        geom.max_tokens_for_cap(eff_cap)
    } else {
        // Reserve full unshrunk family fixed recurrent-state overhead so sub-256 MiB byte caps
        // (e.g. 64 MiB) never under-reserve fixed Mamba/GDN state and overshoot `eff_cap`.
        let (fixed, per_tok) = match family {
            Some(HybridFamily::Cascade) => (
                CASCADE_DEFAULT_FIXED_EXPANDED_BYTES,
                CASCADE_DEFAULT_EXPANDED_BYTES_PER_TOKEN,
            ),
            Some(HybridFamily::Qwen4) | None => (
                QWEN4_DEFAULT_FIXED_EXPANDED_BYTES,
                QWEN4_DEFAULT_EXPANDED_BYTES_PER_TOKEN,
            ),
        };
        let usable = eff_cap.saturating_sub(fixed);
        let raw = usable / per_tok;
        if config.hybrid_prefix_max_tokens.is_none()
            && config.max_hybrid_page_bytes.is_none()
            && eff_cap >= AUTO_HYBRID_PREFIX_FLOOR_MIN_CAP_BYTES
        {
            raw.max(AUTO_HYBRID_PREFIX_TOKEN_BUDGET_FLOOR)
        } else {
            raw
        }
    };
    match config.hybrid_prefix_max_tokens {
        Some(explicit_tokens) => explicit_tokens.min(auto_ceiling),
        None => auto_ceiling,
    }
}

/// Retrieve, authorize, and pack one ordered hybrid prefix.
///
/// Retrieval order is preserved verbatim (never reordered by `memory_id`); hits outside the
/// tenant or the authorized repos are dropped. Packs a contiguous top-ranked prefix that fits
/// within the configured chunk limit, token budget, and optional byte budget. Returns `Ok(None)`
/// when no authorized hit fits.
#[allow(clippy::too_many_arguments)]
pub fn pack_ordered_hybrid_prefix(
    store: &MindfallStore,
    config: &RuntimeConfig,
    embedder: Option<&Arc<dyn EmbeddingProvider>>,
    question: &str,
    system_prompt: Option<&str>,
    separator: &str,
    snapshot: mongreldb_core::Snapshot,
    frozen_read_ts: i64,
) -> Result<Option<PackedHybridPrefix>> {
    pack_ordered_hybrid_prefix_with_options(
        store,
        config,
        embedder,
        question,
        system_prompt,
        separator,
        snapshot,
        frozen_read_ts,
        None,
        None,
        config.hybrid_page_budget_geometry,
        None,
    )
}

/// Retrieve, authorize, and pack one ordered hybrid prefix with explicit target `HybridFamily`
/// and serving-contract `max_hybrid_page_bytes` awareness so capture and runtime selection use
/// identical token/byte budget bounds.
#[allow(clippy::too_many_arguments)]
pub fn pack_ordered_hybrid_prefix_for_family(
    store: &MindfallStore,
    config: &RuntimeConfig,
    embedder: Option<&Arc<dyn EmbeddingProvider>>,
    question: &str,
    system_prompt: Option<&str>,
    separator: &str,
    snapshot: mongreldb_core::Snapshot,
    frozen_read_ts: i64,
    family: Option<HybridFamily>,
    contract_max_hybrid_page_bytes: Option<u64>,
) -> Result<Option<PackedHybridPrefix>> {
    pack_ordered_hybrid_prefix_with_options(
        store,
        config,
        embedder,
        question,
        system_prompt,
        separator,
        snapshot,
        frozen_read_ts,
        family,
        contract_max_hybrid_page_bytes,
        config.hybrid_page_budget_geometry,
        None,
    )
}

/// Full geometry- and tokenizer-aware hybrid prefix packer shared by capture and runtime restore.
#[allow(clippy::too_many_arguments)]
pub fn pack_ordered_hybrid_prefix_with_options(
    store: &MindfallStore,
    config: &RuntimeConfig,
    embedder: Option<&Arc<dyn EmbeddingProvider>>,
    question: &str,
    system_prompt: Option<&str>,
    separator: &str,
    snapshot: mongreldb_core::Snapshot,
    frozen_read_ts: i64,
    family: Option<HybridFamily>,
    contract_max_hybrid_page_bytes: Option<u64>,
    geometry: Option<HybridPageBudgetGeometry>,
    token_counter: Option<&dyn Fn(&str) -> usize>,
) -> Result<Option<PackedHybridPrefix>> {
    if let Some(lim) = config.hybrid_prefix_limit {
        if lim == 0 || lim > crate::protocol::MAX_QUERY_LIMIT {
            return Err(MindfallError::Validation(format!(
                "hybrid_prefix_limit {lim} out of range 1..={}",
                crate::protocol::MAX_QUERY_LIMIT
            )));
        }
    }
    if config.hybrid_prefix_max_tokens == Some(0) {
        return Err(MindfallError::Validation(
            "hybrid_prefix_max_tokens must be > 0".into(),
        ));
    }
    if let Some(bcap) = config.hybrid_prefix_max_bytes {
        if bcap == 0 || bcap > MAX_HYBRID_PAGE_BYTES {
            return Err(MindfallError::Validation(format!(
                "hybrid_prefix_max_bytes {bcap} out of range 1..={MAX_HYBRID_PAGE_BYTES}"
            )));
        }
    }
    if let Some(cap) = config.max_hybrid_page_bytes {
        if cap == 0 || cap > MAX_HYBRID_PAGE_BYTES {
            return Err(MindfallError::Validation(format!(
                "max_hybrid_page_bytes {cap} out of range 1..={MAX_HYBRID_PAGE_BYTES}"
            )));
        }
    }
    if let Some(g) = geometry {
        g.validate()?;
    }
    if question.trim().is_empty() || config.tenant_id <= 0 || config.default_repo_id <= 0 {
        return Ok(None);
    }
    let repo_filter = match config.allowed_repos.as_ref() {
        Some(set) if set.is_empty() => return Ok(None),
        Some(set) if set.len() == 1 => set.iter().next().copied(),
        Some(_) => None,
        None => Some(config.default_repo_id),
    };
    let retrieval_query = extract_last_user_query_for_retrieval(question);
    let dense = embedder.and_then(|p| {
        let ctrl = ExecutionControl::new(None);
        p.embed(EmbeddingRequest {
            texts: &[retrieval_query],
            control: &ctrl,
            trace_id: "mindfall-hybrid-prefix-pack",
        })
        .ok()
        .and_then(|r| r.vectors.into_iter().next())
    });
    let sparse = encode_query_sparse_terms(retrieval_query, 2.5);
    let weights = config
        .hybrid_search
        .resolve_weights(config.use_bm25, retrieval_query, &[])?;
    let hybrid_limit = effective_hybrid_prefix_limit(config);
    let req = MindfallSearch {
        tenant_id: config.tenant_id,
        repo_id: repo_filter,
        as_of_ts: Some(frozen_read_ts),
        symbol_prefix: None,
        use_fm_for_symbol_prefix: false,
        content_contains: None,
        dense_query: dense.clone(),
        sparse_query: Some(sparse),
        bm25_query: (config.use_bm25 && weights.bm25 > 0.0 && !retrieval_query.trim().is_empty())
            .then(|| retrieval_query.to_string()),
        minhash_members: None,
        rerank_exact_vector: dense.is_some(),
        rerank_metric: VectorMetric::Cosine,
        rerank_weight: 1.0,
        fusion_constant: 60,
        limit: hybrid_limit,
        candidate_k: config.candidate_k.max(32).max(hybrid_limit),
    };
    let hits = store.search_with_records_weighted_at(&req, weights, Some(snapshot))?;
    let mut seen: HashSet<i64> = HashSet::new();
    let mut authorized: Vec<HybridPrefixHit> = Vec::new();
    for (rec, _row_id, score) in hits {
        if rec.tenant_id != config.tenant_id || rec.state != "active" {
            continue;
        }
        let repo_ok = match config.allowed_repos.as_ref() {
            Some(set) => set.contains(&rec.repo_id),
            None => rec.repo_id == config.default_repo_id,
        };
        if !repo_ok || !seen.insert(rec.id) {
            continue;
        }
        authorized.push(HybridPrefixHit {
            id: rec.id,
            kind: rec.memory_kind,
            symbol: rec.symbol_path,
            repo_id: rec.repo_id,
            valid_from_ts: rec.valid_from_ts,
            valid_to_ts: rec.valid_to_ts,
            state: rec.state,
            content: rec.content,
            score,
            lineage_id: rec.origin_lineage_id,
        });
    }
    if authorized.is_empty() {
        return Ok(None);
    }

    let max_tokens = effective_hybrid_prefix_token_budget_with_geometry(
        config,
        family,
        contract_max_hybrid_page_bytes,
        geometry,
    );
    if max_tokens == 0 {
        return Ok(None);
    }
    let max_bytes = config.hybrid_prefix_max_bytes;
    let sys_prefix = system_prompt.unwrap_or("");
    let footer = "</mem_result>";

    // Greedily pack the longest contiguous top-ranked prefix that fits within both the
    // token budget and optional raw byte budget, preserving strict retrieval order.
    let mut acc_body = String::new();
    let mut packed = String::new();
    let mut ordered_revisions = Vec::with_capacity(authorized.len());
    for hit in &authorized {
        let mut block = String::new();
        use std::fmt::Write as _;
        let _ = writeln!(
            block,
            "[mem:{} kind=\"{}\" symbol=\"{}\" repo=\"{}\" valid_from=\"{}\" state=\"{}\" score=\"{:.4}\"]",
            hit.id,
            hybrid_xml_escape_attr(&hit.kind),
            hybrid_xml_escape_attr(&hit.symbol),
            hit.repo_id,
            hit.valid_from_ts,
            hybrid_xml_escape_attr(&hit.state),
            hit.score
        );
        let _ = writeln!(
            block,
            "{}",
            crate::protocol::sanitize_evidence_body(&hit.content)
        );
        let _ = writeln!(block, "[/mem:{}]", hit.id);

        let next_count = ordered_revisions.len() + 1;
        let header =
            format!("<mem_result op=\"query\" mode=\"hybrid_prefix\" count=\"{next_count}\">\n");
        let cand_packed_len = header.len() + acc_body.len() + block.len() + footer.len();
        let cand_user_len = cand_packed_len + separator.len() + question.len();
        if let Some(byte_cap) = max_bytes {
            if cand_user_len > byte_cap {
                break;
            }
        }
        let mut cand_packed = String::with_capacity(cand_packed_len);
        cand_packed.push_str(&header);
        cand_packed.push_str(&acc_body);
        cand_packed.push_str(&block);
        cand_packed.push_str(footer);

        let mut token_probe = String::with_capacity(sys_prefix.len() + cand_user_len);
        token_probe.push_str(sys_prefix);
        token_probe.push_str(&cand_packed);
        token_probe.push_str(separator);
        token_probe.push_str(question);
        let est_tokens = match token_counter {
            Some(counter) => counter(&token_probe),
            None => crate::protocol::estimate_model_tokens(&token_probe),
        };
        if est_tokens > max_tokens {
            break;
        }

        acc_body.push_str(&block);
        packed = cand_packed;
        ordered_revisions.push(crate::memory_page::OrderedRevision {
            memory_id: hit.id,
            revision_id: hit.id,
            lineage_id: hit.lineage_id,
            content_hash: crate::memory_page::sha256_bytes_hex(hit.content.as_bytes()),
            valid_from_ts: hit.valid_from_ts,
            valid_to_ts: hit.valid_to_ts,
            repo_id: hit.repo_id,
        });
    }
    if ordered_revisions.is_empty() {
        return Ok(None);
    }

    validate_hybrid_separator(separator, &packed, question)?;

    let user_content = format!("{packed}{separator}{question}");
    let mut messages = Vec::with_capacity(2);
    if let Some(sys) = system_prompt {
        messages.push(serde_json::json!({"role": "system", "content": sys}));
    }
    messages.push(serde_json::json!({"role": "user", "content": user_content}));

    Ok(Some(PackedHybridPrefix {
        packed_evidence: packed,
        ordered_revisions,
        raw_bytes: user_content.into_bytes(),
        question: question.to_string(),
        system_prompt: system_prompt.map(str::to_string),
        system_prompt_sha256: crate::memory_page::sha256_bytes_hex(
            system_prompt.unwrap_or("").as_bytes(),
        ),
        question_sha256: crate::memory_page::sha256_bytes_hex(question.as_bytes()),
        messages,
        separator: separator.to_string(),
    }))
}

/// Candidate-scan bookkeeping kept from `scan_hybrid_page_candidates`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HybridScanCounts {
    pub candidates: usize,
    pub foreign_family_skipped: usize,
    pub stale_skipped: usize,
}

/// One selected, verified hybrid page ready for backend load.
#[derive(Debug, Clone)]
pub struct HybridPageSelection {
    pub page_ref: String,
    pub manifest: crate::memory_page::MemoryPageManifest,
    pub raw_bytes: Vec<u8>,
    pub latent_bytes: Vec<u8>,
    pub scan: HybridScanCounts,
}

/// Outcome of one capture-and-publish flow.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HybridCaptureOutcome {
    /// The page was captured, verified, and published under `page_ref`.
    Published {
        page_ref: String,
        n_pos: u32,
        ordered_revisions: usize,
    },
    /// Retrieval produced zero authorized hits; nothing was captured or published.
    NoHits,
}

impl<B: LlamaBackend> MindfallRuntime<B> {
    /// Adapter fingerprint every hybrid page envelope must carry: the loaded adapter's SHA-256,
    /// or all-zero when no request-time adapter is loaded.
    fn expected_hybrid_adapter_fp(&self) -> Result<[u8; HYBRID_FINGERPRINT_BYTES]> {
        match self.kv_expected_adapter_fp.as_deref() {
            None => Ok([0u8; HYBRID_FINGERPRINT_BYTES]),
            Some(fp) => hex_decode_32(fp).ok_or_else(|| {
                MindfallError::Validation(
                    "expected adapter fingerprint must be a 64-character hex SHA-256".into(),
                )
            }),
        }
    }

    /// Stable manifest label for the embedder bound to this runtime.
    fn embedder_fingerprint_label(&self) -> String {
        match self.embedder.as_deref() {
            Some(provider) => format!(
                "{}:{}:{}:dim={}:pre={}",
                provider.provider_id(),
                provider.model_id(),
                provider.model_version(),
                provider.dimension(),
                provider.preprocessing_version()
            ),
            None => String::new(),
        }
    }

    fn hybrid_turn_family(&self) -> Result<HybridFamily> {
        let family = self.backend.hybrid_state_family().ok_or_else(|| {
            MindfallError::Validation(
                "serving family does not advertise a family-scoped hybrid-state route".into(),
            )
        })?;
        let advertised = match family {
            HybridFamily::Cascade => self.backend.supports_cascade_hybrid_state(),
            HybridFamily::Qwen4 => self.backend.supports_qwen4_hybrid_state(),
        };
        if !advertised {
            return Err(MindfallError::Validation(format!(
                "/health does not advertise hybrid-state support for family '{}'",
                family.as_str()
            )));
        }
        if self.kv_page_ref.is_none() && self.kv_page_store.is_none() {
            return Err(MindfallError::Validation(
                "hybrid-state turns require an explicit --kv-page or --kv-page-dir".into(),
            ));
        }
        let contract = self.backend.hybrid_serving_contract().ok_or_else(|| {
            MindfallError::Validation(
                "hybrid-state turns require a loaded --family-contract serving contract".into(),
            )
        })?;
        if contract.max_hybrid_page_bytes == 0 {
            return Err(MindfallError::Validation(
                "serving contract max_hybrid_page_bytes is 0: refusing hybrid-state transport"
                    .into(),
            ));
        }
        Ok(family)
    }

    fn resolve_hybrid_budget_geometry(
        &self,
        contract: &crate::model_family::FamilyContract,
    ) -> Option<HybridPageBudgetGeometry> {
        self.config
            .hybrid_page_budget_geometry
            .or_else(|| self.backend.hybrid_page_budget_geometry())
            .or_else(|| contract.hybrid_budget_geometry())
            .or_else(|| self.backend.discovered_hybrid_page_budget_geometry())
    }

    /// Resolve matching hybrid page manifest candidates (O(1) v2 catalog lookup plus
    /// durable invalidation merge and contract filter) without loading `.raw`/`.lat` blobs.
    #[allow(clippy::type_complexity)]
    fn select_hybrid_page_manifest_candidates(
        &self,
        family: HybridFamily,
        packed: &PackedHybridPrefix,
        page_store: &crate::memory_page::MemoryPageStore,
    ) -> Result<(
        HybridScanCounts,
        Vec<(String, crate::memory_page::MemoryPageManifest)>,
        usize,
        usize,
    )> {
        let contract = self
            .backend
            .hybrid_serving_contract()
            .ok_or_else(|| {
                MindfallError::Validation(
                    "hybrid-state page selection requires a loaded --family-contract".into(),
                )
            })?
            .clone();
        let eff_cap =
            effective_hybrid_page_byte_cap(&self.config, Some(contract.max_hybrid_page_bytes));
        let eff_geometry = self.resolve_hybrid_budget_geometry(&contract);
        let eff_tok_ceiling = effective_hybrid_prefix_token_budget_with_geometry(
            &self.config,
            Some(family),
            Some(contract.max_hybrid_page_bytes),
            eff_geometry,
        );
        // Durable index: atomically merge pending invalidation receipts under the exclusive
        // page-store lock before loading the merged composite index (prevents lost stale marks).
        let pending_memory_ids: Vec<i64> = self
            .store
            .pending_kv_invalidation_receipts(self.config.tenant_id)?
            .into_iter()
            .map(|(_, mid)| mid)
            .collect();
        if !pending_memory_ids.is_empty() {
            page_store.mark_composite_pages_stale_for_memories(&pending_memory_ids)?;
        }
        let explicit_target = self.kv_page_ref.clone();
        let (counts, candidate_manifests): (
            HybridScanCounts,
            Vec<(String, crate::memory_page::MemoryPageManifest)>,
        ) = match explicit_target.as_ref() {
            Some(target) => {
                // O(1) direct read for explicit `--kv-page <ref>` without listing the directory;
                // validate `target` path confinement before consulting the persisted stale set.
                let manifest = match page_store.try_read_manifest(target)? {
                    Some(m) if m.hybrid_family() == Some(family) => m,
                    _ => {
                        return Err(MindfallError::Validation(format!(
                            "explicit --kv-page '{target}' is not an eligible '{}' hybrid-state page (unpublished, foreign-family, stale, or revoked)",
                            family.as_str()
                        )));
                    }
                };
                let stale_refs = page_store.load_persisted_composite_stale_set()?;
                if stale_refs.contains(target) {
                    return Err(MindfallError::Validation(format!(
                        "explicit --kv-page '{target}' is not an eligible '{}' hybrid-state page (unpublished, foreign-family, stale, or revoked)",
                        family.as_str()
                    )));
                }
                (
                    HybridScanCounts {
                        candidates: 1,
                        foreign_family_skipped: 0,
                        stale_skipped: 0,
                    },
                    vec![(target.clone(), manifest)],
                )
            }
            None => {
                let stale_refs = page_store.load_persisted_composite_stale_set()?;
                let scan = page_store.scan_hybrid_exact_bundle_candidates(
                    family,
                    self.config.tenant_id,
                    &packed.ordered_revisions,
                    &stale_refs,
                )?;
                let c = HybridScanCounts {
                    candidates: scan.candidates.len(),
                    foreign_family_skipped: scan.foreign_family_skipped,
                    stale_skipped: scan.stale_skipped,
                };
                let mut loaded = Vec::with_capacity(scan.candidates.len());
                for page_ref in scan.candidates {
                    match page_store.try_read_manifest(&page_ref) {
                        Ok(Some(m)) => loaded.push((page_ref, m)),
                        Ok(None) => page_store.evict_missing_catalog_ref(&page_ref),
                        Err(MindfallError::Json(_) | MindfallError::Validation(_)) => continue,
                        Err(err) => return Err(err),
                    }
                }
                (c, loaded)
            }
        };
        let policy_floor = self.config.min_policy_generation;
        let expected_sys = packed.system_prompt_sha256.as_str();
        let mut matched: Vec<(String, crate::memory_page::MemoryPageManifest)> = Vec::new();
        for (page_ref, manifest) in candidate_manifests {
            let rejection = if !manifest.is_composite() {
                Some(format!("page {page_ref} is not a schema-2 composite page"))
            } else if manifest.hybrid_family() != Some(family)
                || manifest.family.as_deref() != Some(family.as_str())
            {
                Some(format!(
                    "page {page_ref} is not a '{}' hybrid-state page",
                    family.as_str()
                ))
            } else if manifest.principal_scope.0 != self.config.tenant_id {
                Some(format!(
                    "page {page_ref} manifest principal tenant {} != serving tenant {}",
                    manifest.principal_scope.0, self.config.tenant_id
                ))
            } else if manifest.policy_generation < policy_floor {
                Some(format!(
                    "page {page_ref} policy_generation {} is below the enforced floor {policy_floor}",
                    manifest.policy_generation
                ))
            } else if manifest.model_fingerprint != contract.model_fingerprint
                || manifest.tokenizer_fingerprint != contract.tokenizer_fingerprint
            {
                Some(format!(
                    "page {page_ref} model/tokenizer fingerprints do not match the serving contract"
                ))
            } else if manifest.has_multimodal_fields() {
                Some(format!(
                    "page {page_ref} carries multimodal/Canvas M-RoPE fields and cannot satisfy a text-only hybrid turn"
                ))
            } else if manifest.system_prompt_sha256.as_deref() != Some(expected_sys) {
                Some(format!(
                    "page {page_ref} system_prompt_sha256 does not match this turn"
                ))
            } else if manifest.separator.as_deref() != Some(packed.separator.as_str()) {
                Some(format!(
                    "page {page_ref} separator {:?} does not match serving separator '{}'",
                    manifest.separator, packed.separator
                ))
            } else if manifest.enable_thinking != Some(false) {
                Some(format!(
                    "page {page_ref} enable_thinking {:?} does not match hybrid non-thinking contract",
                    manifest.enable_thinking
                ))
            } else if manifest
                .n_pos
                .is_some_and(|n_pos| (n_pos as usize) > eff_tok_ceiling)
            {
                Some(format!(
                    "page {page_ref} n_pos {} exceeds effective hybrid prefix token ceiling {eff_tok_ceiling}",
                    manifest.n_pos.unwrap_or(0)
                ))
            } else if manifest.ordered_revisions.len() != packed.ordered_revisions.len()
                || !manifest
                    .ordered_revisions
                    .iter()
                    .zip(packed.ordered_revisions.iter())
                    .all(|(a, b)| {
                        a.memory_id == b.memory_id
                            && a.revision_id == b.revision_id
                            && a.content_hash == b.content_hash
                    })
            {
                Some(format!(
                    "page {page_ref} ordered revisions do not match this turn"
                ))
            } else {
                None
            };
            match rejection {
                None => matched.push((page_ref, manifest)),
                // An explicitly requested page never degrades silently to the text path.
                Some(reason) if explicit_target.is_some() => {
                    return Err(MindfallError::Validation(reason));
                }
                Some(_) => continue,
            }
        }
        matched.sort_by(|a, b| {
            b.1.policy_generation
                .cmp(&a.1.policy_generation)
                .then_with(|| a.0.cmp(&b.0))
        });
        Ok((counts, matched, eff_cap, eff_tok_ceiling))
    }

    #[allow(clippy::too_many_arguments)]
    fn load_verified_hybrid_selection_with_caps(
        &self,
        family: HybridFamily,
        page_ref: String,
        counts: HybridScanCounts,
        page_store: &crate::memory_page::MemoryPageStore,
        eff_cap: usize,
        eff_tok_ceiling: usize,
        explicit_target: bool,
        allow_multimodal: bool,
    ) -> Result<Option<HybridPageSelection>> {
        let hmac_key = self.config.page_hmac_key.as_ref().map(|key| key.as_bytes());
        let (manifest, raw_bytes, latent) =
            match page_store.load_verified_for_cartridge(&page_ref, hmac_key) {
                Ok(v) => v,
                Err(e) => {
                    if let Some(ref sched) = self.async_page_compiler {
                        sched.invalidate_completed_page_ref(&page_ref);
                    }
                    return Err(e);
                }
            };
        let latent_bytes = match latent {
            Some(b) => b,
            None => {
                if let Some(ref sched) = self.async_page_compiler {
                    sched.invalidate_completed_page_ref(&page_ref);
                }
                return Err(MindfallError::Validation(format!(
                    "page {page_ref} is missing its .lat hybrid-state blob"
                )));
            }
        };
        let summary =
            match crate::memory_page::verify_manifest_and_hybrid_blob(&manifest, &latent_bytes) {
                Ok(s) => s,
                Err(e) => {
                    if let Some(ref sched) = self.async_page_compiler {
                        sched.invalidate_completed_page_ref(&page_ref);
                    }
                    return Err(e);
                }
            };
        if manifest.hybrid_family() != Some(family) {
            return Err(MindfallError::Validation(format!(
                "page {page_ref} is not a '{}' hybrid-state page",
                family.as_str()
            )));
        }
        if !allow_multimodal {
            let has_mm_ext = summary
                .multimodal_ext
                .is_some_and(|ext| ext.has_media() || ext.has_canvas_mrope());
            if manifest.has_multimodal_fields() || has_mm_ext {
                let reason = format!(
                    "page {page_ref} carries MHSP v3 media or Canvas M-RoPE state and cannot satisfy a text-only hybrid turn"
                );
                if explicit_target {
                    return Err(MindfallError::Validation(reason));
                }
                return Ok(None);
            }
        } else if summary.wire_version != HYBRID_STATE_PAGE_VERSION_V3
            || !summary.multimodal_ext.is_some_and(|ext| ext.has_media())
        {
            let reason = format!(
                "page {page_ref} is not an MHSP v3 HAS_MEDIA multimodal page (version={})",
                summary.wire_version
            );
            if explicit_target {
                return Err(MindfallError::Validation(reason));
            }
            return Ok(None);
        }
        if (summary.n_pos as usize) > eff_tok_ceiling {
            if explicit_target {
                return Err(MindfallError::Validation(format!(
                    "page {page_ref} verified n_pos {} exceeds effective hybrid prefix token ceiling {eff_tok_ceiling}",
                    summary.n_pos
                )));
            }
            return Ok(None);
        }
        if latent_bytes.len() > eff_cap || summary.expanded_fp32_bytes > eff_cap as u64 {
            if explicit_target {
                return Err(MindfallError::Validation(format!(
                    "page {page_ref} size (wire={} B, expanded_fp32={} B) exceeds effective max_hybrid_page_bytes ceiling {eff_cap}",
                    latent_bytes.len(),
                    summary.expanded_fp32_bytes
                )));
            }
            return Ok(None);
        }
        Ok(Some(HybridPageSelection {
            page_ref,
            manifest,
            raw_bytes,
            latent_bytes,
            scan: counts,
        }))
    }

    /// Exact-match candidate selection over the shared page store.
    ///
    /// `question_sha256` is audit metadata only and never blocks reuse.
    pub fn select_hybrid_page(
        &self,
        family: HybridFamily,
        packed: &PackedHybridPrefix,
        page_store: &crate::memory_page::MemoryPageStore,
    ) -> Result<Option<HybridPageSelection>> {
        let (counts, matched, eff_cap, eff_tok_ceiling) =
            self.select_hybrid_page_manifest_candidates(family, packed, page_store)?;
        let explicit_target = self.kv_page_ref.is_some();
        for (page_ref, _manifest) in matched {
            if let Some(selection) = self.load_verified_hybrid_selection_with_caps(
                family,
                page_ref,
                counts,
                page_store,
                eff_cap,
                eff_tok_ceiling,
                explicit_target,
                false,
            )? {
                return Ok(Some(selection));
            }
        }
        Ok(None)
    }

    fn authorize_hybrid_page(
        &self,
        selection: &HybridPageSelection,
        snapshot: mongreldb_core::Snapshot,
        frozen_read_ts: i64,
    ) -> Result<()> {
        self.authorize_hybrid_manifest(
            &selection.page_ref,
            &selection.manifest,
            snapshot,
            frozen_read_ts,
        )
    }

    fn authorize_hybrid_manifest(
        &self,
        page_ref: &str,
        manifest: &crate::memory_page::MemoryPageManifest,
        snapshot: mongreldb_core::Snapshot,
        frozen_read_ts: i64,
    ) -> Result<()> {
        let authorized_repos: HashSet<i64> = match self.config.allowed_repos.as_ref() {
            Some(set) => set.clone(),
            None => HashSet::from([self.config.default_repo_id]),
        };
        // P1-3 / P1-01: Enforce authenticated manifest principal_scope and policy floor BEFORE
        // checking rows, restoring state onto the backend, or publishing a captured page.
        let (manifest_tenant, manifest_repo) = manifest.principal_scope;
        if manifest_tenant != self.config.tenant_id {
            return Err(MindfallError::Authorization(format!(
                "composite page {page_ref} manifest principal tenant {manifest_tenant} != serving tenant {}",
                self.config.tenant_id
            )));
        }
        if !authorized_repos.contains(&manifest_repo) {
            return Err(MindfallError::Authorization(format!(
                "composite page {page_ref} manifest principal repo {manifest_repo} is not authorized for this turn"
            )));
        }
        if manifest.policy_generation < self.config.min_policy_generation {
            return Err(MindfallError::Authorization(format!(
                "composite page {page_ref} policy_generation {} is below enforced floor {}",
                manifest.policy_generation, self.config.min_policy_generation
            )));
        }
        if let Some(first_rev) = manifest.ordered_revisions.first() {
            if manifest_repo != first_rev.repo_id {
                return Err(MindfallError::Authorization(format!(
                    "composite page {page_ref} manifest principal repo {manifest_repo} != first ordered revision repo {}",
                    first_rev.repo_id
                )));
            }
        }
        let receipts = self
            .store
            .pending_kv_invalidation_receipts(self.config.tenant_id)?;
        let mut rows = Vec::with_capacity(manifest.ordered_revisions.len());
        for rev in &manifest.ordered_revisions {
            let rec = self
                .store
                .get_memory_at(rev.memory_id, Some(snapshot))?
                .ok_or_else(|| {
                    MindfallError::Authorization(format!(
                        "composite page {page_ref} memory_id={} missing or hidden at turn snapshot",
                        rev.memory_id
                    ))
                })?;
            if rec.tenant_id != self.config.tenant_id {
                return Err(MindfallError::Authorization(format!(
                    "composite page {page_ref} memory_id={} belongs to another tenant",
                    rev.memory_id
                )));
            }
            if rec.state != "active" {
                return Err(MindfallError::Authorization(format!(
                    "composite page {page_ref} memory_id={} is not active (state='{}')",
                    rev.memory_id, rec.state
                )));
            }
            rows.push(crate::memory_page::ConstituentRevisionRow {
                id: rec.id,
                origin_lineage_id: rec.origin_lineage_id,
                state: rec.state.clone(),
                content: rec.content.clone(),
                repo_id: rec.repo_id,
                valid_from_ts: rec.valid_from_ts,
                valid_to_ts: rec.valid_to_ts,
                pending_invalidation: receipts.iter().any(|&(_, mid)| mid == rec.id),
            });
        }
        crate::memory_page::authorize_composite_revisions(
            manifest,
            &rows,
            &authorized_repos,
            Some(frozen_read_ts),
            frozen_read_ts,
        )?;
        Ok(())
    }

    /// Execute one opt-in Approach 2 hybrid-state turn.
    ///
    /// Falls back to the Approach 1 text path when no page matches, when the hybrid cache is
    /// full (HTTP 507), or when the server rejects the restore request before generation.
    pub fn run_turn_with_hybrid_state(&mut self, question: &str) -> Result<RuntimeTurnOutput> {
        // P1-3: Save and unconditionally restore the backend's raw `turn_max_tokens_override`
        // across hybrid turns (including errors and panics) so a non-`--serve` caller never
        // inherits a lingering cumulative turn cap on subsequent multi-step `<mem_query>` turns.
        struct HybridTurnBackendGuard<'a, B: LlamaBackend> {
            rt: &'a mut MindfallRuntime<B>,
            prev_max_tokens_override: Option<usize>,
        }
        impl<B: LlamaBackend> Drop for HybridTurnBackendGuard<'_, B> {
            fn drop(&mut self) {
                self.rt
                    .backend
                    .set_max_tokens_per_step(self.prev_max_tokens_override);
                self.rt.backend.clear_hybrid_state();
            }
        }
        let prev_max_tokens_override = self.backend.raw_max_tokens_per_step_override();
        let guard = HybridTurnBackendGuard {
            rt: self,
            prev_max_tokens_override,
        };
        guard
            .rt
            .run_turn_with_hybrid_state_inner(question, prev_max_tokens_override)
    }

    /// Whether this runtime can execute an Approach 2 hybrid-state turn: a serving contract is
    /// loaded, the served family advertises `supports_*_hybrid_state`, and a `--kv-page-dir`
    /// store (or explicit `--kv-page`) is attached (or `--hybrid-text-rag` cold baseline is set).
    fn hybrid_turn_enabled(&mut self) -> bool {
        if self.config.hybrid_text_rag {
            if self.backend.hybrid_serving_contract().is_none() {
                return false;
            }
            self.backend.ensure_capabilities_discovered();
            return true;
        }
        if self.kv_page_store.is_none() && self.kv_page_ref.is_none() {
            return false;
        }
        if self.backend.hybrid_serving_contract().is_none() {
            return false;
        }
        self.backend.ensure_capabilities_discovered();
        self.backend.supports_hybrid_state() && self.backend.hybrid_state_family().is_some()
    }

    /// Execute one turn, routing into the Approach 2 hybrid-state path whenever it is enabled and
    /// keeping the Approach 1 text path otherwise.
    ///
    /// Cannot recurse: the hybrid path falls back to `run_turn_with_kv_page_and_hints`, never
    /// back into this router.
    pub fn run_turn_with_hybrid_routing(&mut self, prompt: &str) -> Result<RuntimeTurnOutput> {
        if self.hybrid_turn_enabled() {
            self.run_turn_with_hybrid_state(prompt)
        } else {
            self.run_turn(prompt)
        }
    }

    fn run_turn_with_hybrid_state_inner(
        &mut self,
        question: &str,
        prev_max_tokens_override: Option<usize>,
    ) -> Result<RuntimeTurnOutput> {
        self.backend.ensure_capabilities_discovered();
        let contract = self
            .backend
            .hybrid_serving_contract()
            .cloned()
            .ok_or_else(|| {
                MindfallError::Validation(
                    "hybrid-state turns require a loaded --family-contract".into(),
                )
            })?;
        let separator = self
            .config
            .hybrid_separator
            .clone()
            .unwrap_or_else(|| contract.separator.clone());
        let system_prompt = contract.system_prompt.clone();

        if self.config.hybrid_text_rag {
            let frozen_read_ts = self.next_op_ts();
            let snap = self.store.begin_turn_snapshot();
            let t_ret = std::time::Instant::now();
            let rag_family = self
                .backend
                .hybrid_state_family()
                .or_else(|| hybrid_family_for_arch(&contract.arch));
            let rag_contract_cap =
                (contract.max_hybrid_page_bytes > 0).then_some(contract.max_hybrid_page_bytes);
            let rag_geometry = self.resolve_hybrid_budget_geometry(&contract);
            let token_counter = |text: &str| {
                self.backend
                    .exact_model_token_count(text, contract.add_special)
                    .unwrap_or_else(|| crate::protocol::estimate_model_tokens(text))
            };
            let packed_opt = pack_ordered_hybrid_prefix_with_options(
                &self.store,
                &self.config,
                self.embedder.as_ref(),
                question,
                system_prompt.as_deref(),
                &separator,
                snap.snapshot(),
                frozen_read_ts,
                rag_family,
                rag_contract_cap,
                rag_geometry,
                Some(&token_counter),
            )?;
            let retrieval_ms = t_ret.elapsed().as_secs_f64() * 1000.0;
            let (messages, desired_evidence_ids) = match packed_opt {
                Some(packed) => {
                    let ids: Vec<i64> = packed
                        .ordered_revisions
                        .iter()
                        .map(|r| r.memory_id)
                        .collect();
                    (packed.messages, ids)
                }
                None => {
                    let mut msgs = Vec::with_capacity(2);
                    if let Some(sys) = system_prompt.as_deref() {
                        msgs.push(serde_json::json!({"role": "system", "content": sys}));
                    }
                    msgs.push(serde_json::json!({"role": "user", "content": question}));
                    (msgs, Vec::new())
                }
            };
            let eff_max_tokens = self
                .backend
                .effective_max_tokens_per_step()
                .map(|b| b.min(self.config.max_tokens))
                .unwrap_or(self.config.max_tokens);
            let answer =
                self.backend
                    .run_hybrid_text_rag_messages(messages, eff_max_tokens, None)?;
            let tokens_generated =
                resolved_tokens_generated(&self.backend, eff_max_tokens, 0, 0, &answer);
            let kv_telemetry = self.backend.last_kv_turn_telemetry().map(|mut t| {
                t.retrieval_ms = Some(retrieval_ms);
                t
            });
            return Ok(RuntimeTurnOutput {
                full_transcript: answer.clone(),
                final_answer: sanitize_final_answer(&answer),
                events: Vec::new(),
                tokens_generated,
                kv_tokens_ingested: 0,
                final_kv_position: self.backend.kv_position(),
                verification: None,
                citation_trie_audit: None,
                execution_route: Some(ExecutionRoute::ExplicitAuditPath),
                recommended_route: None,
                attribution_audit: None,
                pipeline_overlap: None,
                alias_map: BTreeMap::new(),
                kv_telemetry,
                kv_attn_sculpt: None,
                async_page_compile: self.async_page_compiler.as_ref().map(|s| s.telemetry()),
                backend_injection_confirmation: BackendInjectionConfirmation::Unknown,
                injected_page_ref: None,
                injected_page_format: None,
                desired_evidence_ids,
                selected_evidence_ids: Vec::new(),
                partial_page_hit: false,
                finish_reason: self
                    .backend
                    .last_finish_reason()
                    .unwrap_or("stop")
                    .to_string(),
            });
        }

        let family = self.hybrid_turn_family()?;
        let Some(page_store) = self.kv_page_store.clone() else {
            return Err(MindfallError::Validation(
                "hybrid-state turns require a --kv-page-dir backed MemoryPageStore".into(),
            ));
        };
        let frozen_read_ts = self.next_op_ts();
        let snap = self.store.begin_turn_snapshot();
        let t_ret = std::time::Instant::now();
        let eff_cap =
            effective_hybrid_page_byte_cap(&self.config, Some(contract.max_hybrid_page_bytes));
        let eff_geometry = self.resolve_hybrid_budget_geometry(&contract);
        let eff_tok_ceiling = effective_hybrid_prefix_token_budget_with_geometry(
            &self.config,
            Some(family),
            Some(contract.max_hybrid_page_bytes),
            eff_geometry,
        );
        let token_counter = |text: &str| {
            self.backend
                .exact_model_token_count(text, contract.add_special)
                .unwrap_or_else(|| crate::protocol::estimate_model_tokens(text))
        };
        let Some(packed) = pack_ordered_hybrid_prefix_with_options(
            &self.store,
            &self.config,
            self.embedder.as_ref(),
            question,
            system_prompt.as_deref(),
            &separator,
            snap.snapshot(),
            frozen_read_ts,
            Some(family),
            Some(contract.max_hybrid_page_bytes),
            eff_geometry,
            Some(&token_counter),
        )?
        else {
            if let Some(ref target) = self.kv_page_ref {
                return Err(MindfallError::Validation(format!(
                    "explicit --kv-page '{target}' cannot be restored because hybrid prefix packing produced no prefix within the configured limit/budget"
                )));
            }
            return self.run_turn_with_kv_page_and_hints(question, None, None, None);
        };
        let retrieval_ms = t_ret.elapsed().as_secs_f64() * 1000.0;
        let miss_adapter_fp = self
            .expected_hybrid_adapter_fp()
            .ok()
            .map(|b| hex_encode(&b));
        let miss_tmax = self
            .backend
            .effective_context_window()
            .and_then(|c| u32::try_from(c).ok())
            .filter(|&c| c > 0)
            .unwrap_or(8192);
        let make_hybrid_miss_ctx = |packed_ref: &PackedHybridPrefix| -> HybridMissCompileContext {
            HybridMissCompileContext {
                family,
                packed: packed_ref.clone(),
                model_fingerprint: contract.model_fingerprint.clone(),
                tokenizer_fingerprint: contract.tokenizer_fingerprint.clone(),
                adapter_fingerprint: miss_adapter_fp.clone(),
                tmax: miss_tmax,
                max_prefix_tokens: u32::try_from(eff_tok_ceiling).ok().filter(|&v| v > 0),
                max_page_bytes: Some(eff_cap as u64),
            }
        };

        let expected_adapter = self.expected_hybrid_adapter_fp()?;
        let tenant = format!("mf_t{}", self.config.tenant_id);
        let t_res = std::time::Instant::now();
        let _active_turn_guard;
        let page_ref: String;
        let selected_evidence_ids: Vec<i64>;
        let page_resolution_ms: f64;

        if self.backend.keep_hybrid_resident() {
            let (cand_counts, matched, cand_eff_cap, cand_eff_tok_ceiling) =
                self.select_hybrid_page_manifest_candidates(family, &packed, &page_store)?;
            if matched.is_empty() {
                let hctx = make_hybrid_miss_ctx(&packed);
                return self.run_turn_with_kv_page_and_hints_with_hybrid_miss(
                    question,
                    None,
                    None,
                    None,
                    Some(hctx),
                );
            }
            _active_turn_guard = self.async_page_compiler.as_ref().map(|s| s.enter_turn());
            let explicit_target = self.kv_page_ref.is_some();
            let mut resolved: Option<(String, Vec<i64>, f64)> = None;
            for (cand_ref, cand_manifest) in matched {
                if let Some(key) = self.config.page_hmac_key.as_ref().map(|k| k.as_bytes()) {
                    cand_manifest.verify_hmac(key)?;
                }
                self.authorize_hybrid_manifest(
                    &cand_ref,
                    &cand_manifest,
                    snap.snapshot(),
                    frozen_read_ts,
                )?;
                let page_adapter = match cand_manifest.adapter_fingerprint.as_deref() {
                    Some(fp) => hex_decode_32(fp).ok_or_else(|| {
                        MindfallError::Validation(format!(
                            "hybrid page {cand_ref} adapter_fingerprint is not a 64-character hex SHA-256"
                        ))
                    })?,
                    None => [0u8; HYBRID_FINGERPRINT_BYTES],
                };
                if family == HybridFamily::Cascade
                    && page_adapter != [0u8; HYBRID_FINGERPRINT_BYTES]
                {
                    return Err(MindfallError::Authorization(
                        "request-time LoRA is rejected on Cascade hybrid-state turns".into(),
                    ));
                }
                if page_adapter != expected_adapter {
                    return Err(MindfallError::Authorization(format!(
                        "hybrid page {cand_ref} adapter_fingerprint does not match the loaded adapter"
                    )));
                }
                self.backend
                    .set_expected_hybrid_adapter_fingerprint(Some(expected_adapter));
                let cand_manifest_digest: [u8; 32] = {
                    let raw_man = serde_json::to_vec(&cand_manifest)?;
                    let h = sha256_bytes(&raw_man);
                    let mut arr = [0u8; 32];
                    arr.copy_from_slice(&h);
                    arr
                };
                let probed = self.backend.probe_resident_hybrid_state(
                    family,
                    &cand_ref,
                    &cand_manifest_digest,
                    &tenant,
                    None,
                )?;
                if let Some(HybridLoadOutcome::Stored { n_pos }) = probed {
                    if (n_pos as usize) > eff_tok_ceiling {
                        self.backend.clear_hybrid_state();
                        return Err(MindfallError::Validation(format!(
                            "loaded hybrid page {cand_ref} n_pos {n_pos} exceeds effective hybrid prefix token ceiling {eff_tok_ceiling}"
                        )));
                    }
                    let res_ms = t_res.elapsed().as_secs_f64() * 1000.0;
                    let ev_ids = cand_manifest
                        .ordered_revisions
                        .iter()
                        .map(|r| r.memory_id)
                        .collect();
                    resolved = Some((cand_ref, ev_ids, res_ms));
                    break;
                }
                let Some(selection) = self.load_verified_hybrid_selection_with_caps(
                    family,
                    cand_ref,
                    cand_counts,
                    &page_store,
                    cand_eff_cap,
                    cand_eff_tok_ceiling,
                    explicit_target,
                    false,
                )?
                else {
                    continue;
                };
                self.authorize_hybrid_page(&selection, snap.snapshot(), frozen_read_ts)?;
                let verified_manifest_digest: [u8; 32] = {
                    let raw_man = serde_json::to_vec(&selection.manifest)?;
                    let h = sha256_bytes(&raw_man);
                    let mut arr = [0u8; 32];
                    arr.copy_from_slice(&h);
                    arr
                };
                let res_ms = t_res.elapsed().as_secs_f64() * 1000.0;
                match self.backend.load_hybrid_state(
                    family,
                    &selection.latent_bytes,
                    &tenant,
                    None,
                )? {
                    HybridLoadOutcome::Stored { n_pos } => {
                        if (n_pos as usize) > eff_tok_ceiling {
                            self.backend.clear_hybrid_state();
                            return Err(MindfallError::Validation(format!(
                                "loaded hybrid page {} n_pos {n_pos} exceeds effective hybrid prefix token ceiling {eff_tok_ceiling}",
                                selection.page_ref
                            )));
                        }
                        self.backend.record_resident_hybrid_page(
                            family,
                            &selection.page_ref,
                            &verified_manifest_digest,
                            &tenant,
                        );
                    }
                    HybridLoadOutcome::CacheFull => {
                        drop(_active_turn_guard);
                        self.backend.clear_hybrid_state();
                        return self.run_turn_with_kv_page_and_hints(question, None, None, None);
                    }
                }
                let ev_ids = selection
                    .manifest
                    .ordered_revisions
                    .iter()
                    .map(|r| r.memory_id)
                    .collect();
                resolved = Some((selection.page_ref, ev_ids, res_ms));
                break;
            }
            let Some((ref_str, ev_ids, res_ms)) = resolved else {
                drop(_active_turn_guard);
                let hctx = make_hybrid_miss_ctx(&packed);
                return self.run_turn_with_kv_page_and_hints_with_hybrid_miss(
                    question,
                    None,
                    None,
                    None,
                    Some(hctx),
                );
            };
            page_ref = ref_str;
            selected_evidence_ids = ev_ids;
            page_resolution_ms = res_ms;
        } else {
            let Some(selection) = self.select_hybrid_page(family, &packed, &page_store)? else {
                let hctx = make_hybrid_miss_ctx(&packed);
                return self.run_turn_with_kv_page_and_hints_with_hybrid_miss(
                    question,
                    None,
                    None,
                    None,
                    Some(hctx),
                );
            };
            _active_turn_guard = self.async_page_compiler.as_ref().map(|s| s.enter_turn());
            self.authorize_hybrid_page(&selection, snap.snapshot(), frozen_read_ts)?;
            page_resolution_ms = t_res.elapsed().as_secs_f64() * 1000.0;
            let page_adapter = match selection.manifest.adapter_fingerprint.as_deref() {
                Some(fp) => hex_decode_32(fp).ok_or_else(|| {
                    MindfallError::Validation(format!(
                        "hybrid page {} adapter_fingerprint is not a 64-character hex SHA-256",
                        selection.page_ref
                    ))
                })?,
                None => [0u8; HYBRID_FINGERPRINT_BYTES],
            };
            if family == HybridFamily::Cascade && page_adapter != [0u8; HYBRID_FINGERPRINT_BYTES] {
                return Err(MindfallError::Authorization(
                    "request-time LoRA is rejected on Cascade hybrid-state turns".into(),
                ));
            }
            if page_adapter != expected_adapter {
                return Err(MindfallError::Authorization(format!(
                    "hybrid page {} adapter_fingerprint does not match the loaded adapter",
                    selection.page_ref
                )));
            }
            self.backend
                .set_expected_hybrid_adapter_fingerprint(Some(expected_adapter));
            match self
                .backend
                .load_hybrid_state(family, &selection.latent_bytes, &tenant, None)?
            {
                HybridLoadOutcome::Stored { n_pos } => {
                    if (n_pos as usize) > eff_tok_ceiling {
                        self.backend.clear_hybrid_state();
                        return Err(MindfallError::Validation(format!(
                            "loaded hybrid page {} n_pos {n_pos} exceeds effective hybrid prefix token ceiling {eff_tok_ceiling}",
                            selection.page_ref
                        )));
                    }
                }
                HybridLoadOutcome::CacheFull => {
                    drop(_active_turn_guard);
                    self.backend.clear_hybrid_state();
                    return self.run_turn_with_kv_page_and_hints(question, None, None, None);
                }
            }
            page_ref = selection.page_ref;
            selected_evidence_ids = selection
                .manifest
                .ordered_revisions
                .iter()
                .map(|r| r.memory_id)
                .collect();
        }
        self.backend.set_tenant_id(tenant.clone());
        self.backend
            .stage_hybrid_restore(&tenant, packed.messages.clone())?;
        // P1-8: Preserve any per-request `--serve` / backend `max_tokens` cap instead of
        // overwriting it with `self.config.max_tokens` (16_384 default).
        let eff_max_tokens = self
            .backend
            .effective_max_tokens_per_step()
            .map(|b| b.min(self.config.max_tokens))
            .unwrap_or(self.config.max_tokens);
        self.backend.set_max_tokens_per_step(Some(eff_max_tokens));
        self.backend.begin_hybrid_generation()?;

        let mut answer = String::new();
        let mut sampled_steps = 0usize;
        let mut failure: Option<MindfallError> = None;
        let max_sample_steps = max_sample_steps_for_backend(&self.backend, eff_max_tokens);
        loop {
            if sampled_steps >= max_sample_steps {
                break;
            }
            match self.backend.sample_next_token() {
                Ok(Some(token)) => {
                    let piece = self.backend.detokenize(token)?;
                    answer.push_str(&piece);
                    sampled_steps += 1;
                    if answer.contains("<mem_query") || answer.contains("<mem_load") {
                        failure = Some(MindfallError::Validation(
                            "model emitted <mem_query>/<mem_load> during a hybrid-state turn: failing closed"
                                .into(),
                        ));
                        break;
                    }
                }
                Ok(None) => break,
                Err(e) => {
                    failure = Some(e);
                    break;
                }
            }
        }
        if failure.is_some() && self.backend.hybrid_restore_fallback_occurred() {
            drop(_active_turn_guard);
            self.backend
                .set_max_tokens_per_step(prev_max_tokens_override);
            self.backend.clear_hybrid_state();
            return self.run_turn_with_kv_page_and_hints(question, None, None, None);
        }
        if let Some(e) = failure {
            return Err(e);
        }
        let truncated_by_safety_cap = max_sample_steps > 0
            && sampled_steps >= max_sample_steps
            && self.backend.has_buffered_tokens();
        // Prefer authoritative server completion token count over char-stream steps when available.
        let tokens_generated =
            resolved_tokens_generated(&self.backend, max_sample_steps, sampled_steps, 0, &answer);

        let backend_injection_confirmation = match self.backend.confirmed_hybrid_state_restore() {
            Some(true) => BackendInjectionConfirmation::Confirmed,
            Some(false) => BackendInjectionConfirmation::Denied,
            None => BackendInjectionConfirmation::Unknown,
        };
        let execution_route =
            if backend_injection_confirmation == BackendInjectionConfirmation::Confirmed {
                Some(ExecutionRoute::LatentKvInjection)
            } else {
                None
            };
        let desired_evidence_ids: Vec<i64> = packed
            .ordered_revisions
            .iter()
            .map(|r| r.memory_id)
            .collect();
        let kv_telemetry = self.backend.last_kv_turn_telemetry().map(|mut t| {
            t.retrieval_ms = Some(retrieval_ms);
            t.page_resolution_ms = Some(page_resolution_ms);
            t
        });

        self.advance_session_hybrid_branch_turn();
        Ok(RuntimeTurnOutput {
            full_transcript: answer.clone(),
            final_answer: sanitize_final_answer(&answer),
            events: Vec::new(),
            tokens_generated,
            kv_tokens_ingested: 0,
            final_kv_position: self.backend.kv_position(),
            verification: None,
            citation_trie_audit: None,
            execution_route,
            recommended_route: None,
            attribution_audit: None,
            pipeline_overlap: None,
            alias_map: BTreeMap::new(),
            kv_telemetry,
            kv_attn_sculpt: None,
            async_page_compile: self.async_page_compiler.as_ref().map(|s| s.telemetry()),
            backend_injection_confirmation,
            injected_page_ref: Some(page_ref),
            injected_page_format: Some(
                crate::async_page_compile::CompiledPageFormat::from_hybrid_family(family)
                    .as_str()
                    .to_string(),
            ),
            desired_evidence_ids,
            selected_evidence_ids,
            partial_page_hit: false,
            finish_reason: if truncated_by_safety_cap {
                "length".to_string()
            } else {
                self.backend
                    .last_finish_reason()
                    .unwrap_or("stop")
                    .to_string()
            },
        })
    }

    /// Capture, verify, and publish one schema-2 composite hybrid page for `question`.
    ///
    /// Never generates an answer.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_hybrid_state_for_question(
        &mut self,
        question: &str,
        system_prompt: Option<&str>,
        separator: Option<&str>,
        tmax: u32,
        continuation_tokens: Option<u64>,
        generation_budget: Option<u64>,
        model: Option<&str>,
        page_store: &crate::memory_page::MemoryPageStore,
        index: Option<&mut crate::memory_page::CompositePageIndex>,
    ) -> Result<HybridCaptureOutcome> {
        // Capability discovery is lazy on HTTP backends; the capture route needs it up front.
        self.backend.ensure_capabilities_discovered();
        let family = self.hybrid_turn_family()?;
        let contract = self
            .backend
            .hybrid_serving_contract()
            .cloned()
            .ok_or_else(|| {
                MindfallError::Validation(
                    "hybrid-state capture requires a loaded --family-contract".into(),
                )
            })?;
        if contract.max_hybrid_page_bytes == 0 {
            return Err(MindfallError::Validation(
                "serving contract max_hybrid_page_bytes is 0: refusing to start hybrid capture"
                    .into(),
            ));
        }
        let separator = separator
            .map(str::to_string)
            .or_else(|| self.config.hybrid_separator.clone())
            .unwrap_or_else(|| contract.separator.clone());
        let eff_system_prompt = system_prompt.or(contract.system_prompt.as_deref());
        let frozen_read_ts = self.next_op_ts();
        let snap = self.store.begin_turn_snapshot();
        let eff_geometry = self.resolve_hybrid_budget_geometry(&contract);
        let eff_tok_ceiling = effective_hybrid_prefix_token_budget_with_geometry(
            &self.config,
            Some(family),
            Some(contract.max_hybrid_page_bytes),
            eff_geometry,
        );
        if eff_tok_ceiling == 0 {
            return Err(MindfallError::Validation(
                "effective hybrid prefix token ceiling is 0 for configured max_hybrid_page_bytes / model geometry; refusing hybrid capture"
                    .into(),
            ));
        }
        let token_counter = |text: &str| {
            self.backend
                .exact_model_token_count(text, contract.add_special)
                .unwrap_or_else(|| crate::protocol::estimate_model_tokens(text))
        };
        let Some(packed) = pack_ordered_hybrid_prefix_with_options(
            &self.store,
            &self.config,
            self.embedder.as_ref(),
            question,
            eff_system_prompt,
            &separator,
            snap.snapshot(),
            frozen_read_ts,
            Some(family),
            Some(contract.max_hybrid_page_bytes),
            eff_geometry,
            Some(&token_counter),
        )?
        else {
            return Ok(HybridCaptureOutcome::NoHits);
        };

        let tenant = format!("mf_t{}", self.config.tenant_id);
        let cap =
            effective_hybrid_page_byte_cap(&self.config, Some(contract.max_hybrid_page_bytes));
        let expected_adapter = self.expected_hybrid_adapter_fp()?;
        if family == HybridFamily::Cascade && expected_adapter != [0u8; 32] {
            return Err(MindfallError::Validation(
                "cascade hybrid capture requires zero adapter fingerprint".into(),
            ));
        }
        let request = HybridCaptureRequest {
            family,
            model,
            tenant_id: tenant.as_str(),
            system_prompt: eff_system_prompt,
            packed_evidence: packed.packed_evidence.as_str(),
            separator: packed.separator.as_str(),
            question: packed.question.as_str(),
            tmax,
            generation_budget,
        };
        self.backend
            .set_expected_hybrid_adapter_fingerprint(Some(expected_adapter));
        let page = self.backend.capture_hybrid_state(&request, cap)?;
        if page.envelope.tmax == 0 {
            return Err(MindfallError::Validation(
                "hybrid capture returned envelope with tmax == 0".into(),
            ));
        }
        if (page.n_pos as usize) > eff_tok_ceiling {
            return Err(MindfallError::Validation(format!(
                "hybrid capture n_pos {} exceeds effective hybrid prefix token ceiling {eff_tok_ceiling}",
                page.n_pos
            )));
        }
        let expanded_fp32_bytes =
            crate::memory_page::hybrid_page_expanded_fp32_bytes(family, &page.bytes)?;
        if page.bytes.len() > cap || expanded_fp32_bytes > cap as u64 {
            return Err(MindfallError::Validation(format!(
                "hybrid capture page size (wire={} B, expanded_fp32={expanded_fp32_bytes} B) exceeds effective max_hybrid_page_bytes ceiling {cap}",
                page.bytes.len()
            )));
        }
        let effective_tmax = page.envelope.tmax;

        if let (Some(continuation), Some(generation)) = (continuation_tokens, generation_budget) {
            let ceiling = match self.backend.effective_context_window() {
                Some(ctx) => u64::from(effective_tmax).min(u64::try_from(ctx).unwrap_or(u64::MAX)),
                None => u64::from(effective_tmax),
            };
            let total = u64::from(page.n_pos)
                .checked_add(continuation)
                .and_then(|v| v.checked_add(generation))
                .ok_or_else(|| {
                    MindfallError::Validation(format!(
                        "hybrid capture budget overflow: n_pos {} + continuation {continuation} + generation {generation} overflows u64",
                        page.n_pos
                    ))
                })?;
            if total > ceiling {
                return Err(MindfallError::Validation(format!(
                    "hybrid capture budget overflow: n_pos {} + continuation {continuation} + generation {generation} = {total} > min(tmax, effective_context) = {ceiling}",
                    page.n_pos
                )));
            }
        }

        let latent = if self.config.hybrid_disk_recurrent_quant == HybridRecurrentQuant::Fp32 {
            page.bytes.clone()
        } else {
            crate::memory_page::compress_hybrid_page_for_disk(
                &page.bytes,
                self.config.hybrid_disk_recurrent_quant,
            )?
        };
        let raw = packed.raw_bytes.clone();
        let lat_sha = hex_encode(&sha256_bytes(&latent));
        let page_ref = format!("hs_{}_{}", family.as_str(), &lat_sha[..32]);
        let geometry = crate::memory_page::hybrid_manifest_geometry(family, &latent, page.n_pos)?;
        let representation_kind = match family {
            HybridFamily::Cascade => "cascade_hybrid_state".to_string(),
            HybridFamily::Qwen4 => "qwen4_hybrid_state".to_string(),
        };
        let first = packed
            .ordered_revisions
            .first()
            .ok_or_else(|| {
                MindfallError::Validation(
                    "hybrid capture requires at least one ordered revision".into(),
                )
            })?
            .clone();
        let mut manifest = crate::memory_page::MemoryPageManifest {
            memory_id: first.memory_id,
            revision_id: first.revision_id,
            parent_id: None,
            lineage_id: first.lineage_id,
            principal_scope: (self.config.tenant_id, first.repo_id),
            policy_generation: self.config.min_policy_generation.max(1),
            transaction_generation: if let Some(ref alloc) = self.turn_ids {
                alloc.next_seq()?
            } else {
                self.turn_seq.fetch_add(1, Ordering::Relaxed) + 1
            },
            valid_from_ts: first.valid_from_ts,
            valid_to_ts: first.valid_to_ts,
            content_hash: crate::memory_page::sha256_bytes_hex(&raw),
            source_byte_ranges: vec![(0, raw.len())],
            tokenizer_fingerprint: contract.tokenizer_fingerprint.clone(),
            token_ids: Vec::new(),
            byte_token_map: Vec::new(),
            embedder_fingerprint: self.embedder_fingerprint_label(),
            representation_kind,
            model_fingerprint: contract.model_fingerprint.clone(),
            adapter_fingerprint: Some(hex_encode(&page.envelope.adapter_fingerprint)),
            layer_set: geometry.layer_set,
            shape: geometry.shape,
            dtype: geometry.dtype,
            quantization: geometry.quantization,
            position_contract: geometry.position_contract,
            payload_reference: page_ref.clone(),
            checksum: crate::memory_page::compute_combined_checksum(&raw, Some(&latent)),
            manifest_hmac_hex: None,
            manifest_schema: Some(crate::memory_page::COMPOSITE_MANIFEST_SCHEMA),
            ordered_revisions: packed.ordered_revisions.clone(),
            prefix_token_sha256: Some(page.prefix_token_sha256.clone()),
            n_pos: Some(page.n_pos),
            tmax: Some(effective_tmax),
            enable_thinking: Some(false),
            separator: Some(packed.separator.clone()),
            family: Some(family.as_str().to_string()),
            question_sha256: Some(packed.question_sha256.clone()),
            system_prompt_sha256: Some(packed.system_prompt_sha256.clone()),
            chunk_spans: Vec::new(),
            rank0_chunk_id: None,
            chunk_layout_unknown: false,
            constituent_memory_ids: Vec::new(),
            captured_token_origin: None,
            media_digest: None,
            mrope_delta: None,
            mrope_sec: None,
            next_image_idx: None,
            mmproj_fingerprint: None,
        };
        manifest.validate_composite_schema()?;
        crate::memory_page::verify_manifest_and_hybrid_blob(&manifest, &latent)?;
        // P1-02: Re-verify current runtime authorization & live constituent revisions against a
        // fresh read snapshot immediately before publication so concurrent revocations,
        // retirements, or supersessions during backend capture cannot publish a stale page.
        let publish_ts = self.next_op_ts();
        let publish_snap = self.store.begin_turn_snapshot();
        self.authorize_hybrid_manifest(&page_ref, &manifest, publish_snap.snapshot(), publish_ts)?;
        if let Some(key) = self.config.page_hmac_key.as_ref() {
            // Schema-2 pages are authenticated whenever a store HMAC key is configured; every
            // later load fails closed on a missing or tampered signature.
            manifest.sign_hmac(key.as_bytes())?;
        }
        page_store.stage_and_publish(
            &manifest,
            &crate::memory_page::PagePayload {
                raw_bytes: raw,
                latent_blob: Some(latent),
            },
        )?;
        if let Some(idx) = index {
            idx.insert_page(&manifest);
        }
        Ok(HybridCaptureOutcome::Published {
            page_ref,
            n_pos: page.n_pos,
            ordered_revisions: manifest.ordered_revisions.len(),
        })
    }

    fn resolve_expected_mmproj_fingerprint(
        &self,
        override_fp: Option<&str>,
        contract: &crate::model_family::FamilyContract,
    ) -> Result<Option<String>> {
        let parse_opt = |label: &str, raw: Option<&str>| -> Result<Option<String>> {
            let Some(val) = raw else {
                return Ok(None);
            };
            let trimmed = val.trim();
            if trimmed.is_empty() {
                return Err(MindfallError::Validation(format!(
                    "{label} must be a non-empty 64-character hex SHA-256"
                )));
            }
            let decoded = hex_decode_32(trimmed).ok_or_else(|| {
                MindfallError::Validation(format!("{label} must be a 64-character hex SHA-256"))
            })?;
            if decoded.iter().all(|&b| b == 0) {
                return Err(MindfallError::Validation(format!(
                    "{label} must be non-zero"
                )));
            }
            Ok(Some(trimmed.to_ascii_lowercase()))
        };
        let ovr = parse_opt("override mmproj_fingerprint", override_fp)?;
        let cfg = parse_opt(
            "config mmproj_fingerprint",
            self.config.mmproj_fingerprint.as_deref(),
        )?;
        let ctr = parse_opt(
            "contract mmproj_fingerprint",
            contract.mmproj_fingerprint.as_deref(),
        )?;
        if let (Some(ref c), Some(ref g)) = (&ctr, &cfg) {
            if !crate::ledger::constant_time_eq(c.as_bytes(), g.as_bytes()) {
                return Err(MindfallError::Authorization(format!(
                    "config mmproj_fingerprint '{g}' conflicts with serving contract mmproj_fingerprint '{c}'"
                )));
            }
        }
        if let (Some(ref c), Some(ref o)) = (&ctr, &ovr) {
            if !crate::ledger::constant_time_eq(c.as_bytes(), o.as_bytes()) {
                return Err(MindfallError::Authorization(format!(
                    "override mmproj_fingerprint '{o}' conflicts with serving contract mmproj_fingerprint '{c}'"
                )));
            }
        }
        if let (Some(ref g), Some(ref o)) = (&cfg, &ovr) {
            if !crate::ledger::constant_time_eq(g.as_bytes(), o.as_bytes()) {
                return Err(MindfallError::Authorization(format!(
                    "override mmproj_fingerprint '{o}' conflicts with config mmproj_fingerprint '{g}'"
                )));
            }
        }
        Ok(ovr.or(cfg).or(ctr))
    }

    /// Resolve matching multimodal `MHSP v3` page manifest candidates via the v2 scoped catalog
    /// and durable `kv_invalidation_outbox`, matching
    /// `(tenant_id, family, ordered_revisions, media_digest, mmproj_fingerprint, system_prompt_sha256)`.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn select_multimodal_hybrid_page_manifest_candidates(
        &self,
        family: HybridFamily,
        ordered_revisions: Option<&[crate::memory_page::OrderedRevision]>,
        expected_media_digest: Option<&str>,
        expected_mmproj_fp: Option<&str>,
        expected_system_prompt_sha256: &str,
        page_store: &crate::memory_page::MemoryPageStore,
    ) -> Result<(
        HybridScanCounts,
        Vec<(String, crate::memory_page::MemoryPageManifest)>,
        usize,
        usize,
    )> {
        if family != HybridFamily::Qwen4 {
            return Err(MindfallError::Validation(
                "multimodal MHSP v3 page selection is only supported for family 'qwen4'".into(),
            ));
        }
        let contract = self
            .backend
            .hybrid_serving_contract()
            .ok_or_else(|| {
                MindfallError::Validation(
                    "multimodal hybrid-state page selection requires a loaded --family-contract"
                        .into(),
                )
            })?
            .clone();
        let eff_cap =
            effective_hybrid_page_byte_cap(&self.config, Some(contract.max_hybrid_page_bytes));
        let eff_geometry = self.resolve_hybrid_budget_geometry(&contract);
        let eff_tok_ceiling = effective_hybrid_prefix_token_budget_with_geometry(
            &self.config,
            Some(family),
            Some(contract.max_hybrid_page_bytes),
            eff_geometry,
        );
        let norm_media_digest = match expected_media_digest {
            Some(raw) => {
                let decoded = hex_decode_32(raw.trim()).ok_or_else(|| {
                    MindfallError::Validation(
                        "expected media_digest must be a 64-character hex SHA-256".into(),
                    )
                })?;
                if decoded.iter().all(|&b| b == 0) {
                    return Err(MindfallError::Validation(
                        "expected media_digest must be non-zero".into(),
                    ));
                }
                Some(raw.trim().to_ascii_lowercase())
            }
            None => None,
        };
        let norm_mmproj_fp =
            self.resolve_expected_mmproj_fingerprint(expected_mmproj_fp, &contract)?;

        let pending_memory_ids: Vec<i64> = self
            .store
            .pending_kv_invalidation_receipts(self.config.tenant_id)?
            .into_iter()
            .map(|(_, mid)| mid)
            .collect();
        if !pending_memory_ids.is_empty() {
            page_store.mark_composite_pages_stale_for_memories(&pending_memory_ids)?;
        }
        let explicit_target = self.kv_page_ref.clone();
        let (counts, candidate_manifests): (
            HybridScanCounts,
            Vec<(String, crate::memory_page::MemoryPageManifest)>,
        ) = match explicit_target.as_ref() {
            Some(target) => {
                let manifest = match page_store.try_read_manifest(target)? {
                    Some(m) if m.hybrid_family() == Some(family) => m,
                    _ => {
                        return Err(MindfallError::Validation(format!(
                            "explicit --kv-page '{target}' is not an eligible '{}' hybrid-state page",
                            family.as_str()
                        )));
                    }
                };
                let stale_refs = page_store.load_persisted_composite_stale_set()?;
                if stale_refs.contains(target) {
                    return Err(MindfallError::Validation(format!(
                        "explicit --kv-page '{target}' is stale or revoked"
                    )));
                }
                (
                    HybridScanCounts {
                        candidates: 1,
                        foreign_family_skipped: 0,
                        stale_skipped: 0,
                    },
                    vec![(target.clone(), manifest)],
                )
            }
            None => {
                let stale_refs = page_store.load_persisted_composite_stale_set()?;
                let scan = if let Some(ref digest) = norm_media_digest {
                    page_store.scan_hybrid_multimodal_candidates(
                        family,
                        self.config.tenant_id,
                        digest,
                        &stale_refs,
                    )?
                } else if let Some(revs) = ordered_revisions {
                    page_store.scan_hybrid_exact_bundle_candidates(
                        family,
                        self.config.tenant_id,
                        revs,
                        &stale_refs,
                    )?
                } else {
                    return Ok((
                        HybridScanCounts::default(),
                        Vec::new(),
                        eff_cap,
                        eff_tok_ceiling,
                    ));
                };
                let c = HybridScanCounts {
                    candidates: scan.candidates.len(),
                    foreign_family_skipped: scan.foreign_family_skipped,
                    stale_skipped: scan.stale_skipped,
                };
                let mut loaded = Vec::with_capacity(scan.candidates.len());
                for page_ref in scan.candidates {
                    match page_store.try_read_manifest(&page_ref) {
                        Ok(Some(m)) => loaded.push((page_ref, m)),
                        Ok(None) => page_store.evict_missing_catalog_ref(&page_ref),
                        Err(MindfallError::Json(_) | MindfallError::Validation(_)) => continue,
                        Err(err) => return Err(err),
                    }
                }
                (c, loaded)
            }
        };

        let policy_floor = self.config.min_policy_generation;
        let mut matched: Vec<(String, crate::memory_page::MemoryPageManifest)> = Vec::new();
        for (page_ref, manifest) in candidate_manifests {
            let rejection = if !manifest.is_composite() {
                Some(format!("page {page_ref} is not a schema-2 composite page"))
            } else if manifest.hybrid_family() != Some(family)
                || manifest.family.as_deref() != Some(family.as_str())
            {
                Some(format!(
                    "page {page_ref} is not a '{}' hybrid-state page",
                    family.as_str()
                ))
            } else if manifest.principal_scope.0 != self.config.tenant_id {
                Some(format!(
                    "page {page_ref} manifest principal tenant {} != serving tenant {}",
                    manifest.principal_scope.0, self.config.tenant_id
                ))
            } else if manifest.policy_generation < policy_floor {
                Some(format!(
                    "page {page_ref} policy_generation {} is below the enforced floor {policy_floor}",
                    manifest.policy_generation
                ))
            } else if manifest.model_fingerprint != contract.model_fingerprint
                || manifest.tokenizer_fingerprint != contract.tokenizer_fingerprint
            {
                Some(format!(
                    "page {page_ref} model/tokenizer fingerprints do not match the serving contract"
                ))
            } else if manifest.system_prompt_sha256.as_deref()
                != Some(expected_system_prompt_sha256)
            {
                Some(format!(
                    "page {page_ref} system_prompt_sha256 does not match this turn"
                ))
            } else if manifest.enable_thinking != Some(false) {
                Some(format!(
                    "page {page_ref} enable_thinking {:?} does not match hybrid non-thinking contract",
                    manifest.enable_thinking
                ))
            } else if manifest
                .n_pos
                .is_some_and(|n_pos| (n_pos as usize) > eff_tok_ceiling)
            {
                Some(format!(
                    "page {page_ref} n_pos {} exceeds effective hybrid prefix token ceiling {eff_tok_ceiling}",
                    manifest.n_pos.unwrap_or(0)
                ))
            } else if manifest.media_digest.is_none() {
                Some(format!(
                    "page {page_ref} is missing required multimodal media_digest"
                ))
            } else if let (Some(ref exp_md), Some(ref got_md)) =
                (&norm_media_digest, &manifest.media_digest)
            {
                if !crate::ledger::constant_time_eq(
                    got_md.to_ascii_lowercase().as_bytes(),
                    exp_md.as_bytes(),
                ) {
                    Some(format!(
                        "page {page_ref} media_digest does not match expected media_digest"
                    ))
                } else {
                    None
                }
            } else {
                None
            };
            let rejection = rejection.or_else(|| {
                if let Some(ref exp_mmproj) = norm_mmproj_fp {
                    match manifest.mmproj_fingerprint.as_deref() {
                        Some(got)
                            if crate::ledger::constant_time_eq(
                                got.to_ascii_lowercase().as_bytes(),
                                exp_mmproj.as_bytes(),
                            ) =>
                        {
                            None
                        }
                        _ => Some(format!(
                            "page {page_ref} mmproj_fingerprint does not match expected '{exp_mmproj}'"
                        )),
                    }
                } else {
                    None
                }
            });
            let rejection = rejection.or_else(|| {
                if let Some(revs) = ordered_revisions {
                    if manifest.ordered_revisions.len() != revs.len()
                        || !manifest
                            .ordered_revisions
                            .iter()
                            .zip(revs.iter())
                            .all(|(a, b)| {
                                a.memory_id == b.memory_id
                                    && a.revision_id == b.revision_id
                                    && a.content_hash == b.content_hash
                            })
                    {
                        return Some(format!(
                            "page {page_ref} ordered revisions do not match active multimodal evidence"
                        ));
                    }
                }
                None
            });
            match rejection {
                None => matched.push((page_ref, manifest)),
                Some(reason) if explicit_target.is_some() => {
                    return Err(MindfallError::Validation(reason));
                }
                Some(_) => continue,
            }
        }
        matched.sort_by(|a, b| {
            b.1.policy_generation
                .cmp(&a.1.policy_generation)
                .then_with(|| a.0.cmp(&b.0))
        });
        Ok((counts, matched, eff_cap, eff_tok_ceiling))
    }

    /// Select, authorize against a pinned DB snapshot (tenant, `allowed_repos`, active
    /// `multimodal_evidence` revisions, temporal bounds, `kv_invalidation_outbox`, adapter
    /// fingerprint, and optional HMAC), and verify a matching multimodal `MHSP v3` page from
    /// `page_store` via the v2 catalog.
    #[allow(clippy::too_many_arguments)]
    pub fn select_multimodal_hybrid_page(
        &self,
        ordered_revisions: Option<&[crate::memory_page::OrderedRevision]>,
        expected_media_digest: Option<&str>,
        expected_mmproj_fp: Option<&str>,
        system_prompt: Option<&str>,
        page_store: &crate::memory_page::MemoryPageStore,
    ) -> Result<Option<HybridPageSelection>> {
        let sys_sha = crate::memory_page::sha256_bytes_hex(system_prompt.unwrap_or("").as_bytes());
        let expected_adapter = self.expected_hybrid_adapter_fp()?;
        let frozen_read_ts = if self.config.use_wall_clock {
            current_wall_clock_ns().max(self.config.now_ns)
        } else {
            self.config.now_ns
        };
        let snap = self.store.begin_turn_snapshot();
        let (counts, matched, eff_cap, eff_tok_ceiling) = self
            .select_multimodal_hybrid_page_manifest_candidates(
                HybridFamily::Qwen4,
                ordered_revisions,
                expected_media_digest,
                expected_mmproj_fp,
                &sys_sha,
                page_store,
            )?;
        let explicit_target = self.kv_page_ref.is_some();
        for (page_ref, cand_manifest) in matched {
            if let Some(key) = self.config.page_hmac_key.as_ref().map(|k| k.as_bytes()) {
                if let Err(err) = cand_manifest.verify_hmac(key) {
                    if explicit_target {
                        return Err(err);
                    }
                    continue;
                }
            }
            if let Err(err) = self.authorize_multimodal_hybrid_manifest(
                &page_ref,
                &cand_manifest,
                snap.snapshot(),
                frozen_read_ts,
            ) {
                if explicit_target {
                    return Err(err);
                }
                continue;
            }
            let page_adapter = match cand_manifest.adapter_fingerprint.as_deref() {
                Some(fp) => hex_decode_32(fp).ok_or_else(|| {
                    MindfallError::Validation(format!(
                        "hybrid page {page_ref} adapter_fingerprint is not a 64-character hex SHA-256"
                    ))
                })?,
                None => [0u8; HYBRID_FINGERPRINT_BYTES],
            };
            if page_adapter != expected_adapter {
                if explicit_target {
                    return Err(MindfallError::Authorization(format!(
                        "hybrid page {page_ref} adapter_fingerprint does not match the loaded adapter"
                    )));
                }
                continue;
            }
            if let Some(selection) = self.load_verified_hybrid_selection_with_caps(
                HybridFamily::Qwen4,
                page_ref,
                counts,
                page_store,
                eff_cap,
                eff_tok_ceiling,
                explicit_target,
                true,
            )? {
                if let Err(err) = self.authorize_multimodal_hybrid_manifest(
                    &selection.page_ref,
                    &selection.manifest,
                    snap.snapshot(),
                    frozen_read_ts,
                ) {
                    if explicit_target {
                        return Err(err);
                    }
                    continue;
                }
                return Ok(Some(selection));
            }
        }
        Ok(None)
    }

    /// Capture, verify, and publish one schema-2 `MHSP v3` multimodal hybrid page bound to
    /// ordered active `multimodal_evidence` record(s) in `MindfallStore`.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_multimodal_hybrid_page(
        &mut self,
        images: &[HybridMultimodalImageInput],
        system_prompt: Option<&str>,
        mmproj_fingerprint: Option<&str>,
        tmax: u32,
        continuation_tokens: Option<u64>,
        generation_budget: Option<u64>,
        model: Option<&str>,
        page_store: &crate::memory_page::MemoryPageStore,
        index: Option<&mut crate::memory_page::CompositePageIndex>,
    ) -> Result<HybridCaptureOutcome> {
        self.backend.ensure_capabilities_discovered();
        let family = self.hybrid_turn_family()?;
        if family != HybridFamily::Qwen4 {
            return Err(MindfallError::Validation(
                "multimodal MHSP v3 capture requires Qwen4 hybrid-state family".into(),
            ));
        }
        if images.is_empty() || images.len() > MHSP_MAX_NEXT_IMAGE_IDX as usize {
            return Err(MindfallError::Validation(format!(
                "capture_multimodal_hybrid_page requires 1..={MHSP_MAX_NEXT_IMAGE_IDX} images (got {})",
                images.len()
            )));
        }
        let contract = self
            .backend
            .hybrid_serving_contract()
            .cloned()
            .ok_or_else(|| {
                MindfallError::Validation(
                    "multimodal hybrid-state capture requires a loaded --family-contract".into(),
                )
            })?;
        if contract.max_hybrid_page_bytes == 0 {
            return Err(MindfallError::Validation(
                "serving contract max_hybrid_page_bytes is 0: refusing to start hybrid capture"
                    .into(),
            ));
        }
        let eff_system_prompt = system_prompt.or(contract.system_prompt.as_deref());
        let resolved_mmproj_fp =
            self.resolve_expected_mmproj_fingerprint(mmproj_fingerprint, &contract)?;
        let eff_geometry = self.resolve_hybrid_budget_geometry(&contract);
        let eff_tok_ceiling = effective_hybrid_prefix_token_budget_with_geometry(
            &self.config,
            Some(family),
            Some(contract.max_hybrid_page_bytes),
            eff_geometry,
        );
        if eff_tok_ceiling == 0 {
            return Err(MindfallError::Validation(
                "effective hybrid prefix token ceiling is 0; refusing multimodal hybrid capture"
                    .into(),
            ));
        }

        let frozen_read_ts = self.next_op_ts();
        let snap = self.store.begin_turn_snapshot();
        let authorized_repos: HashSet<i64> = match self.config.allowed_repos.as_ref() {
            Some(set) => set.clone(),
            None => HashSet::from([self.config.default_repo_id]),
        };
        let pending_receipts = self
            .store
            .pending_kv_invalidation_receipts(self.config.tenant_id)?;

        let mut ordered_revisions = Vec::with_capacity(images.len());
        let mut image_data_urls = Vec::with_capacity(images.len());
        let mut raw_manifest_parts = Vec::with_capacity(images.len());
        for img in images {
            if img.mime_type.trim().is_empty()
                || img
                    .mime_type
                    .chars()
                    .any(|c| c.is_whitespace() || c.is_control() || c == ';')
            {
                return Err(MindfallError::Validation(format!(
                    "invalid image mime_type '{}'",
                    img.mime_type
                )));
            }
            if img.media_bytes.is_empty() {
                return Err(MindfallError::Validation(format!(
                    "multimodal capture image memory_id={} has empty media_bytes",
                    img.memory_id
                )));
            }
            let rec = self
                .store
                .get_memory_at(img.memory_id, Some(snap.snapshot()))?
                .ok_or_else(|| {
                    MindfallError::Authorization(format!(
                        "multimodal evidence memory_id={} missing or hidden at capture snapshot",
                        img.memory_id
                    ))
                })?;
            if rec.tenant_id != self.config.tenant_id || !authorized_repos.contains(&rec.repo_id) {
                return Err(MindfallError::Authorization(format!(
                    "multimodal evidence memory_id={} is outside authorized tenant/repo scope",
                    img.memory_id
                )));
            }
            if rec.state != "active" {
                return Err(MindfallError::Authorization(format!(
                    "multimodal evidence memory_id={} is not active (state='{}')",
                    img.memory_id, rec.state
                )));
            }
            if frozen_read_ts < rec.valid_from_ts || frozen_read_ts > rec.valid_to_ts {
                return Err(MindfallError::Authorization(format!(
                    "multimodal evidence memory_id={} is not visible at ts {frozen_read_ts}",
                    img.memory_id
                )));
            }
            if pending_receipts.iter().any(|&(_, mid)| mid == rec.id) {
                return Err(MindfallError::Authorization(format!(
                    "multimodal evidence memory_id={} has a pending kv invalidation receipt",
                    img.memory_id
                )));
            }
            let parsed_mm = crate::multimodal_evidence::parse_multimodal_evidence_record(&rec)
                .ok_or_else(|| {
                    MindfallError::Validation(format!(
                        "memory_id={} is not a valid multimodal_evidence record",
                        img.memory_id
                    ))
                })?;
            let actual_sha = crate::memory_page::sha256_bytes_hex(&img.media_bytes);
            if !actual_sha.eq_ignore_ascii_case(&parsed_mm.media_sha256) {
                return Err(MindfallError::Validation(format!(
                    "multimodal capture bytes SHA-256 '{actual_sha}' does not match archived media_sha256 '{}' for memory_id={}",
                    parsed_mm.media_sha256, img.memory_id
                )));
            }
            ordered_revisions.push(crate::memory_page::OrderedRevision {
                memory_id: rec.id,
                revision_id: rec.id,
                lineage_id: rec.origin_lineage_id,
                content_hash: crate::memory_page::sha256_bytes_hex(rec.content.as_bytes()),
                valid_from_ts: rec.valid_from_ts,
                valid_to_ts: rec.valid_to_ts,
                repo_id: rec.repo_id,
            });
            raw_manifest_parts.push(format!(
                "[media mem:{} ref={} sha256={}]\n{}",
                rec.id, parsed_mm.media_ref, parsed_mm.media_sha256, parsed_mm.redacted_text
            ));
            let b64 = encode_base64_rfc4648(&img.media_bytes);
            image_data_urls.push(format!("data:{};base64,{b64}", img.mime_type.trim()));
        }

        let tenant = format!("mf_t{}", self.config.tenant_id);
        let cap =
            effective_hybrid_page_byte_cap(&self.config, Some(contract.max_hybrid_page_bytes));
        let expected_adapter = self.expected_hybrid_adapter_fp()?;
        let request = HybridMultimodalCaptureRequest {
            family,
            model,
            tenant_id: tenant.as_str(),
            system_prompt: eff_system_prompt,
            image_data_urls,
            recurrent_quant: self.config.hybrid_disk_recurrent_quant,
            tmax,
            generation_budget,
        };
        self.backend
            .set_expected_hybrid_adapter_fingerprint(Some(expected_adapter));
        let page = self
            .backend
            .capture_multimodal_hybrid_state(&request, cap)?;
        if page.envelope.tmax == 0 {
            return Err(MindfallError::Validation(
                "multimodal hybrid capture returned envelope with tmax == 0".into(),
            ));
        }
        if (page.n_pos as usize) > eff_tok_ceiling {
            return Err(MindfallError::Validation(format!(
                "multimodal hybrid capture n_pos {} exceeds effective hybrid prefix token ceiling {eff_tok_ceiling}",
                page.n_pos
            )));
        }
        let ext = page.multimodal_ext.ok_or_else(|| {
            MindfallError::Validation(
                "multimodal hybrid capture did not return MHSP v3 multimodal extension".into(),
            )
        })?;
        let expanded_fp32_bytes =
            crate::memory_page::hybrid_page_expanded_fp32_bytes(family, &page.bytes)?;
        if page.bytes.len() > cap || expanded_fp32_bytes > cap as u64 {
            return Err(MindfallError::Validation(format!(
                "multimodal hybrid capture page size (wire={} B, expanded_fp32={expanded_fp32_bytes} B) exceeds effective ceiling {cap}",
                page.bytes.len()
            )));
        }
        let effective_tmax = page.envelope.tmax;
        if let (Some(continuation), Some(generation)) = (continuation_tokens, generation_budget) {
            let ceiling = match self.backend.effective_context_window() {
                Some(ctx) => u64::from(effective_tmax).min(u64::try_from(ctx).unwrap_or(u64::MAX)),
                None => u64::from(effective_tmax),
            };
            let total = u64::from(page.n_pos)
                .checked_add(continuation)
                .and_then(|v| v.checked_add(generation))
                .ok_or_else(|| {
                    MindfallError::Validation("multimodal hybrid capture budget overflow".into())
                })?;
            if total > ceiling {
                return Err(MindfallError::Validation(format!(
                    "multimodal hybrid capture budget overflow: {total} > {ceiling}"
                )));
            }
        }

        let latent = if page.envelope.recurrent_quant()? == self.config.hybrid_disk_recurrent_quant
        {
            page.bytes.clone()
        } else {
            crate::memory_page::compress_hybrid_page_for_disk(
                &page.bytes,
                self.config.hybrid_disk_recurrent_quant,
            )?
        };
        let raw = raw_manifest_parts.join("\n").into_bytes();
        let lat_sha = hex_encode(&sha256_bytes(&latent));
        let geometry = crate::memory_page::hybrid_manifest_geometry(family, &latent, page.n_pos)?;
        let first = ordered_revisions[0].clone();
        let policy_generation = self.config.min_policy_generation.max(1);
        let sys_sha =
            crate::memory_page::sha256_bytes_hex(eff_system_prompt.unwrap_or("").as_bytes());
        // Scope multimodal page_ref by principal, policy, system prompt, mmproj, ordered
        // revisions, and latent digest so identical media across tenants, repos, or re-archives
        // never collide in the immutable page store.
        let mut ref_scope = format!(
            "hs_mm:{}:{}:{}:{}:{}:{}:{lat_sha}",
            family.as_str(),
            self.config.tenant_id,
            first.repo_id,
            policy_generation,
            sys_sha,
            resolved_mmproj_fp.as_deref().unwrap_or(""),
        );
        for rev in &ordered_revisions {
            use std::fmt::Write as _;
            let _ = write!(
                ref_scope,
                "|{}:{}:{}:{}:{}",
                rev.memory_id, rev.revision_id, rev.repo_id, rev.lineage_id, rev.content_hash
            );
        }
        let scoped_sha = hex_encode(&sha256_bytes(ref_scope.as_bytes()));
        let page_ref = format!("hs_mm_{}_{}", family.as_str(), &scoped_sha[..32]);
        let mut manifest = crate::memory_page::MemoryPageManifest {
            memory_id: first.memory_id,
            revision_id: first.revision_id,
            parent_id: None,
            lineage_id: first.lineage_id,
            principal_scope: (self.config.tenant_id, first.repo_id),
            policy_generation,
            transaction_generation: if let Some(ref alloc) = self.turn_ids {
                alloc.next_seq()?
            } else {
                self.turn_seq.fetch_add(1, Ordering::Relaxed) + 1
            },
            valid_from_ts: first.valid_from_ts,
            valid_to_ts: first.valid_to_ts,
            content_hash: crate::memory_page::sha256_bytes_hex(&raw),
            source_byte_ranges: vec![(0, raw.len())],
            tokenizer_fingerprint: contract.tokenizer_fingerprint.clone(),
            token_ids: Vec::new(),
            byte_token_map: Vec::new(),
            embedder_fingerprint: self.embedder_fingerprint_label(),
            representation_kind: family.representation_kind().to_string(),
            model_fingerprint: contract.model_fingerprint.clone(),
            adapter_fingerprint: Some(hex_encode(&page.envelope.adapter_fingerprint)),
            layer_set: geometry.layer_set,
            shape: geometry.shape,
            dtype: geometry.dtype,
            quantization: geometry.quantization,
            position_contract: geometry.position_contract,
            payload_reference: page_ref.clone(),
            checksum: crate::memory_page::compute_combined_checksum(&raw, Some(&latent)),
            manifest_hmac_hex: None,
            manifest_schema: Some(crate::memory_page::COMPOSITE_MANIFEST_SCHEMA),
            ordered_revisions,
            prefix_token_sha256: Some(page.prefix_token_sha256.clone()),
            n_pos: Some(page.n_pos),
            tmax: Some(effective_tmax),
            enable_thinking: Some(false),
            separator: Some("\n".to_string()),
            family: Some(family.as_str().to_string()),
            question_sha256: None,
            system_prompt_sha256: Some(sys_sha),
            chunk_spans: Vec::new(),
            rank0_chunk_id: None,
            chunk_layout_unknown: false,
            constituent_memory_ids: Vec::new(),
            captured_token_origin: None,
            media_digest: ext.has_media().then(|| ext.media_digest_hex()),
            mrope_delta: ext.has_canvas_mrope().then_some(ext.mrope_delta),
            mrope_sec: ext.has_canvas_mrope().then_some(ext.mrope_sec),
            next_image_idx: ext.has_media().then_some(ext.next_image_idx),
            mmproj_fingerprint: resolved_mmproj_fp,
        };
        manifest.validate_composite_schema()?;
        crate::memory_page::verify_manifest_and_hybrid_blob(&manifest, &latent)?;
        let publish_ts = self.next_op_ts();
        let publish_snap = self.store.begin_turn_snapshot();
        self.authorize_hybrid_manifest(&page_ref, &manifest, publish_snap.snapshot(), publish_ts)?;
        if let Some(key) = self.config.page_hmac_key.as_ref() {
            manifest.sign_hmac(key.as_bytes())?;
        }
        page_store.stage_and_publish(
            &manifest,
            &crate::memory_page::PagePayload {
                raw_bytes: raw,
                latent_blob: Some(latent),
            },
        )?;
        if let Some(idx) = index {
            idx.insert_page(&manifest);
        }
        Ok(HybridCaptureOutcome::Published {
            page_ref,
            n_pos: page.n_pos,
            ordered_revisions: manifest.ordered_revisions.len(),
        })
    }

    fn retrieve_active_multimodal_revisions(
        &self,
        question: &str,
        snapshot: mongreldb_core::Snapshot,
        frozen_read_ts: i64,
    ) -> Result<Vec<crate::memory_page::OrderedRevision>> {
        if question.trim().is_empty()
            || self.config.tenant_id <= 0
            || self.config.default_repo_id <= 0
        {
            return Ok(Vec::new());
        }
        let repo_filter = match self.config.allowed_repos.as_ref() {
            Some(set) if set.is_empty() => return Ok(Vec::new()),
            Some(set) if set.len() == 1 => set.iter().next().copied(),
            Some(_) => None,
            None => Some(self.config.default_repo_id),
        };
        let retrieval_query = extract_last_user_query_for_retrieval(question);
        let dense = self.embedder.as_ref().and_then(|p| {
            let ctrl = ExecutionControl::new(None);
            p.embed(EmbeddingRequest {
                texts: &[retrieval_query],
                control: &ctrl,
                trace_id: "mindfall-multimodal-hybrid-select",
            })
            .ok()
            .and_then(|r| r.vectors.into_iter().next())
        });
        let sparse = encode_query_sparse_terms(retrieval_query, 2.5);
        let weights = self.config.hybrid_search.resolve_weights(
            self.config.use_bm25,
            retrieval_query,
            &[],
        )?;
        let req = MindfallSearch {
            tenant_id: self.config.tenant_id,
            repo_id: repo_filter,
            as_of_ts: Some(frozen_read_ts),
            symbol_prefix: None,
            use_fm_for_symbol_prefix: false,
            content_contains: None,
            dense_query: dense.clone(),
            sparse_query: Some(sparse),
            bm25_query: (self.config.use_bm25
                && weights.bm25 > 0.0
                && !retrieval_query.trim().is_empty())
            .then(|| retrieval_query.to_string()),
            minhash_members: None,
            rerank_exact_vector: dense.is_some(),
            rerank_metric: VectorMetric::Cosine,
            rerank_weight: 1.0,
            fusion_constant: 60,
            limit: self.config.candidate_k.max(32),
            candidate_k: self.config.candidate_k.max(64),
        };
        let hits = self.store.search_with_records_weighted_at_kind(
            &req,
            weights,
            Some(snapshot),
            Some("multimodal_evidence"),
        )?;
        let mut seen = HashSet::new();
        let mut revs = Vec::new();
        for (rec, _row_id, _score) in hits {
            if rec.tenant_id != self.config.tenant_id
                || rec.state != "active"
                || rec.memory_kind != "multimodal_evidence"
            {
                continue;
            }
            let repo_ok = match self.config.allowed_repos.as_ref() {
                Some(set) => set.contains(&rec.repo_id),
                None => rec.repo_id == self.config.default_repo_id,
            };
            if !repo_ok || !seen.insert(rec.id) {
                continue;
            }
            revs.push(crate::memory_page::OrderedRevision {
                memory_id: rec.id,
                revision_id: rec.id,
                lineage_id: rec.origin_lineage_id,
                content_hash: crate::memory_page::sha256_bytes_hex(rec.content.as_bytes()),
                valid_from_ts: rec.valid_from_ts,
                valid_to_ts: rec.valid_to_ts,
                repo_id: rec.repo_id,
            });
        }
        Ok(revs)
    }

    fn authorize_multimodal_hybrid_manifest(
        &self,
        page_ref: &str,
        manifest: &crate::memory_page::MemoryPageManifest,
        snapshot: mongreldb_core::Snapshot,
        frozen_read_ts: i64,
    ) -> Result<()> {
        self.authorize_hybrid_manifest(page_ref, manifest, snapshot, frozen_read_ts)?;
        for rev in &manifest.ordered_revisions {
            let rec = self
                .store
                .get_memory_at(rev.memory_id, Some(snapshot))?
                .ok_or_else(|| {
                    MindfallError::Authorization(format!(
                        "multimodal page {page_ref} memory_id={} missing at turn snapshot",
                        rev.memory_id
                    ))
                })?;
            if rec.memory_kind != "multimodal_evidence" {
                return Err(MindfallError::Authorization(format!(
                    "multimodal page {page_ref} constituent memory_id={} has memory_kind '{}' (expected 'multimodal_evidence')",
                    rev.memory_id, rec.memory_kind
                )));
            }
        }
        Ok(())
    }

    /// Execute one Arm E multimodal turn: retrieve active `multimodal_evidence` from `MongrelDB`,
    /// resolve its `MHSP v3` page via the v2 catalog, verify snapshot authorization and
    /// `kv_invalidation_outbox`, load or renew resident lease, and drive TriPi in suffix-only
    /// mode (`hybrid_state_suffix_mode: true` + `hybrid_state_media_digest` pin).
    pub fn run_multimodal_turn_with_hybrid_state(
        &mut self,
        question: &str,
        expected_media_digest: Option<&str>,
        mmproj_fingerprint: Option<&str>,
    ) -> Result<MultimodalHybridTurnOutcome> {
        struct MultimodalTurnBackendGuard<'a, B: LlamaBackend> {
            rt: &'a mut MindfallRuntime<B>,
            prev_max_tokens_override: Option<usize>,
        }
        impl<B: LlamaBackend> Drop for MultimodalTurnBackendGuard<'_, B> {
            fn drop(&mut self) {
                self.rt
                    .backend
                    .set_max_tokens_per_step(self.prev_max_tokens_override);
                self.rt.backend.clear_hybrid_state();
            }
        }
        let prev_max_tokens_override = self.backend.raw_max_tokens_per_step_override();
        let guard = MultimodalTurnBackendGuard {
            rt: self,
            prev_max_tokens_override,
        };
        guard.rt.run_multimodal_turn_with_hybrid_state_inner(
            question,
            None,
            expected_media_digest,
            mmproj_fingerprint,
            prev_max_tokens_override,
        )
    }

    /// Explicit-revision variant of [`Self::run_multimodal_turn_with_hybrid_state`] for known
    /// single- or multi-image `multimodal_evidence` bundles (`[imgA]` or `[imgA, imgB]`).
    pub fn run_multimodal_turn_with_hybrid_state_for_memories(
        &mut self,
        question: &str,
        memory_ids: &[i64],
        expected_media_digest: Option<&str>,
        mmproj_fingerprint: Option<&str>,
    ) -> Result<MultimodalHybridTurnOutcome> {
        if memory_ids.is_empty() {
            return Err(MindfallError::Validation(
                "run_multimodal_turn_with_hybrid_state_for_memories requires at least one memory_id"
                    .into(),
            ));
        }
        struct MultimodalTurnBackendGuard<'a, B: LlamaBackend> {
            rt: &'a mut MindfallRuntime<B>,
            prev_max_tokens_override: Option<usize>,
        }
        impl<B: LlamaBackend> Drop for MultimodalTurnBackendGuard<'_, B> {
            fn drop(&mut self) {
                self.rt
                    .backend
                    .set_max_tokens_per_step(self.prev_max_tokens_override);
                self.rt.backend.clear_hybrid_state();
            }
        }
        let prev_max_tokens_override = self.backend.raw_max_tokens_per_step_override();
        let guard = MultimodalTurnBackendGuard {
            rt: self,
            prev_max_tokens_override,
        };
        guard.rt.run_multimodal_turn_with_hybrid_state_inner(
            question,
            Some(memory_ids),
            expected_media_digest,
            mmproj_fingerprint,
            prev_max_tokens_override,
        )
    }

    fn run_multimodal_turn_with_hybrid_state_inner(
        &mut self,
        question: &str,
        explicit_memory_ids: Option<&[i64]>,
        expected_media_digest: Option<&str>,
        mmproj_fingerprint: Option<&str>,
        _prev_max_tokens_override: Option<usize>,
    ) -> Result<MultimodalHybridTurnOutcome> {
        if question.trim().is_empty() {
            return Err(MindfallError::Validation(
                "multimodal hybrid turn question must be non-empty".into(),
            ));
        }
        self.backend.ensure_capabilities_discovered();
        let family = self.hybrid_turn_family()?;
        if family != HybridFamily::Qwen4 {
            return Err(MindfallError::Validation(
                "multimodal MHSP v3 turns require Qwen4 hybrid-state family".into(),
            ));
        }
        let contract = self
            .backend
            .hybrid_serving_contract()
            .cloned()
            .ok_or_else(|| {
                MindfallError::Validation(
                    "multimodal hybrid-state turns require a loaded --family-contract".into(),
                )
            })?;
        let Some(page_store) = self.kv_page_store.clone() else {
            return Err(MindfallError::Validation(
                "multimodal hybrid-state turns require a --kv-page-dir backed MemoryPageStore"
                    .into(),
            ));
        };

        let explicit_target = self.kv_page_ref.clone();
        let frozen_read_ts = self.next_op_ts();
        let snap = self.store.begin_turn_snapshot();
        let t_ret = std::time::Instant::now();
        let target_revisions: Option<Vec<crate::memory_page::OrderedRevision>> = if let Some(mids) =
            explicit_memory_ids
        {
            let authorized_repos: HashSet<i64> = match self.config.allowed_repos.as_ref() {
                Some(set) => set.clone(),
                None => HashSet::from([self.config.default_repo_id]),
            };
            let mut revs = Vec::with_capacity(mids.len());
            for &mid in mids {
                let Some(rec) = self.store.get_memory_at(mid, Some(snap.snapshot()))? else {
                    if let Some(ref target) = explicit_target {
                        return Err(MindfallError::Validation(format!(
                            "explicit --kv-page '{target}' cannot be restored: multimodal evidence memory_id={mid} missing or hidden at turn snapshot"
                        )));
                    }
                    return Ok(MultimodalHybridTurnOutcome::CacheMiss {
                            desired_evidence_ids: mids.to_vec(),
                            retrieval_ms: t_ret.elapsed().as_secs_f64() * 1000.0,
                            page_resolution_ms: 0.0,
                            reason: format!(
                                "multimodal evidence memory_id={mid} missing or hidden at turn snapshot"
                            ),
                        });
                };
                if rec.tenant_id != self.config.tenant_id
                    || !authorized_repos.contains(&rec.repo_id)
                    || rec.state != "active"
                    || rec.memory_kind != "multimodal_evidence"
                {
                    if let Some(ref target) = explicit_target {
                        return Err(MindfallError::Authorization(format!(
                            "explicit --kv-page '{target}' cannot be restored: multimodal evidence memory_id={mid} is inactive, superseded, or unauthorized"
                        )));
                    }
                    return Ok(MultimodalHybridTurnOutcome::CacheMiss {
                            desired_evidence_ids: mids.to_vec(),
                            retrieval_ms: t_ret.elapsed().as_secs_f64() * 1000.0,
                            page_resolution_ms: 0.0,
                            reason: format!(
                                "multimodal evidence memory_id={mid} is inactive, superseded, or unauthorized"
                            ),
                        });
                }
                revs.push(crate::memory_page::OrderedRevision {
                    memory_id: rec.id,
                    revision_id: rec.id,
                    lineage_id: rec.origin_lineage_id,
                    content_hash: crate::memory_page::sha256_bytes_hex(rec.content.as_bytes()),
                    valid_from_ts: rec.valid_from_ts,
                    valid_to_ts: rec.valid_to_ts,
                    repo_id: rec.repo_id,
                });
            }
            Some(revs)
        } else if expected_media_digest.is_some() {
            None
        } else {
            let hits = self.retrieve_active_multimodal_revisions(
                question,
                snap.snapshot(),
                frozen_read_ts,
            )?;
            if hits.is_empty() {
                if let Some(ref target) = explicit_target {
                    return Err(MindfallError::Validation(format!(
                        "explicit --kv-page '{target}' cannot be restored: no active multimodal_evidence hits matched query"
                    )));
                }
                return Ok(MultimodalHybridTurnOutcome::CacheMiss {
                    desired_evidence_ids: Vec::new(),
                    retrieval_ms: t_ret.elapsed().as_secs_f64() * 1000.0,
                    page_resolution_ms: 0.0,
                    reason: "no active multimodal_evidence hits matched query".into(),
                });
            }
            // Match the top-ranked active multimodal evidence record deterministically so a
            // superseded/changed winning image never falls through to an unrelated image.
            Some(vec![hits[0].clone()])
        };
        let retrieval_ms = t_ret.elapsed().as_secs_f64() * 1000.0;
        let desired_evidence_ids: Vec<i64> = target_revisions
            .as_ref()
            .map(|revs| revs.iter().map(|r| r.memory_id).collect())
            .unwrap_or_default();

        let sys_sha = crate::memory_page::sha256_bytes_hex(
            contract.system_prompt.as_deref().unwrap_or("").as_bytes(),
        );
        let expected_adapter = self.expected_hybrid_adapter_fp()?;
        let tenant = format!("mf_t{}", self.config.tenant_id);
        let t_res = std::time::Instant::now();
        let (cand_counts, matched, eff_cap, eff_tok_ceiling) = self
            .select_multimodal_hybrid_page_manifest_candidates(
                family,
                target_revisions.as_deref(),
                expected_media_digest,
                mmproj_fingerprint,
                &sys_sha,
                &page_store,
            )?;
        if matched.is_empty() {
            if let Some(ref target) = explicit_target {
                return Err(MindfallError::Validation(format!(
                    "explicit --kv-page '{target}' did not match multimodal catalog selection"
                )));
            }
            return Ok(MultimodalHybridTurnOutcome::CacheMiss {
                desired_evidence_ids,
                retrieval_ms,
                page_resolution_ms: t_res.elapsed().as_secs_f64() * 1000.0,
                reason: "no eligible MHSP v3 page matched catalog selection".into(),
            });
        }

        let _active_turn_guard = self.async_page_compiler.as_ref().map(|s| s.enter_turn());
        let explicit_target = explicit_target.is_some();
        let mut resolved: Option<(String, String, Vec<i64>, f64)> = None;
        for (cand_ref, cand_manifest) in matched {
            if let Some(key) = self.config.page_hmac_key.as_ref().map(|k| k.as_bytes()) {
                if let Err(err) = cand_manifest.verify_hmac(key) {
                    if explicit_target {
                        return Err(err);
                    }
                    continue;
                }
            }
            if let Err(err) = self.authorize_multimodal_hybrid_manifest(
                &cand_ref,
                &cand_manifest,
                snap.snapshot(),
                frozen_read_ts,
            ) {
                if explicit_target {
                    return Err(err);
                }
                continue;
            }
            let page_adapter = match cand_manifest.adapter_fingerprint.as_deref() {
                Some(fp) => hex_decode_32(fp).ok_or_else(|| {
                    MindfallError::Validation(format!(
                        "hybrid page {cand_ref} adapter_fingerprint is not a 64-character hex SHA-256"
                    ))
                })?,
                None => [0u8; HYBRID_FINGERPRINT_BYTES],
            };
            if page_adapter != expected_adapter {
                if explicit_target {
                    return Err(MindfallError::Authorization(format!(
                        "hybrid page {cand_ref} adapter_fingerprint does not match the loaded adapter"
                    )));
                }
                continue;
            }
            let Some(cand_media_digest) = cand_manifest.media_digest.clone() else {
                continue;
            };
            self.backend
                .set_expected_hybrid_adapter_fingerprint(Some(expected_adapter));

            if self.backend.keep_hybrid_resident() {
                let cand_manifest_digest: [u8; 32] = {
                    let raw_man = serde_json::to_vec(&cand_manifest)?;
                    let h = sha256_bytes(&raw_man);
                    let mut arr = [0u8; 32];
                    arr.copy_from_slice(&h);
                    arr
                };
                let probed = self.backend.probe_resident_hybrid_state(
                    family,
                    &cand_ref,
                    &cand_manifest_digest,
                    &tenant,
                    None,
                )?;
                if let Some(HybridLoadOutcome::Stored { n_pos }) = probed {
                    if (n_pos as usize) > eff_tok_ceiling {
                        self.backend.clear_hybrid_state();
                        return Err(MindfallError::Validation(format!(
                            "loaded MHSP v3 page {cand_ref} n_pos {n_pos} exceeds effective hybrid prefix token ceiling {eff_tok_ceiling}"
                        )));
                    }
                    let res_ms = t_res.elapsed().as_secs_f64() * 1000.0;
                    let ev_ids = cand_manifest
                        .ordered_revisions
                        .iter()
                        .map(|r| r.memory_id)
                        .collect();
                    resolved = Some((cand_ref, cand_media_digest, ev_ids, res_ms));
                    break;
                }
            }

            let Some(selection) = self.load_verified_hybrid_selection_with_caps(
                family,
                cand_ref,
                cand_counts,
                &page_store,
                eff_cap,
                eff_tok_ceiling,
                explicit_target,
                true,
            )?
            else {
                continue;
            };
            if let Err(err) = self.authorize_multimodal_hybrid_manifest(
                &selection.page_ref,
                &selection.manifest,
                snap.snapshot(),
                frozen_read_ts,
            ) {
                if explicit_target {
                    return Err(err);
                }
                continue;
            }
            let verified_media_digest =
                selection.manifest.media_digest.clone().ok_or_else(|| {
                    MindfallError::Validation(format!(
                        "verified page {} missing multimodal media_digest",
                        selection.page_ref
                    ))
                })?;
            let verified_manifest_digest: [u8; 32] = {
                let raw_man = serde_json::to_vec(&selection.manifest)?;
                let h = sha256_bytes(&raw_man);
                let mut arr = [0u8; 32];
                arr.copy_from_slice(&h);
                arr
            };
            let res_ms = t_res.elapsed().as_secs_f64() * 1000.0;
            match self
                .backend
                .load_hybrid_state(family, &selection.latent_bytes, &tenant, None)?
            {
                HybridLoadOutcome::Stored { n_pos } => {
                    if (n_pos as usize) > eff_tok_ceiling {
                        self.backend.clear_hybrid_state();
                        return Err(MindfallError::Validation(format!(
                            "loaded MHSP v3 page {} n_pos {n_pos} exceeds effective hybrid prefix token ceiling {eff_tok_ceiling}",
                            selection.page_ref
                        )));
                    }
                    if self.backend.keep_hybrid_resident() {
                        self.backend.record_resident_hybrid_page(
                            family,
                            &selection.page_ref,
                            &verified_manifest_digest,
                            &tenant,
                        );
                    }
                }
                HybridLoadOutcome::CacheFull => {
                    self.backend.clear_hybrid_state();
                    return Ok(MultimodalHybridTurnOutcome::CacheMiss {
                        desired_evidence_ids,
                        retrieval_ms,
                        page_resolution_ms: res_ms,
                        reason: "tripi hybrid cache full (HTTP 507) after resident eviction".into(),
                    });
                }
            }
            let ev_ids = selection
                .manifest
                .ordered_revisions
                .iter()
                .map(|r| r.memory_id)
                .collect();
            resolved = Some((selection.page_ref, verified_media_digest, ev_ids, res_ms));
            break;
        }

        let Some((page_ref, media_digest, selected_evidence_ids, page_resolution_ms)) = resolved
        else {
            return Ok(MultimodalHybridTurnOutcome::CacheMiss {
                desired_evidence_ids,
                retrieval_ms,
                page_resolution_ms: t_res.elapsed().as_secs_f64() * 1000.0,
                reason: "all candidate MHSP v3 pages failed authorization or verification".into(),
            });
        };

        // The pre-user prefix must mirror `capture_multimodal_hybrid_state_impl` exactly:
        // tripi-server re-renders the system prompt and chat template prefix and rejects the
        // suffix-only restore unless those tokens match the captured MHSP v3 page. The page
        // was selected by `sys_sha` of this same `contract.system_prompt`, and an empty system
        // prompt is treated as absent on both sides because `sys_sha` cannot tell them apart.
        let mut suffix_messages = Vec::with_capacity(2);
        if let Some(sys) = contract.system_prompt.as_deref().filter(|s| !s.is_empty()) {
            suffix_messages.push(serde_json::json!({"role": "system", "content": sys}));
        }
        suffix_messages.push(serde_json::json!({
            "role": "user",
            "content": question,
        }));
        self.backend.set_tenant_id(tenant.clone());
        self.backend
            .stage_multimodal_hybrid_restore(&tenant, suffix_messages, &media_digest)?;
        let eff_max_tokens = self
            .backend
            .effective_max_tokens_per_step()
            .map(|b| b.min(self.config.max_tokens))
            .unwrap_or(self.config.max_tokens);
        self.backend.set_max_tokens_per_step(Some(eff_max_tokens));
        self.backend.begin_hybrid_generation()?;

        let mut answer = String::new();
        let mut sampled_steps = 0usize;
        let mut failure: Option<MindfallError> = None;
        let max_sample_steps = max_sample_steps_for_backend(&self.backend, eff_max_tokens);
        loop {
            if sampled_steps >= max_sample_steps {
                break;
            }
            match self.backend.sample_next_token() {
                Ok(Some(token)) => {
                    let piece = self.backend.detokenize(token)?;
                    answer.push_str(&piece);
                    sampled_steps += 1;
                    if answer.contains("<mem_query") || answer.contains("<mem_load") {
                        failure = Some(MindfallError::Validation(
                            "model emitted <mem_query>/<mem_load> during a multimodal hybrid-state turn: failing closed"
                                .into(),
                        ));
                        break;
                    }
                }
                Ok(None) => break,
                Err(e) => {
                    failure = Some(e);
                    break;
                }
            }
        }
        if let Some(e) = failure {
            return Err(e);
        }
        let truncated_by_safety_cap = max_sample_steps > 0
            && sampled_steps >= max_sample_steps
            && self.backend.has_buffered_tokens();
        let tokens_generated =
            resolved_tokens_generated(&self.backend, max_sample_steps, sampled_steps, 0, &answer);
        let backend_injection_confirmation = match self.backend.confirmed_hybrid_state_restore() {
            Some(true) => BackendInjectionConfirmation::Confirmed,
            Some(false) => BackendInjectionConfirmation::Denied,
            None => BackendInjectionConfirmation::Unknown,
        };
        if backend_injection_confirmation != BackendInjectionConfirmation::Confirmed {
            return Err(MindfallError::Runtime(format!(
                "multimodal suffix-only restore for page '{page_ref}' was not confirmed by backend (confirmation={backend_injection_confirmation:?}): failing closed"
            )));
        }
        let execution_route = Some(ExecutionRoute::LatentKvInjection);
        let kv_telemetry = self.backend.last_kv_turn_telemetry().map(|mut t| {
            t.retrieval_ms = Some(retrieval_ms);
            t.page_resolution_ms = Some(page_resolution_ms);
            t
        });
        let final_desired = if desired_evidence_ids.is_empty() {
            selected_evidence_ids.clone()
        } else {
            desired_evidence_ids
        };
        self.advance_session_hybrid_branch_turn();
        Ok(MultimodalHybridTurnOutcome::Restored(Box::new(
            RuntimeTurnOutput {
                full_transcript: answer.clone(),
                final_answer: sanitize_final_answer(&answer),
                events: Vec::new(),
                tokens_generated,
                kv_tokens_ingested: 0,
                final_kv_position: self.backend.kv_position(),
                verification: None,
                citation_trie_audit: None,
                execution_route,
                recommended_route: None,
                attribution_audit: None,
                pipeline_overlap: None,
                alias_map: BTreeMap::new(),
                kv_telemetry,
                kv_attn_sculpt: None,
                async_page_compile: self.async_page_compiler.as_ref().map(|s| s.telemetry()),
                backend_injection_confirmation,
                injected_page_ref: Some(page_ref),
                injected_page_format: Some(
                    crate::async_page_compile::CompiledPageFormat::from_hybrid_family(family)
                        .as_str()
                        .to_string(),
                ),
                desired_evidence_ids: final_desired,
                selected_evidence_ids,
                partial_page_hit: false,
                finish_reason: if truncated_by_safety_cap {
                    "length".to_string()
                } else {
                    self.backend
                        .last_finish_reason()
                        .unwrap_or("stop")
                        .to_string()
                },
            },
        )))
    }
}
#[cfg(test)]
mod hybrid_state_transport_tests {
    use super::*;

    fn envelope_body(family: HybridFamily, n_pos: u32, prefix: [u8; 32]) -> Vec<u8> {
        let env = HybridEnvelope::new(
            family,
            n_pos,
            8192,
            [0x11u8; 32],
            [0x22u8; 32],
            [0u8; 32],
            prefix,
        );
        let mut out = Vec::new();
        env.encode_into(&mut out).expect("envelope encodes");
        out
    }

    fn capture_headers(
        family: HybridFamily,
        body: &[u8],
        n_pos: u32,
        prefix: [u8; 32],
    ) -> Vec<(String, String)> {
        vec![
            ("content-length".to_string(), body.len().to_string()),
            (
                "x-tripi-hybrid-family".to_string(),
                family.route_segment().to_string(),
            ),
            (
                "x-tripi-hybrid-model".to_string(),
                "served-model".to_string(),
            ),
            (
                "x-tripi-hybrid-sha256".to_string(),
                hex_encode(&sha256_bytes(body)),
            ),
            ("x-tripi-hybrid-n-pos".to_string(), n_pos.to_string()),
            (
                "x-tripi-hybrid-prefix-sha256".to_string(),
                hex_encode(&prefix),
            ),
        ]
    }

    #[test]
    fn hybrid_state_capture_response_verifies_headers_and_envelope() {
        let body = envelope_body(HybridFamily::Cascade, 96, [0xabu8; 32]);
        let headers = capture_headers(HybridFamily::Cascade, &body, 96, [0xabu8; 32]);
        let page = parse_hybrid_capture_response(
            HybridFamily::Cascade,
            200,
            "200 OK",
            &headers,
            &body,
            MAX_HYBRID_PAGE_BYTES,
        )
        .expect("valid capture response");
        assert_eq!(page.family, HybridFamily::Cascade);
        assert_eq!(page.n_pos, 96);
        assert_eq!(page.model, "served-model");
        assert_eq!(page.bytes.len(), body.len());
    }

    #[test]
    fn hybrid_state_capture_response_fails_closed_on_cap_length_and_headers() {
        let body = envelope_body(HybridFamily::Qwen4, 64, [0x5au8; 32]);
        let headers = capture_headers(HybridFamily::Qwen4, &body, 64, [0x5au8; 32]);

        // Oversized relative to the configured cap.
        assert!(parse_hybrid_capture_response(
            HybridFamily::Qwen4,
            200,
            "200 OK",
            &headers,
            &body,
            body.len() - 1
        )
        .is_err());

        // Missing Content-Length.
        let mut no_len = headers.clone();
        no_len.retain(|(k, _)| k != "content-length");
        assert!(parse_hybrid_capture_response(
            HybridFamily::Qwen4,
            200,
            "200 OK",
            &no_len,
            &body,
            MAX_HYBRID_PAGE_BYTES
        )
        .is_err());

        // Content-Length disagreeing with the body.
        let mut bad_len = headers.clone();
        bad_len[0].1 = (body.len() + 1).to_string();
        assert!(parse_hybrid_capture_response(
            HybridFamily::Qwen4,
            200,
            "200 OK",
            &bad_len,
            &body,
            MAX_HYBRID_PAGE_BYTES
        )
        .is_err());

        // Every required hybrid header must be present.
        for required in HYBRID_CAPTURE_REQUIRED_HEADERS {
            let mut missing = headers.clone();
            missing.retain(|(k, _)| k != required);
            assert!(
                parse_hybrid_capture_response(
                    HybridFamily::Qwen4,
                    200,
                    "200 OK",
                    &missing,
                    &body,
                    MAX_HYBRID_PAGE_BYTES
                )
                .is_err(),
                "missing header '{required}' must fail closed"
            );
        }

        // Mismatched SHA-256, n_pos, prefix hash, and family all fail closed.
        let mutate = |key: &str, value: &str| -> Vec<(String, String)> {
            headers
                .iter()
                .map(|(k, v)| {
                    if k == key {
                        (k.clone(), value.to_string())
                    } else {
                        (k.clone(), v.clone())
                    }
                })
                .collect()
        };

        let bad_sha = mutate("x-tripi-hybrid-sha256", &"00".repeat(32));
        assert!(parse_hybrid_capture_response(
            HybridFamily::Qwen4,
            200,
            "200 OK",
            &bad_sha,
            &body,
            MAX_HYBRID_PAGE_BYTES
        )
        .is_err());

        let bad_pos = mutate("x-tripi-hybrid-n-pos", "65");
        assert!(parse_hybrid_capture_response(
            HybridFamily::Qwen4,
            200,
            "200 OK",
            &bad_pos,
            &body,
            MAX_HYBRID_PAGE_BYTES
        )
        .is_err());

        let bad_prefix = mutate("x-tripi-hybrid-prefix-sha256", &hex_encode(&[0x01u8; 32]));
        assert!(parse_hybrid_capture_response(
            HybridFamily::Qwen4,
            200,
            "200 OK",
            &bad_prefix,
            &body,
            MAX_HYBRID_PAGE_BYTES
        )
        .is_err());

        assert!(parse_hybrid_capture_response(
            HybridFamily::Cascade,
            200,
            "200 OK",
            &headers,
            &body,
            MAX_HYBRID_PAGE_BYTES
        )
        .is_err());
    }

    #[test]
    fn hybrid_state_load_response_maps_507_and_fails_closed_on_400_409() {
        let handle = hybrid_page_handle(b"page-bytes");
        validate_hybrid_handle(&handle).expect("derived handle is valid");
        let sha = hex_encode(&sha256_bytes(b"page-bytes"));

        assert_eq!(
            parse_hybrid_load_response(&handle, &sha, 507, "507 Insufficient Storage", b"")
                .expect("507 maps to cache full"),
            HybridLoadOutcome::CacheFull
        );
        assert!(
            parse_hybrid_load_response(&handle, &sha, 400, "400 Bad Request", b"cross-family")
                .is_err()
        );
        assert!(parse_hybrid_load_response(
            &handle,
            &sha,
            409,
            "409 Conflict",
            b"handle collision"
        )
        .is_err());

        let ok_body = serde_json::json!({
            "stored": true,
            "page_handle": handle,
            "sha256": sha,
            "n_pos": 128,
        })
        .to_string();
        assert_eq!(
            parse_hybrid_load_response(&handle, &sha, 200, "200 OK", ok_body.as_bytes())
                .expect("stored load"),
            HybridLoadOutcome::Stored { n_pos: 128 }
        );

        let wrong_sha = serde_json::json!({
            "stored": true,
            "page_handle": handle,
            "sha256": "00".repeat(32),
            "n_pos": 128,
        })
        .to_string();
        assert!(
            parse_hybrid_load_response(&handle, &sha, 200, "200 OK", wrong_sha.as_bytes()).is_err()
        );
    }

    #[test]
    fn hybrid_state_separator_handle_and_tenant_guards() {
        assert!(validate_hybrid_separator("\u{241f}SPLIT", "evidence", "question").is_ok());
        assert!(validate_hybrid_separator("", "evidence", "question").is_err());
        assert!(validate_hybrid_separator("\n\n", "evidence", "question").is_err());
        assert!(validate_hybrid_separator("SEP", "evidence SEP here", "question").is_err());
        assert!(validate_hybrid_separator("SEP", "evidence", "question SEP").is_err());

        assert!(validate_hybrid_handle("hs_0123456789abcdef").is_ok());
        assert!(validate_hybrid_handle("").is_err());
        assert!(validate_hybrid_handle(&"a".repeat(65)).is_err());
        assert!(validate_hybrid_handle("bad handle").is_err());

        assert!(validate_hybrid_tenant("mf_t7").is_ok());
        assert!(validate_hybrid_tenant("tenant7").is_err());
        assert!(validate_hybrid_tenant("mf_t").is_err());

        assert_eq!(
            hybrid_family_for_arch("nemotron_h_moe"),
            Some(HybridFamily::Cascade)
        );
        assert_eq!(
            hybrid_family_for_arch("nemotron_h"),
            Some(HybridFamily::Cascade)
        );
        assert_eq!(
            hybrid_family_for_arch("qwen4exp"),
            Some(HybridFamily::Qwen4)
        );
        assert_eq!(
            hybrid_family_for_arch("qwen4_moe"),
            Some(HybridFamily::Qwen4)
        );
        assert_eq!(hybrid_family_for_arch("qwen35"), Some(HybridFamily::Qwen4));
        assert_eq!(
            hybrid_family_for_arch("qwen35moe"),
            Some(HybridFamily::Qwen4)
        );
        assert_eq!(hybrid_family_for_arch("qwen4"), None);
        assert_eq!(hybrid_family_for_arch("gemma4"), None);
    }

    #[test]
    fn hybrid_state_reader_enforces_configured_cap() {
        let body = vec![7u8; 4096];
        let mut cursor = std::io::Cursor::new(body.clone());
        assert_eq!(
            read_bounded_hybrid_http_response(&mut cursor, MAX_HYBRID_PAGE_BYTES)
                .expect("within cap"),
            body
        );
        // A response larger than cap + header slack fails closed in the reader itself.
        let oversized = vec![7u8; HYBRID_RESPONSE_HEADER_SLACK + 4096];
        let mut cursor = std::io::Cursor::new(oversized);
        assert!(read_bounded_hybrid_http_response(&mut cursor, 1024).is_err());
    }

    #[test]
    fn m1_capture_request_serializes_generation_budget_and_checked_add_overflow() {
        let req = HybridCaptureRequest {
            family: HybridFamily::Cascade,
            model: Some("cascade-3"),
            tenant_id: "mf_t1",
            system_prompt: Some("sys"),
            packed_evidence: "ev",
            separator: "\u{241f}SEP",
            question: "q",
            tmax: 4096,
            generation_budget: Some(64),
        };
        assert_eq!(req.generation_budget, Some(64));
        // Checked overflow mirrors capture_and_publish_hybrid_page budget check.
        let n_pos = 10u32;
        let cont = u64::MAX - 5;
        let gen = 16u64;
        assert!(u64::from(n_pos)
            .checked_add(cont)
            .and_then(|v| v.checked_add(gen))
            .is_none());
    }

    #[test]
    fn http_chunked_transfer_encoding_decodes_and_rejects_malformed() {
        assert!(headers_have_chunked_transfer_encoding(
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip, CHUNKED\r\n"
        ));
        assert!(!headers_have_chunked_transfer_encoding(
            "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n"
        ));

        let raw_chunked = concat!(
            "HTTP/1.1 200 OK\r\n",
            "Content-Type: application/json\r\n",
            "Transfer-Encoding: chunked\r\n\r\n",
            "a;ext=1\r\n{\"ok\":true\r\n",
            "9\r\n,\"val\":42\r\n",
            "1\r\n}\r\n",
            "0\r\n",
            "X-Trailer: done\r\n\r\n"
        );
        let (_hdr, body) = split_and_decode_http_body(raw_chunked.as_bytes()).unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(parsed["ok"], serde_json::json!(true));
        assert_eq!(parsed["val"], serde_json::json!(42));

        // Non-chunked response passes through verbatim.
        let raw_plain = b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\n{\"a\":123}";
        let (_hdr2, body2) = split_and_decode_http_body(raw_plain).unwrap();
        assert_eq!(body2, b"{\"a\":123}");

        // Truncated / malformed chunked responses fail closed.
        let bad_trunc = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nabc";
        assert!(split_and_decode_http_body(bad_trunc).is_err());
        let bad_hex = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nZZ\r\nab\r\n0\r\n\r\n";
        assert!(split_and_decode_http_body(bad_hex).is_err());
        let missing_zero = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nhi\r\n";
        assert!(split_and_decode_http_body(missing_zero).is_err());
        // Crafted near-usize::MAX chunk lengths must fail closed without overflow panic.
        for delta in [0usize, 1, 2, 18] {
            let crafted_len = usize::MAX - delta;
            let crafted = format!(
                "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{crafted_len:x}\r\nabc"
            );
            assert!(
                split_and_decode_http_body(crafted.as_bytes()).is_err(),
                "near-usize::MAX chunk length (delta={delta}) must fail closed"
            );
        }
    }

    #[test]
    fn max_sample_steps_and_turn_budget_distinguish_char_stream_vs_token_backends() {
        let scripted = ScriptedLlamaBackend::from_script("hello");
        assert!(!scripted.sample_steps_are_utf8_chars());
        assert_eq!(max_sample_steps_for_backend(&scripted, 0), 0);
        assert_eq!(max_sample_steps_for_backend(&scripted, 96), 96);
        assert_eq!(max_sample_steps_for_backend(&scripted, 16_384), 16_384);

        let mut tripi = TriPiBackend::new(TriPiConfig {
            mode: TriPiMode::Server {
                host: "127.0.0.1".into(),
                port: 1,
                model_name: String::new(),
            },
            server_endpoint: TriPiServerEndpoint::ChatCompletions,
            system_prompt: None,
            pin_prefix: false,
            conversation_id: None,
            drafter_path: None,
            drafter_k: None,
            mmproj_path: None,
            image_path: None,
            npu_cache_path: None,
            profile: None,
            max_tokens_per_step: 512,
            repeat_penalty: None,
            effective_context_window: None,
            extra_cli_args: Vec::new(),
        });
        assert!(tripi.sample_steps_are_utf8_chars());
        assert_eq!(max_sample_steps_for_backend(&tripi, 0), 0);
        assert_eq!(
            max_sample_steps_for_backend(&tripi, 96),
            96 * MAX_UTF8_CHARS_PER_MODEL_TOKEN
        );
        assert_eq!(
            max_sample_steps_for_backend(&tripi, usize::MAX),
            MAX_HTTP_RESPONSE_BYTES as usize
        );

        // No override, no runtime turn cap -> per-step config cap.
        assert_eq!(tripi.effective_request_max_tokens(), 512);
        assert!(!tripi.has_cumulative_turn_budget());

        // Runtime turn cap smaller than step cap clamps request max_tokens and tracks budget.
        tripi.set_turn_token_budget(Some(96));
        assert_eq!(tripi.raw_turn_token_budget(), Some(96));
        assert!(tripi.has_cumulative_turn_budget());
        assert_eq!(tripi.effective_request_max_tokens(), 96);
        assert_eq!(tripi.remaining_generation_budget(), Some(96));
        tripi.charge_budget_tokens(Some(30), "thirty tokens");
        assert_eq!(tripi.effective_request_max_tokens(), 66);

        // Large runtime turn cap (default 16_384) preserves full per-step cap across hops.
        tripi.set_turn_token_budget(Some(16_384));
        assert_eq!(tripi.effective_request_max_tokens(), 512);

        // Fresh turn installed without reset_kv() starts from current budget baseline,
        // and save/restore preserves any outer (budget, baseline) verbatim.
        tripi.accum_budget_tokens = 96;
        tripi.set_turn_token_budget(Some(96));
        assert_eq!(tripi.effective_request_max_tokens(), 96);
        tripi.accum_budget_tokens = 126; // +30 tokens in outer turn
        assert_eq!(tripi.effective_request_max_tokens(), 66);
        let saved_outer = tripi.turn_token_budget_state();
        tripi.set_turn_token_budget(Some(40));
        assert_eq!(tripi.effective_request_max_tokens(), 40);
        tripi.restore_turn_token_budget_state(saved_outer);
        assert_eq!(tripi.effective_request_max_tokens(), 66);

        // Missing usage or completion_tokens=0 with non-empty text charges estimated BPE tokens
        // without fabricating last_usage().
        tripi.accum_budget_tokens = 0;
        tripi.accum_completion_tokens = 0;
        tripi.set_turn_token_budget(Some(96));
        tripi.charge_budget_tokens(None, "Missing usage response with several BPE tokens here.");
        assert!(tripi.accum_budget_tokens > 0);
        assert!(tripi.effective_request_max_tokens() < 96);
        assert_eq!(tripi.last_usage(), None);
        let before_zero = tripi.accum_budget_tokens;
        tripi.charge_budget_tokens(
            Some(0),
            "Non-empty response claiming zero completion tokens.",
        );
        assert!(tripi.accum_budget_tokens > before_zero);
        let before_empty = tripi.accum_budget_tokens;
        tripi.charge_budget_tokens(Some(0), "");
        assert_eq!(tripi.accum_budget_tokens, before_empty);

        // Per-request override (--serve) bounds cumulatively from 0 and is clamped by turn cap.
        tripi.accum_budget_tokens = 30;
        tripi.set_turn_token_budget(Some(60));
        tripi.set_max_tokens_per_step(Some(80));
        assert_eq!(tripi.effective_request_max_tokens(), 50); // min(80 - 30, 60 - 0)
        tripi.accum_budget_tokens = 75; // +45 in this turn
        assert_eq!(tripi.effective_request_max_tokens(), 5); // min(80 - 75, 60 - 45)
        tripi.accum_budget_tokens = 80;
        assert_eq!(tripi.effective_request_max_tokens(), 0);

        // Restoring turn budget leaves explicit per-step override intact.
        tripi.accum_budget_tokens = 60;
        tripi.set_turn_token_budget(None);
        assert_eq!(tripi.raw_turn_token_budget(), None);
        assert_eq!(tripi.raw_max_tokens_per_step_override(), Some(80));
        assert_eq!(tripi.effective_request_max_tokens(), 20); // 80 - 60
    }
}
