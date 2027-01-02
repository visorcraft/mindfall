//! Caelum Review Milestone B regression tests:
//! - Finding #4: O(1) explicit `--kv-page`, O(1) rebuildable scoped catalog for automatic
//!   resolution, off-lock generation-ordered `PrefixKvCacheIndex` persistence with error
//!   surfacing, and restart durability preserving existing entries.
//! - Finding #5 (#3267): optional interruptible `--async-compile-idle-grace-ms` and
//!   `--async-compile-min-hits` selective admission.

use std::collections::HashSet;
use std::io::{Read as _, Write as _};
use std::net::TcpListener;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use mindfall::adaptive_router::ExecutionRoute;
use mindfall::async_page_compile::{
    AsyncCompileEnqueueOutcome, AsyncPageCompileConfig, AsyncPageCompileRequest,
    AsyncPageCompileScheduler, CompiledPageArtifact, PageCompiler,
};
use mindfall::hybrid_state_page::{HybridEnvelope, HybridFamily, HybridRecurrentQuant};
use mindfall::kv_economics::{BoltKvGeometry, MongrelKvScope};
use mindfall::memory_page::{
    compute_combined_checksum, encode_mongrel_kv_blob_v2, invalidate_sync_report_kv_cache,
    quantize_tensor_to_mongrel_kv, sha256_bytes_hex, ExpectedPageQuant, KvQuantKind,
    MemoryPageManifest, MemoryPageStore, MongrelKvLayerBlob, MongrelKvPageBlob,
    MongrelKvPageSession, MongrelKvPrefixKeyInput, OrderedRevision, PagePayload, PagePrepareMode,
    PrefixKvCacheIndex, PreparedKvPage, MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES,
    MONGREL_KV_VERSION_V2, PAGE_CATALOG_FILENAME, PREFIX_KV_INDEX_FILENAME,
};
use mindfall::qwen4_state_page::{
    compute_mhsp_prefix_token_sha256, Qwen4GdnState, Qwen4Header, Qwen4IndexerState, Qwen4KvType,
    Qwen4LayerRow, Qwen4LayerState, Qwen4StatePage, MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_QSA,
    MHSP_PRESENCE_CONV, MHSP_PRESENCE_GDN, MHSP_PRESENCE_INDEXER, MHSP_PRESENCE_KV,
};
use mindfall::runtime::{
    HashEmbeddingProvider, LlamaBackend, LlamaToken, MindfallRuntime, RuntimeConfig,
};
use mindfall::schema::VALID_OPEN_END;
use mindfall::store::{MemoryInput, MemoryRecord, MindfallStore};
use mindfall::tokenizer::encode_boosted_sparse_terms;
use mindfall::working_set::WorkingSetBudget;
use mongreldb_core::{EmbeddingProvider, EmbeddingRequest, ExecutionControl};

const TOK_FP: &str = "tok_fp_mb_v1";
const MODEL_FP: &str = "model_fp_mb_v1";
const HYBRID_TOK_FP_HEX: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const HYBRID_MODEL_FP_HEX: &str =
    "2222222222222222222222222222222222222222222222222222222222222222";
const HYBRID_ZERO_ADAPTER_HEX: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

fn make_mkkv_v2_blob(n_tokens: u32) -> Vec<u8> {
    let scope = MongrelKvScope::Fa5To23GlobalOnly;
    let geom = BoltKvGeometry::nemotron_bolt_e4b();
    let mut layers = Vec::new();
    for &lid in scope.layer_ids() {
        let q = if lid == 23 {
            KvQuantKind::Int8Group32
        } else {
            KvQuantKind::Int4Group32
        };
        let n_el = (n_tokens as usize) * geom.global_nkv * geom.global_head_dim;
        let k_vals: Vec<f32> = (0..n_el)
            .map(|i| (((i + lid as usize) % 13) as f32 - 6.0) * 0.0625)
            .collect();
        let v_vals: Vec<f32> = (0..n_el)
            .map(|i| (((i * 3 + lid as usize) % 11) as f32 - 5.0) * 0.0625)
            .collect();
        let (k_data, k_scales_f16) = quantize_tensor_to_mongrel_kv(&k_vals, q).unwrap();
        let (v_data, v_scales_f16) = quantize_tensor_to_mongrel_kv(&v_vals, q).unwrap();
        layers.push(MongrelKvLayerBlob {
            layer_id: lid,
            head_dim: geom.global_head_dim as u16,
            is_global: true,
            quant: Some(q),
            k_data,
            v_data,
            k_scales_f16,
            v_scales_f16,
        });
    }
    encode_mongrel_kv_blob_v2(&MongrelKvPageBlob {
        scope,
        quant: KvQuantKind::Bf16,
        group_size: 0,
        n_tokens,
        n_kv_heads: geom.global_nkv as u16,
        is_mixed_v2: true,
        layers,
    })
    .unwrap()
}

fn make_valid_mhsp_v2_bytes(n_pos: u32, tmax: u32) -> Vec<u8> {
    let header = Qwen4Header {
        hidden: 4,
        n_layers: 2,
        n_qsa: 1,
        n_gdn: 1,
        n_kv_heads: 2,
        head_dim: 64,
        idx_hd: 2,
        idx_kpool: 2,
        ple_index: 0,
        hc: 2,
        gdn_nk: 1,
        gdn_nv: 1,
        gdn_dk: 2,
        gdn_dv: 2,
        gdn_dconv: 3,
        ple_conv_k: 2,
        ple_ngram: 2,
        vocab: 100,
        kv_type: Qwen4KvType::F16,
        has_mtp: 0,
        enable_thinking: 0,
        reserved: 0,
    };
    let kv_bytes = header.kv_tensor_bytes(n_pos).unwrap();
    let ring_el = header.indexer_ring_elements().unwrap();
    let conv_el = header.gdn_conv_elements().unwrap();
    let state_el = header.gdn_state_elements().unwrap();
    let pool_stride = 2u32;
    let n_pool = n_pos / pool_stride;
    let pooled_el = (n_pool as usize) * (header.idx_hd as usize);
    let tok_hist: Vec<i32> = (0..n_pos as i32).collect();
    let prefix_sha = compute_mhsp_prefix_token_sha256(&tok_hist);
    let env = HybridEnvelope::new_with_quant(
        HybridFamily::Qwen4,
        n_pos,
        tmax,
        [0x22u8; 32],
        [0x11u8; 32],
        [0x00u8; 32],
        prefix_sha,
        HybridRecurrentQuant::Int8Group32,
    );
    let qsa_layer = Qwen4LayerState {
        row: Qwen4LayerRow {
            layer_id: 0,
            layer_type: MHSP_LAYER_TYPE_QSA,
            presence: MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
            pool_stride,
            n_pool,
            reserved: 0,
        },
        k_bytes: Some(vec![0xAAu8; kv_bytes]),
        v_bytes: Some(vec![0xBBu8; kv_bytes]),
        indexer: Some(Qwen4IndexerState {
            ring: vec![0.125f32; ring_el],
            pooled_keys: vec![0.25f32; pooled_el],
        }),
        gdn: None,
    };
    let gdn_layer = Qwen4LayerState {
        row: Qwen4LayerRow {
            layer_id: 1,
            layer_type: MHSP_LAYER_TYPE_GDN,
            presence: MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV,
            pool_stride: 1,
            n_pool: n_pos,
            reserved: 0,
        },
        k_bytes: None,
        v_bytes: None,
        indexer: None,
        gdn: Some(Qwen4GdnState {
            conv_state: Some(vec![0.5f32; conv_el]),
            state: Some(vec![0.25f32; state_el]),
        }),
    };
    let ple_el = header.ple_conv_elements().unwrap();
    let nextn_el = header.nextn_elements().unwrap();
    let page = Qwen4StatePage {
        envelope: env,
        header,
        multimodal_ext: None,
        layers: vec![qsa_layer, gdn_layer],
        ple_conv: vec![0.0f32; ple_el],
        tok_hist,
        last_h_nextn: vec![0.0f32; nextn_el],
    };
    page.encode_with_quant(HybridRecurrentQuant::Int8Group32)
        .unwrap()
}

#[allow(clippy::too_many_arguments)]
fn insert_mem(
    store: &MindfallStore,
    embedder: &HashEmbeddingProvider,
    id: i64,
    tenant_id: i64,
    repo_id: i64,
    symbol: &str,
    content: &str,
    valid_from_ts: i64,
) {
    let ctrl = ExecutionControl::new(None);
    let vec = embedder
        .embed(EmbeddingRequest {
            texts: &[content],
            control: &ctrl,
            trace_id: "mb",
        })
        .unwrap()
        .vectors
        .into_iter()
        .next()
        .unwrap();
    store
        .insert_memory(&MemoryInput {
            id,
            tenant_id,
            repo_id,
            state: "active".into(),
            memory_kind: "code_chunk".into(),
            origin_lineage_id: id,
            symbol_path: symbol.into(),
            content: content.into(),
            dense_vec: Some(vec),
            sparse_terms: encode_boosted_sparse_terms(content, 2.5),
            valid_from_ts,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: valid_from_ts,
            superseded_by: None,
            trust_ring: mindfall::store::MemoryTrustRing::UserAsserted,
        })
        .unwrap();
}

fn publish_mkkv_page(
    page_store: &MemoryPageStore,
    page_ref: &str,
    tenant_id: i64,
    repo_id: i64,
    memory_id: i64,
    content: &str,
    blob: &[u8],
) {
    let raw_bytes = content.as_bytes().to_vec();
    let content_hash = sha256_bytes_hex(&raw_bytes);
    let checksum = compute_combined_checksum(&raw_bytes, Some(blob));
    let manifest = MemoryPageManifest {
        memory_id,
        revision_id: 1_000,
        parent_id: None,
        lineage_id: memory_id,
        principal_scope: (tenant_id, repo_id),
        policy_generation: 1,
        transaction_generation: 1,
        valid_from_ts: 1_000,
        valid_to_ts: VALID_OPEN_END,
        content_hash: content_hash.clone(),
        source_byte_ranges: vec![(0, raw_bytes.len())],
        tokenizer_fingerprint: TOK_FP.into(),
        token_ids: Vec::new(),
        byte_token_map: Vec::new(),
        embedder_fingerprint: String::new(),
        representation_kind: "mongrel_kv".into(),
        model_fingerprint: MODEL_FP.into(),
        adapter_fingerprint: None,
        layer_set: MongrelKvScope::Fa5To23GlobalOnly.layer_ids().to_vec(),
        shape: vec![4, 2, 2],
        dtype: "mixed_v2".into(),
        quantization: "mixed_v2".into(),
        position_contract: "zero_based_v1".into(),
        payload_reference: page_ref.into(),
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
        constituent_memory_ids: Vec::new(),
        captured_token_origin: None,
        media_digest: None,
        mrope_delta: None,
        mrope_sec: None,
        next_image_idx: None,
        mmproj_fingerprint: None,
    };
    page_store
        .stage_and_publish(
            &manifest,
            &PagePayload {
                raw_bytes,
                latent_blob: Some(blob.to_vec()),
            },
        )
        .unwrap();
}

struct RecordingKvBackend {
    current: Vec<LlamaToken>,
    cursor: usize,
    kv_pos: usize,
    pending_ref: Option<String>,
    injected_refs: Vec<String>,
    family_contract: Option<mindfall::model_family::FamilyContract>,
}

impl RecordingKvBackend {
    fn new(answer: &str) -> Self {
        Self {
            current: answer.chars().map(|c| c as i32).collect(),
            cursor: 0,
            kv_pos: 0,
            pending_ref: None,
            injected_refs: Vec::new(),
            family_contract: None,
        }
    }

    fn with_family_contract(mut self, contract: mindfall::model_family::FamilyContract) -> Self {
        self.family_contract = Some(contract);
        self
    }

    fn reset(&mut self, answer: &str) {
        self.current = answer.chars().map(|c| c as i32).collect();
        self.cursor = 0;
        self.kv_pos = 0;
        self.pending_ref = None;
    }
}

impl LlamaBackend for RecordingKvBackend {
    fn tokenize(&self, text: &str, _add_special: bool) -> mindfall::Result<Vec<LlamaToken>> {
        Ok(text.chars().map(|c| c as i32).collect())
    }

    fn detokenize(&self, token: LlamaToken) -> mindfall::Result<String> {
        Ok(char::from_u32(token as u32)
            .map(|c| c.to_string())
            .unwrap_or_default())
    }

    fn ingest_tokens(&mut self, tokens: &[LlamaToken]) -> mindfall::Result<()> {
        self.kv_pos += tokens.len();
        Ok(())
    }

    fn sample_next_token(&mut self) -> mindfall::Result<Option<LlamaToken>> {
        if self.cursor >= self.current.len() {
            return Ok(None);
        }
        let t = self.current[self.cursor];
        self.cursor += 1;
        self.kv_pos += 1;
        Ok(Some(t))
    }

    fn kv_position(&self) -> usize {
        self.kv_pos
    }

    fn reset_kv(&mut self) -> mindfall::Result<()> {
        self.cursor = 0;
        self.kv_pos = 0;
        self.pending_ref = None;
        Ok(())
    }

    fn supports_mongrel_kv_v2(&self) -> bool {
        true
    }

    fn inject_mongrel_kv_page(&mut self, page: &PreparedKvPage) -> mindfall::Result<bool> {
        self.pending_ref = Some(page.page_ref.clone());
        self.injected_refs.push(page.page_ref.clone());
        Ok(true)
    }

    fn confirmed_mongrel_kv_injection(&self) -> Option<bool> {
        Some(self.pending_ref.is_some())
    }

    fn clear_pending_mongrel_kv_state(&mut self) {
        self.pending_ref = None;
    }

    fn hybrid_serving_contract(&self) -> Option<&mindfall::model_family::FamilyContract> {
        self.family_contract.as_ref()
    }
}

struct DeterministicCompiler {
    prefix: String,
    calls: Arc<AtomicUsize>,
    blob: Vec<u8>,
}

impl PageCompiler for DeterministicCompiler {
    fn compile_page(
        &self,
        req: &AsyncPageCompileRequest,
    ) -> mindfall::Result<CompiledPageArtifact> {
        let n = self.calls.fetch_add(1, Ordering::AcqRel) + 1;
        CompiledPageArtifact::from_mongrel_kv_v2(
            req,
            format!("{}_{n}", self.prefix),
            self.blob.clone(),
            TOK_FP,
            MODEL_FP,
            None,
            "zero_based_v1",
            None,
        )
    }
}

fn make_mem_rec(id: i64, content: &str) -> MemoryRecord {
    MemoryRecord {
        id,
        tenant_id: 1,
        repo_id: 1,
        state: "active".into(),
        memory_kind: "code_chunk".into(),
        origin_lineage_id: id,
        symbol_path: format!("mb::mem_{id}"),
        content: content.into(),
        valid_from_ts: 1_000,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: 1_000,
        superseded_by: None,
        trust_ring: mindfall::store::MemoryTrustRing::UserAsserted,
    }
}

fn make_prefix_key_input(memory_id: i64, content_hash: &str) -> MongrelKvPrefixKeyInput {
    MongrelKvPrefixKeyInput {
        tenant_id: 1,
        repo_id: 1,
        snapshot_epoch: 1,
        policy_generation: 1,
        ordered_revisions: vec![(memory_id, 1_000, content_hash.to_string())],
        tokenizer_fingerprint: TOK_FP.into(),
        model_fingerprint: MODEL_FP.into(),
        adapter_fingerprint: None,
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Bf16,
        position_contract: "zero_based_v1".into(),
        format_version: Some(MONGREL_KV_VERSION_V2),
        layer_quants: None,
        system_prompt_sha256: None,
    }
}

fn b64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[test]
fn finding4_explicit_kv_page_is_o1_with_zero_dir_scans_and_fail_closed_confinement() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path().join("db"), 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    let page_store = Arc::new(MemoryPageStore::open(dir.path().join("pages")).unwrap());
    let blob = make_mkkv_v2_blob(2);

    let hot_content = "explicit_o1_hot_target_token_8811";
    insert_mem(&store, &embedder, 1, 1, 1, "mb::hot", hot_content, 1_000);
    publish_mkkv_page(&page_store, "page_hot_o1", 1, 1, 1, hot_content, &blob);
    for i in 0..512usize {
        publish_mkkv_page(
            &page_store,
            &format!("page_noise_{i:04}"),
            1,
            1,
            10_000 + i as i64,
            &format!("unrelated noise page {i}"),
            &blob,
        );
    }

    // 1. Explicit existing `--kv-page page_hot_o1`: 0 dir scans, 1 manifest open, 1 JSON parse!
    page_store.reset_metrics();
    let sess = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget::default(),
        64,
        1_000_000.0,
    )));
    let cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 2_000,
        default_query_limit: 1,
        kv_max_superpage_pages: 1,
        ..Default::default()
    };
    let mut rt = MindfallRuntime::new(
        Arc::clone(&store),
        RecordingKvBackend::new("HOT_OK [mem:1]"),
        Some(Arc::clone(&embedder) as _),
        cfg.clone(),
    )
    .with_kv_page_store(Some(Arc::clone(&page_store)))
    .with_kv_page_session(Some(Arc::clone(&sess)))
    .with_kv_page_ref(Some("page_hot_o1".into()))
    .with_kv_expected_fingerprints(Some(TOK_FP.into()), Some(MODEL_FP.into()), None);

    let out = rt.run_turn("explicit_o1_hot_target_token_8811").unwrap();
    assert_eq!(out.execution_route, Some(ExecutionRoute::LatentKvInjection));
    assert_eq!(rt.backend().injected_refs, vec!["page_hot_o1"]);
    let m = page_store.metrics_snapshot();
    assert_eq!(
        m.dir_scans, 0,
        "explicit --kv-page must perform ZERO directory walks"
    );
    // 1 manifest read for selection + 1 for `prepare_page_for_query` verification (strictly O(1) vs 513 pages).
    assert!(
        m.manifest_opens <= 2,
        "expected O(1) manifest opens (<=2), got {}",
        m.manifest_opens
    );
    assert!(
        m.json_parses <= 2,
        "expected O(1) manifest JSON parses (<=2), got {}",
        m.json_parses
    );

    // 2. Missing explicit `--kv-page`: clean fallback with ZERO dir scans.
    page_store.reset_metrics();
    let mut rt_missing = MindfallRuntime::new(
        Arc::clone(&store),
        RecordingKvBackend::new("TEXT_FALLBACK [mem:1]"),
        Some(Arc::clone(&embedder) as _),
        cfg.clone(),
    )
    .with_kv_page_store(Some(Arc::clone(&page_store)))
    .with_kv_page_session(Some(Arc::clone(&sess)))
    .with_kv_page_ref(Some("page_does_not_exist_999".into()))
    .with_kv_expected_fingerprints(Some(TOK_FP.into()), Some(MODEL_FP.into()), None);
    let out_missing = rt_missing
        .run_turn("explicit_o1_hot_target_token_8811")
        .unwrap();
    assert_ne!(
        out_missing.execution_route,
        Some(ExecutionRoute::LatentKvInjection)
    );
    assert!(rt_missing.backend().injected_refs.is_empty());
    assert_eq!(page_store.metrics_snapshot().dir_scans, 0);

    // 3. Path traversal explicit `--kv-page`: fail closed with Validation error and 0 dir scans!
    for bad_ref in ["../escape", "sub/dir", "a\\b", ""] {
        page_store.reset_metrics();
        let mut rt_bad = MindfallRuntime::new(
            Arc::clone(&store),
            RecordingKvBackend::new("NEVER"),
            Some(Arc::clone(&embedder) as _),
            cfg.clone(),
        )
        .with_kv_page_store(Some(Arc::clone(&page_store)))
        .with_kv_page_session(Some(Arc::clone(&sess)))
        .with_kv_page_ref(Some(bad_ref.into()))
        .with_kv_expected_fingerprints(Some(TOK_FP.into()), Some(MODEL_FP.into()), None);
        let err = rt_bad
            .run_turn("explicit_o1_hot_target_token_8811")
            .expect_err(&format!("unsafe ref '{bad_ref}' must fail closed"));
        assert!(
            matches!(err, mindfall::MindfallError::Validation(_)),
            "unsafe ref '{bad_ref}' must return Validation error, got {err:?}"
        );
        assert_eq!(page_store.metrics_snapshot().dir_scans, 0);
    }

    // 4. Direct `try_read_manifest` for hybrid composite page is O(1) with 0 dir scans too.
    let mhsp = make_valid_mhsp_v2_bytes(4, 4096);
    let env = HybridEnvelope::decode(&mhsp).unwrap();
    let psha: String = env
        .prefix_token_sha256
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let raw = hot_content.as_bytes().to_vec();
    let h_manifest = MemoryPageManifest {
        memory_id: 1,
        revision_id: 1_000,
        parent_id: None,
        lineage_id: 1,
        principal_scope: (1, 1),
        policy_generation: 1,
        transaction_generation: 1,
        valid_from_ts: 1_000,
        valid_to_ts: VALID_OPEN_END,
        content_hash: sha256_bytes_hex(&raw),
        source_byte_ranges: vec![(0, raw.len())],
        tokenizer_fingerprint: HYBRID_TOK_FP_HEX.into(),
        token_ids: Vec::new(),
        byte_token_map: Vec::new(),
        embedder_fingerprint: String::new(),
        representation_kind: "qwen4_hybrid_state".into(),
        model_fingerprint: HYBRID_MODEL_FP_HEX.into(),
        adapter_fingerprint: Some(HYBRID_ZERO_ADAPTER_HEX.into()),
        layer_set: vec![0, 1],
        shape: vec![1, 4, 2],
        dtype: "f16".into(),
        quantization: "qwen4_hybrid_state_v2".into(),
        position_contract: "zero_based_v1".into(),
        payload_reference: "hs_qwen4_o1_direct".into(),
        checksum: compute_combined_checksum(&raw, Some(&mhsp)),
        manifest_hmac_hex: None,
        manifest_schema: Some(2),
        ordered_revisions: vec![OrderedRevision {
            memory_id: 1,
            lineage_id: 1,
            revision_id: 1_000,
            repo_id: 1,
            valid_from_ts: 1_000,
            valid_to_ts: VALID_OPEN_END,
            content_hash: sha256_bytes_hex(&raw),
        }],
        prefix_token_sha256: Some(psha),
        n_pos: Some(4),
        tmax: Some(4096),
        enable_thinking: Some(false),
        separator: Some("␟MINDFALL-SPLIT␟".into()),
        family: Some("qwen4_hybrid_state".into()),
        question_sha256: None,
        system_prompt_sha256: Some(sha256_bytes_hex(b"sys")),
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
    page_store
        .stage_and_publish(
            &h_manifest,
            &PagePayload {
                raw_bytes: raw,
                latent_blob: Some(mhsp),
            },
        )
        .unwrap();
    page_store.reset_metrics();
    let loaded = page_store
        .try_read_manifest("hs_qwen4_o1_direct")
        .unwrap()
        .expect("explicit hybrid manifest");
    assert_eq!(loaded.payload_reference, "hs_qwen4_o1_direct");
    assert_eq!(page_store.metrics_snapshot().dir_scans, 0);
    assert_eq!(page_store.metrics_snapshot().manifest_opens, 1);
}

#[test]
fn finding4_automatic_resolution_scoped_catalog_is_o1_and_handles_publish_retire_corrupt_external_and_tenant(
) {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path().join("db"), 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    let page_store = Arc::new(MemoryPageStore::open(dir.path().join("pages")).unwrap());
    let blob = make_mkkv_v2_blob(2);

    let c1 = "zxq_alpha_7701";
    let c2 = "qwm_beta_7702";
    let c3 = "vkp_gamma_7703";
    let c4 = "rty_delta_7704";
    insert_mem(&store, &embedder, 1, 1, 1, "mb::a", c1, 1_000);
    insert_mem(&store, &embedder, 2, 1, 1, "mb::b", c2, 1_000);
    insert_mem(&store, &embedder, 3, 1, 1, "mb::c", c3, 1_000);
    insert_mem(&store, &embedder, 4, 1, 1, "mb::d", c4, 1_000);

    publish_mkkv_page(&page_store, "page_alpha", 1, 1, 1, c1, &blob);
    for i in 0..512usize {
        publish_mkkv_page(
            &page_store,
            &format!("page_bg_{i:04}"),
            1,
            1,
            20_000 + i as i64,
            &format!("unrelated catalog background {i}"),
            &blob,
        );
    }

    let sess = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget::default(),
        64,
        1_000_000.0,
    )));
    let cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 2_000,
        default_query_limit: 1,
        kv_max_superpage_pages: 1,
        ..Default::default()
    };
    let mut rt = MindfallRuntime::new(
        Arc::clone(&store),
        RecordingKvBackend::new("ALPHA [mem:1]"),
        Some(Arc::clone(&embedder) as _),
        cfg,
    )
    .with_kv_page_store(Some(Arc::clone(&page_store)))
    .with_kv_page_session(Some(Arc::clone(&sess)))
    .with_kv_expected_fingerprints(Some(TOK_FP.into()), Some(MODEL_FP.into()), None);

    // Cold warmup builds `_mindfall_page_catalog.jsonl` once.
    let w = rt.run_turn(c1).unwrap();
    assert_eq!(w.execution_route, Some(ExecutionRoute::LatentKvInjection));
    assert!(page_store.root().join(PAGE_CATALOG_FILENAME).is_file());
    assert_eq!(page_store.metrics_snapshot().catalog_rebuilds, 1);

    // Steady-state automatic queries: 0 dir scans, 0 rebuilds, 1 manifest open & parse per query!
    page_store.reset_metrics();
    for _ in 0..5 {
        rt.backend_mut().reset("ALPHA [mem:1]");
        let out = rt.run_turn(c1).unwrap();
        assert_eq!(out.execution_route, Some(ExecutionRoute::LatentKvInjection));
    }
    let m = page_store.metrics_snapshot();
    assert_eq!(
        m.dir_scans, 0,
        "steady-state auto resolution must NOT scan dir"
    );
    assert_eq!(m.catalog_rebuilds, 0);
    assert_eq!(m.catalog_hits, 5);
    assert!(
        m.manifest_opens <= 10,
        "expected O(1) manifest opens across 5 queries (<=2/query vs 513/query), got {}",
        m.manifest_opens
    );
    assert!(
        m.json_parses <= 10,
        "expected O(1) manifest JSON parses across 5 queries (<=2/query), got {}",
        m.json_parses
    );

    // Live publish updates catalog in O(1) without dir scan or rebuild.
    publish_mkkv_page(&page_store, "page_beta", 1, 1, 2, c2, &blob);
    page_store.reset_metrics();
    rt.backend_mut().reset("BETA [mem:2]");
    let out_b = rt.run_turn(c2).unwrap();
    assert_eq!(
        out_b.execution_route,
        Some(ExecutionRoute::LatentKvInjection)
    );
    assert_eq!(
        rt.backend().injected_refs.last().map(String::as_str),
        Some("page_beta")
    );
    let mb = page_store.metrics_snapshot();
    assert_eq!(mb.dir_scans, 0);
    assert_eq!(mb.catalog_rebuilds, 0);
    // Only pages referencing retrieved memory IDs (<=2 of 514 total) are opened.
    assert!(
        mb.manifest_opens <= 4,
        "expected O(|matched_candidates|) manifest opens (<=4 vs 514 total), got {}",
        mb.manifest_opens
    );

    // Cross-handle append: a second `MemoryPageStore` handle publishes `page_gamma`; handle 1
    // picks it up via tail-read with 0 dir scans and 0 rebuilds!
    let store_handle2 = MemoryPageStore::open(page_store.root()).unwrap();
    publish_mkkv_page(&store_handle2, "page_gamma", 1, 1, 3, c3, &blob);
    page_store.reset_metrics();
    rt.backend_mut().reset("GAMMA [mem:3]");
    let out_g = rt.run_turn(c3).unwrap();
    assert_eq!(
        out_g.execution_route,
        Some(ExecutionRoute::LatentKvInjection)
    );
    assert_eq!(
        rt.backend().injected_refs.last().map(String::as_str),
        Some("page_gamma")
    );
    let mg = page_store.metrics_snapshot();
    assert_eq!(
        mg.dir_scans, 0,
        "cross-handle tail read must avoid full dir scan"
    );
    assert_eq!(mg.catalog_rebuilds, 0);
    assert!(
        mg.manifest_opens <= 5,
        "expected O(|matched_candidates|) manifest opens (<=5 vs 515 total), got {}",
        mg.manifest_opens
    );

    // Retirement via `recover_orphaned_blobs`: keep everything EXCEPT `page_beta`.
    let mut keep: HashSet<String> = page_store.list_manifest_refs().unwrap();
    keep.remove("page_beta");
    page_store.recover_orphaned_blobs(&keep).unwrap();
    page_store.reset_metrics();
    rt.backend_mut().reset("BETA_FALLBACK [mem:2]");
    let out_b_after = rt.run_turn(c2).unwrap();
    assert_ne!(
        out_b_after.execution_route,
        Some(ExecutionRoute::LatentKvInjection),
        "retired page_beta must no longer resolve from catalog"
    );
    assert_eq!(page_store.metrics_snapshot().dir_scans, 0);

    // Corrupt catalog self-heal: truncate/corrupt `_mindfall_page_catalog.jsonl` -> rebuilds cleanly!
    std::fs::write(
        page_store.root().join(PAGE_CATALOG_FILENAME),
        b"{not_valid_jsonl_header\n",
    )
    .unwrap();
    page_store.reset_metrics();
    rt.backend_mut().reset("ALPHA_HEALED [mem:1]");
    let out_healed = rt.run_turn(c1).unwrap();
    assert_eq!(
        out_healed.execution_route,
        Some(ExecutionRoute::LatentKvInjection)
    );
    assert_eq!(page_store.metrics_snapshot().catalog_rebuilds, 1);

    // External drop (`fs::copy` bypassing `stage_and_publish`): detected via dir_stamp -> rebuilds!
    let ext_dir = tempfile::tempdir().unwrap();
    let ext_store = MemoryPageStore::open(ext_dir.path()).unwrap();
    publish_mkkv_page(&ext_store, "page_delta_ext", 1, 1, 4, c4, &blob);
    // Ensure directory mtime/ctime visibly changes even on coarse filesystems.
    thread::sleep(Duration::from_millis(15));
    for ext in ["raw", "lat", "manifest.json"] {
        std::fs::copy(
            ext_store.root().join(format!("page_delta_ext.{ext}")),
            page_store.root().join(format!("page_delta_ext.{ext}")),
        )
        .unwrap();
    }
    page_store.reset_metrics();
    rt.backend_mut().reset("DELTA_EXT [mem:4]");
    let out_d = rt.run_turn(c4).unwrap();
    assert_eq!(
        out_d.execution_route,
        Some(ExecutionRoute::LatentKvInjection)
    );
    assert_eq!(
        rt.backend().injected_refs.last().map(String::as_str),
        Some("page_delta_ext")
    );
    assert_eq!(page_store.metrics_snapshot().catalog_rebuilds, 1);

    // Cross-tenant isolation: forged tenant-2 page referencing tenant-1 memory 2 (whose
    // tenant-1 page was retired above) must NEVER inject for tenant 1!
    publish_mkkv_page(&page_store, "page_foreign_t2", 2, 1, 2, c2, &blob);
    let cand = page_store
        .candidate_mkkv_refs_for_memories(1, &[2])
        .unwrap();
    assert_eq!(
        cand,
        vec!["page_foreign_t2".to_string()],
        "catalog must still surface foreign-tenant collision so runtime fails closed"
    );
    rt.backend_mut().reset("TENANT_GUARD");
    let foreign_res = rt.run_turn(c2);
    assert!(
        foreign_res.is_err(),
        "forged cross-tenant page must fail closed on authorization check, got {foreign_res:?}"
    );
}

#[test]
fn finding4_off_lock_generation_ordered_persistence_invalidation_ordering_and_error_surfacing() {
    let dir = tempfile::tempdir().unwrap();
    let page_store = Arc::new(MemoryPageStore::open(dir.path().join("pages")).unwrap());
    let blob = make_mkkv_v2_blob(2);

    // 1. Seed 1,000 entries into session prefix_index, then publish #1001 via AsyncPageCompileScheduler
    //    while a contention thread polls `sess.lock()` continuously.
    let sess = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget {
            max_bytes: 512 * 1024 * 1024,
            max_entries: 1024,
        },
        128,
        1_000_000.0,
    )));
    {
        let mut g = sess.lock().unwrap();
        for i in 0..1000usize {
            let inp = make_prefix_key_input(100_000 + i as i64, &format!("h{i:06}"));
            g.prefix_index
                .insert(&inp, format!("page_seed_{i:04}"), blob.len(), 2, None)
                .unwrap();
        }
    }

    let calls = Arc::new(AtomicUsize::new(0));
    let sched = AsyncPageCompileScheduler::new(
        AsyncPageCompileConfig {
            enabled: true,
            persist_prefix_index: true,
            ..Default::default()
        },
        Arc::new(DeterministicCompiler {
            prefix: "p_persist".into(),
            calls: Arc::clone(&calls),
            blob: blob.clone(),
        }),
        None,
        Some(Arc::clone(&page_store)),
        Some(Arc::clone(&sess)),
    )
    .unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let stop_c = Arc::clone(&stop);
    let sess_c = Arc::clone(&sess);
    let max_wait_us = Arc::new(AtomicU64::new(0));
    let max_wait_c = Arc::clone(&max_wait_us);
    let waiter = thread::spawn(move || {
        while !stop_c.load(Ordering::Acquire) {
            let t0 = Instant::now();
            let _g = sess_c.lock().unwrap();
            let w = t0.elapsed().as_micros() as u64;
            max_wait_c.fetch_max(w, Ordering::AcqRel);
            drop(_g);
            thread::sleep(Duration::from_micros(200));
        }
    });

    let rec = make_mem_rec(50, "persist test memory 50");
    let req = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        sched.scope_epoch(1, 1),
        1,
        std::slice::from_ref(&rec),
        Some(MODEL_FP.into()),
        Some(TOK_FP.into()),
        None,
    )
    .unwrap();
    assert_eq!(sched.enqueue(req), AsyncCompileEnqueueOutcome::Enqueued);
    assert!(sched.wait_for_idle(Duration::from_secs(5)));
    assert!(sched.wait_for_persist_idle(Duration::from_secs(5)));
    stop.store(true, Ordering::Release);
    waiter.join().unwrap();

    let tel = sched.telemetry();
    assert_eq!(tel.completed, 1);
    assert_eq!(tel.persist_writes, 1);
    assert!(tel.persist_bytes_written > 100_000);
    assert_eq!(tel.persist_failures, 0);
    assert!(sched.last_persist_error().is_none());
    assert!(
        tel.max_session_lock_hold_us < 100_000,
        "session lock hold must stay decoupled from JSON/fsync (got {} us)",
        tel.max_session_lock_hold_us
    );
    assert!(
        max_wait_us.load(Ordering::Acquire) < 250_000,
        "session mutex waiter should not stall behind JSON/fsync (got {} us)",
        max_wait_us.load(Ordering::Acquire)
    );
    let persisted_after_insert = PrefixKvCacheIndex::load_from_store(&page_store).unwrap();
    assert_eq!(persisted_after_insert.stats().entries, 1001);

    // 2. Strict generation ordering: invalidation advances generation; older snapshot CANNOT
    //    resurrect evicted memory 50!
    let (snap_before_inv, snap_after_inv) = {
        let mut g = sess.lock().unwrap();
        let old_snap = g.prefix_index.snapshot_for_persist();
        let evicted = g.invalidate_memory(1, 50).unwrap();
        assert_eq!(evicted, 1);
        let new_snap = g.prefix_index.snapshot_for_persist();
        assert!(new_snap.generation() > old_snap.generation());
        (old_snap, new_snap)
    };
    assert!(sched.submit_prefix_index_snapshot(snap_after_inv));
    assert!(
        !sched.submit_prefix_index_snapshot(snap_before_inv),
        "older snapshot generation MUST be strictly rejected after newer invalidation"
    );
    assert!(sched.wait_for_persist_idle(Duration::from_secs(5)));
    let reloaded = PrefixKvCacheIndex::load_from_store(&page_store).unwrap();
    assert_eq!(
        reloaded.stats().entries,
        1000,
        "invalidated memory 50 must remain absent on disk"
    );

    // 3. Persistence error surfacing: block `_mindfall_pages.lock` exclusively until write fails
    //    and verify `persist_failures` + `last_persist_error` record the error (NEVER swallowed!).
    let lock_path = page_store.root().join("_mindfall_pages.lock");
    let (tx_locked, rx_locked) = std::sync::mpsc::channel::<()>();
    let (tx_release, rx_release) = std::sync::mpsc::channel::<()>();
    let holder = thread::spawn(move || {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .unwrap();
        f.lock().unwrap();
        tx_locked.send(()).unwrap();
        let _ = rx_release.recv_timeout(Duration::from_secs(10));
        drop(f);
    });
    rx_locked
        .recv_timeout(Duration::from_secs(2))
        .expect("lock holder acquired page-store lock");

    let fail_snap = {
        let mut g = sess.lock().unwrap();
        g.prefix_index.bump_and_snapshot_for_persist()
    };
    assert!(sched.submit_prefix_index_snapshot(fail_snap));
    assert!(sched.wait_for_persist_idle(Duration::from_secs(5)));
    let _ = tx_release.send(());
    holder.join().unwrap();

    let tel_err = sched.telemetry();
    assert_eq!(
        tel_err.persist_failures, 1,
        "persistence error must be counted in telemetry, not ignored"
    );
    assert!(
        sched
            .last_persist_error()
            .unwrap_or_default()
            .contains("page store lock busy"),
        "expected lock busy error, got {:?}",
        sched.last_persist_error()
    );
    sched.shutdown();
}

#[test]
fn finding4_restart_durability_preserves_a_when_publishing_b_and_corrupt_index_fails_closed() {
    let dir = tempfile::tempdir().unwrap();
    let page_dir = dir.path().join("pages");
    let blob = make_mkkv_v2_blob(2);

    // Part 1: Rust API (`MongrelKvPageSession::open_with_store`)
    let rec_a = make_mem_rec(101, "restart entry A payload");
    let rec_b = make_mem_rec(202, "restart entry B payload");
    {
        let page_store = Arc::new(MemoryPageStore::open(&page_dir).unwrap());
        let sess1 = Arc::new(Mutex::new(
            MongrelKvPageSession::open_with_store(
                &page_store,
                WorkingSetBudget::default(),
                64,
                1_000_000.0,
            )
            .unwrap(),
        ));
        let sched1 = AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                persist_prefix_index: true,
                ..Default::default()
            },
            Arc::new(DeterministicCompiler {
                prefix: "page_restart_a".into(),
                calls: Arc::new(AtomicUsize::new(0)),
                blob: blob.clone(),
            }),
            None,
            Some(Arc::clone(&page_store)),
            Some(Arc::clone(&sess1)),
        )
        .unwrap();
        let req_a = AsyncPageCompileRequest::from_evidence_records(
            1,
            1,
            sched1.scope_epoch(1, 1),
            1,
            std::slice::from_ref(&rec_a),
            Some(MODEL_FP.into()),
            Some(TOK_FP.into()),
            None,
        )
        .unwrap();
        assert_eq!(sched1.enqueue(req_a), AsyncCompileEnqueueOutcome::Enqueued);
        assert!(sched1.wait_for_idle(Duration::from_secs(5)));
        sched1.shutdown();
    }

    // Restart session 2 WITHOUT loading A, publish unrelated B -> BOTH A and B must survive!
    {
        let page_store = Arc::new(MemoryPageStore::open(&page_dir).unwrap());
        let sess2 = Arc::new(Mutex::new(
            MongrelKvPageSession::open_with_store(
                &page_store,
                WorkingSetBudget::default(),
                64,
                1_000_000.0,
            )
            .unwrap(),
        ));
        assert_eq!(
            sess2.lock().unwrap().prefix_index.stats().entries,
            1,
            "restarted session must hydrate persisted entry A"
        );
        let sched2 = AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                persist_prefix_index: true,
                ..Default::default()
            },
            Arc::new(DeterministicCompiler {
                prefix: "page_restart_b".into(),
                calls: Arc::new(AtomicUsize::new(0)),
                blob: blob.clone(),
            }),
            None,
            Some(Arc::clone(&page_store)),
            Some(Arc::clone(&sess2)),
        )
        .unwrap();
        let req_b = AsyncPageCompileRequest::from_evidence_records(
            1,
            1,
            sched2.scope_epoch(1, 1),
            1,
            std::slice::from_ref(&rec_b),
            Some(MODEL_FP.into()),
            Some(TOK_FP.into()),
            None,
        )
        .unwrap();
        assert_eq!(sched2.enqueue(req_b), AsyncCompileEnqueueOutcome::Enqueued);
        assert!(sched2.wait_for_idle(Duration::from_secs(5)));
        sched2.shutdown();

        let persisted = PrefixKvCacheIndex::load_from_store(&page_store).unwrap();
        assert_eq!(
            persisted.stats().entries,
            2,
            "publishing B after restart must preserve persisted entry A!"
        );
        assert!(page_store.manifest_exists("page_restart_a_1"));
        assert!(page_store.manifest_exists("page_restart_b_1"));
    }

    // Part 2: Standalone prefix_index hydration in `with_standalone_prefix_index`
    {
        let page_store = Arc::new(MemoryPageStore::open(&page_dir).unwrap());
        let standalone = Arc::new(Mutex::new(PrefixKvCacheIndex::new()));
        let sched3 = AsyncPageCompileScheduler::with_standalone_prefix_index(
            AsyncPageCompileConfig {
                enabled: true,
                persist_prefix_index: true,
                ..Default::default()
            },
            Arc::new(DeterministicCompiler {
                prefix: "page_restart_c".into(),
                calls: Arc::new(AtomicUsize::new(0)),
                blob: blob.clone(),
            }),
            None,
            Some(Arc::clone(&page_store)),
            None,
            Some(Arc::clone(&standalone)),
        )
        .unwrap();
        assert_eq!(
            standalone.lock().unwrap().stats().entries,
            2,
            "standalone prefix_index must hydrate A and B on startup"
        );
        let rec_c = make_mem_rec(303, "restart entry C payload");
        let req_c = AsyncPageCompileRequest::from_evidence_records(
            1,
            1,
            sched3.scope_epoch(1, 1),
            1,
            std::slice::from_ref(&rec_c),
            Some(MODEL_FP.into()),
            Some(TOK_FP.into()),
            None,
        )
        .unwrap();
        assert_eq!(sched3.enqueue(req_c), AsyncCompileEnqueueOutcome::Enqueued);
        assert!(sched3.wait_for_idle(Duration::from_secs(5)));
        sched3.shutdown();

        let persisted = PrefixKvCacheIndex::load_from_store(&page_store).unwrap();
        assert_eq!(persisted.stats().entries, 3);
    }

    // Part 3: Real `mindfall_runtime` CLI automatic single-slot startup (`db/memory_pages`)
    // preserves persisted entry A when publishing unrelated entry B!
    let cli_dir = tempfile::tempdir().unwrap();
    let cli_db = cli_dir.path().join("db");
    let cli_pages = cli_db.join("memory_pages");
    {
        let store = MindfallStore::create(&cli_db, 32).unwrap();
        let embedder = HashEmbeddingProvider::new(32);
        insert_mem(
            &store,
            &embedder,
            1,
            1,
            1,
            "cli::b",
            "cli_restart_entry_b_token_5512",
            1_000,
        );
        let ps = MemoryPageStore::open(&cli_pages).unwrap();
        let mut idx = PrefixKvCacheIndex::new();
        let inp_a = make_prefix_key_input(999, "hash_cli_a");
        idx.insert(&inp_a, "page_cli_a", blob.len(), 2, None)
            .unwrap();
        idx.save_to_store(&ps).unwrap();
    }

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let blob_srv = blob.clone();
    let srv_stop = Arc::new(AtomicBool::new(false));
    let srv_stop_c = Arc::clone(&srv_stop);
    let compiled_b = Arc::new(AtomicBool::new(false));
    let compiled_b_c = Arc::clone(&compiled_b);
    let srv = thread::spawn(move || {
        listener.set_nonblocking(true).unwrap();
        let deadline = Instant::now() + Duration::from_secs(20);
        while !srv_stop_c.load(Ordering::Acquire) && Instant::now() < deadline {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    stream.set_nonblocking(false).unwrap();
                    stream
                        .set_read_timeout(Some(Duration::from_secs(2)))
                        .unwrap();
                    let mut raw_req = Vec::new();
                    let mut tmp = [0u8; 4096];
                    let sep = loop {
                        if let Some(pos) = raw_req.windows(4).position(|w| w == b"\r\n\r\n") {
                            break pos;
                        }
                        let n = stream.read(&mut tmp).unwrap_or(0);
                        if n == 0 {
                            break 0;
                        }
                        raw_req.extend_from_slice(&tmp[..n]);
                    };
                    let head_str = String::from_utf8_lossy(&raw_req[..sep]).to_string();
                    let content_len: usize = head_str
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.trim()
                                .eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    while raw_req.len() < sep + 4 + content_len {
                        let n = stream.read(&mut tmp).unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        raw_req.extend_from_slice(&tmp[..n]);
                    }
                    let req = String::from_utf8_lossy(&raw_req);
                    let first = head_str.lines().next().unwrap_or("");
                    if first.starts_with("GET /health") {
                        let resp_body = serde_json::json!({
                            "status": "ok",
                            "model": "mock-cli",
                            "supports_mongrel_kv_v2": true,
                            "supports_mongrel_kv_page_cache": false
                        })
                        .to_string();
                        let raw = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                            resp_body.len()
                        );
                        let _ = stream.write_all(raw.as_bytes());
                    } else if first.starts_with("POST /v1/mongrelkv/compile") {
                        let resp_body = serde_json::json!({
                            "format": "mkkv_v2",
                            "page_ref": "page_cli_b",
                            "mongrel_kv_v2_b64": b64_encode(&blob_srv)
                        })
                        .to_string();
                        let raw = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                            resp_body.len()
                        );
                        let _ = stream.write_all(raw.as_bytes());
                        compiled_b_c.store(true, Ordering::Release);
                    } else {
                        let content = if req.contains("<mem_result op=\\\"query\\\"") {
                            "CLI_B_OK [mem:1]"
                        } else {
                            "<mem_query mode=\"hybrid\" limit=\"2\">cli_restart_entry_b_token_5512</mem_query>"
                        };
                        let resp_body = serde_json::json!({
                            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 4}
                        })
                        .to_string();
                        let raw = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                            resp_body.len()
                        );
                        let _ = stream.write_all(raw.as_bytes());
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let serve_addr = probe.local_addr().unwrap();
    drop(probe);

    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    let mut child = Command::new(bin)
        .args([
            "--db",
            cli_db.to_str().unwrap(),
            "--allow-hash-embedder",
            "--dim",
            "32",
            "--allow-embedder-migrate",
            "--tenant",
            "1",
            "--repo",
            "1",
            "--now-ns",
            "2000",
            "--tripi-server",
            &addr.to_string(),
            "--serve",
            &serve_addr.to_string(),
            "--max-concurrent-turns",
            "1",
            "--async-compile-pages",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    // Wait for `--serve` to accept TCP connections.
    let mut ready = false;
    let ready_deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < ready_deadline {
        if std::net::TcpStream::connect(serve_addr).is_ok() {
            ready = true;
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    assert!(ready, "mindfall_runtime --serve did not come up in time");

    // Issue one turn that retrieves memory 1 and triggers async compilation of entry B.
    {
        let mut s = std::net::TcpStream::connect(serve_addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let req_body = serde_json::json!({
            "model": "mindfall",
            "messages": [{"role": "user", "content": "cli_restart_entry_b_token_5512"}]
        })
        .to_string();
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {serve_addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{req_body}",
            req_body.len()
        );
        s.write_all(raw.as_bytes()).unwrap();
        let mut resp = Vec::new();
        let _ = s.read_to_end(&mut resp);
        let resp_str = String::from_utf8_lossy(&resp);
        assert!(
            resp_str.contains("200 OK"),
            "unexpected /v1/chat/completions response: {resp_str}"
        );
    }

    // Wait for async compiler + background prefix-index writer to persist both A and B.
    let ps_cli = MemoryPageStore::open(&cli_pages).unwrap();
    let persist_deadline = Instant::now() + Duration::from_secs(10);
    let mut persisted_entries = 0usize;
    while Instant::now() < persist_deadline {
        if compiled_b.load(Ordering::Acquire) {
            if let Ok(idx) = PrefixKvCacheIndex::load_from_store(&ps_cli) {
                persisted_entries = idx.stats().entries;
                if persisted_entries >= 2 {
                    break;
                }
            }
        }
        thread::sleep(Duration::from_millis(25));
    }
    let _ = child.kill();
    let out = child.wait_with_output().unwrap();
    srv_stop.store(true, Ordering::Release);
    let _ = srv.join();

    let cli_idx = PrefixKvCacheIndex::load_from_store(&ps_cli).unwrap();
    assert_eq!(
        cli_idx.stats().entries,
        2,
        "CLI single-slot automatic startup must hydrate entry A before publishing B (got {}, stderr={})",
        persisted_entries,
        String::from_utf8_lossy(&out.stderr)
    );
    let key_a = PrefixKvCacheIndex::compute_key(&make_prefix_key_input(999, "hash_cli_a")).unwrap();
    assert_eq!(
        cli_idx.get_entry(&key_a).map(|e| e.page_ref.as_str()),
        Some("page_cli_a"),
        "entry A must survive CLI restart + publish B"
    );

    // Part 4: Corrupt `_mindfall_prefix_kv_index.json` fails closed (NEVER silently wipes)!
    let corrupt_dir = tempfile::tempdir().unwrap();
    let corrupt_store = MemoryPageStore::open(corrupt_dir.path()).unwrap();
    std::fs::write(
        corrupt_store.root().join(PREFIX_KV_INDEX_FILENAME),
        b"{not valid prefix index json",
    )
    .unwrap();
    let err = MongrelKvPageSession::open_with_store(
        &corrupt_store,
        WorkingSetBudget::default(),
        64,
        1_000_000.0,
    )
    .expect_err("corrupt persisted prefix index must fail closed on startup");
    assert!(
        err.to_string().contains("JSON") || matches!(err, mindfall::MindfallError::Json(_)),
        "unexpected error for corrupt prefix index: {err:?}"
    );
}

#[test]
fn finding5_idle_grace_interruptible_and_min_evidence_hits_selective_admission() {
    let dir = tempfile::tempdir().unwrap();
    let page_store = Arc::new(MemoryPageStore::open(dir.path().join("pages")).unwrap());
    let blob = make_mkkv_v2_blob(2);

    // Part A: Interruptible idle-grace delay (`idle_grace_ms = 140`)
    {
        let calls = Arc::new(AtomicUsize::new(0));
        let sched = AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                wait_for_idle_turn: true,
                idle_grace_ms: 600,
                ..Default::default()
            },
            Arc::new(DeterministicCompiler {
                prefix: "p_grace".into(),
                calls: Arc::clone(&calls),
                blob: blob.clone(),
            }),
            None,
            Some(Arc::clone(&page_store)),
            None,
        )
        .unwrap();

        let rec = make_mem_rec(1, "idle grace payload");
        let req = AsyncPageCompileRequest::from_evidence_records(
            1,
            1,
            sched.scope_epoch(1, 1),
            1,
            std::slice::from_ref(&rec),
            Some(MODEL_FP.into()),
            Some(TOK_FP.into()),
            None,
        )
        .unwrap();

        // Turn 0 ends -> fast Turn 1 starts after 40ms (< 600ms grace): zero overlap!
        let g0 = sched.enter_turn();
        assert_eq!(sched.enqueue(req), AsyncCompileEnqueueOutcome::Enqueued);
        drop(g0);
        thread::sleep(Duration::from_millis(40));
        let g1 = sched.enter_turn();
        assert_eq!(
            calls.load(Ordering::Acquire),
            0,
            "idle grace window must prevent compile from firing before fast Turn 1 arrives"
        );
        thread::sleep(Duration::from_millis(650));
        assert_eq!(
            calls.load(Ordering::Acquire),
            0,
            "compile must stay deferred throughout active Turn 1"
        );
        drop(g1);

        // Once genuinely idle for > 600ms, compile fires and completes cleanly.
        assert!(sched.wait_for_idle(Duration::from_secs(5)));
        assert_eq!(calls.load(Ordering::Acquire), 1);
        assert_eq!(sched.telemetry().completed, 1);
        assert!(sched.telemetry().deferred_idle_grace >= 1);
        sched.shutdown();
    }

    // Part B: Shutdown interrupts idle-grace wait immediately (does NOT stall for 5s grace!)
    {
        let calls = Arc::new(AtomicUsize::new(0));
        let sched = AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                wait_for_idle_turn: true,
                idle_grace_ms: 5_000,
                ..Default::default()
            },
            Arc::new(DeterministicCompiler {
                prefix: "p_grace_shut".into(),
                calls: Arc::clone(&calls),
                blob: blob.clone(),
            }),
            None,
            Some(Arc::clone(&page_store)),
            None,
        )
        .unwrap();
        let g = sched.enter_turn();
        let rec = make_mem_rec(2, "idle grace shutdown payload");
        let req = AsyncPageCompileRequest::from_evidence_records(
            1,
            1,
            sched.scope_epoch(1, 1),
            1,
            std::slice::from_ref(&rec),
            Some(MODEL_FP.into()),
            Some(TOK_FP.into()),
            None,
        )
        .unwrap();
        assert_eq!(sched.enqueue(req), AsyncCompileEnqueueOutcome::Enqueued);
        drop(g);
        thread::sleep(Duration::from_millis(15));
        let t0 = Instant::now();
        sched.shutdown();
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "shutdown must interrupt idle-grace sleep immediately (took {:?})",
            t0.elapsed()
        );
        assert_eq!(calls.load(Ordering::Acquire), 0);
    }

    // Part C: N-hit selective admission (`min_evidence_hits = 2`) + epoch reset
    {
        let calls = Arc::new(AtomicUsize::new(0));
        let sched = AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                min_evidence_hits: 2,
                ..Default::default()
            },
            Arc::new(DeterministicCompiler {
                prefix: "p_minhit".into(),
                calls: Arc::clone(&calls),
                blob: blob.clone(),
            }),
            None,
            Some(Arc::clone(&page_store)),
            None,
        )
        .unwrap();

        let rec = make_mem_rec(3, "min hits selective admission payload");
        let req = AsyncPageCompileRequest::from_evidence_records(
            1,
            1,
            sched.scope_epoch(1, 1),
            1,
            std::slice::from_ref(&rec),
            Some(MODEL_FP.into()),
            Some(TOK_FP.into()),
            None,
        )
        .unwrap();

        // 1st hit: skipped below threshold!
        assert_eq!(
            sched.enqueue(req.clone()),
            AsyncCompileEnqueueOutcome::SkippedBelowMinHits {
                seen: 1,
                required: 2
            }
        );
        assert_eq!(sched.telemetry().skipped_below_min_hits, 1);
        assert_eq!(calls.load(Ordering::Acquire), 0);

        // 2nd hit: admitted and compiled!
        assert_eq!(
            sched.enqueue(req.clone()),
            AsyncCompileEnqueueOutcome::Enqueued
        );
        assert!(sched.wait_for_idle(Duration::from_secs(3)));
        assert_eq!(calls.load(Ordering::Acquire), 1);
        assert_eq!(sched.telemetry().completed, 1);

        // 3rd hit: already compiled -> Deduped (NOT SkippedBelowMinHits)!
        assert_eq!(sched.enqueue(req), AsyncCompileEnqueueOutcome::Deduped);

        // After epoch bump, prior-epoch hit counts are pruned -> 1st hit at new epoch skips again!
        let ep2 = sched.bump_scope_epoch(1, 1);
        let req_ep2 = AsyncPageCompileRequest::from_evidence_records(
            1,
            1,
            ep2,
            1,
            std::slice::from_ref(&rec),
            Some(MODEL_FP.into()),
            Some(TOK_FP.into()),
            None,
        )
        .unwrap();
        assert_eq!(
            sched.enqueue(req_ep2.clone()),
            AsyncCompileEnqueueOutcome::SkippedBelowMinHits {
                seen: 1,
                required: 2
            }
        );
        assert_eq!(sched.enqueue(req_ep2), AsyncCompileEnqueueOutcome::Enqueued);
        assert!(sched.wait_for_idle(Duration::from_secs(3)));
        assert_eq!(calls.load(Ordering::Acquire), 2);
        sched.shutdown();
    }

    // Part D: CLI flag validation (`--async-compile-idle-grace-ms` & `--async-compile-min-hits`)
    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    for (args, expected) in [
        (
            vec![
                "--db",
                "/tmp/unused",
                "--async-compile-idle-grace-ms",
                "150",
            ],
            "--async-compile-idle-grace-ms requires --async-compile-pages",
        ),
        (
            vec!["--db", "/tmp/unused", "--async-compile-min-hits", "2"],
            "--async-compile-min-hits requires --async-compile-pages",
        ),
        (
            vec![
                "--db",
                "/tmp/unused",
                "--async-compile-pages",
                "--async-compile-min-hits",
                "0",
            ],
            "--async-compile-min-hits must be in 1..=1000",
        ),
    ] {
        let out = Command::new(bin).args(&args).output().unwrap();
        assert!(!out.status.success(), "args {args:?} must exit non-zero");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(expected),
            "args {args:?} expected stderr containing '{expected}', got: {stderr}"
        );
    }
}

#[test]
fn polish_3321_cap_bounds_reject_zero_and_above_hard_ceiling() {
    let dir = tempfile::tempdir().unwrap();
    let store = MemoryPageStore::open(dir.path().join("pages")).unwrap();
    let blob = make_mkkv_v2_blob(2);
    publish_mkkv_page(&store, "page_cap_check", 1, 1, 1, "cap payload", &blob);

    let err_zero = store
        .inspect_latent_metadata_with_len_and_cap("page_cap_check", 0)
        .expect_err("cap=0 must fail closed");
    assert!(
        err_zero.to_string().contains("must be in 1..="),
        "unexpected cap=0 error: {err_zero}"
    );

    let err_over = store
        .inspect_latent_metadata_with_len_and_cap(
            "page_cap_check",
            MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES + 1,
        )
        .expect_err("cap > hard ceiling must fail closed");
    assert!(
        err_over.to_string().contains("must be in 1..="),
        "unexpected over-cap error: {err_over}"
    );

    let (meta, len) = store
        .inspect_latent_metadata_with_len_and_cap("page_cap_check", 1024 * 1024)
        .expect("in-range cap must succeed");
    assert_eq!(len, blob.len());
    assert_eq!(meta.version, MONGREL_KV_VERSION_V2);
}

#[test]
fn milestone_b_v2_cold_load_mtime_freshness_wal_orphan_and_single_flight_rebuild() {
    let dir = tempfile::tempdir().unwrap();
    let page_dir = dir.path().join("pages");
    let store1 = MemoryPageStore::open(&page_dir).unwrap();
    let blob = make_mkkv_v2_blob(2);

    publish_mkkv_page(&store1, "page_init_a", 1, 1, 1, "init alpha", &blob);
    assert_eq!(store1.rebuild_page_catalog().unwrap(), 1);
    // Clean subsequent publish updates catalog via WAL + mtime sync: cold handle must NOT rebuild!
    publish_mkkv_page(&store1, "page_init_b", 1, 1, 2, "init beta", &blob);

    let cold_clean = MemoryPageStore::open(&page_dir).unwrap();
    let refs = cold_clean
        .candidate_mkkv_refs_for_memories(1, &[1, 2])
        .unwrap();
    assert_eq!(
        refs,
        vec!["page_init_a".to_string(), "page_init_b".to_string()]
    );
    let m_clean = cold_clean.metrics_snapshot();
    assert_eq!(
        m_clean.dir_scans, 0,
        "clean cold load after WAL publish must perform 0 dir scans"
    );
    assert_eq!(m_clean.catalog_rebuilds, 0);

    // Simulate external / older-binary publish (or crash before catalog sync) leaving
    // `dir.mtime > catalog.mtime`: a BRAND-NEW cold handle MUST rebuild and surface `page_ext_c`!
    let ext_dir = tempfile::tempdir().unwrap();
    let ext_store = MemoryPageStore::open(ext_dir.path()).unwrap();
    publish_mkkv_page(&ext_store, "page_ext_c", 1, 1, 3, "external gamma", &blob);
    thread::sleep(Duration::from_millis(20));
    for ext in ["raw", "lat", "manifest.json"] {
        std::fs::copy(
            ext_store.root().join(format!("page_ext_c.{ext}")),
            page_dir.join(format!("page_ext_c.{ext}")),
        )
        .unwrap();
    }

    // Spawn 4 concurrent cold readers against one shared handle: single-flight re-check under
    // `_mindfall_pages.lock` must do exactly 1 rebuild (not 4 back-to-back rebuilds)!
    let shared_cold = Arc::new(MemoryPageStore::open(&page_dir).unwrap());
    let mut handles = Vec::new();
    for _ in 0..4 {
        let s = Arc::clone(&shared_cold);
        handles.push(thread::spawn(move || {
            s.candidate_mkkv_refs_for_memories(1, &[1, 2, 3]).unwrap()
        }));
    }
    for h in handles {
        let got = h.join().unwrap();
        assert_eq!(
            got,
            vec![
                "page_ext_c".to_string(),
                "page_init_a".to_string(),
                "page_init_b".to_string()
            ]
        );
    }
    assert_eq!(
        shared_cold.metrics_snapshot().catalog_rebuilds,
        1,
        "concurrent stamp-miss readers must perform exactly 1 single-flight rebuild"
    );

    // Simulate crash between WAL catalog `Put` and manifest rename: orphan `Put` in catalog
    // resolves cleanly as missing and is evicted without failing.
    let mut hash_buf = Vec::new();
    hash_buf.extend_from_slice(b"mkkv_exact_v1\0");
    hash_buf.extend_from_slice(&1i64.to_le_bytes());
    hash_buf.extend_from_slice(&1u64.to_le_bytes());
    hash_buf.extend_from_slice(&99i64.to_le_bytes());
    let orphan_exact_hash = xxhash_rust::xxh3::xxh3_64(&hash_buf);
    let mut cat_f = std::fs::OpenOptions::new()
        .append(true)
        .open(page_dir.join(PAGE_CATALOG_FILENAME))
        .unwrap();
    writeln!(
        cat_f,
        "{{\"op\":\"put\",\"entry\":{{\"page_ref\":\"orphan_pre_rename\",\"tenant_id\":1,\"repo_id\":1,\"memory_id\":99,\"constituent_memory_ids\":[99],\"representation_kind\":\"mongrel_kv\",\"quantization\":\"mixed_v2\",\"is_composite\":false,\"policy_generation\":1,\"revision_id\":99,\"valid_from_ts\":1000,\"constituents_valid\":true,\"exact_bundle_hash\":{orphan_exact_hash}}}}}"
    )
    .unwrap();
    cat_f.sync_data().unwrap();
    drop(cat_f);

    let after_orphan = MemoryPageStore::open(&page_dir).unwrap();
    assert_eq!(
        after_orphan
            .candidate_mkkv_refs_for_memories(1, &[99])
            .unwrap(),
        vec!["orphan_pre_rename".to_string()]
    );
    assert!(after_orphan
        .try_read_manifest("orphan_pre_rename")
        .unwrap()
        .is_none());
    after_orphan.evict_missing_catalog_ref("orphan_pre_rename");
    assert!(after_orphan
        .candidate_mkkv_refs_for_memories(1, &[99])
        .unwrap()
        .is_empty());
}

#[test]
fn milestone_b_v2_watcher_invalidation_and_concurrent_writers_never_resurrect() {
    let dir = tempfile::tempdir().unwrap();
    let page_store = Arc::new(MemoryPageStore::open(dir.path().join("pages")).unwrap());

    // Part A: Watcher invalidates A on disk after pre-invalidation snapshot S1={A,B} was captured.
    // Flushing S1 (and even a follow-up S2={A,B,C} from the same un-notified session) MUST NEVER
    // resurrect A, while preserving B and C!
    let inp_a = make_prefix_key_input(1, "hash_a");
    let inp_b = make_prefix_key_input(2, "hash_b");
    let inp_c = make_prefix_key_input(3, "hash_c");
    let key_a = PrefixKvCacheIndex::compute_key(&inp_a).unwrap();
    let key_b = PrefixKvCacheIndex::compute_key(&inp_b).unwrap();
    let key_c = PrefixKvCacheIndex::compute_key(&inp_c).unwrap();

    let mut seed = PrefixKvCacheIndex::new();
    seed.insert(&inp_a, "page_a", 64, 2, None).unwrap();
    seed.save_to_store(&page_store).unwrap();

    let mut writer1 = PrefixKvCacheIndex::load_from_store(&page_store).unwrap();
    writer1.insert(&inp_b, "page_b", 64, 2, None).unwrap();
    let snap1 = writer1.snapshot_for_persist();

    // Watcher invalidates memory 1 (A) and commits bumped disk_revision + tombstones!
    let evicted = invalidate_sync_report_kv_cache(&page_store, 1, &[1]).unwrap();
    assert_eq!(evicted, 1);
    assert!(PrefixKvCacheIndex::load_from_store(&page_store)
        .unwrap()
        .is_empty());

    // Racing pre-invalidation snapshot S1={A,B} flushes AFTER watcher: A MUST NOT resurrect!
    PrefixKvCacheIndex::save_snapshot_to_store(&snap1, &page_store).unwrap();
    let after_s1 = PrefixKvCacheIndex::load_from_store(&page_store).unwrap();
    assert!(
        after_s1.get_entry(&key_a).is_none(),
        "stale snapshot S1 must NEVER resurrect watcher-invalidated A"
    );
    assert_eq!(
        after_s1.get_entry(&key_b).map(|e| e.page_ref.as_str()),
        Some("page_b")
    );

    // Follow-up snapshot S2={A,B,C} from the same un-notified writer1 MUST STILL NOT resurrect A!
    writer1.insert(&inp_c, "page_c", 64, 2, None).unwrap();
    let snap2 = writer1.snapshot_for_persist();
    PrefixKvCacheIndex::save_snapshot_to_store(&snap2, &page_store).unwrap();
    let after_s2 = PrefixKvCacheIndex::load_from_store(&page_store).unwrap();
    assert!(
        after_s2.get_entry(&key_a).is_none(),
        "follow-up snapshot S2 must STILL NOT resurrect watcher-invalidated A"
    );
    assert_eq!(
        after_s2.get_entry(&key_b).map(|e| e.page_ref.as_str()),
        Some("page_b")
    );
    assert_eq!(
        after_s2.get_entry(&key_c).map(|e| e.page_ref.as_str()),
        Some("page_c")
    );

    // Part B: Two independent writers concurrently adding D and E from the same base preserve BOTH!
    let inp_d = make_prefix_key_input(4, "hash_d");
    let inp_e = make_prefix_key_input(5, "hash_e");
    let key_d = PrefixKvCacheIndex::compute_key(&inp_d).unwrap();
    let key_e = PrefixKvCacheIndex::compute_key(&inp_e).unwrap();
    let mut proc_a = PrefixKvCacheIndex::load_from_store(&page_store).unwrap();
    let mut proc_b = PrefixKvCacheIndex::load_from_store(&page_store).unwrap();
    proc_a.insert(&inp_d, "page_d", 64, 2, None).unwrap();
    proc_b.insert(&inp_e, "page_e", 64, 2, None).unwrap();
    proc_a.save_to_store(&page_store).unwrap();
    proc_b.save_to_store(&page_store).unwrap();
    let merged = PrefixKvCacheIndex::load_from_store(&page_store).unwrap();
    assert_eq!(
        merged.get_entry(&key_d).map(|e| e.page_ref.as_str()),
        Some("page_d")
    );
    assert_eq!(
        merged.get_entry(&key_e).map(|e| e.page_ref.as_str()),
        Some("page_e")
    );

    // Part C: Pre-first-flush race (watcher invalidates memory 10 BEFORE first snapshot G1 hits disk).
    let ps_empty = MemoryPageStore::open(dir.path().join("pages_empty_race")).unwrap();
    let inp_10 = make_prefix_key_input(10, "hash_10");
    let key_10 = PrefixKvCacheIndex::compute_key(&inp_10).unwrap();
    let mut w_pre = PrefixKvCacheIndex::new();
    w_pre.insert(&inp_10, "page_10", 64, 2, None).unwrap();
    let snap_g1 = w_pre.snapshot_for_persist();
    assert_eq!(
        invalidate_sync_report_kv_cache(&ps_empty, 1, &[10]).unwrap(),
        0
    );
    PrefixKvCacheIndex::save_snapshot_to_store(&snap_g1, &ps_empty).unwrap();
    let reloaded_empty = PrefixKvCacheIndex::load_from_store(&ps_empty).unwrap();
    assert!(
        reloaded_empty.get_entry(&key_10).is_none(),
        "pre-first-flush snapshot G1 must not resurrect watcher-invalidated memory 10"
    );
}

#[test]
fn milestone_b_v2_hybrid_corrupt_skip_readonly_hydration_and_standalone_prewarm_invalidation() {
    let dir = tempfile::tempdir().unwrap();
    let page_dir = dir.path().join("pages");
    let page_store = Arc::new(MemoryPageStore::open(&page_dir).unwrap());
    let db = Arc::new(MindfallStore::create(dir.path().join("db"), 16).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(16));

    // Part A: Automatic hybrid selection skips ONE corrupt cataloged manifest instead of aborting
    // the entire turn, while explicit `--kv-page <corrupt>` still fails closed!
    let c_hyb = "hybrid resilience marker H_RES_901";
    insert_mem(&db, &embedder, 1, 1, 1, "mb::hyb", c_hyb, 100);
    let mhsp = make_valid_mhsp_v2_bytes(4, 4096);
    let env = HybridEnvelope::decode(&mhsp).unwrap();
    let psha: String = env
        .prefix_token_sha256
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let raw = c_hyb.as_bytes().to_vec();
    let raw_hash = sha256_bytes_hex(&raw);
    let sys_sha = sha256_bytes_hex(b"sys_hyb_test");
    let sep = "\u{241f}MINDFALL-SPLIT\u{241f}";
    let ord_rev = OrderedRevision {
        memory_id: 1,
        lineage_id: 1,
        revision_id: 1,
        repo_id: 1,
        valid_from_ts: 100,
        valid_to_ts: VALID_OPEN_END,
        content_hash: raw_hash.clone(),
    };
    let publish_qwen4 = |pref: &str| {
        let m = MemoryPageManifest {
            memory_id: 1,
            revision_id: 1,
            parent_id: None,
            lineage_id: 1,
            principal_scope: (1, 1),
            policy_generation: 1,
            transaction_generation: 1,
            valid_from_ts: 100,
            valid_to_ts: VALID_OPEN_END,
            content_hash: raw_hash.clone(),
            source_byte_ranges: vec![(0, raw.len())],
            tokenizer_fingerprint: HYBRID_TOK_FP_HEX.into(),
            token_ids: Vec::new(),
            byte_token_map: Vec::new(),
            embedder_fingerprint: String::new(),
            representation_kind: "qwen4_hybrid_state".into(),
            model_fingerprint: HYBRID_MODEL_FP_HEX.into(),
            adapter_fingerprint: Some(HYBRID_ZERO_ADAPTER_HEX.into()),
            layer_set: vec![0, 1],
            shape: vec![1, 4, 2],
            dtype: "f16".into(),
            quantization: "qwen4_hybrid_state_v2".into(),
            position_contract: "zero_based_v1".into(),
            payload_reference: pref.into(),
            checksum: compute_combined_checksum(&raw, Some(&mhsp)),
            manifest_hmac_hex: None,
            manifest_schema: Some(2),
            ordered_revisions: vec![ord_rev.clone()],
            prefix_token_sha256: Some(psha.clone()),
            n_pos: Some(4),
            tmax: Some(4096),
            enable_thinking: Some(false),
            separator: Some(sep.into()),
            family: Some("qwen4".into()),
            question_sha256: None,
            system_prompt_sha256: Some(sys_sha.clone()),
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
        page_store
            .stage_and_publish(
                &m,
                &PagePayload {
                    raw_bytes: raw.clone(),
                    latent_blob: Some(mhsp.clone()),
                },
            )
            .unwrap();
    };
    publish_qwen4("hs_a_corrupt");
    publish_qwen4("hs_b_intact");
    assert_eq!(page_store.rebuild_page_catalog().unwrap(), 2);
    // Corrupt `hs_a_corrupt.manifest.json` after it is cataloged.
    std::fs::write(
        page_dir.join("hs_a_corrupt.manifest.json"),
        b"{not valid json",
    )
    .unwrap();

    let contract_json = serde_json::json!({
        "family": "qwen4",
        "arch": "qwen4exp",
        "tripi_version": "1.16.2",
        "gguf_sha256": HYBRID_MODEL_FP_HEX,
        "tokenizer_sha256": HYBRID_TOK_FP_HEX,
        "renderer": "qwen4-builtin",
        "use_jinja": false,
        "enable_thinking": false,
        "reasoning_effort": null,
        "separator": sep,
        "model_fingerprint": HYBRID_MODEL_FP_HEX,
        "tokenizer_fingerprint": HYBRID_TOK_FP_HEX,
        "tripi_model_fp": HYBRID_MODEL_FP_HEX,
        "max_hybrid_page_bytes": 0,
        "renderer_digest": "renderer-digest-1",
        "user_content_verbatim": true,
        "add_special": false,
        "add_generation_prompt": true,
        "system_prompt": null,
        "stop": ["</mem_query>", "<|im_end|>"],
        "assistant_prefix_utf8": "<|im_start|>assistant\n",
        "assistant_prefix_sha256": "prefix-sha",
        "continuation_sha256": "continuation-sha",
        "prompt_matrix": [
            {"name": "user_thinking_off", "sha256": "a", "utf8_path": "/tmp/a.txt"},
            {"name": "assistant_prefill", "sha256": "b", "utf8_path": "/tmp/b.txt"}
        ]
    })
    .to_string();
    let contract = mindfall::model_family::FamilyContract::from_json_str(&contract_json).unwrap();
    let packed = mindfall::runtime::PackedHybridPrefix {
        packed_evidence: c_hyb.into(),
        ordered_revisions: vec![ord_rev],
        raw_bytes: raw.clone(),
        question: "what is H_RES_901?".into(),
        system_prompt: Some("sys_hyb_test".into()),
        system_prompt_sha256: sys_sha,
        question_sha256: sha256_bytes_hex(b"what is H_RES_901?"),
        messages: Vec::new(),
        separator: sep.into(),
    };
    let cfg_hyb = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 100,
        ..Default::default()
    };
    let rt_auto = MindfallRuntime::new(
        Arc::clone(&db),
        RecordingKvBackend::new("HYB_AUTO_OK").with_family_contract(contract.clone()),
        Some(Arc::clone(&embedder) as _),
        cfg_hyb.clone(),
    )
    .with_kv_page_store(Some(Arc::clone(&page_store)));
    let sel = rt_auto
        .select_hybrid_page(HybridFamily::Qwen4, &packed, &page_store)
        .expect("automatic hybrid selection must skip corrupt hs_a_corrupt and pick hs_b_intact")
        .expect("must select hs_b_intact");
    assert_eq!(sel.page_ref, "hs_b_intact");

    let rt_explicit = MindfallRuntime::new(
        Arc::clone(&db),
        RecordingKvBackend::new("HYB_EXP").with_family_contract(contract),
        Some(Arc::clone(&embedder) as _),
        cfg_hyb,
    )
    .with_kv_page_store(Some(Arc::clone(&page_store)))
    .with_kv_page_ref(Some("hs_a_corrupt".into()));
    assert!(
        rt_explicit
            .select_hybrid_page(HybridFamily::Qwen4, &packed, &page_store)
            .is_err(),
        "explicit --kv-page pointing at corrupt manifest must still fail closed"
    );

    // Part B: Read-only page store hydration succeeds lock-free on `chmod 555` directory!
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let ro_dir = dir.path().join("ro_pages");
        let ro_store = MemoryPageStore::open(&ro_dir).unwrap();
        let inp = make_prefix_key_input(77, "ro_hash");
        let mut idx = PrefixKvCacheIndex::new();
        idx.insert(&inp, "p_readonly_ok", 64, 2, None).unwrap();
        idx.save_to_store(&ro_store).unwrap();
        let _ = std::fs::remove_file(ro_dir.join("_mindfall_pages.lock"));
        std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o555)).unwrap();
        let ro_reopened = MemoryPageStore::open(&ro_dir).unwrap();
        let loaded_res = MongrelKvPageSession::open_with_store(
            &ro_reopened,
            WorkingSetBudget::default(),
            128,
            1_000_000.0,
        );
        std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        let sess_ro = loaded_res.expect("read-only store hydration must succeed lock-free");
        assert_eq!(sess_ro.prefix_index.stats().entries, 1);
    }

    // Part C: Multi-slot prewarm mode (`kv_page_session: None`, `standalone_prefix_index: Some`)
    // prunes AND persists invalidation on committed runtime mutations!
    let prewarm_dir = dir.path().join("prewarm_pages");
    let prewarm_store = Arc::new(MemoryPageStore::open(&prewarm_dir).unwrap());
    let prewarm_db = Arc::new(MindfallStore::create(dir.path().join("prewarm_db"), 16).unwrap());
    {
        let ctrl = ExecutionControl::new(None);
        let vec = embedder
            .embed(EmbeddingRequest {
                texts: &["prewarm alpha token PW_ALPHA_1"],
                control: &ctrl,
                trace_id: "pw",
            })
            .unwrap()
            .vectors
            .into_iter()
            .next()
            .unwrap();
        prewarm_db
            .insert_memory(&MemoryInput {
                id: 1,
                tenant_id: 1,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "note".into(),
                origin_lineage_id: 1,
                symbol_path: "mb::pw".into(),
                content: "prewarm alpha token PW_ALPHA_1".into(),
                dense_vec: Some(vec),
                sparse_terms: encode_boosted_sparse_terms("prewarm alpha token PW_ALPHA_1", 2.5),
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
                superseded_by: None,
                trust_ring: mindfall::store::MemoryTrustRing::AssistantDerived,
            })
            .unwrap();
    }
    let blob = make_mkkv_v2_blob(2);
    let standalone_idx = Arc::new(Mutex::new(PrefixKvCacheIndex::new()));
    let calls = Arc::new(AtomicUsize::new(0));
    let sched = Arc::new(
        AsyncPageCompileScheduler::with_standalone_prefix_index(
            AsyncPageCompileConfig {
                enabled: true,
                persist_prefix_index: true,
                ..Default::default()
            },
            Arc::new(DeterministicCompiler {
                prefix: "p_pw".into(),
                calls: Arc::clone(&calls),
                blob,
            }),
            Some(Arc::clone(&prewarm_db)),
            Some(Arc::clone(&prewarm_store)),
            None,
            Some(Arc::clone(&standalone_idx)),
        )
        .unwrap(),
    );

    let rec1 = prewarm_db.get_memory(1).unwrap().unwrap();
    let req1 = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        sched.scope_epoch(1, 1),
        1,
        std::slice::from_ref(&rec1),
        Some(MODEL_FP.into()),
        Some(TOK_FP.into()),
        None,
    )
    .unwrap();
    assert_eq!(sched.enqueue(req1), AsyncCompileEnqueueOutcome::Enqueued);
    assert!(sched.wait_for_idle(Duration::from_secs(5)));
    assert!(sched.wait_for_persist_idle(Duration::from_secs(5)));
    assert_eq!(standalone_idx.lock().unwrap().stats().entries, 1);
    assert_eq!(
        PrefixKvCacheIndex::load_from_store(&prewarm_store)
            .unwrap()
            .stats()
            .entries,
        1
    );

    // Trigger a committed `<mem_retire>` mutation in `MindfallRuntime` with `kv_page_session: None`:
    let mut rt_pw = MindfallRuntime::new(
        Arc::clone(&prewarm_db),
        RecordingKvBackend::new("<mem_retire id=\"1\" reason=\"obsolete\"/>RETIRED_OK"),
        Some(Arc::clone(&embedder) as _),
        RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            allow_mutations: true,
            allow_retire: true,
            now_ns: 200,
            ..Default::default()
        },
    )
    .with_kv_page_store(Some(Arc::clone(&prewarm_store)))
    .with_async_page_compiler(Some(Arc::clone(&sched)));
    let _ = rt_pw.run_turn("retire PW_ALPHA_1").unwrap();
    assert!(sched.wait_for_persist_idle(Duration::from_secs(5)));
    assert_eq!(
        standalone_idx.lock().unwrap().stats().entries,
        0,
        "standalone prewarm prefix index must evict mutated memory"
    );
    assert_eq!(
        PrefixKvCacheIndex::load_from_store(&prewarm_store)
            .unwrap()
            .stats()
            .entries,
        0,
        "persisted prefix index in standalone prewarm mode must evict mutated memory"
    );
    sched.shutdown();
}

#[test]
fn milestone_b_v3_wal_publish_concurrent_evict_never_hides_durable_page() {
    let dir = tempfile::tempdir().unwrap();
    let page_store = Arc::new(MemoryPageStore::open(dir.path().join("pages")).unwrap());
    let blob = make_mkkv_v2_blob(2);

    publish_mkkv_page(&page_store, "page_seed", 1, 1, 1, "seed", &blob);
    assert_eq!(page_store.rebuild_page_catalog().unwrap(), 1);

    // Direct post-publish eviction attempt on a durable manifest must be a no-op!
    page_store.evict_missing_catalog_ref("page_seed");
    assert_eq!(
        page_store
            .candidate_mkkv_refs_for_memories(1, &[1])
            .unwrap(),
        vec!["page_seed".to_string()],
        "evict_missing_catalog_ref must never evict a page whose manifest exists on disk"
    );

    // Concurrent WAL publish + aggressive eviction hammer across 32 pages:
    // not a single durable published page may be hidden in `self.catalog`!
    let stop = Arc::new(AtomicBool::new(false));
    let stop_c = Arc::clone(&stop);
    let ps_c = Arc::clone(&page_store);
    let evictor = thread::spawn(move || {
        while !stop_c.load(Ordering::Acquire) {
            for i in 0..32usize {
                ps_c.evict_missing_catalog_ref(&format!("page_wal_conc_{i:02}"));
            }
            thread::yield_now();
        }
    });

    for i in 0..32usize {
        let pref = format!("page_wal_conc_{i:02}");
        publish_mkkv_page(
            &page_store,
            &pref,
            1,
            1,
            100 + i as i64,
            &format!("wal conc {i}"),
            &blob,
        );
    }
    stop.store(true, Ordering::Release);
    evictor.join().unwrap();

    for i in 0..32usize {
        let expected = format!("page_wal_conc_{i:02}");
        let got = page_store
            .candidate_mkkv_refs_for_memories(1, &[100 + i as i64])
            .unwrap();
        assert_eq!(
            got,
            vec![expected.clone()],
            "concurrent evict_missing_catalog_ref hid durable WAL-published page {expected}"
        );
    }
}

#[test]
fn milestone_b_v3_a_v2_readmission_and_persistence_after_watcher_invalidation() {
    let dir = tempfile::tempdir().unwrap();
    let page_store = Arc::new(MemoryPageStore::open(dir.path().join("pages")).unwrap());
    let blob = make_mkkv_v2_blob(2);

    // Path 1: `prepare_page_with_mode` -> `save_to_store` after external watcher invalidation!
    // Seed A_v1(mem=42) on disk and hydrate session `sess` at disk_revision=1.
    publish_mkkv_page(
        &page_store,
        "page_42_v1",
        1,
        1,
        42,
        "alpha v1 payload",
        &blob,
    );
    let mut sess = MongrelKvPageSession::new(WorkingSetBudget::default(), 128, 1_000_000.0);
    let _ = sess
        .prepare_page_with_mode(
            &page_store,
            "page_42_v1",
            1,
            1,
            1,
            1,
            1_500,
            TOK_FP,
            MODEL_FP,
            None,
            MongrelKvScope::Fa5To23GlobalOnly,
            ExpectedPageQuant::MixedV2,
            0,
            0,
            PagePrepareMode::WireOnly,
        )
        .unwrap();
    sess.prefix_index.save_to_store(&page_store).unwrap();
    let mut sess_reopened = MongrelKvPageSession::open_with_store(
        &page_store,
        WorkingSetBudget::default(),
        128,
        1_000_000.0,
    )
    .unwrap();
    assert_eq!(sess_reopened.prefix_index.stats().entries, 1);

    // External watcher invalidates memory 42 on disk (evicting A_v1, bumping disk_revision + tombstone).
    assert_eq!(
        invalidate_sync_report_kv_cache(&page_store, 1, &[42]).unwrap(),
        1
    );

    // Publish freshly compiled A_v2(mem=42, new content_hash) and admit via `prepare_page_with_mode`:
    publish_mkkv_page(
        &page_store,
        "page_42_v2",
        1,
        1,
        42,
        "alpha v2 UPDATED payload",
        &blob,
    );
    let _ = sess_reopened
        .prepare_page_with_mode(
            &page_store,
            "page_42_v2",
            1,
            1,
            1,
            1,
            1_500,
            TOK_FP,
            MODEL_FP,
            None,
            MongrelKvScope::Fa5To23GlobalOnly,
            ExpectedPageQuant::MixedV2,
            0,
            0,
            PagePrepareMode::WireOnly,
        )
        .unwrap();
    sess_reopened
        .prefix_index
        .save_to_store(&page_store)
        .unwrap();

    let mut reloaded1 = PrefixKvCacheIndex::load_from_store(&page_store).unwrap();
    assert_eq!(
        reloaded1.stats().entries,
        1,
        "fresh A_v2 admitted via prepare_page after watcher invalidation MUST persist (not dropped)"
    );
    let key_42_v2_ref = reloaded1
        .lookup(
            &MongrelKvPrefixKeyInput {
                tenant_id: 1,
                repo_id: 1,
                snapshot_epoch: 1,
                policy_generation: 1,
                ordered_revisions: vec![(42, 1_000, sha256_bytes_hex(b"alpha v2 UPDATED payload"))],
                tokenizer_fingerprint: TOK_FP.into(),
                model_fingerprint: MODEL_FP.into(),
                adapter_fingerprint: None,
                scope: MongrelKvScope::Fa5To23GlobalOnly,
                quant: KvQuantKind::Bf16,
                position_contract: "zero_based_v1".into(),
                format_version: Some(MONGREL_KV_VERSION_V2),
                layer_quants: Some(vec![
                    (5, KvQuantKind::Int4Group32),
                    (11, KvQuantKind::Int4Group32),
                    (17, KvQuantKind::Int4Group32),
                    (23, KvQuantKind::Int8Group32),
                ]),
                system_prompt_sha256: None,
            },
            None,
        )
        .unwrap();
    assert_eq!(key_42_v2_ref.as_deref(), Some("page_42_v2"));

    // Path 2: Headless `AsyncPageCompileScheduler` (`store: None`) compiles fresh A_v2(mem=55)
    // AFTER watcher invalidation of mem=55 -> reconciles base_disk_revision and persists A_v2!
    let ps2 = Arc::new(MemoryPageStore::open(dir.path().join("pages_headless")).unwrap());
    let sess2 = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget::default(),
        128,
        1_000_000.0,
    )));
    let calls = Arc::new(AtomicUsize::new(0));
    let sched = AsyncPageCompileScheduler::new(
        AsyncPageCompileConfig {
            enabled: true,
            persist_prefix_index: true,
            ..Default::default()
        },
        Arc::new(DeterministicCompiler {
            prefix: "p_hl".into(),
            calls: Arc::clone(&calls),
            blob: blob.clone(),
        }),
        None,
        Some(Arc::clone(&ps2)),
        Some(Arc::clone(&sess2)),
    )
    .unwrap();
    let rec55_v1 = make_mem_rec(55, "mem 55 v1");
    let req55_v1 = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        sched.scope_epoch(1, 1),
        1,
        std::slice::from_ref(&rec55_v1),
        Some(MODEL_FP.into()),
        Some(TOK_FP.into()),
        None,
    )
    .unwrap();
    assert_eq!(
        sched.enqueue(req55_v1),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    assert!(sched.wait_for_idle(Duration::from_secs(5)));
    assert!(sched.wait_for_persist_idle(Duration::from_secs(5)));

    // External watcher invalidates memory 55 on disk!
    assert_eq!(invalidate_sync_report_kv_cache(&ps2, 1, &[55]).unwrap(), 1);

    // Enqueue fresh A_v2(mem=55, updated content) AFTER watcher invalidation:
    let mut rec55_v2 = make_mem_rec(55, "mem 55 v2 POST WATCHER");
    rec55_v2.valid_from_ts = 2_000;
    let req55_v2 = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        sched.scope_epoch(1, 1),
        1,
        std::slice::from_ref(&rec55_v2),
        Some(MODEL_FP.into()),
        Some(TOK_FP.into()),
        None,
    )
    .unwrap();
    assert_eq!(
        sched.enqueue(req55_v2),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    assert!(sched.wait_for_idle(Duration::from_secs(5)));
    assert!(sched.wait_for_persist_idle(Duration::from_secs(5)));
    let reloaded2 = PrefixKvCacheIndex::load_from_store(&ps2).unwrap();
    assert_eq!(
        reloaded2.stats().entries,
        1,
        "headless store:None compile of fresh A_v2 after watcher invalidation MUST persist"
    );
    sched.shutdown();

    // Path 3: Unreconciled insert after off-lock `save_to_store` CANNOT mask a watcher tombstone
    // (stamps `reconciled_disk_revision`, NOT off-lock `base_disk_revision`), whereas calling
    // `reconcile_from_store()` advances `reconciled_disk_revision` so fresh A_v3 persists cleanly!
    let mut writer = PrefixKvCacheIndex::new();
    let inp_v1 = make_prefix_key_input(42, "h42_v1");
    let inp_unreconciled = make_prefix_key_input(42, "h42_unrec");
    let inp_v3 = make_prefix_key_input(42, "h42_v3");
    let key_v1 = writer.insert(&inp_v1, "p42_v1", 64, 2, None).unwrap();
    let ps3 = MemoryPageStore::open(dir.path().join("pages_direct_save")).unwrap();
    writer.save_to_store(&ps3).unwrap();
    assert_eq!(invalidate_sync_report_kv_cache(&ps3, 1, &[42]).unwrap(), 1);
    // First save reconciles disk (dropping v1) without reconciling live `writer`.
    writer.save_to_store(&ps3).unwrap();
    let key_unrec = writer
        .insert(&inp_unreconciled, "p42_unrec", 64, 2, None)
        .unwrap();
    writer.save_to_store(&ps3).unwrap();
    let after_unrec = PrefixKvCacheIndex::load_from_store(&ps3).unwrap();
    assert!(
        after_unrec.get_entry(&key_unrec).is_none(),
        "unreconciled insert after off-lock save_to_store must NOT bypass watcher tombstone"
    );
    // Now explicitly reconcile live `writer`, then insert fresh A_v3 -> persists cleanly!
    writer.reconcile_from_store(&ps3).unwrap();
    let key_v3 = writer.insert(&inp_v3, "p42_v3", 64, 2, None).unwrap();
    writer.save_to_store(&ps3).unwrap();
    let reloaded3 = PrefixKvCacheIndex::load_from_store(&ps3).unwrap();
    assert!(reloaded3.get_entry(&key_v1).is_none());
    assert_eq!(
        reloaded3.get_entry(&key_v3).map(|e| e.page_ref.as_str()),
        Some("p42_v3"),
        "fresh A_v3 inserted after reconcile_from_store must persist cleanly"
    );
}

#[test]
fn milestone_b_v4_reconciled_rev_warm_hit_denial_headless_order_and_multi_save_merge() {
    let dir = tempfile::tempdir().unwrap();
    let blob = make_mkkv_v2_blob(2);

    // 1. P1 #1: Off-lock persist drops watcher-revoked A on disk and advances base_disk_revision
    //    WITHOUT advancing `reconciled_disk_revision`, so warm-hit in `prepare_page_with_mode`
    //    STILL detects the external tombstone and denies serving revoked A from decoded_cache!
    let ps1 = Arc::new(MemoryPageStore::open(dir.path().join("pages_warm_deny")).unwrap());
    publish_mkkv_page(&ps1, "page_a_rev", 1, 1, 1, "alpha warm rev payload", &blob);
    publish_mkkv_page(&ps1, "page_b_ok", 1, 1, 2, "beta ok payload", &blob);
    let mut sess = MongrelKvPageSession::new(WorkingSetBudget::default(), 128, 1_000_000.0);
    let prep_a = sess
        .prepare_page_with_mode(
            &ps1,
            "page_a_rev",
            1,
            1,
            1,
            1,
            1_500,
            TOK_FP,
            MODEL_FP,
            None,
            MongrelKvScope::Fa5To23GlobalOnly,
            ExpectedPageQuant::MixedV2,
            0,
            0,
            PagePrepareMode::WireOnly,
        )
        .unwrap();
    assert!(!prep_a.cache_hit);
    // Warm hit works before revocation:
    let warm_before = sess
        .prepare_page_with_mode(
            &ps1,
            "page_a_rev",
            1,
            1,
            1,
            1,
            1_500,
            TOK_FP,
            MODEL_FP,
            None,
            MongrelKvScope::Fa5To23GlobalOnly,
            ExpectedPageQuant::MixedV2,
            0,
            0,
            PagePrepareMode::WireOnly,
        )
        .unwrap();
    assert!(warm_before.cache_hit);
    sess.prefix_index.save_to_store(&ps1).unwrap();

    // Watcher invalidates memory 1 on disk -> disk_rev = 2.
    assert_eq!(invalidate_sync_report_kv_cache(&ps1, 1, &[1]).unwrap(), 1);
    // Session persists a snapshot containing {A, B} -> disk writes {B} at disk_rev = 3,
    // advancing shared_base_disk_rev to 3 while A stays in memory and reconciled_disk_rev stays 0!
    let inp_b = make_prefix_key_input(2, &sha256_bytes_hex(b"beta ok payload"));
    sess.prefix_index
        .insert(&inp_b, "page_b_ok", blob.len(), 2, None)
        .unwrap();
    let snap = sess.prefix_index.snapshot_for_persist();
    PrefixKvCacheIndex::save_snapshot_to_store(&snap, &ps1).unwrap();

    // Now calling `prepare_page_with_mode` for revoked A MUST NOT serve warm cache_hit == true!
    let after_rev = sess
        .prepare_page_with_mode(
            &ps1,
            "page_a_rev",
            1,
            1,
            1,
            1,
            1_500,
            TOK_FP,
            MODEL_FP,
            None,
            MongrelKvScope::Fa5To23GlobalOnly,
            ExpectedPageQuant::MixedV2,
            0,
            0,
            PagePrepareMode::WireOnly,
        )
        .unwrap();
    assert!(
        !after_rev.cache_hit,
        "warm-hit lookup MUST detect external watcher tombstone and deny serving revoked A from decoded_cache even after off-lock persist"
    );

    // 2. P1 #2: Headless (`store: None`) pre-watcher queued job MUST be rejected even if a
    //    later post-watcher job already reconciled `session_reconciled_disk_rev`!
    struct GatedCompiler {
        gate_mem_id: i64,
        started: Arc<AtomicBool>,
        release: Arc<AtomicBool>,
        blob: Vec<u8>,
    }
    impl PageCompiler for GatedCompiler {
        fn compile_page(
            &self,
            req: &AsyncPageCompileRequest,
        ) -> mindfall::Result<CompiledPageArtifact> {
            let mid = req.evidence_items[0].memory_id;
            if mid == self.gate_mem_id {
                self.started.store(true, Ordering::Release);
                let deadline = Instant::now() + Duration::from_secs(5);
                while !self.release.load(Ordering::Acquire) && Instant::now() < deadline {
                    thread::sleep(Duration::from_millis(5));
                }
            }
            CompiledPageArtifact::from_mongrel_kv_v2(
                req,
                format!("p_hl_ord_{mid}"),
                self.blob.clone(),
                TOK_FP,
                MODEL_FP,
                None,
                "zero_based_v1",
                None,
            )
        }
    }
    let ps2 = Arc::new(MemoryPageStore::open(dir.path().join("pages_hl_order")).unwrap());
    let sess2 = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget::default(),
        128,
        1_000_000.0,
    )));
    let started = Arc::new(AtomicBool::new(false));
    let release = Arc::new(AtomicBool::new(false));
    let sched = AsyncPageCompileScheduler::new(
        AsyncPageCompileConfig {
            enabled: true,
            persist_prefix_index: true,
            ..Default::default()
        },
        Arc::new(GatedCompiler {
            gate_mem_id: 88,
            started: Arc::clone(&started),
            release: Arc::clone(&release),
            blob: blob.clone(),
        }),
        None,
        Some(Arc::clone(&ps2)),
        Some(Arc::clone(&sess2)),
    )
    .unwrap();
    // Seed disk_rev = 1 before enqueuing Job 1 (mem=88) at enqueued_disk_rev = 1.
    let mut seed2 = PrefixKvCacheIndex::new();
    seed2
        .insert(
            &make_prefix_key_input(70, "seed70"),
            "p_seed70",
            64,
            2,
            None,
        )
        .unwrap();
    seed2.save_to_store(&ps2).unwrap();

    let rec88 = make_mem_rec(88, "mem 88 pre-watcher");
    let req88 = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        sched.scope_epoch(1, 1),
        1,
        std::slice::from_ref(&rec88),
        Some(MODEL_FP.into()),
        Some(TOK_FP.into()),
        None,
    )
    .unwrap();
    assert_eq!(sched.enqueue(req88), AsyncCompileEnqueueOutcome::Enqueued);
    let wait_start = Instant::now();
    while !started.load(Ordering::Acquire) && wait_start.elapsed() < Duration::from_secs(3) {
        thread::sleep(Duration::from_millis(5));
    }
    assert!(started.load(Ordering::Acquire));

    // Watcher invalidates memory 88 on disk (disk_rev = 2) WHILE Job 1 is mid-compile!
    let _ = invalidate_sync_report_kv_cache(&ps2, 1, &[88]).unwrap();
    release.store(true, Ordering::Release);
    assert!(sched.wait_for_idle(Duration::from_secs(5)));
    assert!(sched.wait_for_persist_idle(Duration::from_secs(5)));
    assert!(
        !ps2.manifest_exists("p_hl_ord_88"),
        "pre-watcher headless compile of mem 88 must be quarantined and rejected"
    );
    let reloaded2 = PrefixKvCacheIndex::load_from_store(&ps2).unwrap();
    assert_eq!(
        reloaded2.stats().entries,
        1,
        "only seed70 may remain on disk; pre-watcher mem 88 must NOT be admitted"
    );
    sched.shutdown();

    // 3. P1 #6: 2nd and 3rd same-writer saves MUST preserve previously merged external entries!
    let ps6 = MemoryPageStore::open(dir.path().join("pages_multi_save")).unwrap();
    let inp_a = make_prefix_key_input(1, "ms_a");
    let inp_b = make_prefix_key_input(2, "ms_b");
    let inp_c = make_prefix_key_input(3, "ms_c");
    let inp_d = make_prefix_key_input(4, "ms_d");
    let key_a = PrefixKvCacheIndex::compute_key(&inp_a).unwrap();
    let key_b = PrefixKvCacheIndex::compute_key(&inp_b).unwrap();
    let key_c = PrefixKvCacheIndex::compute_key(&inp_c).unwrap();
    let key_d = PrefixKvCacheIndex::compute_key(&inp_d).unwrap();

    let mut w1 = PrefixKvCacheIndex::new();
    w1.insert(&inp_a, "p_a", 64, 2, None).unwrap();
    w1.save_to_store(&ps6).unwrap();

    let mut w2 = PrefixKvCacheIndex::load_from_store(&ps6).unwrap();
    w2.insert(&inp_b, "p_b", 64, 2, None).unwrap();
    w2.save_to_store(&ps6).unwrap();

    // W1 save #2 merges B -> {A, B, C}
    w1.insert(&inp_c, "p_c", 64, 2, None).unwrap();
    w1.save_to_store(&ps6).unwrap();
    // W1 save #3 (same writer again!) MUST NOT drop B -> {A, B, C, D}!
    w1.insert(&inp_d, "p_d", 64, 2, None).unwrap();
    w1.save_to_store(&ps6).unwrap();

    let final_disk = PrefixKvCacheIndex::load_from_store(&ps6).unwrap();
    assert_eq!(
        final_disk.get_entry(&key_a).map(|e| e.page_ref.as_str()),
        Some("p_a")
    );
    assert_eq!(
        final_disk.get_entry(&key_b).map(|e| e.page_ref.as_str()),
        Some("p_b"),
        "2nd same-writer save must NOT drop previously merged external entry B"
    );
    assert_eq!(
        final_disk.get_entry(&key_c).map(|e| e.page_ref.as_str()),
        Some("p_c")
    );
    assert_eq!(
        final_disk.get_entry(&key_d).map(|e| e.page_ref.as_str()),
        Some("p_d")
    );

    // 4. P1 #4 (`#3350`): Headless `load_from_store` error MUST quarantine `newly_published`
    //    rather than leaving an unverified page live on disk/catalog!
    let ps_corrupt = Arc::new(MemoryPageStore::open(dir.path().join("pages_hl_corrupt")).unwrap());
    std::fs::write(
        ps_corrupt.root().join(PREFIX_KV_INDEX_FILENAME),
        b"{corrupt json",
    )
    .unwrap();
    let sess_c = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget::default(),
        128,
        1_000_000.0,
    )));
    // Attach a non-empty dummy entry so `with_standalone_prefix_index` skips initial load_from_store,
    // exercising the headless `publish_and_register` `load_from_store` error path directly.
    sess_c
        .lock()
        .unwrap()
        .prefix_index
        .insert(&make_prefix_key_input(999, "dummy"), "p_dummy", 64, 2, None)
        .unwrap();
    let calls_c = Arc::new(AtomicUsize::new(0));
    let sched_c = AsyncPageCompileScheduler::new(
        AsyncPageCompileConfig {
            enabled: true,
            persist_prefix_index: false,
            ..Default::default()
        },
        Arc::new(DeterministicCompiler {
            prefix: "p_corrupt_q".into(),
            calls: Arc::clone(&calls_c),
            blob: blob.clone(),
        }),
        None,
        Some(Arc::clone(&ps_corrupt)),
        Some(Arc::clone(&sess_c)),
    )
    .unwrap();
    let rec_c = make_mem_rec(91, "corrupt index quarantine check");
    let req_c = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        sched_c.scope_epoch(1, 1),
        1,
        std::slice::from_ref(&rec_c),
        Some(MODEL_FP.into()),
        Some(TOK_FP.into()),
        None,
    )
    .unwrap();
    assert_eq!(sched_c.enqueue(req_c), AsyncCompileEnqueueOutcome::Enqueued);
    assert!(sched_c.wait_for_idle(Duration::from_secs(5)));
    assert_eq!(sched_c.telemetry().completed, 0);
    assert_eq!(sched_c.telemetry().failed, 1);
    assert!(
        !ps_corrupt.manifest_exists("p_corrupt_q_1"),
        "headless load_from_store error must quarantine newly_published page on disk"
    );
    sched_c.shutdown();

    // 5. P1 #2 (`#3350`): Headless tombstone check uses `prefix_key_input.compute_hex()` (NOT
    //    `req.prefix_key`), so a prefix-key-only external revocation (`invalidate_repo_all`)
    //    rejects and quarantines an in-flight headless compile!
    let ps_pk = Arc::new(MemoryPageStore::open(dir.path().join("pages_hl_pk_only")).unwrap());
    let sess_pk = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget::default(),
        128,
        1_000_000.0,
    )));
    let rec_pk = make_mem_rec(92, "prefix key only revoke payload");
    let exact_cache_inp = MongrelKvPrefixKeyInput {
        tenant_id: 1,
        repo_id: 1,
        snapshot_epoch: 1,
        policy_generation: 1,
        ordered_revisions: vec![(92, 1_000, sha256_bytes_hex(rec_pk.content.as_bytes()))],
        tokenizer_fingerprint: TOK_FP.into(),
        model_fingerprint: MODEL_FP.into(),
        adapter_fingerprint: None,
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Bf16,
        position_contract: "zero_based_v1".into(),
        format_version: Some(MONGREL_KV_VERSION_V2),
        layer_quants: Some(vec![
            (5, KvQuantKind::Int4Group32),
            (11, KvQuantKind::Int4Group32),
            (17, KvQuantKind::Int4Group32),
            (23, KvQuantKind::Int8Group32),
        ]),
        system_prompt_sha256: None,
    };
    let mut seed_pk = PrefixKvCacheIndex::new();
    seed_pk
        .insert(&exact_cache_inp, "p_pk_seed", blob.len(), 2, None)
        .unwrap();
    seed_pk.save_to_store(&ps_pk).unwrap();

    let started_pk = Arc::new(AtomicBool::new(false));
    let release_pk = Arc::new(AtomicBool::new(false));
    let sched_pk = AsyncPageCompileScheduler::new(
        AsyncPageCompileConfig {
            enabled: true,
            persist_prefix_index: true,
            ..Default::default()
        },
        Arc::new(GatedCompiler {
            gate_mem_id: 92,
            started: Arc::clone(&started_pk),
            release: Arc::clone(&release_pk),
            blob,
        }),
        None,
        Some(Arc::clone(&ps_pk)),
        Some(Arc::clone(&sess_pk)),
    )
    .unwrap();
    let req_pk = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        sched_pk.scope_epoch(1, 1),
        1,
        std::slice::from_ref(&rec_pk),
        Some(MODEL_FP.into()),
        Some(TOK_FP.into()),
        None,
    )
    .unwrap();
    assert_eq!(
        sched_pk.enqueue(req_pk),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    let wait_pk = Instant::now();
    while !started_pk.load(Ordering::Acquire) && wait_pk.elapsed() < Duration::from_secs(3) {
        thread::sleep(Duration::from_millis(5));
    }
    assert!(started_pk.load(Ordering::Acquire));

    // External writer runs `invalidate_repo_all` (creates prefix-key-only tombstone, NO memory tombstone!).
    let mut ext_pk = PrefixKvCacheIndex::load_from_store(&ps_pk).unwrap();
    assert_eq!(ext_pk.invalidate_repo_all(1, 1), 1);
    ext_pk.save_to_store(&ps_pk).unwrap();

    release_pk.store(true, Ordering::Release);
    assert!(sched_pk.wait_for_idle(Duration::from_secs(5)));
    assert!(sched_pk.wait_for_persist_idle(Duration::from_secs(5)));
    assert!(
        !ps_pk.manifest_exists("p_hl_ord_92"),
        "prefix-key-only external revocation must reject and quarantine in-flight headless compile"
    );
    assert!(
        PrefixKvCacheIndex::load_from_store(&ps_pk)
            .unwrap()
            .is_empty(),
        "prefix-key-only externally revoked entry must NOT be re-admitted on disk"
    );
    sched_pk.shutdown();
}

#[test]
fn finding4_milestone_b_v6_quarantine_failure_propagation_and_combined_session_standalone_atomicity(
) {
    let dir = tempfile::tempdir().unwrap();
    let blob = make_mkkv_v2_blob(2);

    // 1. P1-3 (`#3356`): Headless `load_from_store` error under `_mindfall_pages.lock` contention
    //    must propagate `StaleEpochQuarantineFailed` instead of discarding `quarantine_raced`
    //    behind `Failed(...)` and leaving `quarantine_failures == 0`!
    let ps_q = Arc::new(MemoryPageStore::open(dir.path().join("pages_v6_qfail")).unwrap());
    let mut seed_q = PrefixKvCacheIndex::new();
    seed_q
        .insert(
            &make_prefix_key_input(94, "seed94"),
            "p_seed94",
            64,
            2,
            None,
        )
        .unwrap();
    assert_eq!(seed_q.invalidate_memory_revision(1, 94, None), 1);
    seed_q.save_to_store(&ps_q).unwrap();

    let sess_q = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget::default(),
        128,
        1_000_000.0,
    )));
    // Non-empty dummy entry skips initial `load_from_store`, keeping `session_reconciled_disk_rev = 0`
    // so `publish_and_register` executes the headless `load_from_store` tombstone check.
    sess_q
        .lock()
        .unwrap()
        .prefix_index
        .insert(
            &make_prefix_key_input(994, "dummy994"),
            "p_dummy994",
            64,
            2,
            None,
        )
        .unwrap();
    let calls_q = Arc::new(AtomicUsize::new(0));
    let sched_q = AsyncPageCompileScheduler::new(
        AsyncPageCompileConfig {
            enabled: true,
            persist_prefix_index: false,
            ..Default::default()
        },
        Arc::new(DeterministicCompiler {
            prefix: "p_v6_qfail".into(),
            calls: Arc::clone(&calls_q),
            blob: blob.clone(),
        }),
        None,
        Some(Arc::clone(&ps_q)),
        Some(Arc::clone(&sess_q)),
    )
    .unwrap();

    // Hold `_mindfall_pages.lock` immediately after disk publish so BOTH `load_from_store`
    // AND `quarantine_raced_page` fail with lock contention.
    let ps_q_c = Arc::clone(&ps_q);
    let (tx_rel, rx_rel) = std::sync::mpsc::channel::<()>();
    let rx_rel = Arc::new(Mutex::new(Some(rx_rel)));
    let holder: Arc<Mutex<Option<thread::JoinHandle<()>>>> = Arc::new(Mutex::new(None));
    let holder_c = Arc::clone(&holder);
    sched_q.set_after_publish_hook(Some(Arc::new(move |_pref: &str| {
        let lock_path = ps_q_c.root().join("_mindfall_pages.lock");
        let (tx_locked, rx_locked) = std::sync::mpsc::channel::<()>();
        let rx_r = rx_rel.lock().unwrap().take().expect("hook runs once");
        let h = thread::spawn(move || {
            let f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&lock_path)
                .unwrap();
            f.lock().unwrap();
            tx_locked.send(()).unwrap();
            let _ = rx_r.recv_timeout(Duration::from_secs(10));
            drop(f);
        });
        rx_locked
            .recv_timeout(Duration::from_secs(2))
            .expect("lock holder must acquire store lock");
        *holder_c.lock().unwrap() = Some(h);
    })));
    let rec_q = make_mem_rec(94, "lock contention quarantine failure propagation");
    let req_q = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        sched_q.scope_epoch(1, 1),
        1,
        std::slice::from_ref(&rec_q),
        Some(MODEL_FP.into()),
        Some(TOK_FP.into()),
        None,
    )
    .unwrap();
    assert_eq!(sched_q.enqueue(req_q), AsyncCompileEnqueueOutcome::Enqueued);
    assert!(sched_q.wait_for_idle(Duration::from_secs(10)));
    sched_q.set_after_publish_hook(None);
    let _ = tx_rel.send(());
    if let Some(h) = holder.lock().unwrap().take() {
        h.join().unwrap();
    }
    let tel_q = sched_q.telemetry();
    assert_eq!(tel_q.completed, 0);
    assert_eq!(tel_q.failed, 1);
    assert_eq!(
        tel_q.quarantine_failures, 1,
        "quarantine failure during headless load_from_store error must increment quarantine_failures"
    );
    assert!(
        sched_q
            .last_error()
            .as_deref()
            .unwrap_or("")
            .contains("quarantine"),
        "last_error must report quarantine failure, got {:?}",
        sched_q.last_error()
    );
    sched_q.shutdown();

    // 2. P1-4 (`#3356`): Combined `kv_page_session` + `standalone_prefix_index` atomicity!
    //    When `standalone` rejects an in-flight headless compile whose tombstone was written
    //    by `session`'s own writer_id, BOTH indexes must reject BEFORE registering so `session`,
    //    `working_set`, `standalone`, and the on-disk index have ZERO dangling entries pointing
    //    to the quarantined page!
    struct GatedComboCompiler {
        started: Arc<AtomicBool>,
        release: Arc<AtomicBool>,
        blob: Vec<u8>,
    }
    impl PageCompiler for GatedComboCompiler {
        fn compile_page(
            &self,
            req: &AsyncPageCompileRequest,
        ) -> mindfall::Result<CompiledPageArtifact> {
            self.started.store(true, Ordering::Release);
            let deadline = Instant::now() + Duration::from_secs(5);
            while !self.release.load(Ordering::Acquire) && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(5));
            }
            CompiledPageArtifact::from_mongrel_kv_v2(
                req,
                format!("p_v6_combo_{}", req.evidence_items[0].memory_id),
                self.blob.clone(),
                TOK_FP,
                MODEL_FP,
                None,
                "zero_based_v1",
                None,
            )
        }
    }

    let ps_combo = Arc::new(MemoryPageStore::open(dir.path().join("pages_v6_combo")).unwrap());
    let sess_combo = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget::default(),
        128,
        1_000_000.0,
    )));
    let standalone_combo = Arc::new(Mutex::new(PrefixKvCacheIndex::new()));

    // Seed mem=95 in `sess_combo` and persist at disk_rev = 1 before scheduler startup so
    // `sess_combo` and `standalone_combo` keep distinct writer_ids.
    {
        let mut s = sess_combo.lock().unwrap();
        s.prefix_index
            .insert(
                &make_prefix_key_input(95, "seed95"),
                "p_seed95",
                64,
                2,
                None,
            )
            .unwrap();
        s.prefix_index.save_to_store(&ps_combo).unwrap();
    }
    let started_c = Arc::new(AtomicBool::new(false));
    let release_c = Arc::new(AtomicBool::new(false));
    let sched_combo = AsyncPageCompileScheduler::with_standalone_prefix_index(
        AsyncPageCompileConfig {
            enabled: true,
            persist_prefix_index: true,
            ..Default::default()
        },
        Arc::new(GatedComboCompiler {
            started: Arc::clone(&started_c),
            release: Arc::clone(&release_c),
            blob,
        }),
        None,
        Some(Arc::clone(&ps_combo)),
        Some(Arc::clone(&sess_combo)),
        Some(Arc::clone(&standalone_combo)),
    )
    .unwrap();

    let rec_95 = make_mem_rec(95, "combined session + standalone atomicity");
    let req_95 = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        sched_combo.scope_epoch(1, 1),
        1,
        std::slice::from_ref(&rec_95),
        Some(MODEL_FP.into()),
        Some(TOK_FP.into()),
        None,
    )
    .unwrap();
    assert_eq!(
        sched_combo.enqueue(req_95),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    let wait_c = Instant::now();
    while !started_c.load(Ordering::Acquire) && wait_c.elapsed() < Duration::from_secs(3) {
        thread::sleep(Duration::from_millis(5));
    }
    assert!(started_c.load(Ordering::Acquire));

    // `sess_combo` itself writes a tombstone for mem=95 (disk_rev=2, writer_id=sess_combo).
    // `sess_combo` does not treat its own tombstone as external, whereas `standalone_combo`
    // (distinct writer_id) sees an external tombstone at disk_rev=2 > enqueued_disk_rev=1!
    {
        let mut s = sess_combo.lock().unwrap();
        assert_eq!(s.prefix_index.invalidate_memory_revision(1, 95, None), 1);
        s.prefix_index.save_to_store(&ps_combo).unwrap();
    }

    release_c.store(true, Ordering::Release);
    assert!(sched_combo.wait_for_idle(Duration::from_secs(5)));
    assert!(sched_combo.wait_for_persist_idle(Duration::from_secs(5)));

    let tel_c = sched_combo.telemetry();
    assert_eq!(tel_c.completed, 0);
    assert_eq!(tel_c.discarded_stale_epoch, 1);
    assert!(
        !ps_combo.manifest_exists("p_v6_combo_95"),
        "rejected combined session+standalone artifact must be quarantined on disk"
    );
    {
        let s = sess_combo.lock().unwrap();
        assert!(
            s.prefix_index.is_empty(),
            "session prefix_index must NOT retain a dangling entry when standalone rejects"
        );
        assert_eq!(
            s.working_set.len(),
            0,
            "session working_set must NOT retain a dangling entry when standalone rejects"
        );
    }
    assert!(
        standalone_combo.lock().unwrap().is_empty(),
        "standalone prefix_index must remain empty after rejection"
    );
    assert!(
        PrefixKvCacheIndex::load_from_store(&ps_combo)
            .unwrap()
            .is_empty(),
        "on-disk PrefixKvCacheIndex must NOT contain a dangling entry for quarantined p_v6_combo_95"
    );
    sched_combo.shutdown();
}

#[test]
fn finding4_milestone_b_v7_headless_stamp_rev_standalone_first_rollback_and_hook_panic_quarantine()
{
    let dir = tempfile::tempdir().unwrap();
    let blob = make_mkkv_v2_blob(2);

    // 1. P1-3 (`#3360`): Headless compile (`store: None`) stamps `observed_disk_rev` from the
    //    Phase 0 validated view (`headless_stamp_rev`), NEVER from live `reconciled_disk_revision()`,
    //    so a concurrent external reconcile advancing `reconciled_disk_revision` to rev 2 cannot
    //    make a pre-watcher rev-1 artifact defeat a rev-2 watcher tombstone!
    let ps_hl = Arc::new(MemoryPageStore::open(dir.path().join("pages_v7_hl_stamp")).unwrap());
    let sess_hl = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget::default(),
        128,
        1_000_000.0,
    )));
    // Seed `ps_hl` with `sess_hl`'s own writer_id at disk_rev = 1 (0 tombstones) so Phase 0's
    // stat-cached tombstone check returns false (`shared_on_disk = None`, `headless_stamp_rev = 1`).
    {
        let mut s = sess_hl.lock().unwrap();
        s.prefix_index
            .insert(
                &make_prefix_key_input(90, "seed90"),
                "p_seed90",
                64,
                2,
                None,
            )
            .unwrap();
        s.prefix_index.save_to_store(&ps_hl).unwrap(); // disk_rev = 1, 0 tombstones
    }
    let calls_hl = Arc::new(AtomicUsize::new(0));
    let sched_hl = AsyncPageCompileScheduler::new(
        AsyncPageCompileConfig {
            enabled: true,
            persist_prefix_index: false,
            ..Default::default()
        },
        Arc::new(DeterministicCompiler {
            prefix: "p_v7_hl_stamp".into(),
            calls: Arc::clone(&calls_hl),
            blob: blob.clone(),
        }),
        None,
        Some(Arc::clone(&ps_hl)),
        Some(Arc::clone(&sess_hl)),
    )
    .unwrap();

    // Prepare a separate disk_rev = 2 store so `after_publish_hook` advances `sess_hl`'s live
    // `reconciled_disk_revision` to 2 WITHOUT mutating `ps_hl` (modeling the exact Phase 0 ->
    // Phase 2 concurrency window where Phase 0 validated rev 1 while another thread reconciled
    // `sess_hl` to rev 2 before Phase 2 ran!).
    let ps_rev2 = Arc::new(MemoryPageStore::open(dir.path().join("pages_v7_rev2_peer")).unwrap());
    let mut r2 = PrefixKvCacheIndex::new();
    r2.insert(&make_prefix_key_input(91, "r2a"), "p_r2a", 64, 2, None)
        .unwrap();
    r2.save_to_store(&ps_rev2).unwrap(); // disk_rev = 1
    r2.insert(&make_prefix_key_input(92, "r2b"), "p_r2b", 64, 2, None)
        .unwrap();
    r2.save_to_store(&ps_rev2).unwrap(); // disk_rev = 2

    let ps_rev2_hook = Arc::clone(&ps_rev2);
    let sess_hl_hook = Arc::clone(&sess_hl);
    sched_hl.set_after_publish_hook(Some(Arc::new(move |_pref: &str| {
        sess_hl_hook
            .lock()
            .unwrap()
            .prefix_index
            .reconcile_from_store(&ps_rev2_hook)
            .unwrap();
    })));
    let rec96 = make_mem_rec(96, "headless stamp rev isolation");
    let req96 = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        sched_hl.scope_epoch(1, 1),
        1,
        std::slice::from_ref(&rec96),
        Some(MODEL_FP.into()),
        Some(TOK_FP.into()),
        None,
    )
    .unwrap();
    assert_eq!(
        sched_hl.enqueue(req96),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    assert!(sched_hl.wait_for_idle(Duration::from_secs(5)));
    sched_hl.set_after_publish_hook(None);
    assert_eq!(sched_hl.telemetry().completed, 1);

    // Build a rev-2 watcher tombstone for mem=96 on a fresh store (disk_rev == 2 == sess_hl's
    // reconciled_disk_revision!) to prove the inserted entry carried `observed_disk_rev <= 1 < 2`
    // rather than live `reconciled_disk_revision = 2`!
    let ps_tomb2 = Arc::new(MemoryPageStore::open(dir.path().join("pages_v7_tomb2")).unwrap());
    let mut t1 = PrefixKvCacheIndex::new();
    t1.insert(&make_prefix_key_input(96, "t1"), "p_t1", 64, 2, None)
        .unwrap();
    t1.save_to_store(&ps_tomb2).unwrap(); // disk_rev = 1
    assert_eq!(
        invalidate_sync_report_kv_cache(&ps_tomb2, 1, &[96]).unwrap(),
        1
    ); // disk_rev = 2!
    let pk96_inp = MongrelKvPrefixKeyInput {
        tenant_id: 1,
        repo_id: 1,
        snapshot_epoch: 1,
        policy_generation: 1,
        ordered_revisions: vec![(96, 1_000, sha256_bytes_hex(rec96.content.as_bytes()))],
        tokenizer_fingerprint: TOK_FP.into(),
        model_fingerprint: MODEL_FP.into(),
        adapter_fingerprint: None,
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Bf16,
        position_contract: "zero_based_v1".into(),
        format_version: Some(MONGREL_KV_VERSION_V2),
        layer_quants: Some(vec![
            (5, KvQuantKind::Int4Group32),
            (11, KvQuantKind::Int4Group32),
            (17, KvQuantKind::Int4Group32),
            (23, KvQuantKind::Int8Group32),
        ]),
        system_prompt_sha256: None,
    };
    let pk96_hex = PrefixKvCacheIndex::compute_key(&pk96_inp).unwrap();
    // Save check: persisting `sess_hl.prefix_index` onto `ps_tomb2` (rev-2 tombstone) MUST drop
    // the pre-watcher rev-1 entry!
    let idx_clone = sess_hl.lock().unwrap().prefix_index.clone();
    idx_clone.save_to_store(&ps_tomb2).unwrap();
    assert!(
        PrefixKvCacheIndex::load_from_store(&ps_tomb2)
            .unwrap()
            .get_entry(&pk96_hex)
            .is_none(),
        "headless entry stamped at Phase-0 rev 1 must be dropped by rev-2 watcher tombstone on persist"
    );

    // Same-store verified warm-hit check (`#3364` P1-4): establish a verified `cache_hit == true`
    // via two `prepare_page_with_mode` calls on the SAME store `ps_hl` (populating the exact
    // prefix key + `decoded_cache` at `observed_disk_rev = 1`), then apply a rev-2 watcher
    // tombstone on `ps_hl` and assert `!cache_hit` (evicted fail-closed)!
    let mut sess_same_warm =
        MongrelKvPageSession::new(WorkingSetBudget::default(), 128, 1_000_000.0);
    let cold_p = sess_same_warm
        .prepare_page_with_mode(
            &ps_hl,
            "p_v7_hl_stamp_1",
            1,
            1,
            1,
            1,
            1_500,
            TOK_FP,
            MODEL_FP,
            None,
            MongrelKvScope::Fa5To23GlobalOnly,
            ExpectedPageQuant::MixedV2,
            0,
            0,
            PagePrepareMode::WireOnly,
        )
        .unwrap();
    assert!(!cold_p.cache_hit);
    let warm_p = sess_same_warm
        .prepare_page_with_mode(
            &ps_hl,
            "p_v7_hl_stamp_1",
            1,
            1,
            1,
            1,
            1_500,
            TOK_FP,
            MODEL_FP,
            None,
            MongrelKvScope::Fa5To23GlobalOnly,
            ExpectedPageQuant::MixedV2,
            0,
            0,
            PagePrepareMode::WireOnly,
        )
        .unwrap();
    assert!(
        warm_p.cache_hit,
        "second prepare on same store ps_hl must establish a verified warm cache_hit"
    );
    let _ = invalidate_sync_report_kv_cache(&ps_hl, 1, &[96]).unwrap(); // disk_rev = 2 on ps_hl!
    let prep_after_tomb2 = sess_same_warm
        .prepare_page_with_mode(
            &ps_hl,
            "p_v7_hl_stamp_1",
            1,
            1,
            1,
            1,
            1_500,
            TOK_FP,
            MODEL_FP,
            None,
            MongrelKvScope::Fa5To23GlobalOnly,
            ExpectedPageQuant::MixedV2,
            0,
            0,
            PagePrepareMode::WireOnly,
        )
        .unwrap();
    assert!(
        !prep_after_tomb2.cache_hit,
        "same-store warm lookup must evict cached entry against rev-2 watcher tombstone"
    );
    sched_hl.shutdown();

    // 2. P1-4 + P1-5 + P2-1 (`#3360`): Phase 2 registers `standalone_prefix_index` FIRST and
    //    `kv_page_session` SECOND; if `kv_page_session` rejects admission (tiny WorkingSetBudget),
    //    `standalone` restores its exact prior entry, `kv_page_session` is untouched, and the
    //    newly published artifact is quarantined via `fail_and_quarantine`!
    let ps_rb = Arc::new(MemoryPageStore::open(dir.path().join("pages_v7_rollback")).unwrap());
    let sess_tiny = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget {
            max_bytes: 1,
            max_entries: 1,
        },
        128,
        1_000_000.0,
    )));
    let standalone_prior = Arc::new(Mutex::new(PrefixKvCacheIndex::new()));
    let rec97 = make_mem_rec(97, "standalone exact rollback payload");
    let exact_inp_97 = MongrelKvPrefixKeyInput {
        tenant_id: 1,
        repo_id: 1,
        snapshot_epoch: 1,
        policy_generation: 1,
        ordered_revisions: vec![(97, 1_000, sha256_bytes_hex(rec97.content.as_bytes()))],
        tokenizer_fingerprint: TOK_FP.into(),
        model_fingerprint: MODEL_FP.into(),
        adapter_fingerprint: None,
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Bf16,
        position_contract: "zero_based_v1".into(),
        format_version: Some(MONGREL_KV_VERSION_V2),
        layer_quants: Some(vec![
            (5, KvQuantKind::Int4Group32),
            (11, KvQuantKind::Int4Group32),
            (17, KvQuantKind::Int4Group32),
            (23, KvQuantKind::Int8Group32),
        ]),
        system_prompt_sha256: None,
    };
    let key_97 = standalone_prior
        .lock()
        .unwrap()
        .insert(&exact_inp_97, "p_prior_exact_97", 64, 2, None)
        .unwrap();
    let calls_rb = Arc::new(AtomicUsize::new(0));
    let sched_rb = AsyncPageCompileScheduler::with_standalone_prefix_index(
        AsyncPageCompileConfig {
            enabled: true,
            persist_prefix_index: false,
            ..Default::default()
        },
        Arc::new(DeterministicCompiler {
            prefix: "p_v7_wsfail".into(),
            calls: Arc::clone(&calls_rb),
            blob: blob.clone(),
        }),
        None,
        Some(Arc::clone(&ps_rb)),
        Some(Arc::clone(&sess_tiny)),
        Some(Arc::clone(&standalone_prior)),
    )
    .unwrap();
    let req97 = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        sched_rb.scope_epoch(1, 1),
        1,
        std::slice::from_ref(&rec97),
        Some(MODEL_FP.into()),
        Some(TOK_FP.into()),
        None,
    )
    .unwrap();
    assert_eq!(
        sched_rb.enqueue(req97),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    assert!(sched_rb.wait_for_idle(Duration::from_secs(5)));
    let tel_rb = sched_rb.telemetry();
    assert_eq!(tel_rb.completed, 0);
    assert_eq!(tel_rb.failed, 1);
    assert_eq!(
        standalone_prior
            .lock()
            .unwrap()
            .get_entry(&key_97)
            .map(|e| e.page_ref.as_str()),
        Some("p_prior_exact_97"),
        "standalone must restore its exact prior entry when session admission fails"
    );
    assert!(
        sess_tiny.lock().unwrap().prefix_index.is_empty(),
        "session must stay untouched when ws.admit rejects"
    );
    assert!(
        !ps_rb.manifest_exists("p_v7_wsfail_1"),
        "newly published artifact must be quarantined when session ws.admit fails (P2-1)"
    );
    sched_rb.shutdown();

    // 3. P2-1 (`#3360`): `after_publish_hook` panic under `_mindfall_pages.lock` contention must
    //    route through `fail_and_quarantine` so `quarantine_failures` increments to 1!
    let ps_hp = Arc::new(MemoryPageStore::open(dir.path().join("pages_v7_hook_qfail")).unwrap());
    let calls_hp = Arc::new(AtomicUsize::new(0));
    let sched_hp = AsyncPageCompileScheduler::new(
        AsyncPageCompileConfig {
            enabled: true,
            persist_prefix_index: false,
            ..Default::default()
        },
        Arc::new(DeterministicCompiler {
            prefix: "p_v7_hp".into(),
            calls: Arc::clone(&calls_hp),
            blob,
        }),
        None,
        Some(Arc::clone(&ps_hp)),
        None,
    )
    .unwrap();
    let ps_hp_c = Arc::clone(&ps_hp);
    let (tx_hp, rx_hp) = std::sync::mpsc::channel::<()>();
    let rx_hp = Arc::new(Mutex::new(Some(rx_hp)));
    let holder_hp: Arc<Mutex<Option<thread::JoinHandle<()>>>> = Arc::new(Mutex::new(None));
    let holder_hp_c = Arc::clone(&holder_hp);
    sched_hp.set_after_publish_hook(Some(Arc::new(move |_pref: &str| {
        let lock_path = ps_hp_c.root().join("_mindfall_pages.lock");
        let (tx_locked, rx_locked) = std::sync::mpsc::channel::<()>();
        let rx_r = rx_hp.lock().unwrap().take().expect("hook runs once");
        let h = thread::spawn(move || {
            let f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&lock_path)
                .unwrap();
            f.lock().unwrap();
            tx_locked.send(()).unwrap();
            let _ = rx_r.recv_timeout(Duration::from_secs(10));
            drop(f);
        });
        rx_locked
            .recv_timeout(Duration::from_secs(2))
            .expect("lock holder acquires lock");
        *holder_hp_c.lock().unwrap() = Some(h);
        panic!("simulated panic with lock contention");
    })));
    let rec98 = make_mem_rec(98, "hook panic quarantine failure");
    let req98 = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        sched_hp.scope_epoch(1, 1),
        1,
        std::slice::from_ref(&rec98),
        Some(MODEL_FP.into()),
        Some(TOK_FP.into()),
        None,
    )
    .unwrap();
    assert_eq!(
        sched_hp.enqueue(req98),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    assert!(sched_hp.wait_for_idle(Duration::from_secs(10)));
    sched_hp.set_after_publish_hook(None);
    let _ = tx_hp.send(());
    if let Some(h) = holder_hp.lock().unwrap().take() {
        h.join().unwrap();
    }
    let tel_hp = sched_hp.telemetry();
    assert_eq!(tel_hp.completed, 0);
    assert_eq!(tel_hp.failed, 1);
    assert_eq!(
        tel_hp.quarantine_failures, 1,
        "after_publish_hook panic with quarantine failure must increment quarantine_failures"
    );
    sched_hp.shutdown();
}
