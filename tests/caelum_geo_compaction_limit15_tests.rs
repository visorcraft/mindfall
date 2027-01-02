//! Regression tests for Caelum Follow-Up #2:
//! - Part 1: Geometric checkpoint compaction O(1) write amplification across scale & cold replay.
//! - Part 2: Elimination of hardcoded `limit: 15` cutoffs across ranks 14, 15, 16, 17
//!   (MKKV automatic resolution, Hybrid MHSP/CHSP prefix packing, and speculative prefetch)
//!   plus token/byte-budget-aware hybrid packing staying strictly within `MAX_HYBRID_PAGE_BYTES`.

use std::collections::HashMap;
use std::fs;
use std::io::{Read as _, Write as _};
use std::net::TcpListener;
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use mindfall::async_page_compile::{
    AsyncPageCompileConfig, AsyncPageCompileRequest, AsyncPageCompileScheduler,
    CompiledPageArtifact, PageCompiler,
};

use mindfall::cascade_state_page::{
    CascadeAttnLayer, CascadeHeader, CascadeKvType, CascadeMambaLayer, CascadeStatePage,
    CHSP_FIXED_HEADER_BYTES,
};
use mindfall::hybrid_state_page::{
    HybridEnvelope, HybridFamily, HybridPageBudgetGeometry, HybridRecurrentQuant,
    HYBRID_ENVELOPE_BYTES, HYBRID_FINGERPRINT_BYTES, MAX_HYBRID_PAGE_BYTES,
};
use mindfall::kv_economics::{BoltKvGeometry, MongrelKvScope};
use mindfall::memory_page::{
    compute_combined_checksum, encode_mongrel_kv_blob_v2, quantize_tensor_to_mongrel_kv,
    sha256_bytes_hex, KvQuantKind, MemoryPageManifest, MemoryPageStore, MongrelKvChunkSpan,
    MongrelKvLayerBlob, MongrelKvPageBlob, MongrelKvPageSession, MongrelKvPrefixKeyInput,
    PagePayload, PrefixKvCacheIndex, PreparedKvPage, PREFIX_KV_INDEX_FILENAME,
    PREFIX_KV_INDEX_WAL_FILENAME,
};
use mindfall::model_family::FamilyContract;
use mindfall::protocol::{estimate_model_tokens, MAX_QUERY_LIMIT};
use mindfall::qwen4_state_page::{
    compute_mhsp_prefix_token_sha256, estimate_mhsp_budget_geometry, estimate_mhsp_page_sizes,
    Qwen4GdnState, Qwen4Header, Qwen4IndexerState, Qwen4KvType, Qwen4LayerRow, Qwen4LayerState,
    Qwen4StatePage, MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_QSA, MHSP_PRESENCE_CONV,
    MHSP_PRESENCE_GDN, MHSP_PRESENCE_INDEXER, MHSP_PRESENCE_KV,
};
use mindfall::runtime::{
    effective_hybrid_prefix_limit, effective_hybrid_prefix_token_budget_with_geometry,
    pack_ordered_hybrid_prefix, pack_ordered_hybrid_prefix_for_family,
    pack_ordered_hybrid_prefix_with_options, CapturedHybridPage, HybridCaptureOutcome,
    HybridCaptureRequest, HybridLoadOutcome, LlamaBackend, LlamaToken, MindfallRuntime,
    RuntimeConfig, TriPiBackend, TriPiConfig, TriPiMode, TriPiServerEndpoint,
    DEFAULT_HYBRID_PREFIX_LIMIT,
};
use mindfall::schema::VALID_OPEN_END;
use mindfall::store::{MemoryInput, MemoryTrustRing, MindfallSearch, MindfallStore};
use mindfall::tokenizer::encode_boosted_sparse_terms;
use mindfall::working_set::WorkingSetBudget;
use mongreldb_core::query::VectorMetric;
use mongreldb_core::{
    EmbeddingError, EmbeddingNormalization, EmbeddingProvider, EmbeddingRequest, EmbeddingResponse,
};
use sha2::{Digest as _, Sha256};

const HYBRID_TOK_FP_HEX: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const HYBRID_MODEL_FP_HEX: &str =
    "2222222222222222222222222222222222222222222222222222222222222222";
const HYBRID_SEP: &str = "\n---MINDFALL_HYBRID_SEP---\n";
const NEEDLE_CODE: &str = "NEEDLE_CODE_9472_OMEGA";
const QUERY_TEXT: &str = "albatross calibration protocol verification";

struct ConstantQueryEmbedder;

impl EmbeddingProvider for ConstantQueryEmbedder {
    fn provider_id(&self) -> &str {
        "det-rank-embedder"
    }
    fn model_id(&self) -> &str {
        "det-rank-16d"
    }
    fn model_version(&self) -> &str {
        "1"
    }
    fn dimension(&self) -> u32 {
        16
    }
    fn normalization(&self) -> EmbeddingNormalization {
        EmbeddingNormalization::L2
    }
    fn preprocessing_version(&self) -> &str {
        "v1"
    }
    fn embed(
        &self,
        request: EmbeddingRequest<'_>,
    ) -> std::result::Result<EmbeddingResponse, EmbeddingError> {
        let mut vectors = Vec::with_capacity(request.texts.len());
        for _ in request.texts {
            let mut v = vec![0.0f32; 16];
            v[0] = 1.0;
            vectors.push(v);
        }
        Ok(EmbeddingResponse { vectors })
    }
}

fn unit_vec_for_cosine(cos_sim: f32) -> Vec<f32> {
    let c = cos_sim.clamp(-1.0, 1.0);
    let s = (1.0 - c * c).max(0.0).sqrt();
    let mut v = vec![0.0f32; 16];
    v[0] = c;
    v[1] = s;
    v
}

fn build_rank_controlled_store(
    db_dir: &Path,
    target_rank: usize,
    padding_words: usize,
) -> (Arc<MindfallStore>, i64, Vec<i64>) {
    let store = Arc::new(MindfallStore::create(db_dir, 16).unwrap());
    let embedder = ConstantQueryEmbedder;
    let pad = if padding_words > 0 {
        let mut s = String::with_capacity(padding_words * 16);
        for w in 0..padding_words {
            s.push_str(&format!(" payload_field_{w:04}"));
        }
        s
    } else {
        String::new()
    };
    let decoy_cos = |k: usize| -> f32 { 0.99 - 0.02 * ((k - 1) as f32) };
    let base_sparse = encode_boosted_sparse_terms(QUERY_TEXT, 2.5);
    let scaled_sparse = |scale: f32| -> Vec<(u32, f32)> {
        base_sparse
            .iter()
            .map(|&(tid, w)| (tid, w * scale))
            .collect()
    };
    for k in 1..=24usize {
        let id = k as i64;
        let c = decoy_cos(k);
        store
            .insert_memory(&MemoryInput {
                id,
                tenant_id: 1,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "doc".into(),
                origin_lineage_id: id,
                symbol_path: format!("svc/decoy_{k:02}"),
                content: format!("{QUERY_TEXT} decoy_record_{k:02} status=nominal{pad}"),
                dense_vec: Some(unit_vec_for_cosine(c)),
                sparse_terms: scaled_sparse(c),
                valid_from_ts: 1,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 1,
                superseded_by: None,
                trust_ring: MemoryTrustRing::UserAsserted,
            })
            .unwrap();
    }
    let needle_id = 100i64;
    let needle_cos = if target_rank <= 1 {
        0.998
    } else {
        0.5 * (decoy_cos(target_rank - 1) + decoy_cos(target_rank))
    };
    store
        .insert_memory(&MemoryInput {
            id: needle_id,
            tenant_id: 1,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "doc".into(),
            origin_lineage_id: needle_id,
            symbol_path: "svc/needle_target".into(),
            content: format!("{QUERY_TEXT} secret_key={NEEDLE_CODE} status=verified{pad}"),
            dense_vec: Some(unit_vec_for_cosine(needle_cos)),
            sparse_terms: scaled_sparse(needle_cos),
            valid_from_ts: 1,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 1,
            superseded_by: None,
            trust_ring: MemoryTrustRing::UserAsserted,
        })
        .unwrap();

    let snap = store.begin_turn_snapshot();
    let qvec = embedder
        .embed(EmbeddingRequest {
            texts: &[QUERY_TEXT],
            control: &mongreldb_core::ExecutionControl::new(None),
            trace_id: "verify-rank",
        })
        .unwrap()
        .vectors
        .into_iter()
        .next()
        .unwrap();
    let weights = mindfall::protocol::HybridSearchOptions::default()
        .resolve_weights(false, QUERY_TEXT, &[])
        .unwrap();
    let hits = store
        .search_with_records_weighted_at(
            &MindfallSearch {
                tenant_id: 1,
                repo_id: Some(1),
                as_of_ts: Some(1_000),
                symbol_prefix: None,
                use_fm_for_symbol_prefix: false,
                content_contains: None,
                dense_query: Some(qvec),
                sparse_query: Some(mindfall::tokenizer::encode_query_sparse_terms(
                    QUERY_TEXT, 2.5,
                )),
                bm25_query: None,
                minhash_members: None,
                rerank_exact_vector: true,
                rerank_metric: VectorMetric::Cosine,
                rerank_weight: 1.0,
                fusion_constant: 60,
                limit: 25,
                candidate_k: 64,
            },
            weights,
            Some(snap.snapshot()),
        )
        .unwrap();
    let ranked_ids: Vec<i64> = hits.iter().map(|(r, _, _)| r.id).collect();
    let actual_rank = ranked_ids
        .iter()
        .position(|&id| id == needle_id)
        .map(|i| i + 1)
        .unwrap();
    assert_eq!(actual_rank, target_rank);
    (store, needle_id, ranked_ids)
}

fn qwen4_35b_geometry(
    kv_type: Qwen4KvType,
    n_pos: u32,
    idx_hd: u32,
) -> (Qwen4Header, Vec<Qwen4LayerRow>) {
    let idx_kpool = 4u32;
    let h = Qwen4Header {
        hidden: 2048,
        n_layers: 40,
        n_qsa: 10,
        n_gdn: 30,
        n_kv_heads: 2,
        head_dim: 256,
        idx_hd,
        idx_kpool,
        ple_index: 0,
        hc: 1,
        gdn_nk: 16,
        gdn_nv: 32,
        gdn_dk: 128,
        gdn_dv: 128,
        gdn_dconv: 4,
        ple_conv_k: 1,
        ple_ngram: 1,
        vocab: 248_320,
        kv_type,
        has_mtp: 0,
        enable_thinking: 0,
        reserved: 0,
    };
    let mut rows = Vec::with_capacity(40);
    let qsa_presence = MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER;
    let n_pool = n_pos / idx_kpool;
    for lid in 0..40u16 {
        if lid % 4 == 3 {
            rows.push(Qwen4LayerRow {
                layer_id: lid,
                layer_type: MHSP_LAYER_TYPE_QSA,
                presence: qsa_presence,
                pool_stride: idx_kpool,
                n_pool,
                reserved: 0,
            });
        } else {
            rows.push(Qwen4LayerRow {
                layer_id: lid,
                layer_type: MHSP_LAYER_TYPE_GDN,
                presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                pool_stride: 1,
                n_pool: n_pos,
                reserved: 0,
            });
        }
    }
    (h, rows)
}

fn cascade_large_geometry(kv_type: CascadeKvType) -> CascadeHeader {
    let mut pattern = Vec::with_capacity(40);
    for i in 0..40 {
        if i % 5 == 0 || i % 5 == 3 {
            pattern.push(b'A');
        } else {
            pattern.push(b'M');
        }
    }
    CascadeHeader {
        hidden: 2048,
        n_mamba: 24,
        n_attn: 16,
        n_heads: 32,
        n_kv_heads: 8,
        head_dim: 128,
        rope_dim: 128,
        ssm_conv_kernel: 4,
        ssm_inner_size: 2048,
        ssm_n_groups: 8,
        ssm_state_size: 64,
        ssm_n_heads: 32,
        ssm_head_dim: 64,
        kv_type,
        last_hidden_valid: 1,
        position_contract: b"zero_based_v1".to_vec(),
        layer_pattern: pattern,
    }
}

fn estimate_chsp_expanded_bytes(
    header: &CascadeHeader,
    n_pos: u32,
    quant: HybridRecurrentQuant,
) -> (u64, u64) {
    let header_bytes = (HYBRID_ENVELOPE_BYTES + CHSP_FIXED_HEADER_BYTES) as u64
        + header.position_contract.len() as u64
        + header.layer_pattern.len() as u64;
    let conv_el = header.conv_elements().unwrap() as u64;
    let ssm_el = header.ssm_elements().unwrap() as u64;
    let ssm_wire = match quant {
        HybridRecurrentQuant::Fp32 => ssm_el * 4,
        HybridRecurrentQuant::Bf16 => ssm_el * 2,
        HybridRecurrentQuant::Int8Group32 => ssm_el.div_ceil(32) * 2 + ssm_el,
    };
    let mamba_wire = (header.n_mamba as u64) * (conv_el * 4 + ssm_wire);
    let mamba_exp = (header.n_mamba as u64) * (conv_el + ssm_el) * 4;
    let kv_head_wire = header.kv_type.head_bytes(header.head_dim).unwrap() as u64;
    let attn_wire =
        (header.n_attn as u64) * 2 * (n_pos as u64) * (header.n_kv_heads as u64) * kv_head_wire;
    let attn_exp = (header.n_attn as u64)
        * 2
        * (n_pos as u64)
        * (header.n_kv_heads as u64)
        * (header.head_dim as u64)
        * 4;
    let last_h = (header.hidden as u64) * 4;
    (
        header_bytes + mamba_wire + attn_wire + last_h,
        header_bytes + mamba_exp + attn_exp + last_h,
    )
}

fn make_compact_mhsp_bytes(
    n_pos: u32,
    tmax: u32,
    evidence_bytes: &[u8],
) -> (Vec<u8>, HybridEnvelope, String) {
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
    let pool_stride = header.idx_kpool;
    let n_pool = n_pos / pool_stride;
    let pooled_el = (n_pool as usize) * (header.idx_hd as usize);
    let kv_len = header.kv_tensor_bytes(n_pos).unwrap();
    let ev_digest: [u8; 32] = Sha256::digest(evidence_bytes).into();
    let tok_hist: Vec<i32> = (0..n_pos as usize)
        .map(|i| {
            let b0 = ev_digest[i % 32] as i32;
            let b1 = ev_digest[(i * 7 + 3) % 32] as i32;
            ((b0 * 13 + b1 + (i as i32)) % 97).abs() + 1
        })
        .collect();
    let prefix_sha = compute_mhsp_prefix_token_sha256(&tok_hist);
    let env = HybridEnvelope::new_with_quant(
        HybridFamily::Qwen4,
        n_pos,
        tmax,
        [0x22u8; HYBRID_FINGERPRINT_BYTES],
        [0x11u8; HYBRID_FINGERPRINT_BYTES],
        [0u8; HYBRID_FINGERPRINT_BYTES],
        prefix_sha,
        HybridRecurrentQuant::Int8Group32,
    );
    let page = Qwen4StatePage {
        envelope: env,
        header: header.clone(),
        multimodal_ext: None,
        layers: vec![
            Qwen4LayerState {
                row: Qwen4LayerRow {
                    layer_id: 0,
                    layer_type: MHSP_LAYER_TYPE_QSA,
                    presence: MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                    pool_stride,
                    n_pool,
                    reserved: 0,
                },
                k_bytes: Some(vec![0u8; kv_len]),
                v_bytes: Some(vec![0u8; kv_len]),
                indexer: Some(Qwen4IndexerState {
                    ring: vec![0.0; header.indexer_ring_elements().unwrap()],
                    pooled_keys: vec![0.0; pooled_el],
                }),
                gdn: None,
            },
            Qwen4LayerState {
                row: Qwen4LayerRow {
                    layer_id: 1,
                    layer_type: MHSP_LAYER_TYPE_GDN,
                    presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                    pool_stride: 1,
                    n_pool: n_pos,
                    reserved: 0,
                },
                k_bytes: None,
                v_bytes: None,
                indexer: None,
                gdn: Some(Qwen4GdnState {
                    conv_state: Some(vec![0.0; header.gdn_conv_elements().unwrap()]),
                    state: Some(vec![0.1; header.gdn_state_elements().unwrap()]),
                }),
            },
        ],
        ple_conv: vec![0.0; header.ple_conv_elements().unwrap()],
        tok_hist,
        last_h_nextn: vec![0.0; header.nextn_elements().unwrap()],
    };
    let bytes = page
        .encode_with_quant(HybridRecurrentQuant::Int8Group32)
        .unwrap();
    let psha_hex: String = prefix_sha.iter().map(|b| format!("{b:02x}")).collect();
    (bytes, env, psha_hex)
}

fn make_compact_chsp_bytes(
    n_pos: u32,
    tmax: u32,
    evidence_bytes: &[u8],
) -> (Vec<u8>, HybridEnvelope, String) {
    let header = CascadeHeader {
        hidden: 4,
        n_mamba: 1,
        n_attn: 1,
        n_heads: 2,
        n_kv_heads: 2,
        head_dim: 32,
        rope_dim: 32,
        ssm_conv_kernel: 3,
        ssm_inner_size: 4,
        ssm_n_groups: 1,
        ssm_state_size: 2,
        ssm_n_heads: 1,
        ssm_head_dim: 4,
        kv_type: CascadeKvType::F16,
        last_hidden_valid: 1,
        position_contract: b"zero_based_v1".to_vec(),
        layer_pattern: b"MA".to_vec(),
    };
    let mut hasher = Sha256::new();
    hasher.update(b"chsp-test-");
    hasher.update(n_pos.to_le_bytes());
    hasher.update(evidence_bytes);
    let prefix_sha: [u8; 32] = hasher.finalize().into();
    let env = HybridEnvelope::new_with_quant(
        HybridFamily::Cascade,
        n_pos,
        tmax,
        [0x22u8; HYBRID_FINGERPRINT_BYTES],
        [0x11u8; HYBRID_FINGERPRINT_BYTES],
        [0u8; HYBRID_FINGERPRINT_BYTES],
        prefix_sha,
        HybridRecurrentQuant::Int8Group32,
    );
    let attn_len = header.attn_tensor_bytes(n_pos).unwrap();
    let page = CascadeStatePage {
        envelope: env,
        header: header.clone(),
        mamba_layers: vec![CascadeMambaLayer {
            conv_state: vec![0.0; header.conv_elements().unwrap()],
            ssm_state: vec![0.1; header.ssm_elements().unwrap()],
        }],
        attn_layers: vec![CascadeAttnLayer {
            k_bytes: vec![0u8; attn_len],
            v_bytes: vec![0u8; attn_len],
        }],
        last_hidden: vec![0.0; header.hidden as usize],
    };
    let bytes = page
        .encode_with_quant(HybridRecurrentQuant::Int8Group32)
        .unwrap();
    let psha_hex: String = prefix_sha.iter().map(|b| format!("{b:02x}")).collect();
    (bytes, env, psha_hex)
}

fn make_contract(family: HybridFamily) -> FamilyContract {
    let (fam, arch) = match family {
        HybridFamily::Qwen4 => ("qwen4", "qwen4exp"),
        HybridFamily::Cascade => ("cascade3", "nemotron_h_moe"),
    };
    let geom = match family {
        HybridFamily::Qwen4 => {
            let (h, rows) = qwen4_35b_geometry(Qwen4KvType::Q8_0, 1, 128);
            estimate_mhsp_budget_geometry(&h, &rows).unwrap()
        }
        HybridFamily::Cascade => cascade_large_geometry(CascadeKvType::Q8_0)
            .expanded_budget_geometry()
            .unwrap(),
    };
    serde_json::from_value(serde_json::json!({
        "family": fam,
        "arch": arch,
        "tripi_version": "0.1.0-test",
        "gguf_sha256": HYBRID_MODEL_FP_HEX,
        "tokenizer_sha256": HYBRID_TOK_FP_HEX,
        "renderer": "test",
        "use_jinja": false,
        "enable_thinking": false,
        "separator": HYBRID_SEP,
        "model_fingerprint": HYBRID_MODEL_FP_HEX,
        "tokenizer_fingerprint": HYBRID_TOK_FP_HEX,
        "tripi_model_fp": HYBRID_MODEL_FP_HEX,
        "max_hybrid_page_bytes": MAX_HYBRID_PAGE_BYTES as u64,
        "hybrid_fixed_expanded_bytes": geom.fixed_expanded_bytes,
        "hybrid_expanded_bytes_per_token": geom.expanded_bytes_per_token,
        "renderer_digest": "rd",
        "user_content_verbatim": true,
        "add_special": false,
        "add_generation_prompt": true,
        "system_prompt": "Answer strictly from injected memory.",
        "stop": ["</mem_query>"],
        "assistant_prefix_utf8": "<|im_start|>assistant\n",
        "assistant_prefix_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "continuation_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "prompt_matrix": [{"name": "user_thinking_off", "sha256": "aa", "utf8_path": "a"}]
    }))
    .unwrap()
}

struct DetBackend {
    family: Option<HybridFamily>,
    contract: Option<FamilyContract>,
    enforce_256mib: bool,
    forced_capture_n_pos: Option<u32>,
    forced_load_n_pos: Option<u32>,
    exact_tok_multiplier: Option<usize>,
    budget_geometry: Option<HybridPageBudgetGeometry>,
    page_raw: HashMap<String, String>,
    captured_evidence_by_prefix_sha: HashMap<[u8; HYBRID_FINGERPRINT_BYTES], String>,
    loaded_prefix_sha: Option<[u8; HYBRID_FINGERPRINT_BYTES]>,
    injected_kv: Option<String>,
    hybrid_restored: bool,
    out_toks: Vec<LlamaToken>,
    cursor: usize,
    kv_pos: usize,
}

impl DetBackend {
    fn hybrid(family: HybridFamily, enforce_256mib: bool) -> Self {
        Self {
            family: Some(family),
            contract: Some(make_contract(family)),
            enforce_256mib,
            forced_capture_n_pos: None,
            forced_load_n_pos: None,
            exact_tok_multiplier: None,
            budget_geometry: None,
            page_raw: HashMap::new(),
            captured_evidence_by_prefix_sha: HashMap::new(),
            loaded_prefix_sha: None,
            injected_kv: None,
            hybrid_restored: false,
            out_toks: Vec::new(),
            cursor: 0,
            kv_pos: 0,
        }
    }

    fn mkkv(page_raw: HashMap<String, String>) -> Self {
        Self {
            family: None,
            contract: None,
            enforce_256mib: false,
            forced_capture_n_pos: None,
            forced_load_n_pos: None,
            exact_tok_multiplier: None,
            budget_geometry: None,
            page_raw,
            captured_evidence_by_prefix_sha: HashMap::new(),
            loaded_prefix_sha: None,
            injected_kv: None,
            hybrid_restored: false,
            out_toks: Vec::new(),
            cursor: 0,
            kv_pos: 0,
        }
    }

    fn set_answer_from(&mut self, text: &str) {
        let ans = if text.contains(NEEDLE_CODE) {
            format!("Verified: {NEEDLE_CODE}")
        } else {
            "MISSING_NEEDLE".into()
        };
        self.out_toks = ans.chars().map(|c| c as i32).collect();
        self.cursor = 0;
    }
}

impl LlamaBackend for DetBackend {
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
        if self.out_toks.is_empty() {
            let txt = self
                .injected_kv
                .as_deref()
                .and_then(|r| self.page_raw.get(r))
                .cloned()
                .unwrap_or_default();
            self.set_answer_from(&txt);
        }
        Ok(())
    }
    fn sample_next_token(&mut self) -> mindfall::Result<Option<LlamaToken>> {
        if self.cursor >= self.out_toks.len() {
            return Ok(None);
        }
        let t = self.out_toks[self.cursor];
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
        self.out_toks.clear();
        self.injected_kv = None;
        self.hybrid_restored = false;
        self.loaded_prefix_sha = None;
        Ok(())
    }
    fn supports_mongrel_kv_v2(&self) -> bool {
        self.family.is_none()
    }
    fn inject_mongrel_kv_page(&mut self, page: &PreparedKvPage) -> mindfall::Result<bool> {
        self.injected_kv = Some(page.page_ref.clone());
        let txt = self
            .page_raw
            .get(&page.page_ref)
            .cloned()
            .unwrap_or_default();
        self.set_answer_from(&txt);
        Ok(true)
    }
    fn confirmed_mongrel_kv_injection(&self) -> Option<bool> {
        Some(self.injected_kv.is_some())
    }
    fn clear_pending_mongrel_kv_state(&mut self) {
        self.injected_kv = None;
    }
    fn supports_cascade_hybrid_state(&self) -> bool {
        self.family == Some(HybridFamily::Cascade)
    }
    fn supports_qwen4_hybrid_state(&self) -> bool {
        self.family == Some(HybridFamily::Qwen4)
    }
    fn supports_hybrid_state(&self) -> bool {
        self.family.is_some()
    }
    fn hybrid_state_family(&self) -> Option<HybridFamily> {
        self.family
    }
    fn hybrid_serving_contract(&self) -> Option<&FamilyContract> {
        self.contract.as_ref()
    }
    fn exact_model_token_count(&self, text: &str, _add_special: bool) -> Option<usize> {
        self.exact_tok_multiplier
            .map(|m| estimate_model_tokens(text).saturating_mul(m))
    }
    fn hybrid_page_budget_geometry(&self) -> Option<HybridPageBudgetGeometry> {
        self.budget_geometry
    }
    fn capture_hybrid_state(
        &mut self,
        request: &HybridCaptureRequest<'_>,
        max_page_bytes: usize,
    ) -> mindfall::Result<CapturedHybridPage> {
        let full = format!(
            "{}{}{}{}",
            request.system_prompt.unwrap_or(""),
            request.packed_evidence,
            request.separator,
            request.question
        );
        let n_pos = self
            .forced_capture_n_pos
            .unwrap_or_else(|| estimate_model_tokens(&full).clamp(4, u32::MAX as usize) as u32);
        if self.enforce_256mib {
            let cap = max_page_bytes.min(MAX_HYBRID_PAGE_BYTES) as u64;
            match request.family {
                HybridFamily::Qwen4 => {
                    let (h, rows) = qwen4_35b_geometry(Qwen4KvType::Q8_0, n_pos, 128);
                    let est = estimate_mhsp_page_sizes(
                        &h,
                        &rows,
                        n_pos,
                        HybridRecurrentQuant::Int8Group32,
                    )?;
                    if est.expanded_total_bytes > cap || est.wire_total_bytes > cap {
                        return Err(mindfall::MindfallError::Validation(format!(
                            "MHSP expanded FP32 {} > {cap}",
                            est.expanded_total_bytes
                        )));
                    }
                }
                HybridFamily::Cascade => {
                    let h = cascade_large_geometry(CascadeKvType::Q8_0);
                    let (w, e) =
                        estimate_chsp_expanded_bytes(&h, n_pos, HybridRecurrentQuant::Int8Group32);
                    if e > cap || w > cap {
                        return Err(mindfall::MindfallError::Validation(format!(
                            "CHSP expanded FP32 {e} > {cap}"
                        )));
                    }
                }
            }
        }
        let compact_n_pos = self.forced_capture_n_pos.unwrap_or_else(|| n_pos.min(256));
        let (bytes, envelope, psha) = match request.family {
            HybridFamily::Qwen4 => make_compact_mhsp_bytes(
                compact_n_pos,
                request.tmax,
                request.packed_evidence.as_bytes(),
            ),
            HybridFamily::Cascade => make_compact_chsp_bytes(
                compact_n_pos,
                request.tmax,
                request.packed_evidence.as_bytes(),
            ),
        };
        self.captured_evidence_by_prefix_sha.insert(
            envelope.prefix_token_sha256,
            request.packed_evidence.to_string(),
        );
        Ok(CapturedHybridPage {
            family: request.family,
            model: "det".into(),
            sha256: sha256_bytes_hex(&bytes),
            n_pos: envelope.n_pos,
            prefix_token_sha256: psha,
            envelope,
            multimodal_ext: None,
            bytes,
        })
    }
    fn load_hybrid_state(
        &mut self,
        _family: HybridFamily,
        page_bytes: &[u8],
        _tenant_id: &str,
        _model: Option<&str>,
    ) -> mindfall::Result<HybridLoadOutcome> {
        let env = HybridEnvelope::decode(page_bytes)?;
        self.loaded_prefix_sha = Some(env.prefix_token_sha256);
        Ok(HybridLoadOutcome::Stored {
            n_pos: self.forced_load_n_pos.unwrap_or(env.n_pos),
        })
    }
    fn stage_hybrid_restore(
        &mut self,
        _tenant_id: &str,
        _messages: Vec<serde_json::Value>,
    ) -> mindfall::Result<()> {
        self.hybrid_restored = self.loaded_prefix_sha.is_some();
        Ok(())
    }
    fn begin_hybrid_generation(&mut self) -> mindfall::Result<()> {
        let txt = self
            .loaded_prefix_sha
            .and_then(|sha| self.captured_evidence_by_prefix_sha.get(&sha))
            .cloned()
            .unwrap_or_default();
        self.set_answer_from(&txt);
        Ok(())
    }
    fn confirmed_hybrid_state_restore(&self) -> Option<bool> {
        Some(self.hybrid_restored)
    }
    fn clear_hybrid_state(&mut self) {
        self.hybrid_restored = false;
        self.loaded_prefix_sha = None;
    }
}

fn make_mkkv_blob(n_tokens: u32) -> Vec<u8> {
    let scope = MongrelKvScope::Fa5To23GlobalOnly;
    let geom = BoltKvGeometry::nemotron_bolt_e4b();
    let mut layers = Vec::new();
    for &lid in scope.layer_ids() {
        let n_el = (n_tokens as usize) * geom.global_nkv * geom.global_head_dim;
        let k_vals = vec![0.125f32; n_el];
        let v_vals = vec![0.0625f32; n_el];
        let (k_data, k_scales_f16) =
            quantize_tensor_to_mongrel_kv(&k_vals, KvQuantKind::Int8Group32).unwrap();
        let (v_data, v_scales_f16) =
            quantize_tensor_to_mongrel_kv(&v_vals, KvQuantKind::Int8Group32).unwrap();
        layers.push(MongrelKvLayerBlob {
            layer_id: lid,
            head_dim: geom.global_head_dim as u16,
            is_global: true,
            quant: Some(KvQuantKind::Int8Group32),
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

fn publish_mkkv(page_store: &MemoryPageStore, page_ref: &str, ids: &[i64], raw: &str, blob: &[u8]) {
    let scope = MongrelKvScope::Fa5To23GlobalOnly;
    let geom = BoltKvGeometry::nemotron_bolt_e4b();
    let raw_bytes = raw.as_bytes().to_vec();
    let spans: Vec<MongrelKvChunkSpan> = ids
        .iter()
        .enumerate()
        .map(|(i, cid)| MongrelKvChunkSpan {
            id: cid.to_string(),
            start: i as u32,
            end: (i + 1) as u32,
        })
        .collect();
    let manifest = MemoryPageManifest {
        memory_id: ids[0],
        revision_id: 1,
        parent_id: None,
        lineage_id: ids[0],
        principal_scope: (1, 1),
        policy_generation: 1,
        transaction_generation: 1,
        valid_from_ts: 1,
        valid_to_ts: VALID_OPEN_END,
        content_hash: sha256_bytes_hex(&raw_bytes),
        source_byte_ranges: vec![(0, raw_bytes.len())],
        tokenizer_fingerprint: "tok_t".into(),
        token_ids: vec![1; ids.len().max(2)],
        byte_token_map: Vec::new(),
        embedder_fingerprint: "det-rank-16d".into(),
        representation_kind: "mongrel_kv".into(),
        model_fingerprint: "mod_t".into(),
        adapter_fingerprint: None,
        layer_set: scope.layer_ids().to_vec(),
        shape: vec![4, ids.len().max(2), geom.global_nkv],
        dtype: "mixed_v2".into(),
        quantization: "mixed_v2".into(),
        position_contract: "abs_rope_sw512".into(),
        payload_reference: page_ref.into(),
        checksum: compute_combined_checksum(&raw_bytes, Some(blob)),
        chunk_spans: spans,
        rank0_chunk_id: Some(ids[0].to_string()),
        constituent_memory_ids: ids.to_vec(),
        ..Default::default()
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

#[test]
fn geometric_compaction_o1_wa_and_streaming_cold_replay() {
    let dir = tempfile::tempdir().unwrap();
    let store = MemoryPageStore::open(dir.path().join("pages")).unwrap();
    let mut idx = PrefixKvCacheIndex::new();
    let mut total_written = 0u64;
    let mut compactions = 0usize;
    let mut prev_wal = 0u64;

    for n in 1..=3_000usize {
        let inp = MongrelKvPrefixKeyInput {
            tenant_id: 1,
            repo_id: 1,
            snapshot_epoch: 1,
            policy_generation: 1,
            ordered_revisions: vec![(1, 1, "a".into()), (1_000 + n as i64, 1, format!("c_{n}"))],
            tokenizer_fingerprint: "tok".into(),
            model_fingerprint: "mod".into(),
            adapter_fingerprint: None,
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: KvQuantKind::Int4Group32,
            position_contract: "zero_based_v1".into(),
            format_version: Some(mindfall::memory_page::MONGREL_KV_VERSION_V2),
            layer_quants: None,
            system_prompt_sha256: None,
        };
        idx.insert(&inp, format!("p_{n:05}"), 4096, 64, None)
            .unwrap();
        let snap = idx.snapshot_for_persist();
        let (_p, nb) = PrefixKvCacheIndex::save_snapshot_to_store(&snap, &store).unwrap();
        total_written += nb as u64;
        let wal_len = fs::metadata(store.root().join(PREFIX_KV_INDEX_WAL_FILENAME))
            .map(|m| m.len())
            .unwrap_or(0);
        if prev_wal > 0 && wal_len == 0 {
            compactions += 1;
        }
        prev_wal = wal_len;
    }

    let ckpt_len = fs::metadata(store.root().join(PREFIX_KV_INDEX_FILENAME))
        .unwrap()
        .len();
    let disk_total = ckpt_len + prev_wal;
    let wa = total_written as f64 / disk_total as f64;
    assert!(compactions >= 3, "expected geometric compactions across 3K");
    assert!(wa < 6.0, "expected O(1) WA (<6x), got {wa:.2}x");

    let cold_store = MemoryPageStore::open(store.root()).unwrap();
    let loaded = PrefixKvCacheIndex::load_from_store(&cold_store).unwrap();
    assert_eq!(loaded.len(), 3_000);
}

#[test]
fn limit15_boundary_ranks_14_15_16_17_mhsp_chsp_and_mkkv() {
    let dir = tempfile::tempdir().unwrap();
    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(ConstantQueryEmbedder);
    let blob20 = make_mkkv_blob(20);
    let blob15 = make_mkkv_blob(15);
    let blob2 = make_mkkv_blob(2);

    for rank in [14usize, 15, 16, 17] {
        let (store, needle_id, ranked_ids) =
            build_rank_controlled_store(&dir.path().join(format!("db_r{rank}")), rank, 0);

        // 1. Hybrid MHSP (Qwen4) and CHSP (Cascade) paths with default_query_limit = 20.
        for family in [HybridFamily::Qwen4, HybridFamily::Cascade] {
            let ps = Arc::new(
                MemoryPageStore::open(dir.path().join(format!("hyb_{}_r{rank}", family.as_str())))
                    .unwrap(),
            );
            let cfg = RuntimeConfig {
                tenant_id: 1,
                default_repo_id: 1,
                now_ns: 1_000,
                default_query_limit: 20,
                candidate_k: 64,
                hybrid_disk_recurrent_quant: HybridRecurrentQuant::Int8Group32,
                hybrid_separator: Some(HYBRID_SEP.into()),
                ..Default::default()
            };
            let mut rt = MindfallRuntime::new(
                Arc::clone(&store),
                DetBackend::hybrid(family, false),
                Some(Arc::clone(&embedder)),
                cfg,
            )
            .with_kv_page_store(Some(Arc::clone(&ps)));

            let cap = rt
                .capture_hybrid_state_for_question(
                    QUERY_TEXT,
                    Some("Answer strictly from injected memory."),
                    Some(HYBRID_SEP),
                    8192,
                    None,
                    None,
                    Some("det"),
                    &ps,
                    None,
                )
                .unwrap();
            match cap {
                HybridCaptureOutcome::Published {
                    ordered_revisions, ..
                } => assert_eq!(ordered_revisions, 20),
                other => panic!(
                    "expected Published for {} rank {rank}, got {other:?}",
                    family.as_str()
                ),
            }
            let turn = rt.run_turn_with_hybrid_state(QUERY_TEXT).unwrap();
            assert!(turn.injected_page_ref.is_some());
            assert_eq!(turn.selected_evidence_ids.len(), 20);
            assert!(
                turn.selected_evidence_ids.contains(&needle_id),
                "{} rank {rank} must retain needle_id",
                family.as_str()
            );
            assert!(
                turn.final_answer.contains(NEEDLE_CODE),
                "{} rank {rank} must answer with needle code",
                family.as_str()
            );
        }

        // 2. MKKV automatic resolution (both dual top-15 vs top-20 AND needle-only page).
        let top15: Vec<i64> = ranked_ids.iter().take(15).copied().collect();
        let top20: Vec<i64> = ranked_ids.iter().take(20).copied().collect();
        let mk_raw = |ids: &[i64]| -> String {
            ids.iter()
                .map(|&id| {
                    let rec = store.get_memory(id).unwrap().unwrap();
                    format!("[mem:{id}] {} [/mem:{id}]", rec.content)
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        let raw15 = mk_raw(&top15);
        let raw20 = mk_raw(&top20);
        let raw_needle = mk_raw(&[needle_id]);

        let ps_dual =
            Arc::new(MemoryPageStore::open(dir.path().join(format!("mkkv_dual_r{rank}"))).unwrap());
        publish_mkkv(&ps_dual, "page_top15", &top15, &raw15, &blob15);
        publish_mkkv(&ps_dual, "page_top20", &top20, &raw20, &blob20);
        let mut raw_map = HashMap::new();
        raw_map.insert("page_top15".into(), raw15);
        raw_map.insert("page_top20".into(), raw20);
        let sess = Arc::new(std::sync::Mutex::new(MongrelKvPageSession::new(
            WorkingSetBudget {
                max_bytes: 128 * 1024 * 1024,
                max_entries: 32,
            },
            4096,
            1_000_000.0,
        )));
        let cfg = RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 1_000,
            default_query_limit: 20,
            candidate_k: 10, // intentionally < 20 to verify candidate_k floors at desired_limit!
            ..Default::default()
        };
        let mut rt = MindfallRuntime::new(
            Arc::clone(&store),
            DetBackend::mkkv(raw_map),
            Some(Arc::clone(&embedder)),
            cfg.clone(),
        )
        .with_kv_page_session(Some(sess))
        .with_kv_page_store(Some(ps_dual));
        let turn = rt.run_turn(QUERY_TEXT).unwrap();
        assert_eq!(turn.desired_evidence_ids.len(), 20);
        assert!(turn.desired_evidence_ids.contains(&needle_id));
        assert_eq!(turn.injected_page_ref.as_deref(), Some("page_top20"));
        assert!(turn.selected_evidence_ids.contains(&needle_id));
        assert!(turn.final_answer.contains(NEEDLE_CODE));

        let ps_one =
            Arc::new(MemoryPageStore::open(dir.path().join(format!("mkkv_one_r{rank}"))).unwrap());
        publish_mkkv(&ps_one, "page_needle", &[needle_id], &raw_needle, &blob2);
        let mut raw_one = HashMap::new();
        raw_one.insert("page_needle".into(), raw_needle);
        let sess_one = Arc::new(std::sync::Mutex::new(MongrelKvPageSession::new(
            WorkingSetBudget {
                max_bytes: 128 * 1024 * 1024,
                max_entries: 32,
            },
            4096,
            1_000_000.0,
        )));
        let mut rt_one = MindfallRuntime::new(
            Arc::clone(&store),
            DetBackend::mkkv(raw_one),
            Some(Arc::clone(&embedder)),
            cfg,
        )
        .with_kv_page_session(Some(sess_one))
        .with_kv_page_store(Some(ps_one));
        let turn_one = rt_one.run_turn(QUERY_TEXT).unwrap();
        assert_eq!(turn_one.injected_page_ref.as_deref(), Some("page_needle"));
        assert!(turn_one.final_answer.contains(NEEDLE_CODE));
    }
}

#[test]
fn hybrid_prefix_defaults_preserved_and_validation_fails_closed() {
    let dir = tempfile::tempdir().unwrap();
    let (store, _nid, ranked_ids) = build_rank_controlled_store(&dir.path().join("db"), 14, 0);
    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(ConstantQueryEmbedder);
    let snap = store.begin_turn_snapshot();

    // 1. Default config preserves 15-chunk hybrid prefix default.
    let def_cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 1_000,
        ..Default::default()
    };
    assert_eq!(
        effective_hybrid_prefix_limit(&def_cfg),
        DEFAULT_HYBRID_PREFIX_LIMIT
    );
    let packed_def = pack_ordered_hybrid_prefix(
        &store,
        &def_cfg,
        Some(&embedder),
        QUERY_TEXT,
        None,
        HYBRID_SEP,
        snap.snapshot(),
        1_000,
    )
    .unwrap()
    .unwrap();
    assert_eq!(packed_def.ordered_revisions.len(), 15);

    // 2. Explicit lower & higher hybrid_prefix_limit overrides work and respect exact rank order.
    for lim in [8usize, 22usize] {
        let cfg = RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 1_000,
            hybrid_prefix_limit: Some(lim),
            candidate_k: 8, // intentionally smaller than lim to ensure candidate_k never clips lim
            ..Default::default()
        };
        let packed = pack_ordered_hybrid_prefix(
            &store,
            &cfg,
            Some(&embedder),
            QUERY_TEXT,
            None,
            HYBRID_SEP,
            snap.snapshot(),
            1_000,
        )
        .unwrap()
        .unwrap();
        assert_eq!(packed.ordered_revisions.len(), lim);
        let got_ids: Vec<i64> = packed
            .ordered_revisions
            .iter()
            .map(|r| r.memory_id)
            .collect();
        assert_eq!(got_ids, ranked_ids[..lim]);
    }

    // 3. Invalid zero / out-of-range limits and budgets fail closed.
    let bad_configs = [
        RuntimeConfig {
            hybrid_prefix_limit: Some(0),
            ..def_cfg.clone()
        },
        RuntimeConfig {
            hybrid_prefix_limit: Some(MAX_QUERY_LIMIT + 1),
            ..def_cfg.clone()
        },
        RuntimeConfig {
            hybrid_prefix_max_tokens: Some(0),
            ..def_cfg.clone()
        },
        RuntimeConfig {
            hybrid_prefix_max_bytes: Some(0),
            ..def_cfg.clone()
        },
        RuntimeConfig {
            hybrid_prefix_max_bytes: Some(MAX_HYBRID_PAGE_BYTES + 1),
            ..def_cfg.clone()
        },
        RuntimeConfig {
            hybrid_page_budget_geometry: Some(HybridPageBudgetGeometry {
                fixed_expanded_bytes: 0,
                expanded_bytes_per_token: 0,
            }),
            ..def_cfg.clone()
        },
        RuntimeConfig {
            max_hybrid_page_bytes: Some(0),
            ..def_cfg.clone()
        },
        RuntimeConfig {
            max_hybrid_page_bytes: Some(MAX_HYBRID_PAGE_BYTES + 1),
            ..def_cfg.clone()
        },
    ];
    for cfg in bad_configs {
        assert!(
            pack_ordered_hybrid_prefix(
                &store,
                &cfg,
                Some(&embedder),
                QUERY_TEXT,
                None,
                HYBRID_SEP,
                snap.snapshot(),
                1_000,
            )
            .is_err(),
            "invalid config must fail closed: {cfg:?}"
        );
    }

    // 4. Explicit tight byte & token budgets cap strictly and return Ok(None) if chunk #1 exceeds cap.
    let tight_tok_cfg = RuntimeConfig {
        hybrid_prefix_max_tokens: Some(250),
        ..def_cfg.clone()
    };
    let packed_tok = pack_ordered_hybrid_prefix(
        &store,
        &tight_tok_cfg,
        Some(&embedder),
        QUERY_TEXT,
        Some("sys"),
        HYBRID_SEP,
        snap.snapshot(),
        1_000,
    )
    .unwrap()
    .unwrap();
    let full_probe = format!("sys{}{HYBRID_SEP}{QUERY_TEXT}", packed_tok.packed_evidence);
    assert!(estimate_model_tokens(&full_probe) <= 250);
    assert!(packed_tok.ordered_revisions.len() < 15);

    let impossible_tok_cfg = RuntimeConfig {
        hybrid_prefix_max_tokens: Some(5),
        ..def_cfg.clone()
    };
    assert!(pack_ordered_hybrid_prefix(
        &store,
        &impossible_tok_cfg,
        Some(&embedder),
        QUERY_TEXT,
        None,
        HYBRID_SEP,
        snap.snapshot(),
        1_000,
    )
    .unwrap()
    .is_none());

    let tight_byte_cfg = RuntimeConfig {
        hybrid_prefix_max_bytes: Some(900),
        ..def_cfg.clone()
    };
    let packed_bytes = pack_ordered_hybrid_prefix(
        &store,
        &tight_byte_cfg,
        Some(&embedder),
        QUERY_TEXT,
        None,
        HYBRID_SEP,
        snap.snapshot(),
        1_000,
    )
    .unwrap()
    .unwrap();
    assert!(packed_bytes.raw_bytes.len() <= 900);
    assert!(!packed_bytes.ordered_revisions.is_empty());
}

#[test]
fn large_chunk_256mib_budget_packing_succeeds_for_mhsp_and_chsp_with_auth_intact() {
    let dir = tempfile::tempdir().unwrap();
    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(ConstantQueryEmbedder);
    let (store, needle_id, ranked_ids) =
        build_rank_controlled_store(&dir.path().join("db_large"), 1, 65);

    // Inject an unauthorized foreign-tenant memory with even higher score (cosine 1.0)
    // and verify authorization still excludes it BEFORE budget packing!
    store
        .insert_memory(&MemoryInput {
            id: 999,
            tenant_id: 2,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "doc".into(),
            origin_lineage_id: 999,
            symbol_path: "svc/foreign".into(),
            content: format!("{QUERY_TEXT} FOREIGN_SECRET_DO_NOT_LEAK"),
            dense_vec: Some(unit_vec_for_cosine(1.0)),
            sparse_terms: encode_boosted_sparse_terms(QUERY_TEXT, 5.0),
            valid_from_ts: 1,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 1,
            superseded_by: None,
            trust_ring: MemoryTrustRing::UserAsserted,
        })
        .unwrap();

    for family in [HybridFamily::Qwen4, HybridFamily::Cascade] {
        let ps = Arc::new(
            MemoryPageStore::open(dir.path().join(format!("pages_{}", family.as_str()))).unwrap(),
        );
        let cfg = RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 1_000,
            default_query_limit: 20,
            candidate_k: 64,
            max_hybrid_page_bytes: Some(MAX_HYBRID_PAGE_BYTES),
            hybrid_disk_recurrent_quant: HybridRecurrentQuant::Int8Group32,
            hybrid_separator: Some(HYBRID_SEP.into()),
            ..Default::default()
        };
        let contract = make_contract(family);
        let geom = contract.hybrid_budget_geometry();
        let snap = store.begin_turn_snapshot();
        let packed = pack_ordered_hybrid_prefix_with_options(
            &store,
            &cfg,
            Some(&embedder),
            QUERY_TEXT,
            Some("Answer strictly from injected memory."),
            HYBRID_SEP,
            snap.snapshot(),
            1_000,
            Some(family),
            Some(MAX_HYBRID_PAGE_BYTES as u64),
            geom,
            None,
        )
        .unwrap()
        .unwrap();

        assert!(!packed
            .packed_evidence
            .contains("FOREIGN_SECRET_DO_NOT_LEAK"));
        let kept_ids: Vec<i64> = packed
            .ordered_revisions
            .iter()
            .map(|r| r.memory_id)
            .collect();
        assert_eq!(kept_ids[0], needle_id);
        assert_eq!(kept_ids, ranked_ids[..kept_ids.len()]);
        assert!(
            kept_ids.len() < 15,
            "large chunks must be budget-capped below 15"
        );

        let budget = effective_hybrid_prefix_token_budget_with_geometry(
            &cfg,
            Some(family),
            Some(MAX_HYBRID_PAGE_BYTES as u64),
            geom,
        );
        let full_prompt = format!(
            "Answer strictly from injected memory.{}{HYBRID_SEP}{QUERY_TEXT}",
            packed.packed_evidence
        );
        let n_pos = estimate_model_tokens(&full_prompt) as u32;
        assert!(n_pos as usize <= budget);
        // Independently verify REAL expanded FP32 + wire byte totals against MAX_HYBRID_PAGE_BYTES.
        match family {
            HybridFamily::Qwen4 => {
                let (h, rows) = qwen4_35b_geometry(Qwen4KvType::Q8_0, n_pos, 128);
                let est =
                    estimate_mhsp_page_sizes(&h, &rows, n_pos, HybridRecurrentQuant::Int8Group32)
                        .unwrap();
                assert!(est.fits_budget());
                assert!(est.expanded_total_bytes <= MAX_HYBRID_PAGE_BYTES as u64);
                assert!(est.wire_total_bytes <= MAX_HYBRID_PAGE_BYTES as u64);
            }
            HybridFamily::Cascade => {
                let h = cascade_large_geometry(CascadeKvType::Q8_0);
                let (wire_b, exp_b) =
                    estimate_chsp_expanded_bytes(&h, n_pos, HybridRecurrentQuant::Int8Group32);
                assert!(exp_b <= MAX_HYBRID_PAGE_BYTES as u64);
                assert!(wire_b <= MAX_HYBRID_PAGE_BYTES as u64);
            }
        }

        let mut rt = MindfallRuntime::new(
            Arc::clone(&store),
            DetBackend::hybrid(family, true),
            Some(Arc::clone(&embedder)),
            cfg,
        )
        .with_kv_page_store(Some(Arc::clone(&ps)));
        let cap = rt
            .capture_hybrid_state_for_question(
                QUERY_TEXT,
                Some("Answer strictly from injected memory."),
                Some(HYBRID_SEP),
                8192,
                None,
                None,
                Some("det"),
                &ps,
                None,
            )
            .unwrap();
        match cap {
            HybridCaptureOutcome::Published {
                ordered_revisions, ..
            } => assert_eq!(ordered_revisions, kept_ids.len()),
            other => panic!(
                "expected Published for large-chunk {}, got {other:?}",
                family.as_str()
            ),
        }
        let turn = rt.run_turn_with_hybrid_state(QUERY_TEXT).unwrap();
        assert!(turn.injected_page_ref.is_some());
        assert_eq!(turn.selected_evidence_ids, kept_ids);
        assert!(turn.final_answer.contains(NEEDLE_CODE));
    }
}

#[test]
fn cli_rejects_invalid_query_and_hybrid_prefix_limits() {
    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    let over_max_bytes = (MAX_HYBRID_PAGE_BYTES + 1).to_string();
    let cases: &[(&[&str], &str)] = &[
        (&["--query-limit", "0"], "--query-limit must be in 1..=50"),
        (&["--query-limit", "51"], "--query-limit must be in 1..=50"),
        (
            &["--hybrid-prefix-limit", "0"],
            "--hybrid-prefix-limit must be in 1..=50",
        ),
        (
            &["--hybrid-prefix-limit", "51"],
            "--hybrid-prefix-limit must be in 1..=50",
        ),
        (
            &["--hybrid-prefix-max-tokens", "0"],
            "--hybrid-prefix-max-tokens must be > 0",
        ),
        (
            &["--hybrid-prefix-max-bytes", "0"],
            "--hybrid-prefix-max-bytes must be in 1..=268435456",
        ),
        (
            &["--hybrid-prefix-max-bytes", over_max_bytes.as_str()],
            "--hybrid-prefix-max-bytes must be in 1..=268435456",
        ),
    ];
    for (bad_args, expected_err) in cases {
        let out = Command::new(bin).args(*bad_args).output().unwrap();
        assert!(
            !out.status.success(),
            "CLI must reject invalid args {bad_args:?}"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(expected_err),
            "CLI stderr for {bad_args:?} missing '{expected_err}'; got: {stderr}"
        );
    }
}

#[test]
fn wide_kv_head_geometry_clamps_explicit_max_tokens_within_256mib() {
    let dir = tempfile::tempdir().unwrap();
    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(ConstantQueryEmbedder);
    let (store, _needle_id, _ranked_ids) =
        build_rank_controlled_store(&dir.path().join("db_wide"), 1, 65);
    let snap = store.begin_turn_snapshot();

    // Case 1: Wide Qwen4 (`n_kv_heads = 4` -> 80 KiB/tok FP32, would exceed 256 MiB at 2,816 tok!).
    let (mut qh, qrows) = qwen4_35b_geometry(Qwen4KvType::Q8_0, 0, 128);
    qh.n_kv_heads = 4;
    let q_geom = estimate_mhsp_budget_geometry(&qh, &qrows).unwrap();
    let q_cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 1_000,
        default_query_limit: 20,
        hybrid_prefix_max_tokens: Some(100_000), // intentionally huge override -> must clamp!
        hybrid_page_budget_geometry: Some(q_geom),
        max_hybrid_page_bytes: Some(MAX_HYBRID_PAGE_BYTES),
        ..Default::default()
    };
    let q_budget = effective_hybrid_prefix_token_budget_with_geometry(
        &q_cfg,
        Some(HybridFamily::Qwen4),
        Some(MAX_HYBRID_PAGE_BYTES as u64),
        Some(q_geom),
    );
    assert!(
        q_budget < 2_500,
        "wide n_kv_heads=4 Qwen4 budget must clamp below 2500 tok, got {q_budget}"
    );
    let q_packed = pack_ordered_hybrid_prefix_for_family(
        &store,
        &q_cfg,
        Some(&embedder),
        QUERY_TEXT,
        Some("sys"),
        HYBRID_SEP,
        snap.snapshot(),
        1_000,
        Some(HybridFamily::Qwen4),
        Some(MAX_HYBRID_PAGE_BYTES as u64),
    )
    .unwrap()
    .unwrap();
    let q_n_pos = estimate_model_tokens(&format!(
        "sys{}{HYBRID_SEP}{QUERY_TEXT}",
        q_packed.packed_evidence
    )) as u32;
    let (_, mut qrows_eval) = qwen4_35b_geometry(Qwen4KvType::Q8_0, q_n_pos, 128);
    for r in &mut qrows_eval {
        if r.layer_type == MHSP_LAYER_TYPE_QSA {
            r.n_pool = q_n_pos / r.pool_stride;
        }
    }
    let q_est =
        estimate_mhsp_page_sizes(&qh, &qrows_eval, q_n_pos, HybridRecurrentQuant::Int8Group32)
            .unwrap();
    assert!(
        q_est.expanded_total_bytes <= MAX_HYBRID_PAGE_BYTES as u64,
        "wide Qwen4 expanded {} > 256 MiB",
        q_est.expanded_total_bytes
    );

    // Case 2: Wide Cascade (`n_kv_heads = 16` -> 256 KiB/tok FP32, would exceed 256 MiB at 1,200 tok!).
    let mut ch = cascade_large_geometry(CascadeKvType::Q8_0);
    ch.n_kv_heads = 16;
    let c_geom = ch.expanded_budget_geometry().unwrap();
    let c_cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 1_000,
        default_query_limit: 20,
        hybrid_prefix_max_tokens: Some(100_000),
        hybrid_page_budget_geometry: Some(c_geom),
        max_hybrid_page_bytes: Some(MAX_HYBRID_PAGE_BYTES),
        ..Default::default()
    };
    let c_packed = pack_ordered_hybrid_prefix_for_family(
        &store,
        &c_cfg,
        Some(&embedder),
        QUERY_TEXT,
        Some("sys"),
        HYBRID_SEP,
        snap.snapshot(),
        1_000,
        Some(HybridFamily::Cascade),
        Some(MAX_HYBRID_PAGE_BYTES as u64),
    )
    .unwrap()
    .unwrap();
    let c_n_pos = estimate_model_tokens(&format!(
        "sys{}{HYBRID_SEP}{QUERY_TEXT}",
        c_packed.packed_evidence
    )) as u32;
    let (_, c_exp) = estimate_chsp_expanded_bytes(&ch, c_n_pos, HybridRecurrentQuant::Int8Group32);
    assert!(
        c_exp <= MAX_HYBRID_PAGE_BYTES as u64,
        "wide Cascade expanded {c_exp} > 256 MiB"
    );
}

#[test]
fn capture_inherits_contract_sys_prompt_checks_n_pos_and_explicit_ref_fails_closed() {
    let dir = tempfile::tempdir().unwrap();
    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(ConstantQueryEmbedder);
    let (store, _needle_id, _ranked_ids) =
        build_rank_controlled_store(&dir.path().join("db_p2"), 14, 0);
    let ps = Arc::new(MemoryPageStore::open(dir.path().join("pages_p2")).unwrap());

    // 1. P2-01: capture_hybrid_state_for_question with `system_prompt: None` inherits
    //    `contract.system_prompt` so `run_turn_with_hybrid_state` matches the published page!
    let cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 1_000,
        default_query_limit: 20,
        hybrid_disk_recurrent_quant: HybridRecurrentQuant::Int8Group32,
        hybrid_separator: Some(HYBRID_SEP.into()),
        ..Default::default()
    };
    let mut rt = MindfallRuntime::new(
        Arc::clone(&store),
        DetBackend::hybrid(HybridFamily::Qwen4, false),
        Some(Arc::clone(&embedder)),
        cfg.clone(),
    )
    .with_kv_page_store(Some(Arc::clone(&ps)));
    let published_ref = match rt
        .capture_hybrid_state_for_question(
            QUERY_TEXT,
            None, // intentionally None -> must inherit contract.system_prompt!
            Some(HYBRID_SEP),
            8192,
            None,
            None,
            Some("det"),
            &ps,
            None,
        )
        .unwrap()
    {
        HybridCaptureOutcome::Published { page_ref, .. } => page_ref,
        other => panic!("expected Published, got {other:?}"),
    };
    let turn = rt.run_turn_with_hybrid_state(QUERY_TEXT).unwrap();
    assert_eq!(
        turn.injected_page_ref.as_deref(),
        Some(published_ref.as_str()),
        "turn-time restore must match page captured with system_prompt=None via contract fallback"
    );
    assert!(turn.final_answer.contains(NEEDLE_CODE));

    // 2. P1-02: capture_hybrid_state_for_question rejects captured page.n_pos > hybrid_prefix_max_tokens
    //    AND respects backend.exact_model_token_count when provided.
    let mut strict_backend = DetBackend::hybrid(HybridFamily::Qwen4, false);
    strict_backend.forced_capture_n_pos = Some(512);
    let mut rt_npos = MindfallRuntime::new(
        Arc::clone(&store),
        strict_backend,
        Some(Arc::clone(&embedder)),
        RuntimeConfig {
            hybrid_prefix_max_tokens: Some(400),
            ..cfg.clone()
        },
    )
    .with_kv_page_store(Some(Arc::clone(&ps)));
    let npos_err = rt_npos
        .capture_hybrid_state_for_question(
            QUERY_TEXT,
            None,
            Some(HYBRID_SEP),
            8192,
            None,
            None,
            Some("det"),
            &ps,
            None,
        )
        .expect_err("captured n_pos=512 > hybrid_prefix_max_tokens=400 must fail closed");
    assert!(npos_err
        .to_string()
        .contains("exceeds effective hybrid prefix token ceiling"));

    let mut tok_backend = DetBackend::hybrid(HybridFamily::Qwen4, false);
    tok_backend.exact_tok_multiplier = Some(4); // 4x denser tokenizer -> packs fewer chunks!
    let ps_tok = Arc::new(MemoryPageStore::open(dir.path().join("pages_tok")).unwrap());
    let mut rt_tok = MindfallRuntime::new(
        Arc::clone(&store),
        tok_backend,
        Some(Arc::clone(&embedder)),
        RuntimeConfig {
            hybrid_prefix_max_tokens: Some(600),
            ..cfg.clone()
        },
    )
    .with_kv_page_store(Some(Arc::clone(&ps_tok)));
    let tok_chunks = match rt_tok
        .capture_hybrid_state_for_question(
            QUERY_TEXT,
            None,
            Some(HYBRID_SEP),
            8192,
            None,
            None,
            Some("det"),
            &ps_tok,
            None,
        )
        .unwrap()
    {
        HybridCaptureOutcome::Published {
            ordered_revisions, ..
        } => ordered_revisions,
        other => panic!("expected Published, got {other:?}"),
    };
    assert!(
        tok_chunks < 5,
        "4x exact_model_token_count must tighten packed chunks below 5 (got {tok_chunks})"
    );

    // 3. P2-02: Explicit --kv-page with impossible budget MUST fail closed instead of falling
    //    back silently to ordinary text generation!
    let mut rt_explicit = MindfallRuntime::new(
        Arc::clone(&store),
        DetBackend::hybrid(HybridFamily::Qwen4, false),
        Some(Arc::clone(&embedder)),
        RuntimeConfig {
            hybrid_prefix_max_tokens: Some(1),
            ..cfg
        },
    )
    .with_kv_page_store(Some(Arc::clone(&ps)))
    .with_kv_page_ref(Some(published_ref.clone()));
    let explicit_err = rt_explicit
        .run_turn_with_hybrid_state(QUERY_TEXT)
        .expect_err("explicit --kv-page must fail closed when packing budget produces None");
    assert!(explicit_err.to_string().contains("explicit --kv-page"));
}

fn spawn_one_shot_health_server(health_body: String) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        // Serve up to 2 GET requests (/health and optional /v1/models).
        for _ in 0..2 {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut req_buf = [0u8; 1024];
            let n = stream.read(&mut req_buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&req_buf[..n]);
            let body = if req.starts_with("GET /v1/models") {
                r#"{"data":[{"id":"mock-hybrid"}]}"#.to_string()
            } else {
                health_body.clone()
            };
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });
    port
}

#[test]
fn tripi_health_geometry_no_geometry_wide_kv_and_no_floor_on_explicit_caps() {
    // 1. P1-01: Even with ZERO geometry (no contract fields, no backend geometry, no config override),
    //    fallback defaults keep wide n_kv_heads=4 Qwen4 AND wide n_kv_heads=16 Cascade <= 256 MiB!
    let dir = tempfile::tempdir().unwrap();
    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(ConstantQueryEmbedder);
    let (store, _needle_id, _ranked_ids) =
        build_rank_controlled_store(&dir.path().join("db_nogeom"), 1, 65);
    let snap = store.begin_turn_snapshot();
    let cfg_nogeom = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 1_000,
        default_query_limit: 20,
        ..Default::default()
    };

    let q_packed = pack_ordered_hybrid_prefix_for_family(
        &store,
        &cfg_nogeom,
        Some(&embedder),
        QUERY_TEXT,
        Some("sys"),
        HYBRID_SEP,
        snap.snapshot(),
        1_000,
        Some(HybridFamily::Qwen4),
        Some(MAX_HYBRID_PAGE_BYTES as u64),
    )
    .unwrap()
    .unwrap();
    let q_n_pos = estimate_model_tokens(&format!(
        "sys{}{HYBRID_SEP}{QUERY_TEXT}",
        q_packed.packed_evidence
    )) as u32;
    let (mut qh, mut qrows) = qwen4_35b_geometry(Qwen4KvType::Q8_0, q_n_pos, 128);
    qh.n_kv_heads = 4;
    for r in &mut qrows {
        if r.layer_type == MHSP_LAYER_TYPE_QSA {
            r.n_pool = q_n_pos / r.pool_stride;
        }
    }
    let q_est =
        estimate_mhsp_page_sizes(&qh, &qrows, q_n_pos, HybridRecurrentQuant::Int8Group32).unwrap();
    assert!(
        q_est.expanded_total_bytes <= MAX_HYBRID_PAGE_BYTES as u64,
        "no-geometry wide Qwen4 expanded {} > 256 MiB",
        q_est.expanded_total_bytes
    );

    let c_packed = pack_ordered_hybrid_prefix_for_family(
        &store,
        &cfg_nogeom,
        Some(&embedder),
        QUERY_TEXT,
        Some("sys"),
        HYBRID_SEP,
        snap.snapshot(),
        1_000,
        Some(HybridFamily::Cascade),
        Some(MAX_HYBRID_PAGE_BYTES as u64),
    )
    .unwrap()
    .unwrap();
    let c_n_pos = estimate_model_tokens(&format!(
        "sys{}{HYBRID_SEP}{QUERY_TEXT}",
        c_packed.packed_evidence
    )) as u32;
    let mut ch = cascade_large_geometry(CascadeKvType::Q8_0);
    ch.n_kv_heads = 16;
    let (_, c_exp) = estimate_chsp_expanded_bytes(&ch, c_n_pos, HybridRecurrentQuant::Int8Group32);
    assert!(
        c_exp <= MAX_HYBRID_PAGE_BYTES as u64,
        "no-geometry wide Cascade expanded {c_exp} > 256 MiB"
    );

    // 2. P1-01: TriPiBackend /health auto-discovers BOTH explicit (fixed, per_tok) geometry AND
    //    KV model-dim geometry (n_kv_heads, head_dim, n_qsa) with ZERO RuntimeConfig override.
    let port_explicit = spawn_one_shot_health_server(
        serde_json::json!({
            "model": "qwen4-wide",
            "arch": "qwen4exp",
            "supports_qwen4_hybrid_state": true,
            "hybrid_fixed_expanded_bytes": 43_067_640u64,
            "hybrid_expanded_bytes_per_token": 90_756u64
        })
        .to_string(),
    );
    let mk_tripi_cfg = |port: u16, model_name: &str| TriPiConfig {
        mode: TriPiMode::Server {
            host: "127.0.0.1".into(),
            port,
            model_name: model_name.into(),
        },
        server_endpoint: TriPiServerEndpoint::ChatCompletions,
        system_prompt: None,
        pin_prefix: true,
        conversation_id: None,
        drafter_path: None,
        drafter_k: None,
        mmproj_path: None,
        image_path: None,
        npu_cache_path: None,
        profile: None,
        max_tokens_per_step: 64,
        repeat_penalty: None,
        effective_context_window: None,
        extra_cli_args: Vec::new(),
    };
    let mut b_explicit = TriPiBackend::new(mk_tripi_cfg(port_explicit, "qwen4-wide"));
    b_explicit.ensure_capabilities_discovered();
    assert_eq!(
        b_explicit.discovered_hybrid_budget_geometry(),
        Some(HybridPageBudgetGeometry {
            fixed_expanded_bytes: 43_067_640,
            expanded_bytes_per_token: 90_756,
        })
    );
    assert_eq!(
        b_explicit.discovered_hybrid_page_budget_geometry(),
        Some(HybridPageBudgetGeometry {
            fixed_expanded_bytes: 43_067_640,
            expanded_bytes_per_token: 90_756,
        })
    );
    assert_eq!(
        b_explicit.hybrid_page_budget_geometry(),
        None,
        "/health discovery must not masquerade as an explicit backend override"
    );

    // /health KV dims WITHOUT hybrid_fixed_expanded_bytes must return None (never guess 32/80 MiB).
    let port_dims_no_fixed = spawn_one_shot_health_server(
        serde_json::json!({
            "model": "qwen4-dims-nofixed",
            "arch": "qwen4exp",
            "supports_qwen4_hybrid_state": true,
            "n_kv_heads": 4,
            "head_dim": 256,
            "n_qsa": 10,
            "has_mtp": 1
        })
        .to_string(),
    );
    let mut b_dims_no_fixed = TriPiBackend::new(mk_tripi_cfg(port_dims_no_fixed, "qwen4-nofixed"));
    b_dims_no_fixed.ensure_capabilities_discovered();
    assert_eq!(
        b_dims_no_fixed.discovered_hybrid_budget_geometry(),
        None,
        "/health omitting hybrid_fixed_expanded_bytes must not guess fixed recurrent overhead"
    );

    // /health KV dims WITH explicit hybrid_fixed_expanded_bytes and omitted idx_kpool defaults
    // idx_kpool conservatively to 1 (never under-bounds idx_kpool=4 Qwen4-35B).
    let port_dims_with_fixed = spawn_one_shot_health_server(
        serde_json::json!({
            "model": "qwen4-dims-fixed",
            "arch": "qwen4exp",
            "supports_qwen4_hybrid_state": true,
            "hybrid_fixed_expanded_bytes": 43_067_640u64,
            "n_kv_heads": 4,
            "head_dim": 256,
            "n_qsa": 10,
            "has_mtp": 1,
            "idx_hd": 128
        })
        .to_string(),
    );
    let mut b_dims = TriPiBackend::new(mk_tripi_cfg(port_dims_with_fixed, "qwen4-dims"));
    b_dims.ensure_capabilities_discovered();
    let dims_geom = b_dims
        .discovered_hybrid_budget_geometry()
        .expect("/health KV dims with explicit fixed bytes must populate discovered geometry");
    // 11 KV layers * 2 * 4 * 256 * 4 = 90,112 + 4 (tok_hist) + 10 * (128 * 4 / 1) = 95,236 B/tok.
    assert_eq!(dims_geom.fixed_expanded_bytes, 43_067_640);
    assert_eq!(dims_geom.expanded_bytes_per_token, 95_236);

    // P2-01: /health Qwen4 dims omitting `idx_hd` must return None (never guess 128), while
    // explicit `idx_hd: 0` (non-indexer Qwen3.5/MiniCPM-V-4.7) succeeds cleanly.
    let port_dims_no_idx = spawn_one_shot_health_server(
        serde_json::json!({
            "model": "qwen4-noidx",
            "arch": "qwen4exp",
            "supports_qwen4_hybrid_state": true,
            "hybrid_fixed_expanded_bytes": 43_067_640u64,
            "n_kv_heads": 4,
            "head_dim": 256,
            "n_qsa": 10,
            "has_mtp": 1
        })
        .to_string(),
    );
    let mut b_dims_no_idx = TriPiBackend::new(mk_tripi_cfg(port_dims_no_idx, "qwen4-noidx"));
    b_dims_no_idx.ensure_capabilities_discovered();
    assert_eq!(
        b_dims_no_idx.discovered_hybrid_budget_geometry(),
        None,
        "/health Qwen4 dims omitting idx_hd must return None instead of guessing 128"
    );

    let port_dims_zero_idx = spawn_one_shot_health_server(
        serde_json::json!({
            "model": "qwen35-zeroidx",
            "arch": "qwen4exp",
            "supports_qwen4_hybrid_state": true,
            "hybrid_fixed_expanded_bytes": 12_000_000u64,
            "n_kv_heads": 2,
            "head_dim": 256,
            "n_qsa": 6,
            "has_mtp": 0,
            "idx_hd": 0
        })
        .to_string(),
    );
    let mut b_dims_zero_idx = TriPiBackend::new(mk_tripi_cfg(port_dims_zero_idx, "qwen35-zeroidx"));
    b_dims_zero_idx.ensure_capabilities_discovered();
    assert_eq!(
        b_dims_zero_idx.discovered_hybrid_budget_geometry(),
        Some(HybridPageBudgetGeometry {
            fixed_expanded_bytes: 12_000_000,
            expanded_bytes_per_token: 6 * 2 * 2 * 256 * 4 + 4,
        })
    );

    // Precedence check: exact FamilyContract geometry beats /health discovered geometry!
    let ps_prec = Arc::new(MemoryPageStore::open(dir.path().join("pages_prec")).unwrap());
    let mut strict_contract = make_contract(HybridFamily::Qwen4);
    // Deliberately tiny per_tok budget on contract (128 MiB/tok -> max 1 tok at 256 MiB) while
    // /health advertises generous 43 MiB fixed + 90 KiB/tok -> contract MUST take precedence!
    strict_contract.hybrid_fixed_expanded_bytes = Some(256 * 1024 * 1024);
    strict_contract.hybrid_expanded_bytes_per_token = Some(1024);
    let b_prec = b_explicit.with_family_contract(Some(strict_contract));
    let mut rt_prec = MindfallRuntime::new(
        Arc::clone(&store),
        b_prec,
        Some(Arc::clone(&embedder)),
        cfg_nogeom.clone(),
    )
    .with_kv_page_store(Some(Arc::clone(&ps_prec)));
    let prec_err = rt_prec
        .capture_hybrid_state_for_question(
            QUERY_TEXT,
            None,
            Some(HYBRID_SEP),
            8192,
            None,
            None,
            Some("qwen4-wide"),
            &ps_prec,
            None,
        )
        .expect_err("exact FamilyContract geometry (0-tok cap) must beat looser /health discovery");
    assert!(
        prec_err.to_string().contains("token ceiling is 0"),
        "unexpected precedence error: {prec_err}"
    );

    // 2b. P1-02: Unshrunk fixed overhead prevents sub-256 MiB overshoot on wide Cascade at 64 MiB!
    let cfg_64m = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 1_000,
        default_query_limit: 20,
        max_hybrid_page_bytes: Some(64 * 1024 * 1024),
        ..Default::default()
    };
    let budget_64m = effective_hybrid_prefix_token_budget_with_geometry(
        &cfg_64m,
        Some(HybridFamily::Cascade),
        Some(MAX_HYBRID_PAGE_BYTES as u64),
        None,
    );
    assert_eq!(
        budget_64m, 128,
        "unshrunk 32 MiB fixed at 64 MiB Cascade cap must permit 128 tokens, got {budget_64m}"
    );
    let (_, c64_exp) =
        estimate_chsp_expanded_bytes(&ch, budget_64m as u32, HybridRecurrentQuant::Int8Group32);
    assert!(
        c64_exp <= 64 * 1024 * 1024,
        "wide Cascade at 64 MiB cap expanded {c64_exp} > 64 MiB"
    );

    // 3. P1-01 unconditional capture page.n_pos guard (even when eff_geometry=None and
    //    hybrid_prefix_max_tokens=None).
    let ps_uncond = Arc::new(MemoryPageStore::open(dir.path().join("pages_uncond")).unwrap());
    let mut uncond_backend = DetBackend::hybrid(HybridFamily::Qwen4, false);
    let mut no_geom_contract = make_contract(HybridFamily::Qwen4);
    no_geom_contract.hybrid_fixed_expanded_bytes = None;
    no_geom_contract.hybrid_expanded_bytes_per_token = None;
    uncond_backend.contract = Some(no_geom_contract);
    uncond_backend.forced_capture_n_pos = Some(5_000); // > 1,877 no-geometry fallback ceiling!
    let mut rt_uncond = MindfallRuntime::new(
        Arc::clone(&store),
        uncond_backend,
        Some(Arc::clone(&embedder)),
        cfg_nogeom.clone(),
    )
    .with_kv_page_store(Some(Arc::clone(&ps_uncond)));
    let uncond_err = rt_uncond
        .capture_hybrid_state_for_question(
            QUERY_TEXT,
            None,
            Some(HYBRID_SEP),
            8192,
            None,
            None,
            Some("det"),
            &ps_uncond,
            None,
        )
        .expect_err(
            "capture n_pos=5000 must fail closed even with no geometry and no explicit max_tokens",
        );
    assert!(uncond_err
        .to_string()
        .contains("exceeds effective hybrid prefix token ceiling"));

    // 4. P2-03: Explicit hybrid_prefix_max_tokens or explicit max_hybrid_page_bytes must NEVER
    //    inherit the 256-token synthetic floor!
    let cfg_tiny_both = RuntimeConfig {
        max_hybrid_page_bytes: Some(1),
        hybrid_prefix_max_tokens: Some(1_000),
        ..Default::default()
    };
    assert_eq!(
        effective_hybrid_prefix_token_budget_with_geometry(
            &cfg_tiny_both,
            Some(HybridFamily::Qwen4),
            Some(MAX_HYBRID_PAGE_BYTES as u64),
            None,
        ),
        0,
        "max_hybrid_page_bytes=1 + hybrid_prefix_max_tokens=1000 must yield 0, not 256"
    );
    let cfg_tiny_cap_only = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 1_000,
        max_hybrid_page_bytes: Some(4096),
        ..Default::default()
    };
    assert_eq!(
        effective_hybrid_prefix_token_budget_with_geometry(
            &cfg_tiny_cap_only,
            Some(HybridFamily::Cascade),
            Some(MAX_HYBRID_PAGE_BYTES as u64),
            None,
        ),
        0,
        "explicit max_hybrid_page_bytes=4096 without geometry must yield 0, not 256"
    );
    assert_eq!(
        effective_hybrid_prefix_token_budget_with_geometry(
            &RuntimeConfig {
                max_hybrid_page_bytes: Some(1024 * 1024),
                ..Default::default()
            },
            Some(HybridFamily::Cascade),
            Some(MAX_HYBRID_PAGE_BYTES as u64),
            None,
        ),
        0,
        "sub-32 MiB max_hybrid_page_bytes=1 MiB must yield 0 with unshrunk fixed and no 256 floor"
    );
    assert_eq!(
        effective_hybrid_prefix_token_budget_with_geometry(
            &RuntimeConfig {
                max_hybrid_page_bytes: Some(8 * 1024 * 1024),
                ..Default::default()
            },
            Some(HybridFamily::Cascade),
            Some(MAX_HYBRID_PAGE_BYTES as u64),
            None,
        ),
        0,
        "explicit max_hybrid_page_bytes=8 MiB with hybrid_prefix_max_tokens=None must yield 0, not 256 floor"
    );
    assert_eq!(
        effective_hybrid_prefix_token_budget_with_geometry(
            &RuntimeConfig {
                max_hybrid_page_bytes: Some(8 * 1024 * 1024),
                hybrid_prefix_max_tokens: Some(1_000),
                ..Default::default()
            },
            Some(HybridFamily::Cascade),
            Some(MAX_HYBRID_PAGE_BYTES as u64),
            None,
        ),
        0,
        "explicit hybrid_prefix_max_tokens at 8 MiB must yield 0 with unshrunk fixed, never 256 floor"
    );
    let mut rt_tiny_cap = MindfallRuntime::new(
        Arc::clone(&store),
        DetBackend::hybrid(HybridFamily::Cascade, false),
        Some(Arc::clone(&embedder)),
        cfg_tiny_cap_only,
    )
    .with_kv_page_store(Some(Arc::clone(&ps_uncond)));
    let tiny_err = rt_tiny_cap
        .capture_hybrid_state_for_question(
            QUERY_TEXT,
            None,
            Some(HYBRID_SEP),
            8192,
            None,
            None,
            Some("det"),
            &ps_uncond,
            None,
        )
        .expect_err("capture with effective ceiling 0 must fail closed");
    assert!(tiny_err.to_string().contains("token ceiling is 0"));

    // 5. P2-01 / P2-02: Baseline contracts validate cleanly FIRST (non-vacuous!), then partial
    //    geometry (either field alone, or per_tok == 0) fails with the exact geometry error!
    let baseline_cascade = make_contract(HybridFamily::Cascade);
    assert!(
        baseline_cascade.validate().is_ok(),
        "baseline Cascade contract must pass validate() first: {:?}",
        baseline_cascade.validate()
    );
    let baseline_qwen4 = make_contract(HybridFamily::Qwen4);
    assert!(
        baseline_qwen4.validate().is_ok(),
        "baseline Qwen4 contract must pass validate() first: {:?}",
        baseline_qwen4.validate()
    );

    let mut partial_per_tok = make_contract(HybridFamily::Cascade);
    partial_per_tok.hybrid_fixed_expanded_bytes = None;
    partial_per_tok.hybrid_expanded_bytes_per_token = Some(262_144);
    let err_pt = partial_per_tok
        .validate()
        .expect_err("per_tok without fixed must fail closed in FamilyContract::validate")
        .to_string();
    assert!(
        err_pt.contains("hybrid_fixed_expanded_bytes")
            && err_pt.contains("hybrid_expanded_bytes_per_token"),
        "unexpected partial_per_tok error: {err_pt}"
    );
    assert!(partial_per_tok.hybrid_budget_geometry().is_none());

    let mut partial_fixed = make_contract(HybridFamily::Cascade);
    partial_fixed.hybrid_fixed_expanded_bytes = Some(13_476_103);
    partial_fixed.hybrid_expanded_bytes_per_token = None;
    let err_fx = partial_fixed
        .validate()
        .expect_err("fixed without per_tok must fail closed in FamilyContract::validate")
        .to_string();
    assert!(
        err_fx.contains("hybrid_fixed_expanded_bytes")
            && err_fx.contains("hybrid_expanded_bytes_per_token"),
        "unexpected partial_fixed error: {err_fx}"
    );
    assert!(partial_fixed.hybrid_budget_geometry().is_none());

    let mut zero_per_tok = make_contract(HybridFamily::Cascade);
    zero_per_tok.hybrid_fixed_expanded_bytes = Some(13_476_103);
    zero_per_tok.hybrid_expanded_bytes_per_token = Some(0);
    let err_zero = zero_per_tok
        .validate()
        .expect_err("per_tok == 0 must fail closed")
        .to_string();
    assert!(
        err_zero.contains("hybrid_expanded_bytes_per_token"),
        "unexpected zero_per_tok error: {err_zero}"
    );
    assert!(zero_per_tok.hybrid_budget_geometry().is_none());
}

#[test]
fn restore_path_and_async_hybrid_compile_enforce_effective_token_ceiling() {
    let dir = tempfile::tempdir().unwrap();
    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(ConstantQueryEmbedder);
    let (store, _needle_id, _ranked_ids) =
        build_rank_controlled_store(&dir.path().join("db_restore_async"), 1, 0);
    let ps = Arc::new(MemoryPageStore::open(dir.path().join("pages_ra")).unwrap());

    // Capture a 1-chunk page with forced n_pos = 512 under a generous cap (hybrid_prefix_limit = 1).
    let base_cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 1_000,
        hybrid_prefix_limit: Some(1),
        hybrid_prefix_max_tokens: Some(1_000),
        hybrid_disk_recurrent_quant: HybridRecurrentQuant::Int8Group32,
        hybrid_separator: Some(HYBRID_SEP.into()),
        ..Default::default()
    };
    let mut cap_backend = DetBackend::hybrid(HybridFamily::Qwen4, false);
    cap_backend.forced_capture_n_pos = Some(512);
    let mut rt_cap = MindfallRuntime::new(
        Arc::clone(&store),
        cap_backend,
        Some(Arc::clone(&embedder)),
        base_cfg.clone(),
    )
    .with_kv_page_store(Some(Arc::clone(&ps)));
    let captured_ref = match rt_cap
        .capture_hybrid_state_for_question(
            QUERY_TEXT,
            None,
            Some(HYBRID_SEP),
            8192,
            None,
            None,
            Some("det"),
            &ps,
            None,
        )
        .unwrap()
    {
        HybridCaptureOutcome::Published { page_ref, .. } => page_ref,
        other => panic!("expected Published, got {other:?}"),
    };

    // P1-02 (a): Lower hybrid_prefix_max_tokens to 400 (1 chunk still packs with identical
    // ordered_revisions!). Auto-select MUST skip the 512-token page; explicit --kv-page MUST fail closed.
    let tight_cfg = RuntimeConfig {
        hybrid_prefix_max_tokens: Some(400),
        ..base_cfg.clone()
    };
    let snap = store.begin_turn_snapshot();
    let packed_tight = pack_ordered_hybrid_prefix_for_family(
        &store,
        &tight_cfg,
        Some(&embedder),
        QUERY_TEXT,
        Some("Answer strictly from injected memory."),
        HYBRID_SEP,
        snap.snapshot(),
        1_000,
        Some(HybridFamily::Qwen4),
        Some(MAX_HYBRID_PAGE_BYTES as u64),
    )
    .unwrap()
    .unwrap();
    assert_eq!(packed_tight.ordered_revisions.len(), 1);

    let rt_auto = MindfallRuntime::new(
        Arc::clone(&store),
        DetBackend::hybrid(HybridFamily::Qwen4, false),
        Some(Arc::clone(&embedder)),
        tight_cfg.clone(),
    )
    .with_kv_page_store(Some(Arc::clone(&ps)));
    let auto_sel = rt_auto
        .select_hybrid_page(HybridFamily::Qwen4, &packed_tight, &ps)
        .unwrap();
    assert!(
        auto_sel.is_none(),
        "auto-select must skip stored page with n_pos=512 when effective ceiling is 400"
    );

    let rt_explicit = MindfallRuntime::new(
        Arc::clone(&store),
        DetBackend::hybrid(HybridFamily::Qwen4, false),
        Some(Arc::clone(&embedder)),
        tight_cfg.clone(),
    )
    .with_kv_page_store(Some(Arc::clone(&ps)))
    .with_kv_page_ref(Some(captured_ref.clone()));
    let exp_err = rt_explicit
        .select_hybrid_page(HybridFamily::Qwen4, &packed_tight, &ps)
        .expect_err("explicit --kv-page with n_pos=512 > 400 must fail closed");
    assert!(exp_err
        .to_string()
        .contains("exceeds effective hybrid prefix token ceiling"));

    // P1-02 (b): Even if a stored page's manifest/envelope fit, a backend reporting
    // HybridLoadOutcome::Stored { n_pos: 512 } above ceiling 400 fails closed in run_turn_with_hybrid_state.
    let ps_small = Arc::new(MemoryPageStore::open(dir.path().join("pages_small")).unwrap());
    let mut rt_small_cap = MindfallRuntime::new(
        Arc::clone(&store),
        DetBackend::hybrid(HybridFamily::Qwen4, false),
        Some(Arc::clone(&embedder)),
        tight_cfg.clone(),
    )
    .with_kv_page_store(Some(Arc::clone(&ps_small)));
    let _small_ref = rt_small_cap
        .capture_hybrid_state_for_question(
            QUERY_TEXT,
            None,
            Some(HYBRID_SEP),
            8192,
            None,
            None,
            Some("det"),
            &ps_small,
            None,
        )
        .unwrap();
    let mut bad_load_backend = DetBackend::hybrid(HybridFamily::Qwen4, false);
    bad_load_backend.forced_load_n_pos = Some(512);
    let mut rt_bad_load = MindfallRuntime::new(
        Arc::clone(&store),
        bad_load_backend,
        Some(Arc::clone(&embedder)),
        tight_cfg.clone(),
    )
    .with_kv_page_store(Some(Arc::clone(&ps_small)));
    let load_err = rt_bad_load
        .run_turn_with_hybrid_state(QUERY_TEXT)
        .expect_err("HybridLoadOutcome::Stored { n_pos: 512 } > ceiling 400 must fail closed");
    assert!(load_err
        .to_string()
        .contains("exceeds effective hybrid prefix token ceiling"));

    // P2-02: AsyncPageCompileRequest + CompiledPageArtifact::from_hybrid_state +
    // AsyncPageCompileScheduler reject oversized hybrid n_pos AND runtime miss enqueue populates
    // hybrid_max_prefix_tokens.
    let ps_async = Arc::new(MemoryPageStore::open(dir.path().join("pages_async")).unwrap());
    let seen_caps = Arc::new(Mutex::new(Vec::new()));
    let (oversized_bytes, _, _) = make_compact_mhsp_bytes(512, 8192, b"ev");
    struct OversizedHybridCompiler {
        seen_caps: Arc<Mutex<Vec<Option<u32>>>>,
        oversized_bytes: Vec<u8>,
    }
    impl PageCompiler for OversizedHybridCompiler {
        fn compile_page(
            &self,
            request: &AsyncPageCompileRequest,
        ) -> mindfall::Result<CompiledPageArtifact> {
            self.seen_caps
                .lock()
                .unwrap()
                .push(request.hybrid_max_prefix_tokens);
            let mut uncapped = request.clone();
            uncapped.hybrid_max_prefix_tokens = None;
            CompiledPageArtifact::from_hybrid_state(
                &uncapped,
                format!(
                    "hs_qwen4_bypass_512_{}",
                    self.seen_caps.lock().unwrap().len()
                ),
                self.oversized_bytes.clone(),
                Some(HYBRID_TOK_FP_HEX),
                Some(HYBRID_MODEL_FP_HEX),
                None,
                None,
            )
        }
    }
    let compiler = Arc::new(OversizedHybridCompiler {
        seen_caps: Arc::clone(&seen_caps),
        oversized_bytes: oversized_bytes.clone(),
    });
    let sched = Arc::new(
        AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                idle_grace_ms: 0,
                ..Default::default()
            },
            compiler,
            Some(Arc::clone(&store)),
            Some(Arc::clone(&ps_async)),
            None,
        )
        .unwrap(),
    );

    let rec = store.get_memory(1).unwrap().unwrap();
    let base_req = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        sched.scope_epoch(1, 1),
        1,
        std::slice::from_ref(&rec),
        Some(HYBRID_MODEL_FP_HEX.into()),
        Some(HYBRID_TOK_FP_HEX.into()),
        None,
    )
    .unwrap()
    .with_hybrid_context(
        HybridFamily::Qwen4,
        Some("Answer strictly from injected memory.".into()),
        sha256_bytes_hex(b"Answer strictly from injected memory."),
        HYBRID_SEP.into(),
        Some(QUERY_TEXT.into()),
        Some(sha256_bytes_hex(QUERY_TEXT.as_bytes())),
        Some("ev".into()),
        Some(8192),
    )
    .unwrap();
    let req_400 = base_req
        .clone()
        .with_hybrid_max_prefix_tokens(Some(400))
        .unwrap();
    let req_800 = base_req
        .clone()
        .with_hybrid_max_prefix_tokens(Some(800))
        .unwrap();
    assert_ne!(
        req_400.prefix_key, req_800.prefix_key,
        "distinct hybrid_max_prefix_tokens must produce distinct dedup prefix_key"
    );
    assert!(base_req
        .clone()
        .with_hybrid_max_prefix_tokens(Some(0))
        .is_err());

    let art_err = CompiledPageArtifact::from_hybrid_state(
        &req_400,
        "hs_qwen4_oversized",
        oversized_bytes,
        Some(HYBRID_TOK_FP_HEX),
        Some(HYBRID_MODEL_FP_HEX),
        None,
        None,
    )
    .expect_err("from_hybrid_state must reject n_pos=512 > hybrid_max_prefix_tokens=400");
    assert!(art_err
        .to_string()
        .contains("exceeds requested hybrid_max_prefix_tokens"));

    let _ = sched.enqueue(req_400);
    assert!(sched.wait_for_idle(Duration::from_secs(2)));
    let tel = sched.telemetry();
    assert_eq!(
        tel.completed, 0,
        "scheduler must reject oversized n_pos=512 page under hybrid_max_prefix_tokens=400"
    );
    assert!(
        tel.failed >= 1,
        "scheduler must record failure for oversized hybrid page (telemetry={tel:?})"
    );
    assert!(
        sched
            .last_error()
            .as_deref()
            .is_some_and(|e| e.contains("exceeds effective hybrid_max_prefix_tokens ceiling")),
        "unexpected scheduler last_error: {:?}",
        sched.last_error()
    );
    assert!(ps_async.list_manifest_refs().unwrap().is_empty());

    // Also verify runtime miss enqueue forwards hybrid_max_prefix_tokens = Some(400).
    let mut rt_miss = MindfallRuntime::new(
        Arc::clone(&store),
        DetBackend::hybrid(HybridFamily::Qwen4, false),
        Some(Arc::clone(&embedder)),
        RuntimeConfig {
            async_compile_pages: true,
            ..tight_cfg
        },
    )
    .with_kv_page_store(Some(Arc::clone(&ps_async)))
    .with_async_page_compiler(Some(Arc::clone(&sched)));
    let _ = rt_miss.run_turn_with_hybrid_routing(QUERY_TEXT).unwrap();
    assert!(sched.wait_for_idle(Duration::from_secs(2)));
    let caps = seen_caps.lock().unwrap().clone();
    assert!(
        caps.len() >= 2 && caps.iter().all(|&c| c == Some(400)),
        "both direct and runtime-enqueued async hybrid compiles must carry hybrid_max_prefix_tokens=Some(400), got {caps:?}"
    );
    assert_eq!(sched.telemetry().completed, 0);
    assert!(ps_async.list_manifest_refs().unwrap().is_empty());
    sched.shutdown();
}

#[test]
fn expanded_fp32_byte_cap_enforced_on_capture_restore_and_async_publish() {
    // Build a valid compressed CHSP v2 page (Q8_0 KV + Int8Group32 SSM) whose wire bytes are
    // strictly smaller than its materialized FP32 expanded bytes, then set `eff_cap` strictly
    // BETWEEN wire_bytes and expanded_fp32_bytes so token-count and wire-byte checks both pass
    // while the exact decoded expanded_fp32_bytes check MUST reject on capture, restore, and async!
    let dir = tempfile::tempdir().unwrap();
    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(ConstantQueryEmbedder);
    let (store, _needle_id, _ranked_ids) =
        build_rank_controlled_store(&dir.path().join("db_exp_cap"), 1, 0);

    let header = CascadeHeader {
        hidden: 128,
        n_mamba: 2,
        n_attn: 2,
        n_heads: 4,
        n_kv_heads: 4,
        head_dim: 128,
        rope_dim: 64,
        ssm_conv_kernel: 4,
        ssm_inner_size: 128,
        ssm_n_groups: 2,
        ssm_state_size: 64,
        ssm_n_heads: 4,
        ssm_head_dim: 32,
        kv_type: CascadeKvType::Q8_0,
        last_hidden_valid: 1,
        position_contract: b"engine_post_rope".to_vec(),
        layer_pattern: b"MMAA".to_vec(),
    };
    let n_pos = 16u32;
    let conv_el = header.conv_elements().unwrap();
    let ssm_el = header.ssm_elements().unwrap();
    let attn_bytes = header.attn_tensor_bytes(n_pos).unwrap();
    let prefix_sha = [0x5Au8; HYBRID_FINGERPRINT_BYTES];
    let env = HybridEnvelope::new(
        HybridFamily::Cascade,
        n_pos,
        8192,
        [0x22u8; HYBRID_FINGERPRINT_BYTES],
        [0x11u8; HYBRID_FINGERPRINT_BYTES],
        [0u8; HYBRID_FINGERPRINT_BYTES],
        prefix_sha,
    );
    let chsp_v2 = CascadeStatePage {
        envelope: env,
        mamba_layers: (0..header.n_mamba)
            .map(|_| CascadeMambaLayer {
                conv_state: vec![0.125; conv_el],
                ssm_state: vec![0.25; ssm_el],
            })
            .collect(),
        attn_layers: (0..header.n_attn)
            .map(|_| CascadeAttnLayer {
                k_bytes: vec![0u8; attn_bytes],
                v_bytes: vec![0u8; attn_bytes],
            })
            .collect(),
        last_hidden: vec![0.5; header.hidden as usize],
        header,
    }
    .encode_with_quant(HybridRecurrentQuant::Int8Group32)
    .unwrap();
    let wire_bytes = chsp_v2.len() as u64;
    let expanded_bytes =
        mindfall::memory_page::hybrid_page_expanded_fp32_bytes(HybridFamily::Cascade, &chsp_v2)
            .unwrap();
    assert!(
        expanded_bytes > wire_bytes * 2,
        "expected compressed CHSP v2 expanded ({expanded_bytes}) > 2x wire ({wire_bytes})"
    );
    let tight_cap = ((wire_bytes + expanded_bytes) / 2) as usize;
    assert!(tight_cap > wire_bytes as usize && (tight_cap as u64) < expanded_bytes);

    // Custom backend returning this exact compressed CHSP v2 page regardless of packing.
    struct FixedChspBackend {
        contract: FamilyContract,
        chsp_bytes: Vec<u8>,
    }
    impl LlamaBackend for FixedChspBackend {
        fn tokenize(&self, text: &str, _add_special: bool) -> mindfall::Result<Vec<LlamaToken>> {
            Ok(text.chars().map(|c| c as i32).collect())
        }
        fn detokenize(&self, token: LlamaToken) -> mindfall::Result<String> {
            Ok(char::from_u32(token as u32)
                .map(|c| c.to_string())
                .unwrap_or_default())
        }
        fn ingest_tokens(&mut self, _tokens: &[LlamaToken]) -> mindfall::Result<()> {
            Ok(())
        }
        fn sample_next_token(&mut self) -> mindfall::Result<Option<LlamaToken>> {
            Ok(None)
        }
        fn kv_position(&self) -> usize {
            0
        }
        fn reset_kv(&mut self) -> mindfall::Result<()> {
            Ok(())
        }
        fn supports_cascade_hybrid_state(&self) -> bool {
            true
        }
        fn supports_hybrid_state(&self) -> bool {
            true
        }
        fn hybrid_state_family(&self) -> Option<HybridFamily> {
            Some(HybridFamily::Cascade)
        }
        fn hybrid_serving_contract(&self) -> Option<&FamilyContract> {
            Some(&self.contract)
        }
        fn capture_hybrid_state(
            &mut self,
            _request: &HybridCaptureRequest<'_>,
            _max_page_bytes: usize,
        ) -> mindfall::Result<CapturedHybridPage> {
            let env = HybridEnvelope::decode(&self.chsp_bytes)?;
            let psha: String = env
                .prefix_token_sha256
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            Ok(CapturedHybridPage {
                family: HybridFamily::Cascade,
                model: "det".into(),
                sha256: sha256_bytes_hex(&self.chsp_bytes),
                n_pos: env.n_pos,
                prefix_token_sha256: psha,
                envelope: env,
                multimodal_ext: None,
                bytes: self.chsp_bytes.clone(),
            })
        }
    }

    // Loose geometry so packing & n_pos <= eff_tok_ceiling both pass cleanly.
    let loose_geom = HybridPageBudgetGeometry {
        fixed_expanded_bytes: 0,
        expanded_bytes_per_token: 64,
    };
    let ps = Arc::new(MemoryPageStore::open(dir.path().join("pages_exp")).unwrap());

    // 1. Capture under `tight_cap` MUST fail closed on expanded_fp32_bytes > tight_cap!
    let mut rt_cap_tight = MindfallRuntime::new(
        Arc::clone(&store),
        FixedChspBackend {
            contract: make_contract(HybridFamily::Cascade),
            chsp_bytes: chsp_v2.clone(),
        },
        Some(Arc::clone(&embedder)),
        RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 1_000,
            hybrid_prefix_limit: Some(1),
            max_hybrid_page_bytes: Some(tight_cap),
            hybrid_page_budget_geometry: Some(loose_geom),
            hybrid_disk_recurrent_quant: HybridRecurrentQuant::Int8Group32,
            hybrid_separator: Some(HYBRID_SEP.into()),
            ..Default::default()
        },
    )
    .with_kv_page_store(Some(Arc::clone(&ps)));
    let cap_err = rt_cap_tight
        .capture_hybrid_state_for_question(
            QUERY_TEXT,
            None,
            Some(HYBRID_SEP),
            8192,
            None,
            None,
            Some("det"),
            &ps,
            None,
        )
        .expect_err(
            "capture must reject expanded_fp32_bytes > tight_cap even when wire <= tight_cap",
        );
    assert!(
        cap_err.to_string().contains("expanded_fp32="),
        "unexpected capture error: {cap_err}"
    );
    assert!(ps.list_manifest_refs().unwrap().is_empty());

    // 1b. P1-01: Contract-only cap (`config.max_hybrid_page_bytes = None`,
    //     `contract.max_hybrid_page_bytes = tight_cap`) MUST ALSO fail closed on capture!
    let mut contract_only_cap = make_contract(HybridFamily::Cascade);
    contract_only_cap.max_hybrid_page_bytes = tight_cap as u64;
    let mut rt_cap_contract_only = MindfallRuntime::new(
        Arc::clone(&store),
        FixedChspBackend {
            contract: contract_only_cap,
            chsp_bytes: chsp_v2.clone(),
        },
        Some(Arc::clone(&embedder)),
        RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 1_000,
            hybrid_prefix_limit: Some(1),
            max_hybrid_page_bytes: None,
            hybrid_page_budget_geometry: Some(loose_geom),
            hybrid_disk_recurrent_quant: HybridRecurrentQuant::Int8Group32,
            hybrid_separator: Some(HYBRID_SEP.into()),
            ..Default::default()
        },
    )
    .with_kv_page_store(Some(Arc::clone(&ps)));
    let contract_cap_err = rt_cap_contract_only
        .capture_hybrid_state_for_question(
            QUERY_TEXT,
            None,
            Some(HYBRID_SEP),
            8192,
            None,
            None,
            Some("det"),
            &ps,
            None,
        )
        .expect_err("contract-only max_hybrid_page_bytes must reject expanded_fp32 > contract cap");
    assert!(
        contract_cap_err.to_string().contains("expanded_fp32="),
        "unexpected contract-only capture error: {contract_cap_err}"
    );
    assert!(ps.list_manifest_refs().unwrap().is_empty());

    // 2. Capture under full 256 MiB succeeds, then restore under `tight_cap` skips (auto) and
    //    fails closed (explicit --kv-page)!
    let mut rt_cap_ok = MindfallRuntime::new(
        Arc::clone(&store),
        FixedChspBackend {
            contract: make_contract(HybridFamily::Cascade),
            chsp_bytes: chsp_v2.clone(),
        },
        Some(Arc::clone(&embedder)),
        RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 1_000,
            hybrid_prefix_limit: Some(1),
            max_hybrid_page_bytes: Some(MAX_HYBRID_PAGE_BYTES),
            hybrid_page_budget_geometry: Some(loose_geom),
            hybrid_disk_recurrent_quant: HybridRecurrentQuant::Int8Group32,
            hybrid_separator: Some(HYBRID_SEP.into()),
            ..Default::default()
        },
    )
    .with_kv_page_store(Some(Arc::clone(&ps)));
    let published_ref = match rt_cap_ok
        .capture_hybrid_state_for_question(
            QUERY_TEXT,
            None,
            Some(HYBRID_SEP),
            8192,
            None,
            None,
            Some("det"),
            &ps,
            None,
        )
        .unwrap()
    {
        HybridCaptureOutcome::Published { page_ref, .. } => page_ref,
        other => panic!("expected Published under 256 MiB, got {other:?}"),
    };

    let snap = store.begin_turn_snapshot();
    let tight_restore_cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 1_000,
        hybrid_prefix_limit: Some(1),
        max_hybrid_page_bytes: Some(tight_cap),
        hybrid_page_budget_geometry: Some(loose_geom),
        hybrid_separator: Some(HYBRID_SEP.into()),
        ..Default::default()
    };
    let packed = pack_ordered_hybrid_prefix_with_options(
        &store,
        &tight_restore_cfg,
        Some(&embedder),
        QUERY_TEXT,
        Some("Answer strictly from injected memory."),
        HYBRID_SEP,
        snap.snapshot(),
        1_000,
        Some(HybridFamily::Cascade),
        Some(MAX_HYBRID_PAGE_BYTES as u64),
        Some(loose_geom),
        None,
    )
    .unwrap()
    .unwrap();

    let rt_auto = MindfallRuntime::new(
        Arc::clone(&store),
        FixedChspBackend {
            contract: make_contract(HybridFamily::Cascade),
            chsp_bytes: chsp_v2.clone(),
        },
        Some(Arc::clone(&embedder)),
        tight_restore_cfg.clone(),
    )
    .with_kv_page_store(Some(Arc::clone(&ps)));
    assert!(
        rt_auto
            .select_hybrid_page(HybridFamily::Cascade, &packed, &ps)
            .unwrap()
            .is_none(),
        "auto-select must skip stored page whose expanded_fp32_bytes > tight_cap"
    );

    let rt_exp = MindfallRuntime::new(
        Arc::clone(&store),
        FixedChspBackend {
            contract: make_contract(HybridFamily::Cascade),
            chsp_bytes: chsp_v2.clone(),
        },
        Some(Arc::clone(&embedder)),
        tight_restore_cfg,
    )
    .with_kv_page_store(Some(Arc::clone(&ps)))
    .with_kv_page_ref(Some(published_ref.clone()));
    let exp_err = rt_exp
        .select_hybrid_page(HybridFamily::Cascade, &packed, &ps)
        .expect_err("explicit --kv-page with expanded_fp32_bytes > tight_cap must fail closed");
    assert!(
        exp_err.to_string().contains("expanded_fp32="),
        "unexpected explicit restore error: {exp_err}"
    );

    // 3. Async compile: BOTH CompiledPageArtifact::from_hybrid_state and AsyncPageCompileScheduler
    //    must reject expanded_fp32_bytes > hybrid_max_page_bytes!
    let ps_async = Arc::new(MemoryPageStore::open(dir.path().join("pages_exp_async")).unwrap());
    struct FixedChspCompiler {
        chsp_bytes: Vec<u8>,
    }
    impl PageCompiler for FixedChspCompiler {
        fn compile_page(
            &self,
            request: &AsyncPageCompileRequest,
        ) -> mindfall::Result<CompiledPageArtifact> {
            let mut uncapped = request.clone();
            uncapped.hybrid_max_page_bytes = None;
            CompiledPageArtifact::from_hybrid_state(
                &uncapped,
                "hs_cascade_bypass_exp",
                self.chsp_bytes.clone(),
                Some(HYBRID_TOK_FP_HEX),
                Some(HYBRID_MODEL_FP_HEX),
                None,
                None,
            )
        }
    }
    let sched = Arc::new(
        AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                idle_grace_ms: 0,
                ..Default::default()
            },
            Arc::new(FixedChspCompiler {
                chsp_bytes: chsp_v2.clone(),
            }),
            Some(Arc::clone(&store)),
            Some(Arc::clone(&ps_async)),
            None,
        )
        .unwrap(),
    );
    let rec = store.get_memory(1).unwrap().unwrap();
    let req_tight = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        sched.scope_epoch(1, 1),
        1,
        std::slice::from_ref(&rec),
        Some(HYBRID_MODEL_FP_HEX.into()),
        Some(HYBRID_TOK_FP_HEX.into()),
        None,
    )
    .unwrap()
    .with_hybrid_context(
        HybridFamily::Cascade,
        Some("Answer strictly from injected memory.".into()),
        sha256_bytes_hex(b"Answer strictly from injected memory."),
        HYBRID_SEP.into(),
        Some(QUERY_TEXT.into()),
        Some(sha256_bytes_hex(QUERY_TEXT.as_bytes())),
        Some("ev".into()),
        Some(8192),
    )
    .unwrap()
    .with_hybrid_max_page_bytes(Some(tight_cap as u64))
    .unwrap();

    let art_err = CompiledPageArtifact::from_hybrid_state(
        &req_tight,
        "hs_cascade_direct_exp",
        chsp_v2,
        Some(HYBRID_TOK_FP_HEX),
        Some(HYBRID_MODEL_FP_HEX),
        None,
        None,
    )
    .expect_err("from_hybrid_state must reject expanded_fp32_bytes > hybrid_max_page_bytes");
    assert!(art_err.to_string().contains("hybrid_max_page_bytes"));

    let _ = sched.enqueue(req_tight);
    assert!(sched.wait_for_idle(Duration::from_secs(2)));
    assert_eq!(sched.telemetry().completed, 0);
    assert!(sched.telemetry().failed >= 1);
    assert!(
        sched
            .last_error()
            .as_deref()
            .is_some_and(|e| e.contains("hybrid_max_page_bytes")),
        "unexpected scheduler error: {:?}",
        sched.last_error()
    );
    assert!(ps_async.list_manifest_refs().unwrap().is_empty());
    sched.shutdown();

    // 4. P1-02: Generic fallback async enqueue (when hybrid prefix packing returns Ok(None) under
    //    a tight hybrid_prefix_max_tokens cap and the text fallback turn issues a <mem_query>)
    //    MUST still propagate hybrid_max_prefix_tokens & hybrid_max_page_bytes so oversized hybrid
    //    artifacts are rejected fail-closed!
    struct FallbackQueryBackend {
        contract: FamilyContract,
        step: usize,
        out_toks: Vec<LlamaToken>,
        cursor: usize,
        kv_pos: usize,
    }
    impl LlamaBackend for FallbackQueryBackend {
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
            let reply = if self.step == 0 {
                format!("<mem_query>{QUERY_TEXT}</mem_query>")
            } else {
                "done".to_string()
            };
            self.step += 1;
            self.out_toks = reply.chars().map(|c| c as i32).collect();
            self.cursor = 0;
            Ok(())
        }
        fn sample_next_token(&mut self) -> mindfall::Result<Option<LlamaToken>> {
            if self.cursor >= self.out_toks.len() {
                return Ok(None);
            }
            let t = self.out_toks[self.cursor];
            self.cursor += 1;
            self.kv_pos += 1;
            Ok(Some(t))
        }
        fn kv_position(&self) -> usize {
            self.kv_pos
        }
        fn reset_kv(&mut self) -> mindfall::Result<()> {
            self.step = 0;
            self.out_toks.clear();
            self.cursor = 0;
            self.kv_pos = 0;
            Ok(())
        }
        fn supports_cascade_hybrid_state(&self) -> bool {
            true
        }
        fn supports_hybrid_state(&self) -> bool {
            true
        }
        fn hybrid_state_family(&self) -> Option<HybridFamily> {
            Some(HybridFamily::Cascade)
        }
        fn hybrid_serving_contract(&self) -> Option<&FamilyContract> {
            Some(&self.contract)
        }
    }

    let ps_fallback =
        Arc::new(MemoryPageStore::open(dir.path().join("pages_exp_fallback")).unwrap());
    type SeenCapTuple = (Option<u32>, Option<u64>);
    let seen_generic: Arc<Mutex<Vec<SeenCapTuple>>> = Arc::new(Mutex::new(Vec::new()));
    struct RecordingHybridCompiler {
        seen: Arc<Mutex<Vec<SeenCapTuple>>>,
        chsp_bytes: Vec<u8>,
    }
    impl PageCompiler for RecordingHybridCompiler {
        fn compile_page(
            &self,
            request: &AsyncPageCompileRequest,
        ) -> mindfall::Result<CompiledPageArtifact> {
            self.seen.lock().unwrap().push((
                request.hybrid_max_prefix_tokens,
                request.hybrid_max_page_bytes,
            ));
            let mut uncapped = request.clone();
            uncapped.hybrid_max_prefix_tokens = None;
            uncapped.hybrid_max_page_bytes = None;
            CompiledPageArtifact::from_hybrid_state(
                &uncapped,
                "hs_cascade_generic_fallback_oversized",
                self.chsp_bytes.clone(),
                Some(HYBRID_TOK_FP_HEX),
                Some(HYBRID_MODEL_FP_HEX),
                None,
                None,
            )
        }
    }
    let chsp_v2_rec = mindfall::memory_page::compress_hybrid_page_for_disk(
        &std::fs::read(ps.root().join(format!("{published_ref}.lat"))).unwrap(),
        HybridRecurrentQuant::Int8Group32,
    )
    .unwrap();
    let sched_fb = Arc::new(
        AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                idle_grace_ms: 0,
                ..Default::default()
            },
            Arc::new(RecordingHybridCompiler {
                seen: Arc::clone(&seen_generic),
                chsp_bytes: chsp_v2_rec,
            }),
            Some(Arc::clone(&store)),
            Some(Arc::clone(&ps_fallback)),
            None,
        )
        .unwrap(),
    );
    let mut rt_fb = MindfallRuntime::new(
        Arc::clone(&store),
        FallbackQueryBackend {
            contract: make_contract(HybridFamily::Cascade),
            step: 0,
            out_toks: Vec::new(),
            cursor: 0,
            kv_pos: 0,
        },
        Some(Arc::clone(&embedder)),
        RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 1_000,
            hybrid_prefix_max_tokens: Some(1), // causes hybrid packing to return Ok(None)!
            max_hybrid_page_bytes: Some(tight_cap),
            hybrid_page_budget_geometry: Some(loose_geom),
            async_compile_pages: true,
            ..Default::default()
        },
    )
    .with_kv_page_store(Some(Arc::clone(&ps_fallback)))
    .with_async_page_compiler(Some(Arc::clone(&sched_fb)));
    let _ = rt_fb.run_turn_with_hybrid_routing(QUERY_TEXT).unwrap();
    assert!(sched_fb.wait_for_idle(Duration::from_secs(2)));
    let observed = seen_generic.lock().unwrap().clone();
    assert_eq!(
        observed,
        vec![(Some(1), Some(tight_cap as u64))],
        "generic fallback async request must carry hybrid_max_prefix_tokens and hybrid_max_page_bytes"
    );
    assert_eq!(sched_fb.telemetry().completed, 0);
    assert!(sched_fb.telemetry().failed >= 1);
    assert!(ps_fallback.list_manifest_refs().unwrap().is_empty());

    // 5. P1-01 (v5): Direct run_turn() with contract.max_hybrid_page_bytes == 0 MUST skip
    //    generic async enqueue completely (never fall back to 256 MiB!).
    let mut zero_cap_contract = make_contract(HybridFamily::Cascade);
    zero_cap_contract.max_hybrid_page_bytes = 0;
    let enq_before = sched_fb.telemetry().enqueued;
    let mut rt_zero = MindfallRuntime::new(
        Arc::clone(&store),
        FallbackQueryBackend {
            contract: zero_cap_contract,
            step: 0,
            out_toks: Vec::new(),
            cursor: 0,
            kv_pos: 0,
        },
        Some(Arc::clone(&embedder)),
        RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 1_000,
            async_compile_pages: true,
            ..Default::default()
        },
    )
    .with_kv_page_store(Some(Arc::clone(&ps_fallback)))
    .with_async_page_compiler(Some(Arc::clone(&sched_fb)));
    let _ = rt_zero.run_turn(QUERY_TEXT).unwrap();
    assert!(sched_fb.wait_for_idle(Duration::from_secs(2)));
    assert_eq!(
        sched_fb.telemetry().enqueued,
        enq_before,
        "contract.max_hybrid_page_bytes == 0 must skip generic async enqueue completely"
    );
    assert_eq!(
        seen_generic.lock().unwrap().len(),
        1,
        "zero-byte hybrid contract must not invoke PageCompiler"
    );
    assert!(ps_fallback.list_manifest_refs().unwrap().is_empty());
    sched_fb.shutdown();

    // 6. P2-01 (v5): Generic AsyncPageCompileRequest (hybrid_family == None) folds hybrid caps
    //    into prefix_key while preserving exact legacy prefix_key when both caps are None.
    let gen_base = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        1,
        1,
        std::slice::from_ref(&rec),
        Some(HYBRID_MODEL_FP_HEX.into()),
        Some(HYBRID_TOK_FP_HEX.into()),
        None,
    )
    .unwrap();
    let gen_none = gen_base
        .clone()
        .with_hybrid_max_prefix_tokens(None)
        .unwrap()
        .with_hybrid_max_page_bytes(None)
        .unwrap();
    assert_eq!(
        gen_base.prefix_key, gen_none.prefix_key,
        "uncapped generic request must keep byte-identical legacy prefix_key"
    );
    let gen_tok1 = gen_base
        .clone()
        .with_hybrid_max_prefix_tokens(Some(1))
        .unwrap();
    let gen_tok32 = gen_base
        .clone()
        .with_hybrid_max_prefix_tokens(Some(32))
        .unwrap();
    assert_ne!(gen_base.prefix_key, gen_tok1.prefix_key);
    assert_ne!(gen_base.prefix_key, gen_tok32.prefix_key);
    assert_ne!(gen_tok1.prefix_key, gen_tok32.prefix_key);

    let gen_bytes1 = gen_base
        .clone()
        .with_hybrid_max_page_bytes(Some(65_536))
        .unwrap();
    let gen_bytes2 = gen_base
        .clone()
        .with_hybrid_max_page_bytes(Some(131_072))
        .unwrap();
    assert_ne!(gen_base.prefix_key, gen_bytes1.prefix_key);
    assert_ne!(gen_base.prefix_key, gen_bytes2.prefix_key);
    assert_ne!(gen_bytes1.prefix_key, gen_bytes2.prefix_key);
    assert_ne!(gen_tok1.prefix_key, gen_bytes1.prefix_key);
}
