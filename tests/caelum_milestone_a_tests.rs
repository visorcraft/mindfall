//! Regression tests for Caelum January 1 review — Milestone A (Findings #1, #3, #6).
//! (Finding #2 is covered by `fresh_epoch_survives_*` in `tests/async_page_compile_tests.rs`.)

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use mindfall::adaptive_router::ExecutionRoute;
use mindfall::async_page_compile::{
    AsyncCompileEnqueueOutcome, AsyncPageCompileConfig, AsyncPageCompileRequest,
    AsyncPageCompileScheduler, CompiledPageArtifact, CompiledPageFormat, HttpPageCompiler,
    PageCompiler,
};
use mindfall::cascade_state_page::{
    CascadeHeader, CascadeKvType, CascadeMambaLayer, CascadeStatePage,
};
use mindfall::explore::{
    compile_evidence_bundle, explore_codebase, EvidenceCompileRequest, ExploreRequest,
};
use mindfall::hybrid_state_page::{HybridEnvelope, HybridFamily, HybridRecurrentQuant};
use mindfall::kv_economics::{BoltKvGeometry, MongrelKvScope};
use mindfall::memory_page::{
    compute_combined_checksum, encode_mongrel_kv_blob_v2, quantize_tensor_to_mongrel_kv,
    sha256_bytes_hex, KvQuantKind, MemoryPageManifest, MemoryPageStore, MongrelKvLayerBlob,
    MongrelKvPageBlob, MongrelKvPageSession, PagePayload, PreparedKvPage,
};
use mindfall::model_family::FamilyContract;
use mindfall::qwen4_state_page::{
    compute_mhsp_prefix_token_sha256, Qwen4GdnState, Qwen4Header, Qwen4IndexerState, Qwen4KvType,
    Qwen4LayerRow, Qwen4LayerState, Qwen4StatePage, MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_QSA,
    MHSP_PRESENCE_CONV, MHSP_PRESENCE_GDN, MHSP_PRESENCE_INDEXER, MHSP_PRESENCE_KV,
};
use mindfall::reranker::{RerankCandidate, Reranker};
use mindfall::retrieval::{insert_edge_batch, EdgeInput};
use mindfall::runtime::{
    BackendInjectionConfirmation, HashEmbeddingProvider, LlamaBackend, LlamaToken, MindfallRuntime,
    RuntimeConfig, TriPiBackend, TriPiConfig, TriPiMode, TriPiServerEndpoint,
};
use mindfall::schema::VALID_OPEN_END;
use mindfall::store::{MemoryInput, MemoryRecord, MindfallStore};
use mindfall::tokenizer::encode_boosted_sparse_terms;
use mindfall::working_set::WorkingSetBudget;
use mongreldb_core::{
    EmbeddingError, EmbeddingNormalization, EmbeddingProvider, EmbeddingRequest, EmbeddingResponse,
    ExecutionControl,
};

const TOK_FP: &str = "tok_fp_caelum_a_v1";
const MODEL_FP: &str = "model_fp_caelum_a_v1";
const HYBRID_MODEL_FP_HEX: &str =
    "1111111111111111111111111111111111111111111111111111111111111111";
const HYBRID_TOK_FP_HEX: &str = "2222222222222222222222222222222222222222222222222222222222222222";
const HYBRID_ZERO_ADAPTER_HEX: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

fn b64_encode(bytes: &[u8]) -> String {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };
        out.push(TBL[(b0 >> 2) as usize] as char);
        out.push(TBL[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TBL[(((b1 & 0x0F) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TBL[(b2 & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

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
        [0x11u8; 32],
        [0x22u8; 32],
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

fn make_valid_chsp_v2_bytes(n_pos: u32, tmax: u32) -> Vec<u8> {
    let env = HybridEnvelope::new_with_quant(
        HybridFamily::Cascade,
        n_pos,
        tmax,
        [0x11u8; 32],
        [0x22u8; 32],
        [0x00u8; 32],
        [0x55u8; 32],
        HybridRecurrentQuant::Int8Group32,
    );
    let header = CascadeHeader {
        hidden: 8,
        n_mamba: 1,
        n_attn: 0,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 8,
        rope_dim: 8,
        ssm_conv_kernel: 3,
        ssm_inner_size: 4,
        ssm_n_groups: 1,
        ssm_state_size: 2,
        ssm_n_heads: 2,
        ssm_head_dim: 2,
        kv_type: CascadeKvType::F16,
        last_hidden_valid: 1,
        position_contract: b"engine_post_rope".to_vec(),
        layer_pattern: b"M".to_vec(),
    };
    let conv_el = header.conv_elements().unwrap();
    let ssm_el = header.ssm_elements().unwrap();
    let page = CascadeStatePage {
        envelope: env,
        header,
        mamba_layers: vec![CascadeMambaLayer {
            conv_state: vec![0.125f32; conv_el],
            ssm_state: vec![0.25f32; ssm_el],
        }],
        attn_layers: Vec::new(),
        last_hidden: vec![0.0f32; 8],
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
            trace_id: "caelum-a",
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
            trust_ring: mindfall::store::MemoryTrustRing::AssistantDerived,
        })
        .unwrap();
}

fn publish_mkkv_page(
    page_store: &MemoryPageStore,
    page_ref: &str,
    primary_id: i64,
    constituent_ids: Vec<i64>,
    valid_from_ts: i64,
    blob: &[u8],
) {
    let raw_bytes = format!("bundle:{page_ref}:{constituent_ids:?}").into_bytes();
    let content_hash = sha256_bytes_hex(&raw_bytes);
    let checksum = compute_combined_checksum(&raw_bytes, Some(blob));
    let scope = MongrelKvScope::Fa5To23GlobalOnly;
    let manifest = MemoryPageManifest {
        memory_id: primary_id,
        revision_id: valid_from_ts,
        parent_id: None,
        lineage_id: primary_id,
        principal_scope: (1, 1),
        policy_generation: 1,
        transaction_generation: 1,
        valid_from_ts,
        valid_to_ts: VALID_OPEN_END,
        content_hash,
        source_byte_ranges: vec![(0, raw_bytes.len())],
        tokenizer_fingerprint: TOK_FP.into(),
        token_ids: Vec::new(),
        byte_token_map: Vec::new(),
        embedder_fingerprint: String::new(),
        representation_kind: "mongrel_kv".into(),
        model_fingerprint: MODEL_FP.into(),
        adapter_fingerprint: None,
        layer_set: scope.layer_ids().to_vec(),
        shape: vec![scope.layer_ids().len(), 2, 2],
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
        constituent_memory_ids: constituent_ids,
        captured_token_origin: Some(0),
        media_digest: None,
        mrope_delta: None,
        mrope_sec: None,
        next_image_idx: None,
        mmproj_fingerprint: None,
    };
    let payload = PagePayload {
        raw_bytes,
        latent_blob: Some(blob.to_vec()),
    };
    page_store.stage_and_publish(&manifest, &payload).unwrap();
}

struct ConfigurableKvBackend {
    scripts: VecDeque<Vec<LlamaToken>>,
    current: Vec<LlamaToken>,
    cursor: usize,
    kv_pos: usize,
    confirmation_mode: Option<bool>,
    pending_staged: bool,
    injected_refs: Vec<String>,
    injected_constituents: Vec<Vec<i64>>,
}

impl ConfigurableKvBackend {
    fn new(scripts: Vec<&str>, confirmation_mode: Option<bool>) -> Self {
        let mut q: VecDeque<Vec<LlamaToken>> = scripts
            .into_iter()
            .map(|s| s.chars().map(|c| c as i32).collect())
            .collect();
        let current = q.pop_front().unwrap_or_default();
        Self {
            scripts: q,
            current,
            cursor: 0,
            kv_pos: 0,
            confirmation_mode,
            pending_staged: false,
            injected_refs: Vec::new(),
            injected_constituents: Vec::new(),
        }
    }

    fn advance(&mut self) {
        self.current = self.scripts.pop_front().unwrap_or_default();
        self.cursor = 0;
        self.kv_pos = 0;
    }
}

impl LlamaBackend for ConfigurableKvBackend {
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
        self.pending_staged = false;
        Ok(())
    }
    fn supports_mongrel_kv_v2(&self) -> bool {
        true
    }
    fn inject_mongrel_kv_page(&mut self, page: &PreparedKvPage) -> mindfall::Result<bool> {
        self.pending_staged = true;
        self.injected_refs.push(page.page_ref.clone());
        self.injected_constituents
            .push(page.constituent_memory_ids().to_vec());
        Ok(true)
    }
    fn confirmed_mongrel_kv_injection(&self) -> Option<bool> {
        if !self.pending_staged {
            return Some(false);
        }
        self.confirmation_mode
    }
    fn clear_pending_mongrel_kv_state(&mut self) {
        self.pending_staged = false;
    }
}

fn read_http_request(stream: &mut std::net::TcpStream) -> (String, String, Vec<u8>) {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut tmp).unwrap_or(0);
        if n == 0 {
            break buf.len();
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let first_line = head.lines().next().unwrap_or_default().to_string();
    let content_len: usize = head
        .lines()
        .skip(1)
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            if k.trim().eq_ignore_ascii_case("content-length") {
                v.trim().parse().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);
    let body_start = (header_end + 4).min(buf.len());
    let mut body = buf[body_start..].to_vec();
    while body.len() < content_len {
        let n = stream.read(&mut tmp).unwrap_or(0);
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_len);
    (first_line, head, body)
}

#[test]
fn finding1_http_page_compiler_dispatches_mhsp_chsp_mkkv_binary_and_json_fail_closed() {
    let mhsp_v2 = make_valid_mhsp_v2_bytes(8, 4096);
    let chsp_v2 = make_valid_chsp_v2_bytes(8, 4096);
    let mkkv_v2 = make_mkkv_v2_blob(2);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let mhsp_c = mhsp_v2.clone();
    let chsp_c = chsp_v2.clone();
    let mkkv_c = mkkv_v2.clone();

    let srv = thread::spawn(move || {
        let env_prefix_hex = |blob: &[u8]| -> String {
            let env = HybridEnvelope::decode(blob).unwrap();
            env.prefix_token_sha256
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect()
        };
        for mode in 0..8 {
            let (mut stream, _) = listener.accept().unwrap();
            let (_first, _head, req_body) = read_http_request(&mut stream);
            let req_json: serde_json::Value = serde_json::from_slice(&req_body).unwrap();
            let reusable_sha = req_json
                .get("reusable_prefix_sha256")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            match mode {
                // 0: Binary MHSP v2 with full integrity + prefix binding headers
                0 => {
                    let body_sha = sha256_bytes_hex(&mhsp_c);
                    let psha = env_prefix_hex(&mhsp_c);
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nX-Mindfall-Page-Ref: mhsp_bin_1\r\nX-TriPi-Hybrid-Family: qwen4\r\nX-TriPi-Hybrid-Sha256: {body_sha}\r\nX-TriPi-Hybrid-N-Pos: 8\r\nX-TriPi-Hybrid-Prefix-Sha256: {psha}\r\nX-Mindfall-Reusable-Prefix-Sha256: {reusable_sha}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        mhsp_c.len()
                    );
                    stream.write_all(hdr.as_bytes()).unwrap();
                    stream.write_all(&mhsp_c).unwrap();
                }
                // 1: JSON mhsp_b64 with complete required hybrid metadata + prefix binding
                1 => {
                    let body = serde_json::json!({
                        "page_ref": "mhsp_json_2",
                        "format": "mhsp",
                        "family": "qwen4",
                        "sha256": sha256_bytes_hex(&mhsp_c),
                        "n_pos": 8,
                        "prefix_token_sha256": env_prefix_hex(&mhsp_c),
                        "reusable_prefix_sha256": reusable_sha,
                        "mhsp_b64": b64_encode(&mhsp_c),
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    stream.write_all(resp.as_bytes()).unwrap();
                }
                // 2: Binary CHSP v2 with full integrity + prefix binding headers
                2 => {
                    let body_sha = sha256_bytes_hex(&chsp_c);
                    let psha = env_prefix_hex(&chsp_c);
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nX-Mindfall-Page-Ref: chsp_bin_3\r\nX-TriPi-Hybrid-Family: cascade\r\nX-TriPi-Hybrid-Sha256: {body_sha}\r\nX-TriPi-Hybrid-N-Pos: 8\r\nX-TriPi-Hybrid-Prefix-Sha256: {psha}\r\nX-Mindfall-Reusable-Prefix-Sha256: {reusable_sha}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        chsp_c.len()
                    );
                    stream.write_all(hdr.as_bytes()).unwrap();
                    stream.write_all(&chsp_c).unwrap();
                }
                // 3: JSON chsp_b64 with complete required hybrid metadata + prefix binding
                3 => {
                    let body = serde_json::json!({
                        "page_ref": "chsp_json_4",
                        "format": "chsp",
                        "family": "cascade",
                        "sha256": sha256_bytes_hex(&chsp_c),
                        "n_pos": 8,
                        "prefix_token_sha256": env_prefix_hex(&chsp_c),
                        "reusable_prefix_sha256": reusable_sha,
                        "chsp_b64": b64_encode(&chsp_c),
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    stream.write_all(resp.as_bytes()).unwrap();
                }
                // 4: Control binary MKKV v2
                4 => {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nX-Mindfall-Page-Ref: mkkv_bin_5\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        mkkv_c.len()
                    );
                    stream.write_all(hdr.as_bytes()).unwrap();
                    stream.write_all(&mkkv_c).unwrap();
                }
                // 5: Corrupt MHSP (truncated) -> MUST fail closed
                5 => {
                    let bad = &mhsp_c[..mhsp_c.len() - 7];
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        bad.len()
                    );
                    stream.write_all(hdr.as_bytes()).unwrap();
                    stream.write_all(bad).unwrap();
                }
                // 6: JSON mhsp_b64 carrying MKKV bytes -> MUST fail closed
                6 => {
                    let body = serde_json::json!({
                        "mhsp_b64": b64_encode(&mkkv_c),
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    stream.write_all(resp.as_bytes()).unwrap();
                }
                // 7: Unknown magic -> MUST fail closed
                _ => {
                    let bad = b"JUNK000011112222";
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        bad.len()
                    );
                    stream.write_all(hdr.as_bytes()).unwrap();
                    stream.write_all(bad).unwrap();
                }
            }
        }
    });

    let compiler = HttpPageCompiler::from_url(
        &format!("http://{addr}/v1/mongrelkv/compile"),
        Duration::from_secs(5),
        HYBRID_TOK_FP_HEX,
        HYBRID_MODEL_FP_HEX,
        None,
        None,
    )
    .unwrap();
    let rec = MemoryRecord {
        id: 7,
        tenant_id: 1,
        repo_id: 1,
        state: "active".into(),
        memory_kind: "code_chunk".into(),
        origin_lineage_id: 7,
        symbol_path: "qwen4::hybrid".into(),
        content: "hybrid test payload".into(),
        valid_from_ts: 100,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: 100,
        superseded_by: None,
        trust_ring: mindfall::store::MemoryTrustRing::UserAsserted,
    };
    let req = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        1,
        1,
        &[rec],
        Some(HYBRID_MODEL_FP_HEX.into()),
        Some(HYBRID_TOK_FP_HEX.into()),
        Some(HYBRID_ZERO_ADAPTER_HEX.into()),
    )
    .unwrap();

    // 0: Binary MHSP v2
    let a0 = compiler.compile_page(&req).unwrap();
    assert_eq!(a0.format, CompiledPageFormat::Mhsp);
    assert_eq!(a0.page_ref, "mhsp_bin_1");
    assert!(a0.manifest.is_composite());
    assert_eq!(a0.manifest.hybrid_family(), Some(HybridFamily::Qwen4));
    assert!(a0.prefix_key_input.is_none());

    // 1: JSON MHSP v2
    let a1 = compiler.compile_page(&req).unwrap();
    assert_eq!(a1.format, CompiledPageFormat::Mhsp);
    assert_eq!(a1.page_ref, "mhsp_json_2");

    // 2: Binary CHSP v2
    let a2 = compiler.compile_page(&req).unwrap();
    assert_eq!(a2.format, CompiledPageFormat::Chsp);
    assert_eq!(a2.page_ref, "chsp_bin_3");
    assert_eq!(a2.manifest.hybrid_family(), Some(HybridFamily::Cascade));

    // 3: JSON CHSP v2
    let a3 = compiler.compile_page(&req).unwrap();
    assert_eq!(a3.format, CompiledPageFormat::Chsp);
    assert_eq!(a3.page_ref, "chsp_json_4");

    // 4: Control MKKV v2
    let a4 = compiler.compile_page(&req).unwrap();
    assert_eq!(a4.format, CompiledPageFormat::MongrelKvV2);
    assert_eq!(a4.page_ref, "mkkv_bin_5");
    assert!(a4.prefix_key_input.is_some());

    // 5..7: Corrupt MHSP, mismatched mhsp_b64, unknown magic MUST fail closed
    assert!(compiler.compile_page(&req).is_err());
    assert!(compiler.compile_page(&req).is_err());
    assert!(compiler.compile_page(&req).is_err());

    srv.join().unwrap();
}

#[test]
fn finding1_qwen4_mhsp_v2_e2e_async_compile_publish_and_confirmed_next_turn_restore() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let page_dir = dir.path().join("pages");
    let store = Arc::new(MindfallStore::create(&db_dir, 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    insert_mem(
        &store,
        &embedder,
        1,
        1,
        1,
        "qwen4::anchor",
        "cobalt beacon port 9473 qwen4 mhsp async test",
        1_000,
    );

    let contract_path = dir.path().join("qwen4_contract.json");
    let contract_json = serde_json::json!({
        "family": "qwen4",
        "arch": "qwen4exp",
        "tripi_version": "1.16.2",
        "gguf_sha256": "gguf-sha",
        "tokenizer_sha256": "tok-sha",
        "renderer": "recorded-live",
        "use_jinja": false,
        "enable_thinking": false,
        "reasoning_effort": null,
        "separator": "␟MINDFALL-SPLIT␟",
        "model_fingerprint": HYBRID_MODEL_FP_HEX,
        "tokenizer_fingerprint": HYBRID_TOK_FP_HEX,
        "tripi_model_fp": "tripi-qwen4-fp",
        "max_hybrid_page_bytes": 8 * 1024 * 1024,
        "renderer_digest": "digest-qwen4-1",
        "user_content_verbatim": true,
        "add_special": false,
        "add_generation_prompt": true,
        "system_prompt": "You are a concise assistant.",
        "stop": ["</mem_query>", "<|im_end|>"],
        "assistant_prefix_utf8": "<|im_start|>assistant\n",
        "assistant_prefix_sha256": "prefix-sha",
        "continuation_sha256": "continuation-sha",
        "prompt_matrix": [
            {"name": "user_thinking_off", "sha256": "a", "utf8_path": "/tmp/a.txt"},
            {"name": "assistant_prefill", "sha256": "b", "utf8_path": "/tmp/b.txt"}
        ]
    });
    std::fs::write(
        &contract_path,
        serde_json::to_vec_pretty(&contract_json).unwrap(),
    )
    .unwrap();
    let contract = FamilyContract::load(&contract_path).unwrap();

    let mhsp_v2 = make_valid_mhsp_v2_bytes(8, 4096);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let mhsp_for_srv = mhsp_v2.clone();
    let compile_hits = Arc::new(AtomicUsize::new(0));
    let load_hits = Arc::new(AtomicUsize::new(0));
    let restore_hits = Arc::new(AtomicUsize::new(0));
    let compile_hits_c = Arc::clone(&compile_hits);
    let load_hits_c = Arc::clone(&load_hits);
    let restore_hits_c = Arc::clone(&restore_hits);

    let srv = thread::spawn(move || {
        // Handle health, Turn 0 text chat, async compile, Turn 1 load + chat restore + delete,
        // Turn 2 load + unconfirmed chat restore + delete.
        for _ in 0..16 {
            let (mut stream, _) = match listener.accept() {
                Ok(s) => s,
                Err(_) => break,
            };
            let (first, head, body) = read_http_request(&mut stream);
            if first.starts_with("GET /health") {
                let resp = serde_json::json!({
                    "status": "ok",
                    "model": "qwen4-test",
                    "arch": "qwen4exp",
                    "supports_assistant_prefill": true,
                    "supports_qwen4_hybrid_state": true,
                    "supports_cascade_hybrid_state": false,
                    "supports_mongrel_kv_v2": false,
                    "supports_mongrel_kv_page_cache": false
                })
                .to_string();
                let raw = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                    resp.len()
                );
                let _ = stream.write_all(raw.as_bytes());
            } else if first.starts_with("POST /v1/mongrelkv/compile") {
                compile_hits_c.fetch_add(1, Ordering::AcqRel);
                let req_json: serde_json::Value = serde_json::from_slice(&body).unwrap();
                let reusable_sha = req_json
                    .get("reusable_prefix_sha256")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let body_sha = sha256_bytes_hex(&mhsp_for_srv);
                let env = HybridEnvelope::decode(&mhsp_for_srv).unwrap();
                let psha: String = env
                    .prefix_token_sha256
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect();
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nX-TriPi-Hybrid-Family: qwen4\r\nX-TriPi-Hybrid-Sha256: {body_sha}\r\nX-TriPi-Hybrid-N-Pos: 8\r\nX-TriPi-Hybrid-Prefix-Sha256: {psha}\r\nX-Mindfall-Reusable-Prefix-Sha256: {reusable_sha}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    mhsp_for_srv.len()
                );
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(&mhsp_for_srv);
            } else if first.starts_with("POST /v1/hybridstate/qwen4/load") {
                load_hits_c.fetch_add(1, Ordering::AcqRel);
                // Verify native v2 MHSP Int8Group32 bytes are uploaded directly without client FP32 expansion!
                let env = HybridEnvelope::decode(&body).unwrap();
                assert_eq!(
                    env.recurrent_quant().unwrap(),
                    HybridRecurrentQuant::Int8Group32
                );
                let handle = head
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.trim()
                            .eq_ignore_ascii_case("x-tripi-hybrid-handle")
                            .then(|| v.trim().to_string())
                    })
                    .unwrap();
                let sha = sha256_bytes_hex(&body);
                let resp = serde_json::json!({
                    "stored": true,
                    "page_handle": handle,
                    "sha256": sha,
                    "n_pos": 8
                })
                .to_string();
                let raw = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                    resp.len()
                );
                let _ = stream.write_all(raw.as_bytes());
            } else if first.starts_with("DELETE /v1/hybridstate/qwen4/pages/") {
                let raw = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
                let _ = stream.write_all(raw.as_bytes());
            } else if first.starts_with("POST /v1/chat/completions") {
                let req_json: serde_json::Value = serde_json::from_slice(&body).unwrap();
                let has_handle = req_json.get("hybrid_state_page_handle").is_some();
                let resp = if has_handle {
                    let n = restore_hits_c.fetch_add(1, Ordering::AcqRel);
                    if n == 0 {
                        // Turn 1: explicit confirmation
                        serde_json::json!({
                            "choices": [{"message": {"content": "Port 9473 [mem:1]."}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 12, "completion_tokens": 5},
                            "tripi_stats": {"renderer_digest": "digest-qwen4-1", "prompt_sha256": "p1"},
                            "hybrid_state_restored": true
                        })
                    } else {
                        // Turn 2: omit confirmation -> MUST surface Unknown, NOT Confirmed!
                        serde_json::json!({
                            "choices": [{"message": {"content": "Port 9473 [mem:1]."}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 12, "completion_tokens": 5},
                            "tripi_stats": {"renderer_digest": "digest-qwen4-1", "prompt_sha256": "p2"}
                        })
                    }
                } else {
                    // Turn 0 text fallback
                    serde_json::json!({
                        "choices": [{"message": {"content": "Port 9473 text fallback."}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 6},
                        "tripi_stats": {"renderer_digest": "digest-qwen4-1", "prompt_sha256": "p0"}
                    })
                }
                .to_string();
                let raw = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                    resp.len()
                );
                let _ = stream.write_all(raw.as_bytes());
            }
            if restore_hits_c.load(Ordering::Acquire) >= 2 && first.starts_with("DELETE ") {
                break;
            }
        }
    });

    let page_store = Arc::new(MemoryPageStore::open(&page_dir).unwrap());
    let compiler = Arc::new(
        HttpPageCompiler::from_url(
            &format!("http://{addr}/v1/mongrelkv/compile"),
            Duration::from_secs(5),
            HYBRID_TOK_FP_HEX,
            HYBRID_MODEL_FP_HEX,
            None,
            None,
        )
        .unwrap(),
    );
    let sched = Arc::new(
        AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                ..Default::default()
            },
            compiler,
            Some(Arc::clone(&store)),
            Some(Arc::clone(&page_store)),
            None,
        )
        .unwrap(),
    );

    let backend = TriPiBackend::new(TriPiConfig {
        mode: TriPiMode::Server {
            host: addr.ip().to_string(),
            port: addr.port(),
            model_name: "qwen4-test".into(),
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
        effective_context_window: Some(4096),
        extra_cli_args: Vec::new(),
    })
    .with_family_contract(Some(contract));

    let cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 2_000,
        async_compile_pages: true,
        ..Default::default()
    };
    let mut rt = MindfallRuntime::new(store, backend, Some(embedder), cfg)
        .with_kv_page_store(Some(Arc::clone(&page_store)))
        .with_async_page_compiler(Some(Arc::clone(&sched)));

    // Turn 0: miss -> text fallback -> enqueues MHSP v2 compile
    let out0 = rt
        .run_turn_with_hybrid_routing("What port is cobalt beacon?")
        .unwrap();
    assert_eq!(
        out0.backend_injection_confirmation,
        BackendInjectionConfirmation::NotAttempted
    );
    assert!(sched.wait_for_idle(Duration::from_secs(5)));
    let tel = sched.telemetry();
    assert_eq!(tel.completed, 1, "last_error={:?}", sched.last_error());
    assert_eq!(tel.completed_mhsp, 1);
    assert_eq!(sched.last_compiled_format(), Some(CompiledPageFormat::Mhsp));
    let published_ref = sched.last_published_page_ref().expect("published ref");
    assert!(published_ref.starts_with("hs_qwen4_"));
    assert_eq!(compile_hits.load(Ordering::Acquire), 1);

    // Turn 1: selects published MHSP v2 page -> expands & loads -> confirmed restore!
    let out1 = rt
        .run_turn_with_hybrid_routing("What port is cobalt beacon?")
        .unwrap();
    assert_eq!(
        out1.backend_injection_confirmation,
        BackendInjectionConfirmation::Confirmed
    );
    assert_eq!(
        out1.execution_route,
        Some(ExecutionRoute::LatentKvInjection)
    );
    assert_eq!(
        out1.injected_page_ref.as_deref(),
        Some(published_ref.as_str())
    );
    assert_eq!(out1.injected_page_format.as_deref(), Some("mhsp"));
    assert_eq!(out1.desired_evidence_ids, vec![1]);
    assert_eq!(out1.selected_evidence_ids, vec![1]);
    assert_eq!(load_hits.load(Ordering::Acquire), 1);

    // Turn 2: server omits hybrid_state_restored -> MUST distinguish Unknown (not Confirmed)!
    let out2 = rt
        .run_turn_with_hybrid_routing("What port is cobalt beacon?")
        .unwrap();
    assert_eq!(
        out2.backend_injection_confirmation,
        BackendInjectionConfirmation::Unknown
    );
    assert_eq!(out2.execution_route, None);
    assert_eq!(load_hits.load(Ordering::Acquire), 2);
    assert_eq!(compile_hits.load(Ordering::Acquire), 1);

    sched.shutdown();
    srv.join().unwrap();
}

#[test]
fn finding1_distinguishes_confirmed_denied_and_unknown_without_inferring_from_staging() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path().join("db"), 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    insert_mem(
        &store,
        &embedder,
        1,
        1,
        1,
        "s::k",
        "confirm_test_anchor",
        1_000,
    );
    let page_store = Arc::new(MemoryPageStore::open(dir.path().join("pages")).unwrap());
    publish_mkkv_page(
        &page_store,
        "p_confirm",
        1,
        vec![1],
        1_000,
        &make_mkkv_v2_blob(2),
    );

    for (mode, expected_conf, expected_route) in [
        (
            Some(true),
            BackendInjectionConfirmation::Confirmed,
            ExecutionRoute::LatentKvInjection,
        ),
        (
            Some(false),
            BackendInjectionConfirmation::Denied,
            ExecutionRoute::ExplicitAuditPath,
        ),
        (
            None,
            BackendInjectionConfirmation::Unknown,
            ExecutionRoute::ExplicitAuditPath,
        ),
    ] {
        let sess = Arc::new(Mutex::new(MongrelKvPageSession::new(
            WorkingSetBudget::default(),
            128,
            1_000_000.0,
        )));
        let backend = ConfigurableKvBackend::new(vec!["Answer [mem:1]."], mode);
        let cfg = RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 2_000,
            ..Default::default()
        };
        let mut rt = MindfallRuntime::new(
            Arc::clone(&store),
            backend,
            Some(Arc::clone(&embedder) as _),
            cfg,
        )
        .with_kv_page_store(Some(Arc::clone(&page_store)))
        .with_kv_page_session(Some(sess))
        .with_kv_expected_fingerprints(Some(TOK_FP.into()), Some(MODEL_FP.into()), None);
        let out = rt.run_turn("confirm_test_anchor").unwrap();
        assert_eq!(out.backend_injection_confirmation, expected_conf);
        assert_eq!(out.execution_route, Some(expected_route));
        assert_eq!(out.injected_page_ref.as_deref(), Some("p_confirm"));
    }
}

#[test]
fn finding1_multislot_skips_unconsumable_async_compile_unless_prewarm_only_opted_in() {
    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let store = MindfallStore::create(&db_dir, 32).unwrap();
    let embedder = HashEmbeddingProvider::new(32);
    insert_mem(
        &store,
        &embedder,
        1,
        1,
        1,
        "slot::doc",
        "multislot_guard_anchor value is 9988",
        1_000,
    );
    drop(store);

    // --async-compile-prewarm-only without --async-compile-pages must exit 2
    let bad = Command::new(bin)
        .args([
            "--db",
            &db_dir.display().to_string(),
            "--async-compile-prewarm-only",
        ])
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(2));

    let run_arm = |slots: usize,
                   prewarm_only: bool,
                   db_sub: &std::path::Path|
     -> (usize, usize, usize, String) {
        let store = MindfallStore::create(db_sub, 32).unwrap();
        let embedder = HashEmbeddingProvider::new(32);
        insert_mem(
            &store,
            &embedder,
            1,
            1,
            1,
            "slot::doc",
            "multislot_guard_anchor value is 9988",
            1_000,
        );
        drop(store);

        let blob = make_mkkv_v2_blob(2);
        let backend_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let backend_addr = backend_listener.local_addr().unwrap();
        let compile_calls = Arc::new(AtomicUsize::new(0));
        let compile_calls_c = Arc::clone(&compile_calls);
        let stop_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_c = Arc::clone(&stop_flag);
        backend_listener.set_nonblocking(true).unwrap();
        let backend_srv = thread::spawn(move || {
            while !stop_c.load(Ordering::Acquire) {
                match backend_listener.accept() {
                    Ok((mut stream, _)) => {
                        stream.set_nonblocking(false).unwrap();
                        let (first, _head, body) = read_http_request(&mut stream);
                        if first.starts_with("GET /health") {
                            let resp = serde_json::json!({
                                "status": "ok",
                                "supports_mongrel_kv_v2": true,
                                "supports_mongrel_kv_page_cache": false
                            })
                            .to_string();
                            let raw = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                                resp.len()
                            );
                            let _ = stream.write_all(raw.as_bytes());
                        } else if first.starts_with("POST /v1/mongrelkv/compile") {
                            compile_calls_c.fetch_add(1, Ordering::AcqRel);
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                blob.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(&blob);
                        } else if first.starts_with("POST /v1/chat/completions") {
                            let req_json: serde_json::Value =
                                serde_json::from_slice(&body).unwrap_or_default();
                            let has_kv = req_json.get("mongrel_kv_v2_b64").is_some()
                                || req_json.get("mongrel_kv_page_handle").is_some();
                            let msgs_str = req_json.to_string();
                            let content = if has_kv
                                || msgs_str.contains("<mem_result op=\\\"query\\\"")
                                || msgs_str.contains("<mem_result op=\"query\"")
                            {
                                "Value is 9988 [mem:1]."
                            } else {
                                "<mem_query mode=\"hybrid\">multislot_guard_anchor</mem_query>"
                            };
                            let resp = serde_json::json!({
                                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                                "mongrel_kv_injected": has_kv
                            })
                            .to_string();
                            let raw = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                                resp.len()
                            );
                            let _ = stream.write_all(raw.as_bytes());
                        }
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        // Reserve a free port for mindfall_runtime --serve
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let serve_addr = probe.local_addr().unwrap();
        drop(probe);

        let mut args = vec![
            "--db".to_string(),
            db_sub.display().to_string(),
            "--allow-hash-embedder".into(),
            "--dim".into(),
            "32".into(),
            "--allow-embedder-migrate".into(),
            "--tenant".into(),
            "1".into(),
            "--repo".into(),
            "1".into(),
            "--now-ns".into(),
            "2000".into(),
            "--tripi-server".into(),
            backend_addr.to_string(),
            "--serve".into(),
            serve_addr.to_string(),
            "--max-concurrent-turns".into(),
            slots.to_string(),
            "--async-compile-pages".into(),
        ];
        if prewarm_only {
            args.push("--async-compile-prewarm-only".into());
        }
        let mut child = Command::new(bin)
            .args(&args)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();

        // Wait for --serve port to come up
        let mut ready = false;
        for _ in 0..80 {
            if std::net::TcpStream::connect(serve_addr).is_ok() {
                ready = true;
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        assert!(ready, "mindfall_runtime --serve failed to start");

        let mut confirmed_injections = 0usize;
        let mut completed_artifacts = 0usize;
        let mut last_resp_body = String::new();
        for _ in 0..3 {
            let mut stream = std::net::TcpStream::connect(serve_addr).unwrap();
            let req_body = serde_json::json!({
                "model": "mindfall",
                "messages": [{"role": "user", "content": "What is multislot_guard_anchor?"}]
            })
            .to_string();
            let raw = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {serve_addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{req_body}",
                req_body.len()
            );
            stream.write_all(raw.as_bytes()).unwrap();
            let mut resp = Vec::new();
            stream.read_to_end(&mut resp).unwrap();
            let sep = resp.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
            let body_slice = &resp[sep + 4..];
            last_resp_body = String::from_utf8_lossy(body_slice).into_owned();
            let body: serde_json::Value = serde_json::from_slice(body_slice).unwrap();
            if body["mindfall_backend_injection_confirmation"] == "confirmed" {
                confirmed_injections += 1;
            }
            if let Some(c) = body
                .get("mindfall_async_page_compile")
                .and_then(|v| v.get("completed"))
                .and_then(|v| v.as_u64())
            {
                completed_artifacts = completed_artifacts.max(c as usize);
            }
            // Allow background compile work to finish between requests
            thread::sleep(Duration::from_millis(120));
        }

        let _ = child.kill();
        let out = child.wait_with_output().unwrap();
        let stderr_str = format!(
            "{}\n[last_resp_body={}]",
            String::from_utf8_lossy(&out.stderr),
            last_resp_body
        );
        stop_flag.store(true, Ordering::Release);
        backend_srv.join().unwrap();

        let published_count = if db_sub.join("memory_pages").is_dir() {
            MemoryPageStore::open(db_sub.join("memory_pages"))
                .unwrap()
                .list_manifest_refs()
                .unwrap()
                .len()
        } else {
            0
        };
        (
            compile_calls.load(Ordering::Acquire),
            published_count.max(completed_artifacts),
            confirmed_injections,
            stderr_str,
        )
    };

    // Arm 1: 1 slot -> compiles once on Turn 0, injects & confirms on Turn 1 & Turn 2!
    let (calls1, comp1, inj1, stderr1) = run_arm(1, false, &dir.path().join("db_slot1"));
    assert_eq!(
        calls1, 1,
        "1-slot should compile exactly once; stderr={stderr1}"
    );
    assert_eq!(comp1, 1);
    assert_eq!(
        inj1, 2,
        "1-slot Turn 1 & Turn 2 must hit confirmed KV injection"
    );

    // Arm 2: 2 slots default (no prewarm flag) -> warns & skips unconsumable work!
    let (calls2, comp2, inj2, stderr2) = run_arm(2, false, &dir.path().join("db_slot2_skip"));
    assert_eq!(
        calls2, 0,
        "2-slot default must skip unconsumable async compiles"
    );
    assert_eq!(comp2, 0);
    assert_eq!(inj2, 0);
    assert!(
        stderr2.contains("skipping --async-compile-pages")
            && stderr2.contains("--async-compile-prewarm-only"),
        "expected clear warning in stderr, got: {stderr2}"
    );

    // Arm 3: 2 slots with explicit --async-compile-prewarm-only -> compiles ONCE (no duplicate work on turns 2..3!), keeps multi-slot KV injection disabled!
    let (calls3, comp3, inj3, stderr3) = run_arm(2, true, &dir.path().join("db_slot2_prewarm"));
    assert_eq!(
        calls3, 1,
        "2-slot prewarm-only must compile once without duplicating after completion"
    );
    assert_eq!(comp3, 1);
    assert_eq!(
        inj3, 0,
        "multi-slot KV injection restriction must remain intact"
    );
    assert!(stderr3.contains("--async-compile-prewarm-only enabled"));
}

#[test]
fn finding3_abc_vs_abd_exact_bundle_and_partial_hit_triggers_abd_compile() {
    let db_dir = tempfile::tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(db_dir.path(), 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));

    // Fresh ranking for query "zephyr_anchor_tok" is strictly [1(A), 2(B), 4(D)], with 3(C) absent.
    // Only D (4) contains the answer. Use sparse-only records (dense_vec: None) so ordering is
    // 100% deterministic: A (3 hits) > B (2 hits) > D (1 hit), C (0 hits -> absent).
    for (id, sym, content) in [
        (
            1i64,
            "svc::a",
            "zephyr_anchor_tok zephyr_anchor_tok zephyr_anchor_tok primary context A",
        ),
        (
            2i64,
            "svc::b",
            "zephyr_anchor_tok zephyr_anchor_tok shared context B",
        ),
        (3i64, "svc::c", "completely unrelated plumbing record C"),
        (4i64, "svc::d", "zephyr_anchor_tok ANSWER_D_ONLY_7788"),
    ] {
        store
            .insert_memory(&MemoryInput {
                id,
                tenant_id: 1,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "code_chunk".into(),
                origin_lineage_id: id,
                symbol_path: sym.into(),
                content: content.into(),
                dense_vec: None,
                sparse_terms: encode_boosted_sparse_terms(content, 2.5),
                valid_from_ts: 1_000,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 1_000,
                superseded_by: None,
                trust_ring: mindfall::store::MemoryTrustRing::AssistantDerived,
            })
            .unwrap();
    }

    let blob = make_mkkv_v2_blob(2);

    // Test BOTH lexical orderings using freshly built valid manifests!
    for (abc_ref, abd_ref) in [
        ("aaa_page_abc", "zzz_page_abd"),
        ("zzz_page_abc", "aaa_page_abd"),
    ] {
        let page_dir = tempfile::tempdir().unwrap();
        let page_store = Arc::new(MemoryPageStore::open(page_dir.path()).unwrap());
        publish_mkkv_page(&page_store, abc_ref, 1, vec![1, 2, 3], 1_000, &blob);
        publish_mkkv_page(&page_store, abd_ref, 1, vec![1, 2, 4], 1_000, &blob);

        let session = Arc::new(Mutex::new(MongrelKvPageSession::new(
            WorkingSetBudget::default(),
            128,
            1_000_000.0,
        )));
        let backend = ConfigurableKvBackend::new(vec!["ANSWER_D_ONLY_7788 [mem:4]."], Some(true));
        let cfg = RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 2_000,
            default_query_limit: 3,
            kv_max_superpage_pages: 1,
            ..Default::default()
        };
        let mut rt = MindfallRuntime::new(Arc::clone(&store), backend, None, cfg)
            .with_kv_page_store(Some(page_store))
            .with_kv_page_session(Some(session))
            .with_kv_expected_fingerprints(Some(TOK_FP.into()), Some(MODEL_FP.into()), None);

        let out = rt.run_turn("zephyr_anchor_tok").unwrap();
        assert_eq!(out.execution_route, Some(ExecutionRoute::LatentKvInjection));
        assert_eq!(
            out.backend_injection_confirmation,
            BackendInjectionConfirmation::Confirmed
        );
        assert_eq!(
            rt.backend().injected_refs,
            vec![abd_ref.to_string()],
            "must select ABD ({abd_ref}) over ABC ({abc_ref}) regardless of lexical order"
        );
        assert_eq!(out.injected_page_ref.as_deref(), Some(abd_ref));
        assert_eq!(out.desired_evidence_ids, vec![1, 2, 4]);
        assert_eq!(out.selected_evidence_ids, vec![1, 2, 4]);
        assert!(!out.partial_page_hit);
    }

    // Text-only comparison: verify text retrieval yields [1, 2, 4] containing D's answer.
    {
        let backend = ConfigurableKvBackend::new(
            vec!["<mem_query mode=\"hybrid\" limit=\"3\">zephyr_anchor_tok</mem_query>ANSWER_D_ONLY_7788 [mem:4]."],
            Some(true),
        );
        let cfg = RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 2_000,
            default_query_limit: 3,
            ..Default::default()
        };
        let mut rt = MindfallRuntime::new(Arc::clone(&store), backend, None, cfg);
        let out = rt.run_turn("zephyr_anchor_tok").unwrap();
        assert!(out.events[0].injected_xml.contains("ANSWER_D_ONLY_7788"));
        assert!(!out.events[0].injected_xml.contains("plumbing record C"));
    }

    // Partial hit (only ABC cached): MUST NOT suppress post-turn async compilation of exact ABD!
    {
        let page_dir = tempfile::tempdir().unwrap();
        let page_store = Arc::new(MemoryPageStore::open(page_dir.path()).unwrap());
        publish_mkkv_page(&page_store, "aaa_page_abc", 1, vec![1, 2, 3], 1_000, &blob);

        let compiled_bundles = Arc::new(Mutex::new(Vec::<Vec<i64>>::new()));
        struct CapturingCompiler {
            bundles: Arc<Mutex<Vec<Vec<i64>>>>,
            blob: Vec<u8>,
        }
        impl PageCompiler for CapturingCompiler {
            fn compile_page(
                &self,
                request: &AsyncPageCompileRequest,
            ) -> mindfall::Result<CompiledPageArtifact> {
                let ids: Vec<i64> = request.evidence_items.iter().map(|i| i.memory_id).collect();
                self.bundles.lock().unwrap().push(ids);
                CompiledPageArtifact::from_mongrel_kv_v2(
                    request,
                    format!("zzz_compiled_abd_{}", &request.prefix_key[..8]),
                    self.blob.clone(),
                    TOK_FP,
                    MODEL_FP,
                    None,
                    "zero_based_v1",
                    None,
                )
            }
        }

        let session = Arc::new(Mutex::new(MongrelKvPageSession::new(
            WorkingSetBudget::default(),
            128,
            1_000_000.0,
        )));
        let sched = Arc::new(
            AsyncPageCompileScheduler::new(
                AsyncPageCompileConfig {
                    enabled: true,
                    ..Default::default()
                },
                Arc::new(CapturingCompiler {
                    bundles: Arc::clone(&compiled_bundles),
                    blob: blob.clone(),
                }),
                Some(Arc::clone(&store)),
                Some(Arc::clone(&page_store)),
                Some(Arc::clone(&session)),
            )
            .unwrap(),
        );
        let backend = ConfigurableKvBackend::new(
            vec!["Partial [mem:1].", "Exact ABD ANSWER_D_ONLY_7788 [mem:4]."],
            Some(true),
        );
        let cfg = RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 2_000,
            default_query_limit: 3,
            kv_max_superpage_pages: 1,
            async_compile_pages: true,
            ..Default::default()
        };
        let _ = &embedder;
        let mut rt = MindfallRuntime::new(store, backend, None, cfg)
            .with_kv_page_store(Some(page_store))
            .with_kv_page_session(Some(session))
            .with_kv_expected_fingerprints(Some(TOK_FP.into()), Some(MODEL_FP.into()), None)
            .with_async_page_compiler(Some(Arc::clone(&sched)));

        // Turn 0: stages partial ABC, flags partial_page_hit=true, AND enqueues exact ABD!
        let out0 = rt.run_turn("zephyr_anchor_tok").unwrap();
        assert_eq!(out0.injected_page_ref.as_deref(), Some("aaa_page_abc"));
        assert!(out0.partial_page_hit);
        assert_eq!(out0.desired_evidence_ids, vec![1, 2, 4]);
        assert_eq!(out0.selected_evidence_ids, vec![1, 2, 3]);
        assert!(sched.wait_for_idle(Duration::from_secs(5)));
        assert_eq!(sched.telemetry().enqueued, 1);
        assert_eq!(sched.telemetry().completed, 1);
        assert_eq!(*compiled_bundles.lock().unwrap(), vec![vec![1, 2, 4]]);

        // Turn 1: immediately hits the newly compiled exact ABD (no redundant compile)!
        rt.backend_mut().advance();
        let out1 = rt.run_turn("zephyr_anchor_tok").unwrap();
        assert!(!out1.partial_page_hit);
        assert!(out1
            .injected_page_ref
            .as_deref()
            .unwrap()
            .starts_with("zzz_compiled_abd_"));
        assert_eq!(out1.selected_evidence_ids, vec![1, 2, 4]);
        assert_eq!(sched.telemetry().enqueued, 1);
    }
}

#[test]
fn finding6_mcp_stdio_matches_batch_exec_jsonl_for_bm25_and_source_first_pack() {
    let db_dir = tempfile::tempdir().unwrap();
    let store = MindfallStore::create(db_dir.path(), 32).unwrap();
    let embedder = HashEmbeddingProvider::new(32);

    // Split symbol (#part1/#part2) + rare identifier + noisy distractor
    let part1_body = format!(
        "pub fn rare_qx91_zvm_handler() -> i32 {{\n    {}\n}}",
        "let padding_line_one = 1;\n    ".repeat(25)
    );
    let part2_body = format!(
        "    // part2 continuation for rare_qx91_zvm_handler\n    {}\n    42\n}}",
        "let padding_line_two = 2;\n    ".repeat(25)
    );
    insert_mem(
        &store,
        &embedder,
        101,
        1,
        1,
        "pkg/mod.rs::rare_qx91_zvm_handler#part1",
        &part1_body,
        1_000,
    );
    insert_mem(
        &store,
        &embedder,
        102,
        1,
        1,
        "pkg/mod.rs::rare_qx91_zvm_handler#part2",
        &part2_body,
        1_000,
    );
    insert_mem(
        &store,
        &embedder,
        103,
        1,
        1,
        "pkg/other.rs::distractor",
        &"ordinary distractor code block ".repeat(40),
        1_000,
    );
    insert_mem(
        &store,
        &embedder,
        104,
        1,
        1,
        "pkg/rare.rs::k9_zx77_omega_token",
        "pub const K9_ZX77_OMEGA_TOKEN: &str = \"k9_zx77_omega_token_unique\";",
        1_000,
    );
    drop(store);

    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    for query in ["rare_qx91_zvm_handler", "k9_zx77_omega_token_unique"] {
        let batch_req = serde_json::json!({
            "request_id": "q1",
            "span_xml": format!("<mem_query mode=\"hybrid\" limit=\"5\">{query}</mem_query>"),
            "tenant_id": 1,
            "repo_id": 1,
            "now_ns": 2000
        })
        .to_string();
        let mut batch_child = Command::new(bin)
            .args([
                "--db",
                &db_dir.path().display().to_string(),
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
                "--enable-bm25",
                "--source-first-pack",
                "--source-first-budget",
                "900",
                "--batch-exec-jsonl",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(batch_child.stdin.as_mut().unwrap(), "{batch_req}").unwrap();
        let batch_out = batch_child.wait_with_output().unwrap();
        assert!(
            batch_out.status.success(),
            "stderr={}",
            String::from_utf8_lossy(&batch_out.stderr)
        );
        let batch_json: serde_json::Value = serde_json::from_slice(&batch_out.stdout).unwrap();
        let batch_xml = batch_json["xml"].as_str().unwrap().to_string();

        let mcp_req = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "mindfall_query",
                "arguments": {
                    "query": query,
                    "mode": "hybrid",
                    "limit": 5,
                    "graph_expand": false
                }
            }
        })
        .to_string();
        let mut mcp_child = Command::new(bin)
            .args([
                "--db",
                &db_dir.path().display().to_string(),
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
                "--enable-bm25",
                "--source-first-pack",
                "--source-first-budget",
                "900",
                "--mcp",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(mcp_child.stdin.as_mut().unwrap(), "{mcp_req}").unwrap();
        let mcp_out = mcp_child.wait_with_output().unwrap();
        assert!(
            mcp_out.status.success(),
            "stderr={}",
            String::from_utf8_lossy(&mcp_out.stderr)
        );
        let mcp_json: serde_json::Value = serde_json::from_slice(&mcp_out.stdout).unwrap();
        let mcp_xml = mcp_json["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .to_string();

        assert!(
            batch_xml.chars().count() <= 900,
            "query={query} batch exceeded 900 chars: {}",
            batch_xml.chars().count()
        );
        assert!(
            mcp_xml.chars().count() <= 900,
            "query={query} mcp exceeded 900 chars: {}",
            mcp_xml.chars().count()
        );
        assert_eq!(
            mcp_xml, batch_xml,
            "MCP stdio and --batch-exec-jsonl must produce identical packed XML & ranked IDs for query={query}"
        );
    }
}

#[test]
fn finding6_scip_packing_enriches_reranked_b_directly_with_zero_extra_embed_or_search() {
    struct CountingEmbedder {
        inner: HashEmbeddingProvider,
        calls: Arc<AtomicUsize>,
    }
    impl EmbeddingProvider for CountingEmbedder {
        fn provider_id(&self) -> &str {
            self.inner.provider_id()
        }
        fn model_id(&self) -> &str {
            self.inner.model_id()
        }
        fn model_version(&self) -> &str {
            self.inner.model_version()
        }
        fn dimension(&self) -> u32 {
            self.inner.dimension()
        }
        fn preprocessing_version(&self) -> &str {
            self.inner.preprocessing_version()
        }
        fn normalization(&self) -> EmbeddingNormalization {
            self.inner.normalization()
        }
        fn embed(&self, req: EmbeddingRequest<'_>) -> Result<EmbeddingResponse, EmbeddingError> {
            self.calls.fetch_add(1, Ordering::AcqRel);
            self.inner.embed(req)
        }
    }

    struct PreferBReranker(i64);
    impl Reranker for PreferBReranker {
        fn name(&self) -> &str {
            "prefer-b"
        }
        fn score(
            &self,
            _query: &str,
            _symbols: &[String],
            candidates: &[RerankCandidate],
        ) -> mindfall::Result<Vec<f64>> {
            Ok(candidates
                .iter()
                .map(|c| if c.id == self.0 { 10.0 } else { 0.01 })
                .collect())
        }
    }

    let db_dir = tempfile::tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(db_dir.path(), 32).unwrap());
    let base_emb = HashEmbeddingProvider::new(32);

    // A matches raw retrieval much more strongly than B; B has caller C in SCIP graph.
    insert_mem(
        &store,
        &base_emb,
        1,
        1,
        1,
        "mod::alpha_a",
        "pub fn alpha_a() { /* scip_target_token scip_target_token scip_target_token */ }",
        1_000,
    );
    insert_mem(
        &store,
        &base_emb,
        2,
        1,
        1,
        "mod::beta_b",
        "pub fn beta_real_winner() -> i32 { /* scip_target_token */ 42 }",
        1_000,
    );
    insert_mem(
        &store,
        &base_emb,
        3,
        1,
        1,
        "mod::caller_of_b",
        "pub fn caller_of_b() { beta_real_winner(); }",
        1_000,
    );
    insert_edge_batch(
        &store,
        &[EdgeInput {
            edge_id: 1,
            tenant_id: 1,
            repo_id: 1,
            src_memory_id: 3,
            dst_memory_id: 2,
            edge_kind: "calls".into(),
            weight: 1.0,
            valid_from_ts: 1_000,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 1_000,
        }],
    )
    .unwrap();

    // Confirm standalone explore_codebase at limit=1 prefers A (id=1), NOT B (id=2).
    let raw_explore = explore_codebase(
        &store,
        Some(Arc::new(HashEmbeddingProvider::new(32))),
        &ExploreRequest {
            query: "scip_target_token".into(),
            tenant_id: 1,
            repo_id: Some(1),
            now_ns: 2_000,
            limit: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(raw_explore.entries.len(), 1);
    assert_eq!(
        raw_explore.entries[0].memory_id, 1,
        "precondition: raw explorer must prefer A over B at limit=1"
    );

    // Direct compile_evidence_bundle with candidate_ids=[2] must NOT invoke embedder at all!
    let direct_embed_calls = Arc::new(AtomicUsize::new(0));
    let direct_emb: Arc<dyn EmbeddingProvider> = Arc::new(CountingEmbedder {
        inner: HashEmbeddingProvider::new(32),
        calls: Arc::clone(&direct_embed_calls),
    });
    let direct_bundle = compile_evidence_bundle(
        &store,
        Some(direct_emb),
        &EvidenceCompileRequest {
            query: "scip_target_token".into(),
            tenant_id: 1,
            repo_id: Some(1),
            now_ns: 2_000,
            max_entries: 1,
            token_budget: 256,
            candidate_ids: Some(vec![2]),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        direct_embed_calls.load(Ordering::Acquire),
        0,
        "direct candidate_ids SCIP enrichment must make ZERO embed calls"
    );
    assert_eq!(direct_bundle.retained_ids, vec![2]);
    assert_eq!(direct_bundle.blocks.len(), 1);
    assert_eq!(direct_bundle.blocks[0].memory_id, 2);
    assert_eq!(direct_bundle.blocks[0].callers.len(), 1);
    assert_eq!(direct_bundle.blocks[0].callers[0].memory_id, 3);

    // End-to-end MindfallRuntime with limit=1, scip_compile_evidence=true, and PreferBReranker:
    let runtime_embed_calls = Arc::new(AtomicUsize::new(0));
    let runtime_emb: Arc<dyn EmbeddingProvider> = Arc::new(CountingEmbedder {
        inner: HashEmbeddingProvider::new(32),
        calls: Arc::clone(&runtime_embed_calls),
    });
    let backend = ConfigurableKvBackend::new(
        vec!["<mem_query mode=\"hybrid\" limit=\"1\">scip_target_token</mem_query>Winner [mem:2]."],
        Some(true),
    );
    let cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 2_000,
        default_query_limit: 1,
        scip_compile_evidence: true,
        compact_evidence_budget: 256,
        ..Default::default()
    };
    let mut rt = MindfallRuntime::new(store, backend, Some(runtime_emb), cfg)
        .with_reranker(Some(Arc::new(PreferBReranker(2))));
    let out = rt.run_turn("Find scip_target_token").unwrap();
    assert_eq!(out.events.len(), 1);
    let xml = &out.events[0].injected_xml;
    assert!(
        xml.contains("count=\"1\"") && xml.contains("[mem:2 ") && xml.contains("beta_real_winner"),
        "reranked hit B must be enriched directly and NEVER wiped: {xml}"
    );
    assert!(
        xml.contains("callers=id=3(calls:mod::caller_of_b)"),
        "SCIP callers graph must be enriched onto reranked hit B: {xml}"
    );
    assert_eq!(
        runtime_embed_calls.load(Ordering::Acquire),
        1,
        "runtime turn must invoke embedder ONLY ONCE (0 redundant SCIP embed calls)"
    );
}

// =========================================================================
// Milestone A v2 Negative Regression Suite (Codex P1-01..05, P2-01..08)
// =========================================================================

#[test]
fn milestone_a_p1_01_and_p2_08_hybrid_miss_rejects_compile_on_constituent_retire_and_multi_repo() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path().join("db"), 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    insert_mem(
        &store,
        &embedder,
        1,
        1,
        1,
        "hyb::a",
        "obsidian prism beacon alpha",
        1_000,
    );
    insert_mem(
        &store,
        &embedder,
        2,
        1,
        1,
        "hyb::b",
        "obsidian prism beacon beta secret",
        1_000,
    );

    let contract_path = dir.path().join("qwen4_contract.json");
    let contract_json = serde_json::json!({
        "family": "qwen4",
        "arch": "qwen4exp",
        "tripi_version": "1.16.2",
        "gguf_sha256": "gguf-sha",
        "tokenizer_sha256": "tok-sha",
        "renderer": "recorded-live",
        "use_jinja": false,
        "enable_thinking": false,
        "reasoning_effort": null,
        "separator": "␟MINDFALL-SPLIT␟",
        "model_fingerprint": HYBRID_MODEL_FP_HEX,
        "tokenizer_fingerprint": HYBRID_TOK_FP_HEX,
        "tripi_model_fp": "tripi-qwen4-fp",
        "max_hybrid_page_bytes": 8 * 1024 * 1024,
        "renderer_digest": "digest-qwen4-p101",
        "user_content_verbatim": true,
        "add_special": false,
        "add_generation_prompt": true,
        "system_prompt": "You are a concise assistant.",
        "stop": ["</mem_query>", "</mem_retire>", "<|im_end|>"],
        "assistant_prefix_utf8": "<|im_start|>assistant\n",
        "assistant_prefix_sha256": "prefix-sha",
        "continuation_sha256": "continuation-sha",
        "prompt_matrix": [
            {"name": "user_thinking_off", "sha256": "a", "utf8_path": "/tmp/a.txt"},
            {"name": "assistant_prefill", "sha256": "b", "utf8_path": "/tmp/b.txt"}
        ]
    });
    std::fs::write(
        &contract_path,
        serde_json::to_vec_pretty(&contract_json).unwrap(),
    )
    .unwrap();
    let contract = FamilyContract::load(&contract_path).unwrap();

    // During fallback turn, the model retires memory B (id=2), which was packed into `hctx`.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let compile_calls = Arc::new(AtomicUsize::new(0));
    let compile_calls_c = Arc::clone(&compile_calls);

    let srv = thread::spawn(move || {
        let mut chat_step = 0usize;
        for _ in 0..8 {
            let (mut stream, _) = match listener.accept() {
                Ok(s) => s,
                Err(_) => break,
            };
            let (first, _head, _body) = read_http_request(&mut stream);
            if first.starts_with("GET /health") {
                let resp = serde_json::json!({
                    "status": "ok",
                    "model": "qwen4-test",
                    "arch": "qwen4exp",
                    "supports_assistant_prefill": true,
                    "supports_qwen4_hybrid_state": true,
                    "supports_cascade_hybrid_state": false,
                    "supports_mongrel_kv_v2": false,
                    "supports_mongrel_kv_page_cache": false
                })
                .to_string();
                let raw = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                    resp.len()
                );
                let _ = stream.write_all(raw.as_bytes());
            } else if first.starts_with("POST /v1/mongrelkv/compile") {
                compile_calls_c.fetch_add(1, Ordering::AcqRel);
                let raw = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                let _ = stream.write_all(raw.as_bytes());
            } else if first.starts_with("POST /v1/chat/completions") {
                let content = if chat_step == 0 {
                    "<mem_retire id=\"2\" reason=\"revoked_secret\"></mem_retire>"
                } else {
                    "Retired B cleanly."
                };
                chat_step += 1;
                let resp = serde_json::json!({
                    "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4},
                    "tripi_stats": {"renderer_digest": "digest-qwen4-p101", "prompt_sha256": "p"}
                })
                .to_string();
                let raw = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                    resp.len()
                );
                let _ = stream.write_all(raw.as_bytes());
                if chat_step >= 2 {
                    break;
                }
            }
        }
    });

    let page_store = Arc::new(MemoryPageStore::open(dir.path().join("pages")).unwrap());
    let compiler = Arc::new(
        HttpPageCompiler::from_url(
            &format!("http://{addr}/v1/mongrelkv/compile"),
            Duration::from_secs(5),
            HYBRID_TOK_FP_HEX,
            HYBRID_MODEL_FP_HEX,
            None,
            None,
        )
        .unwrap(),
    );
    let sched = Arc::new(
        AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                ..Default::default()
            },
            compiler,
            Some(Arc::clone(&store)),
            Some(Arc::clone(&page_store)),
            None,
        )
        .unwrap(),
    );

    let backend = TriPiBackend::new(TriPiConfig {
        mode: TriPiMode::Server {
            host: addr.ip().to_string(),
            port: addr.port(),
            model_name: "qwen4-test".into(),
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
        effective_context_window: Some(4096),
        extra_cli_args: Vec::new(),
    })
    .with_family_contract(Some(contract));

    let cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 2_000,
        async_compile_pages: true,
        allow_mutations: true,
        allow_retire: true,
        ..Default::default()
    };
    let mut rt = MindfallRuntime::new(
        Arc::clone(&store),
        backend,
        Some(Arc::clone(&embedder) as Arc<dyn EmbeddingProvider>),
        cfg,
    )
    .with_kv_page_store(Some(Arc::clone(&page_store)))
    .with_async_page_compiler(Some(Arc::clone(&sched)));

    let _out = rt
        .run_turn_with_hybrid_routing("obsidian prism beacon")
        .unwrap();
    assert_ne!(
        store.get_memory(2).unwrap().unwrap().state,
        "active",
        "precondition: fallback turn must have retired/superseded constituent B (id=2)"
    );
    assert!(sched.wait_for_idle(Duration::from_secs(3)));
    let tel = sched.telemetry();
    assert_eq!(
        tel.enqueued, 0,
        "retiring constituent B during fallback turn must reject the entire hybrid compile request (never publish revoked B under reduced manifest [A])"
    );
    assert_eq!(compile_calls.load(Ordering::Acquire), 0);
    assert!(page_store.list_manifest_refs().unwrap().is_empty());

    sched.shutdown();
    srv.join().unwrap();

    // P2-08: Multi-repo `allowed_repos` hybrid miss containing records from BOTH repo 1 and repo 2
    // must fail closed instead of publishing cross-repo evidence under a single-repo epoch!
    insert_mem(
        &store,
        &embedder,
        3,
        1,
        2,
        "hyb::repo2",
        "obsidian prism beacon gamma repo2",
        1_000,
    );
    let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let srv2 = thread::spawn(move || {
        for _ in 0..4 {
            let (mut stream, _) = match listener2.accept() {
                Ok(s) => s,
                Err(_) => break,
            };
            let (first, _head, _body) = read_http_request(&mut stream);
            if first.starts_with("GET /health") {
                let resp = serde_json::json!({
                    "status": "ok",
                    "model": "qwen4-test",
                    "arch": "qwen4exp",
                    "supports_assistant_prefill": true,
                    "supports_qwen4_hybrid_state": true,
                    "supports_cascade_hybrid_state": false,
                    "supports_mongrel_kv_v2": false,
                    "supports_mongrel_kv_page_cache": false
                })
                .to_string();
                let raw = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                    resp.len()
                );
                let _ = stream.write_all(raw.as_bytes());
            } else if first.starts_with("POST /v1/chat/completions") {
                let resp = serde_json::json!({
                    "choices": [{"message": {"content": "Cross-repo fallback."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4},
                    "tripi_stats": {"renderer_digest": "digest-qwen4-p101", "prompt_sha256": "p2"}
                })
                .to_string();
                let raw = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                    resp.len()
                );
                let _ = stream.write_all(raw.as_bytes());
                break;
            }
        }
    });
    let contract2 = FamilyContract::load(&contract_path).unwrap();
    let compiler2 = Arc::new(
        HttpPageCompiler::from_url(
            &format!("http://{addr2}/v1/mongrelkv/compile"),
            Duration::from_secs(5),
            HYBRID_TOK_FP_HEX,
            HYBRID_MODEL_FP_HEX,
            None,
            None,
        )
        .unwrap(),
    );
    let sched2 = Arc::new(
        AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                ..Default::default()
            },
            compiler2,
            Some(Arc::clone(&store)),
            Some(Arc::clone(&page_store)),
            None,
        )
        .unwrap(),
    );
    let backend2 = TriPiBackend::new(TriPiConfig {
        mode: TriPiMode::Server {
            host: addr2.ip().to_string(),
            port: addr2.port(),
            model_name: "qwen4-test".into(),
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
        effective_context_window: Some(4096),
        extra_cli_args: Vec::new(),
    })
    .with_family_contract(Some(contract2));
    let mut rt2 = MindfallRuntime::new(
        store,
        backend2,
        Some(embedder),
        RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            allowed_repos: Some(std::collections::HashSet::from([1, 2])),
            now_ns: 2_000,
            async_compile_pages: true,
            ..Default::default()
        },
    )
    .with_kv_page_store(Some(Arc::clone(&page_store)))
    .with_async_page_compiler(Some(Arc::clone(&sched2)));
    let _out2 = rt2
        .run_turn_with_hybrid_routing("obsidian prism beacon")
        .unwrap();
    assert!(sched2.wait_for_idle(Duration::from_secs(3)));
    assert_eq!(
        sched2.telemetry().enqueued,
        0,
        "multi-repo hybrid miss spanning repo 1 and repo 2 must not enqueue under single-repo epoch"
    );
    sched2.shutdown();
    srv2.join().unwrap();
}

#[test]
fn milestone_a_p1_02_and_p1_03_http_hybrid_binding_and_json_strict_rejection() {
    let mhsp_v2 = make_valid_mhsp_v2_bytes(8, 4096);
    let chsp_v2 = make_valid_chsp_v2_bytes(8, 4096);
    let mkkv_v2 = make_mkkv_v2_blob(2);
    let env_mhsp = HybridEnvelope::decode(&mhsp_v2).unwrap();
    let mhsp_psha: String = env_mhsp
        .prefix_token_sha256
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let mhsp_body_sha = sha256_bytes_hex(&mhsp_v2);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let mhsp_c = mhsp_v2.clone();
    let chsp_c = chsp_v2.clone();
    let mkkv_c = mkkv_v2.clone();
    let mhsp_psha_c = mhsp_psha.clone();
    let mhsp_sha_c = mhsp_body_sha.clone();

    let srv = thread::spawn(move || {
        for mode in 0..24 {
            let (mut stream, _) = listener.accept().unwrap();
            let (_first, _head, req_body) = read_http_request(&mut stream);
            let req_json: serde_json::Value = serde_json::from_slice(&req_body).unwrap();
            let reusable_sha = req_json
                .get("reusable_prefix_sha256")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let req_prefix_key = req_json
                .get("prefix_key")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let req_evidence_sha = req_json
                .get("evidence_sha256")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let send_json = |s: &mut std::net::TcpStream, val: serde_json::Value| {
                let body = val.to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                s.write_all(resp.as_bytes()).unwrap();
            };
            let send_json_with_headers =
                |s: &mut std::net::TcpStream, extra_hdrs: &str, val: serde_json::Value| {
                    let body = val.to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n{extra_hdrs}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    s.write_all(resp.as_bytes()).unwrap();
                };
            match mode {
                // 0 (P1-02): Binary MHSP belonging to DIFFERENT prefix (wrong X-Mindfall-Reusable-Prefix-Sha256)
                0 => {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nX-TriPi-Hybrid-Family: qwen4\r\nX-TriPi-Hybrid-Sha256: {mhsp_sha_c}\r\nX-TriPi-Hybrid-N-Pos: 8\r\nX-TriPi-Hybrid-Prefix-Sha256: {mhsp_psha_c}\r\nX-Mindfall-Reusable-Prefix-Sha256: ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        mhsp_c.len()
                    );
                    stream.write_all(hdr.as_bytes()).unwrap();
                    stream.write_all(&mhsp_c).unwrap();
                }
                // 1 (P1-02): Binary MHSP missing required X-TriPi-Hybrid-Sha256 header
                1 => {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nX-TriPi-Hybrid-Family: qwen4\r\nX-TriPi-Hybrid-N-Pos: 8\r\nX-TriPi-Hybrid-Prefix-Sha256: {mhsp_psha_c}\r\nX-Mindfall-Reusable-Prefix-Sha256: {reusable_sha}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        mhsp_c.len()
                    );
                    stream.write_all(hdr.as_bytes()).unwrap();
                    stream.write_all(&mhsp_c).unwrap();
                }
                // 2 (P1-02): JSON MHSP with all 4 hybrid headers/fields EXCEPT missing prefix binding
                2 => send_json(
                    &mut stream,
                    serde_json::json!({
                        "format": "mhsp",
                        "family": "qwen4",
                        "sha256": mhsp_sha_c,
                        "n_pos": 8,
                        "prefix_token_sha256": mhsp_psha_c,
                        "mhsp_b64": b64_encode(&mhsp_c),
                    }),
                ),
                // 3 (P1-03): Contradictory multiple payload keys (mhsp_b64 + chsp_b64)
                3 => send_json(
                    &mut stream,
                    serde_json::json!({
                        "family": "qwen4",
                        "sha256": mhsp_sha_c,
                        "n_pos": 8,
                        "prefix_token_sha256": mhsp_psha_c,
                        "reusable_prefix_sha256": reusable_sha,
                        "mhsp_b64": b64_encode(&mhsp_c),
                        "chsp_b64": b64_encode(&chsp_c),
                    }),
                ),
                // 4 (P1-03): Typed field mongrel_kv_v2_b64 carrying MHSP bytes
                4 => send_json(
                    &mut stream,
                    serde_json::json!({
                        "reusable_prefix_sha256": reusable_sha,
                        "mongrel_kv_v2_b64": b64_encode(&mhsp_c),
                    }),
                ),
                // 5 (P1-03): Typed field hybrid_state_b64 carrying MKKV bytes
                5 => send_json(
                    &mut stream,
                    serde_json::json!({
                        "reusable_prefix_sha256": reusable_sha,
                        "hybrid_state_b64": b64_encode(&mkkv_c),
                    }),
                ),
                // 6 (P1-03): Non-string "format" field
                6 => send_json(
                    &mut stream,
                    serde_json::json!({
                        "format": 12345,
                        "family": "qwen4",
                        "sha256": mhsp_sha_c,
                        "n_pos": 8,
                        "prefix_token_sha256": mhsp_psha_c,
                        "reusable_prefix_sha256": reusable_sha,
                        "mhsp_b64": b64_encode(&mhsp_c),
                    }),
                ),
                // 7 (P1-03): JSON attempting to override caller-expected adapter_fingerprint
                7 => send_json(
                    &mut stream,
                    serde_json::json!({
                        "format": "mhsp",
                        "family": "qwen4",
                        "sha256": mhsp_sha_c,
                        "n_pos": 8,
                        "prefix_token_sha256": mhsp_psha_c,
                        "reusable_prefix_sha256": reusable_sha,
                        "adapter_fingerprint": "9999999999999999999999999999999999999999999999999999999999999999",
                        "mhsp_b64": b64_encode(&mhsp_c),
                    }),
                ),
                // 8 (P1-01 v2): JSON MHSP missing required 'family'
                8 => send_json(
                    &mut stream,
                    serde_json::json!({
                        "format": "mhsp",
                        "sha256": mhsp_sha_c,
                        "n_pos": 8,
                        "prefix_token_sha256": mhsp_psha_c,
                        "reusable_prefix_sha256": reusable_sha,
                        "mhsp_b64": b64_encode(&mhsp_c),
                    }),
                ),
                // 9 (P1-01 v2): JSON MHSP missing required 'sha256'
                9 => send_json(
                    &mut stream,
                    serde_json::json!({
                        "format": "mhsp",
                        "family": "qwen4",
                        "n_pos": 8,
                        "prefix_token_sha256": mhsp_psha_c,
                        "reusable_prefix_sha256": reusable_sha,
                        "mhsp_b64": b64_encode(&mhsp_c),
                    }),
                ),
                // 10 (P1-01 v2): JSON MHSP missing required 'n_pos'
                10 => send_json(
                    &mut stream,
                    serde_json::json!({
                        "format": "mhsp",
                        "family": "qwen4",
                        "sha256": mhsp_sha_c,
                        "prefix_token_sha256": mhsp_psha_c,
                        "reusable_prefix_sha256": reusable_sha,
                        "mhsp_b64": b64_encode(&mhsp_c),
                    }),
                ),
                // 11 (P1-01 v2): JSON MHSP missing required 'prefix_token_sha256'
                11 => send_json(
                    &mut stream,
                    serde_json::json!({
                        "format": "mhsp",
                        "family": "qwen4",
                        "sha256": mhsp_sha_c,
                        "n_pos": 8,
                        "reusable_prefix_sha256": reusable_sha,
                        "mhsp_b64": b64_encode(&mhsp_c),
                    }),
                ),
                // 12 (P1-03): Hybrid request receiving MKKV bytes -> MUST reject!
                12 => send_json(
                    &mut stream,
                    serde_json::json!({
                        "format": "mkkv_v2",
                        "mongrel_kv_v2_b64": b64_encode(&mkkv_c),
                    }),
                ),
                // 13 (P1-02): Caller set explicit hybrid_expected_prefix_sha256 that differs from envelope
                13 => send_json(
                    &mut stream,
                    serde_json::json!({
                        "format": "mhsp",
                        "family": "qwen4",
                        "sha256": mhsp_sha_c,
                        "n_pos": 8,
                        "prefix_token_sha256": mhsp_psha_c,
                        "reusable_prefix_sha256": reusable_sha,
                        "mhsp_b64": b64_encode(&mhsp_c),
                    }),
                ),
                // 14 (P1-01 v3): evidence_sha256 alone MUST NOT bind a hybrid response!
                14 => send_json(
                    &mut stream,
                    serde_json::json!({
                        "format": "mhsp",
                        "family": "qwen4",
                        "sha256": mhsp_sha_c,
                        "n_pos": 8,
                        "prefix_token_sha256": mhsp_psha_c,
                        "evidence_sha256": req_evidence_sha,
                        "mhsp_b64": b64_encode(&mhsp_c),
                    }),
                ),
                // 15 (P1-01 v3): Valid JSON reusable_prefix_sha256 + contradictory HTTP header
                15 => send_json_with_headers(
                    &mut stream,
                    "X-Mindfall-Reusable-Prefix-Sha256: 0000000000000000000000000000000000000000000000000000000000000000\r\n",
                    serde_json::json!({
                        "format": "mhsp",
                        "family": "qwen4",
                        "sha256": mhsp_sha_c,
                        "n_pos": 8,
                        "prefix_token_sha256": mhsp_psha_c,
                        "reusable_prefix_sha256": reusable_sha,
                        "mhsp_b64": b64_encode(&mhsp_c),
                    }),
                ),
                // 16 (P1-01 v3): Valid JSON prefix_key + contradictory X-Mindfall-Prefix-Key header
                16 => send_json_with_headers(
                    &mut stream,
                    "X-Mindfall-Prefix-Key: 1111111111111111111111111111111111111111111111111111111111111111\r\n",
                    serde_json::json!({
                        "format": "mhsp",
                        "family": "qwen4",
                        "sha256": mhsp_sha_c,
                        "n_pos": 8,
                        "prefix_token_sha256": mhsp_psha_c,
                        "prefix_key": req_prefix_key,
                        "mhsp_b64": b64_encode(&mhsp_c),
                    }),
                ),
                // 17 (P2-01 v3): Empty/whitespace hybrid header alongside valid JSON must reject!
                17 => send_json_with_headers(
                    &mut stream,
                    "X-TriPi-Hybrid-Family:    \r\n",
                    serde_json::json!({
                        "format": "mhsp",
                        "family": "qwen4",
                        "sha256": mhsp_sha_c,
                        "n_pos": 8,
                        "prefix_token_sha256": mhsp_psha_c,
                        "reusable_prefix_sha256": reusable_sha,
                        "mhsp_b64": b64_encode(&mhsp_c),
                    }),
                ),
                // 18 (P2-01 v3): Conflicting duplicate string headers must reject!
                18 => send_json_with_headers(
                    &mut stream,
                    "X-TriPi-Hybrid-Family: qwen4\r\nX-TriPi-Hybrid-Family: cascade\r\n",
                    serde_json::json!({
                        "format": "mhsp",
                        "family": "qwen4",
                        "sha256": mhsp_sha_c,
                        "n_pos": 8,
                        "prefix_token_sha256": mhsp_psha_c,
                        "reusable_prefix_sha256": reusable_sha,
                        "mhsp_b64": b64_encode(&mhsp_c),
                    }),
                ),
                // 19 (P2-01 v3): Explicit JSON null for family alongside valid header must reject!
                19 => send_json_with_headers(
                    &mut stream,
                    "X-TriPi-Hybrid-Family: qwen4\r\n",
                    serde_json::json!({
                        "format": "mhsp",
                        "family": serde_json::Value::Null,
                        "sha256": mhsp_sha_c,
                        "n_pos": 8,
                        "prefix_token_sha256": mhsp_psha_c,
                        "reusable_prefix_sha256": reusable_sha,
                        "mhsp_b64": b64_encode(&mhsp_c),
                    }),
                ),
                // 20 (P2-01 v3): Explicit JSON null for sha256 alongside valid header must reject!
                20 => send_json_with_headers(
                    &mut stream,
                    &format!("X-TriPi-Hybrid-Sha256: {mhsp_sha_c}\r\n"),
                    serde_json::json!({
                        "format": "mhsp",
                        "family": "qwen4",
                        "sha256": serde_json::Value::Null,
                        "n_pos": 8,
                        "prefix_token_sha256": mhsp_psha_c,
                        "reusable_prefix_sha256": reusable_sha,
                        "mhsp_b64": b64_encode(&mhsp_c),
                    }),
                ),
                // 21 (P2-01 v3): Explicit JSON null for prefix_token_sha256 alongside valid header must reject!
                21 => send_json_with_headers(
                    &mut stream,
                    &format!("X-TriPi-Hybrid-Prefix-Sha256: {mhsp_psha_c}\r\n"),
                    serde_json::json!({
                        "format": "mhsp",
                        "family": "qwen4",
                        "sha256": mhsp_sha_c,
                        "n_pos": 8,
                        "prefix_token_sha256": serde_json::Value::Null,
                        "reusable_prefix_sha256": reusable_sha,
                        "mhsp_b64": b64_encode(&mhsp_c),
                    }),
                ),
                // 22 (P2-01 v3): Contradictory JSON page_ref vs X-Mindfall-Page-Ref header
                22 => send_json_with_headers(
                    &mut stream,
                    "X-Mindfall-Page-Ref: hdr_ref_other\r\n",
                    serde_json::json!({
                        "format": "mhsp",
                        "page_ref": "json_ref_one",
                        "family": "qwen4",
                        "sha256": mhsp_sha_c,
                        "n_pos": 8,
                        "prefix_token_sha256": mhsp_psha_c,
                        "reusable_prefix_sha256": reusable_sha,
                        "mhsp_b64": b64_encode(&mhsp_c),
                    }),
                ),
                // 23 (P1-01 v3 positive control): Valid mixed JSON + matching HTTP headers succeeds!
                _ => send_json_with_headers(
                    &mut stream,
                    &format!(
                        "X-Mindfall-Page-Ref: mhsp_mixed_ok\r\nX-TriPi-Hybrid-Family: qwen4\r\nX-TriPi-Hybrid-Sha256: {mhsp_sha_c}\r\nX-TriPi-Hybrid-N-Pos: 8\r\nX-TriPi-Hybrid-Prefix-Sha256: {mhsp_psha_c}\r\nX-Mindfall-Prefix-Key: {req_prefix_key}\r\nX-Mindfall-Reusable-Prefix-Sha256: {reusable_sha}\r\nX-Mindfall-Evidence-Sha256: {req_evidence_sha}\r\n"
                    ),
                    serde_json::json!({
                        "format": "mhsp",
                        "page_ref": "mhsp_mixed_ok",
                        "family": "qwen4",
                        "sha256": mhsp_sha_c,
                        "n_pos": 8,
                        "prefix_token_sha256": mhsp_psha_c,
                        "prefix_key": req_prefix_key,
                        "reusable_prefix_sha256": reusable_sha,
                        "evidence_sha256": req_evidence_sha,
                        "mhsp_b64": b64_encode(&mhsp_c),
                    }),
                ),
            }
        }
    });

    let compiler = HttpPageCompiler::from_url(
        &format!("http://{addr}/v1/mongrelkv/compile"),
        Duration::from_secs(5),
        HYBRID_TOK_FP_HEX,
        HYBRID_MODEL_FP_HEX,
        None,
        None,
    )
    .unwrap();
    let rec = MemoryRecord {
        id: 10,
        tenant_id: 1,
        repo_id: 1,
        state: "active".into(),
        memory_kind: "code_chunk".into(),
        origin_lineage_id: 10,
        symbol_path: "hyb::p102".into(),
        content: "strict prefix binding payload".into(),
        valid_from_ts: 100,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: 100,
        superseded_by: None,
        trust_ring: mindfall::store::MemoryTrustRing::UserAsserted,
    };
    let req_base = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        1,
        1,
        &[rec],
        Some(HYBRID_MODEL_FP_HEX.into()),
        Some(HYBRID_TOK_FP_HEX.into()),
        Some(HYBRID_ZERO_ADAPTER_HEX.into()),
    )
    .unwrap();
    let req_hybrid = req_base
        .clone()
        .with_hybrid_context(
            HybridFamily::Qwen4,
            Some("sys".into()),
            sha256_bytes_hex(b"sys"),
            "␟MINDFALL-SPLIT␟".into(),
            Some("q".into()),
            Some(sha256_bytes_hex(b"q")),
            Some("packed".into()),
            Some(4096),
        )
        .unwrap();

    let expected_substrings = [
        (0, "X-Mindfall-Reusable-Prefix-Sha256"),
        (1, "X-TriPi-Hybrid-Sha256"),
        (2, "not cryptographically bound"),
        (3, "contradictory payload fields"),
        (4, "incompatible wire magic"),
        (5, "incompatible wire magic"),
        (6, "'format' field must be a string"),
        (7, "adapter_fingerprint"),
        (8, "missing required 'family'"),
        (9, "missing required 'sha256'"),
        (10, "missing required 'n_pos'"),
        (11, "missing required 'prefix_token_sha256'"),
    ];
    for (case, needle) in expected_substrings {
        let err = compiler
            .compile_page(&req_base)
            .expect_err(&format!("case {case} must fail closed"))
            .to_string();
        assert!(
            err.contains(needle),
            "case {case} expected error containing '{needle}', got: {err}"
        );
    }
    // Case 12: hybrid request receiving MKKV must fail closed with exact mismatch error
    let err12 = compiler
        .compile_page(&req_hybrid)
        .expect_err("hybrid request receiving MKKV must fail closed")
        .to_string();
    assert!(
        err12.contains("received MongrelKV v2 (MKKV) artifact for hybrid-state"),
        "unexpected error for case 12: {err12}"
    );
    // Case 13: explicit hybrid_expected_prefix_sha256 mismatch must fail closed
    let req_wrong_exp = req_hybrid
        .clone()
        .with_expected_hybrid_prefix_sha256(Some(
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".into(),
        ))
        .unwrap();
    let err13 = compiler
        .compile_page(&req_wrong_exp)
        .expect_err("mismatched hybrid_expected_prefix_sha256 must fail closed")
        .to_string();
    assert!(
        err13.contains("prefix_token_sha256"),
        "unexpected error for case 13: {err13}"
    );

    // Cases 14..22 (P1-01 & P2-01 v3): evidence_sha256-only binding, mixed JSON+contradictory
    // header, empty/whitespace header, conflicting duplicate headers, explicit JSON null
    // metadata, and contradictory page_ref must ALL fail closed!
    let extra_reject_cases = [
        (14, "not cryptographically bound"),
        (15, "X-Mindfall-Reusable-Prefix-Sha256"),
        (16, "X-Mindfall-Prefix-Key"),
        (17, "must not be empty"),
        (18, "conflicting duplicate HTTP header"),
        (19, "field 'family' must be a non-empty string"),
        (20, "field 'sha256' must be a non-empty string"),
        (21, "field 'prefix_token_sha256' must be a non-empty string"),
        (22, "disagrees with X-Mindfall-Page-Ref"),
    ];
    for (case, needle) in extra_reject_cases {
        let err = compiler
            .compile_page(&req_hybrid)
            .expect_err(&format!("case {case} must fail closed"))
            .to_string();
        assert!(
            err.contains(needle),
            "case {case} expected error containing '{needle}', got: {err}"
        );
    }

    // Case 23 (positive control): matching mixed JSON + HTTP headers succeeds cleanly.
    let ok_art = compiler
        .compile_page(&req_hybrid)
        .expect("matching mixed JSON + HTTP headers must succeed");
    assert_eq!(ok_art.page_ref, "mhsp_mixed_ok");
    assert_eq!(ok_art.format, CompiledPageFormat::Mhsp);

    // P1-01 v3 prefix_key completeness: distinct packed_evidence MUST produce distinct
    // prefix_key AND reusable_hybrid_prefix_sha256 even with identical evidence_items/prompt/sep!
    let req_hybrid_other_pack = req_base
        .with_hybrid_context(
            HybridFamily::Qwen4,
            Some("sys".into()),
            sha256_bytes_hex(b"sys"),
            "␟MINDFALL-SPLIT␟".into(),
            Some("q".into()),
            Some(sha256_bytes_hex(b"q")),
            Some("packed_variant_two".into()),
            Some(4096),
        )
        .unwrap();
    assert_ne!(
        req_hybrid.prefix_key, req_hybrid_other_pack.prefix_key,
        "distinct packed_evidence must yield distinct hybrid prefix_key"
    );
    assert_ne!(
        req_hybrid.reusable_hybrid_prefix_sha256(),
        req_hybrid_other_pack.reusable_hybrid_prefix_sha256(),
    );

    srv.join().unwrap();
}

#[test]
fn milestone_a_p1_04_hybrid_confirmation_ignores_mongrel_kv_injected_and_eager_false_is_denied() {
    // Part A: Hybrid restore response with ONLY `mongrel_kv_injected: true` (no
    // `hybrid_state_restored`) must report `Unknown`, NEVER `Confirmed`.
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path().join("db"), 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    insert_mem(
        &store,
        &embedder,
        1,
        1,
        1,
        "hyb::p104",
        "cobalt beacon port 9473 hybrid confirmation test",
        1_000,
    );

    let contract_path = dir.path().join("qwen4_contract.json");
    let contract_json = serde_json::json!({
        "family": "qwen4",
        "arch": "qwen4exp",
        "tripi_version": "1.16.2",
        "gguf_sha256": "gguf-sha",
        "tokenizer_sha256": "tok-sha",
        "renderer": "recorded-live",
        "use_jinja": false,
        "enable_thinking": false,
        "reasoning_effort": null,
        "separator": "␟MINDFALL-SPLIT␟",
        "model_fingerprint": HYBRID_MODEL_FP_HEX,
        "tokenizer_fingerprint": HYBRID_TOK_FP_HEX,
        "tripi_model_fp": "tripi-qwen4-fp",
        "max_hybrid_page_bytes": 8 * 1024 * 1024,
        "renderer_digest": "digest-qwen4-p104",
        "user_content_verbatim": true,
        "add_special": false,
        "add_generation_prompt": true,
        "system_prompt": "You are a concise assistant.",
        "stop": ["</mem_query>", "<|im_end|>"],
        "assistant_prefix_utf8": "<|im_start|>assistant\n",
        "assistant_prefix_sha256": "prefix-sha",
        "continuation_sha256": "continuation-sha",
        "prompt_matrix": [
            {"name": "user_thinking_off", "sha256": "a", "utf8_path": "/tmp/a.txt"},
            {"name": "assistant_prefill", "sha256": "b", "utf8_path": "/tmp/b.txt"}
        ]
    });
    std::fs::write(
        &contract_path,
        serde_json::to_vec_pretty(&contract_json).unwrap(),
    )
    .unwrap();
    let contract = FamilyContract::load(&contract_path).unwrap();

    // Pre-publish valid Qwen4 MHSP page matching the turn
    let page_store = Arc::new(MemoryPageStore::open(dir.path().join("pages")).unwrap());
    let mhsp_v2 = make_valid_mhsp_v2_bytes(8, 4096);
    let rec = store.get_memory(1).unwrap().unwrap();
    let req = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        1,
        1,
        &[rec],
        Some(HYBRID_MODEL_FP_HEX.into()),
        Some(HYBRID_TOK_FP_HEX.into()),
        Some(HYBRID_ZERO_ADAPTER_HEX.into()),
    )
    .unwrap()
    .with_hybrid_context(
        HybridFamily::Qwen4,
        Some("You are a concise assistant.".into()),
        sha256_bytes_hex(b"You are a concise assistant."),
        "␟MINDFALL-SPLIT␟".into(),
        Some("q".into()),
        Some(sha256_bytes_hex(b"q")),
        Some("packed".into()),
        Some(4096),
    )
    .unwrap();
    let art = CompiledPageArtifact::from_hybrid_state(
        &req,
        "hs_qwen4_p104",
        mhsp_v2,
        Some(HYBRID_TOK_FP_HEX),
        Some(HYBRID_MODEL_FP_HEX),
        Some(HYBRID_ZERO_ADAPTER_HEX),
        None,
    )
    .unwrap();
    page_store
        .stage_and_publish(&art.manifest, &art.payload)
        .unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        for _ in 0..8 {
            let (mut stream, _) = match listener.accept() {
                Ok(s) => s,
                Err(_) => break,
            };
            let (first, head, body) = read_http_request(&mut stream);
            if first.starts_with("GET /health") {
                let resp = serde_json::json!({
                    "status": "ok",
                    "model": "qwen4-test",
                    "arch": "qwen4exp",
                    "supports_assistant_prefill": true,
                    "supports_qwen4_hybrid_state": true,
                    "supports_cascade_hybrid_state": false,
                    "supports_mongrel_kv_v2": false,
                    "supports_mongrel_kv_page_cache": false
                })
                .to_string();
                let raw = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                    resp.len()
                );
                let _ = stream.write_all(raw.as_bytes());
            } else if first.starts_with("POST /v1/hybridstate/qwen4/load") {
                let handle = head
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.trim()
                            .eq_ignore_ascii_case("x-tripi-hybrid-handle")
                            .then(|| v.trim().to_string())
                    })
                    .unwrap();
                let resp = serde_json::json!({
                    "stored": true,
                    "page_handle": handle,
                    "sha256": sha256_bytes_hex(&body),
                    "n_pos": 8
                })
                .to_string();
                let raw = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                    resp.len()
                );
                let _ = stream.write_all(raw.as_bytes());
            } else if first.starts_with("POST /v1/chat/completions") {
                // Return ONLY `mongrel_kv_injected: true` (no `hybrid_state_restored`)!
                let resp = serde_json::json!({
                    "choices": [{"message": {"content": "Port 9473 [mem:1]."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 5},
                    "tripi_stats": {"renderer_digest": "digest-qwen4-p104", "prompt_sha256": "p1"},
                    "mongrel_kv_injected": true
                })
                .to_string();
                let raw = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                    resp.len()
                );
                let _ = stream.write_all(raw.as_bytes());
            } else if first.starts_with("DELETE ") {
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                );
                break;
            }
        }
    });

    let backend = TriPiBackend::new(TriPiConfig {
        mode: TriPiMode::Server {
            host: addr.ip().to_string(),
            port: addr.port(),
            model_name: "qwen4-test".into(),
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
        effective_context_window: Some(4096),
        extra_cli_args: Vec::new(),
    })
    .with_family_contract(Some(contract));

    let mut rt = MindfallRuntime::new(
        Arc::clone(&store),
        backend,
        Some(Arc::clone(&embedder) as Arc<dyn EmbeddingProvider>),
        RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 2_000,
            ..Default::default()
        },
    )
    .with_kv_page_store(Some(page_store));

    let out = rt
        .run_turn_with_hybrid_routing("cobalt beacon port 9473")
        .unwrap();
    assert_eq!(
        out.backend_injection_confirmation,
        BackendInjectionConfirmation::Unknown,
        "mongrel_kv_injected:true must NEVER confirm a hybrid-state restore"
    );
    assert_eq!(out.execution_route, None);
    srv.join().unwrap();

    // Part B: Eager MKKV backend returning `inject_mongrel_kv_page -> Ok(false)` must report
    // `Denied` rather than `NotAttempted`.
    struct RejectingKvBackend {
        inner: ConfigurableKvBackend,
    }
    impl LlamaBackend for RejectingKvBackend {
        fn tokenize(&self, text: &str, add_special: bool) -> mindfall::Result<Vec<LlamaToken>> {
            self.inner.tokenize(text, add_special)
        }
        fn detokenize(&self, token: LlamaToken) -> mindfall::Result<String> {
            self.inner.detokenize(token)
        }
        fn ingest_tokens(&mut self, tokens: &[LlamaToken]) -> mindfall::Result<()> {
            self.inner.ingest_tokens(tokens)
        }
        fn sample_next_token(&mut self) -> mindfall::Result<Option<LlamaToken>> {
            self.inner.sample_next_token()
        }
        fn kv_position(&self) -> usize {
            self.inner.kv_position()
        }
        fn reset_kv(&mut self) -> mindfall::Result<()> {
            self.inner.reset_kv()
        }
        fn supports_mongrel_kv_v2(&self) -> bool {
            true
        }
        fn inject_mongrel_kv_page(&mut self, _page: &PreparedKvPage) -> mindfall::Result<bool> {
            Ok(false)
        }
    }
    let mkkv_dir = MemoryPageStore::open(dir.path().join("mkkv_pages")).unwrap();
    let blob = make_mkkv_v2_blob(2);
    publish_mkkv_page(&mkkv_dir, "p_rej", 1, vec![1], 1_000, &blob);
    let sess = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget::default(),
        128,
        1_000_000.0,
    )));
    let mut rt_rej = MindfallRuntime::new(
        store,
        RejectingKvBackend {
            inner: ConfigurableKvBackend::new(vec!["Fallback answer."], None),
        },
        Some(embedder),
        RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 2_000,
            ..Default::default()
        },
    )
    .with_kv_page_session(Some(sess))
    .with_kv_page_store(Some(Arc::new(mkkv_dir)))
    .with_kv_page_ref(Some("p_rej".into()));
    let out_rej = rt_rej.run_turn("cobalt beacon port 9473").unwrap();
    assert_eq!(
        out_rej.backend_injection_confirmation,
        BackendInjectionConfirmation::Denied,
        "eager inject_mongrel_kv_page -> Ok(false) must surface as Denied, not NotAttempted"
    );
}

#[test]
fn milestone_a_p1_05_oversized_manifest_rejected_before_writing_any_files() {
    let dir = tempfile::tempdir().unwrap();
    let page_store = MemoryPageStore::open(dir.path().join("pages")).unwrap();
    let lat = make_mkkv_v2_blob(2);
    let raw = b"tiny payload".to_vec();
    let mut manifest = MemoryPageManifest {
        memory_id: 1,
        revision_id: 1,
        parent_id: None,
        lineage_id: 1,
        principal_scope: (1, 1),
        policy_generation: 1,
        transaction_generation: 1,
        valid_from_ts: 1_000,
        valid_to_ts: VALID_OPEN_END,
        content_hash: sha256_bytes_hex(&raw),
        source_byte_ranges: vec![(0, raw.len())],
        tokenizer_fingerprint: TOK_FP.into(),
        token_ids: Vec::new(),
        byte_token_map: Vec::new(),
        embedder_fingerprint: String::new(),
        representation_kind: "mongrel_kv".into(),
        model_fingerprint: MODEL_FP.into(),
        adapter_fingerprint: None,
        layer_set: MongrelKvScope::Fa5To23GlobalOnly.layer_ids().to_vec(),
        shape: vec![4, 2, 1],
        dtype: "mixed_v2".into(),
        quantization: "mixed_v2".into(),
        position_contract: "x".repeat(mindfall::memory_page::MAX_MANIFEST_BYTES + 1024),
        payload_reference: "p_oversized".into(),
        checksum: compute_combined_checksum(&raw, Some(&lat)),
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
        captured_token_origin: Some(0),
        media_digest: None,
        mrope_delta: None,
        mrope_sec: None,
        next_image_idx: None,
        mmproj_fingerprint: None,
    };
    let res = page_store.stage_and_publish(
        &manifest,
        &PagePayload {
            raw_bytes: raw.clone(),
            latent_blob: Some(lat.clone()),
        },
    );
    assert!(res.is_err(), "oversized manifest must fail closed");
    assert!(
        !page_store.root().join("p_oversized.raw").exists()
            && !page_store.root().join("p_oversized.lat").exists()
            && !page_store.root().join("p_oversized.manifest.json").exists(),
        "no files may be written to disk when manifest exceeds MAX_MANIFEST_BYTES"
    );
    manifest.position_contract = "zero_based_v1".into();
    assert!(page_store
        .stage_and_publish(
            &manifest,
            &PagePayload {
                raw_bytes: raw,
                latent_blob: Some(lat),
            },
        )
        .is_ok());
}

#[test]
fn milestone_a_p2_01_p2_02_p2_04_completed_recovery_identity_check_and_raced_publish_quarantine() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path().join("db"), 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    insert_mem(&store, &embedder, 1, 1, 1, "m::1", "payload one", 1_000);
    let rec = store.get_memory(1).unwrap().unwrap();
    let page_store = Arc::new(MemoryPageStore::open(dir.path().join("pages")).unwrap());

    // P2-01: After successful publish + deletion of manifest on disk, same-epoch enqueue MUST
    // NOT stay stuck returning `Deduped` — it must recover and recompile!
    struct StaticMkkvCompiler {
        page_ref: String,
        calls: Arc<AtomicUsize>,
    }
    impl PageCompiler for StaticMkkvCompiler {
        fn compile_page(
            &self,
            req: &AsyncPageCompileRequest,
        ) -> mindfall::Result<CompiledPageArtifact> {
            self.calls.fetch_add(1, Ordering::AcqRel);
            CompiledPageArtifact::from_mongrel_kv_v2(
                req,
                self.page_ref.clone(),
                make_mkkv_v2_blob(2),
                TOK_FP,
                MODEL_FP,
                None,
                "zero_based_v1",
                None,
            )
        }
    }
    let calls = Arc::new(AtomicUsize::new(0));
    let sched = AsyncPageCompileScheduler::new(
        AsyncPageCompileConfig {
            enabled: true,
            ..Default::default()
        },
        Arc::new(StaticMkkvCompiler {
            page_ref: "p_recover_1".into(),
            calls: Arc::clone(&calls),
        }),
        Some(Arc::clone(&store)),
        Some(Arc::clone(&page_store)),
        None,
    )
    .unwrap();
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
    assert_eq!(
        sched.enqueue(req.clone()),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    assert!(sched.wait_for_idle(Duration::from_secs(3)));
    assert_eq!(calls.load(Ordering::Acquire), 1);
    assert_eq!(
        sched.enqueue(req.clone()),
        AsyncCompileEnqueueOutcome::Deduped
    );

    // Simulate artifact removal on disk -> next enqueue must recover instead of Deduped!
    std::fs::remove_file(page_store.root().join("p_recover_1.manifest.json")).unwrap();
    std::fs::remove_file(page_store.root().join("p_recover_1.raw")).unwrap();
    std::fs::remove_file(page_store.root().join("p_recover_1.lat")).unwrap();
    assert_eq!(
        sched.enqueue(req.clone()),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    assert!(sched.wait_for_idle(Duration::from_secs(3)));
    assert_eq!(calls.load(Ordering::Acquire), 2);
    assert!(page_store.manifest_exists("p_recover_1"));

    // Simulate corrupt/unreadable manifest STILL PRESENT on disk (P2-03 v3): next enqueue
    // MUST invalidate the completed entry, safely quarantine the corrupt manifest under the
    // page-store lock, and automatically republish a verified readable page with ZERO manual
    // file deletion!
    let prev_completed = sched.telemetry().completed;
    let prev_failed_corrupt = sched.telemetry().failed;
    std::fs::write(
        page_store.root().join("p_recover_1.manifest.json"),
        b"{not valid json",
    )
    .unwrap();
    assert!(page_store.manifest_exists("p_recover_1"));
    assert!(page_store.read_manifest("p_recover_1").is_err());
    assert_eq!(
        sched.enqueue(req.clone()),
        AsyncCompileEnqueueOutcome::Enqueued,
        "corrupt unreadable manifest still on disk must invalidate completed_keys"
    );
    assert!(sched.wait_for_idle(Duration::from_secs(3)));
    assert_eq!(calls.load(Ordering::Acquire), 3);
    assert_eq!(
        sched.telemetry().completed,
        prev_completed + 1,
        "corrupt manifest auto-recovery must complete publication without manual file deletion"
    );
    assert_eq!(
        sched.telemetry().failed,
        prev_failed_corrupt,
        "corrupt manifest auto-recovery must not fail: {:?}",
        sched.last_error()
    );
    assert!(
        page_store
            .load_verified(
                "p_recover_1",
                TOK_FP,
                MODEL_FP,
                mindfall::memory_page::PageTransport::Latent
            )
            .is_ok(),
        "recovered manifest and latent blob must verify cleanly on disk"
    );
    // Subsequent enqueue for the recovered page now dedups cleanly again!
    assert_eq!(
        sched.enqueue(req.clone()),
        AsyncCompileEnqueueOutcome::Deduped
    );

    // P2-03 v4 (a): Parseable VALID JSON manifest with corrupted `content_hash` MUST NOT remain
    // `Deduped` forever and MUST auto-quarantine + republish verified files with ZERO manual deletion!
    {
        let prev_completed_json = sched.telemetry().completed;
        let prev_failed_json = sched.telemetry().failed;
        let man_path = page_store.root().join("p_recover_1.manifest.json");
        let mut man_val: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&man_path).unwrap()).unwrap();
        man_val["content_hash"] = serde_json::Value::String(
            "0000000000000000000000000000000000000000000000000000000000000000".into(),
        );
        std::fs::write(&man_path, serde_json::to_vec_pretty(&man_val).unwrap()).unwrap();
        assert!(
            page_store.read_manifest("p_recover_1").is_ok(),
            "precondition: manifest must still be syntactically valid JSON"
        );
        assert_eq!(
            sched.enqueue(req.clone()),
            AsyncCompileEnqueueOutcome::Enqueued,
            "parseable manifest with corrupted content_hash must NOT stay Deduped"
        );
        assert!(sched.wait_for_idle(Duration::from_secs(3)));
        assert_eq!(calls.load(Ordering::Acquire), 4);
        assert_eq!(sched.telemetry().completed, prev_completed_json + 1);
        assert_eq!(
            sched.telemetry().failed,
            prev_failed_json,
            "damaged content_hash auto-recovery must succeed without failure: {:?}",
            sched.last_error()
        );
        assert!(page_store
            .load_verified(
                "p_recover_1",
                TOK_FP,
                MODEL_FP,
                mindfall::memory_page::PageTransport::Latent
            )
            .is_ok());
        assert_eq!(
            sched.enqueue(req.clone()),
            AsyncCompileEnqueueOutcome::Deduped
        );
    }

    // P2-03 v4 (b): Intact manifest JSON with corrupted `.lat` payload bytes on disk MUST NOT
    // remain `Deduped` forever and MUST auto-quarantine + republish verified files!
    {
        let prev_completed_lat = sched.telemetry().completed;
        let prev_failed_lat = sched.telemetry().failed;
        let lat_path = page_store.root().join("p_recover_1.lat");
        let mut lat_bytes = std::fs::read(&lat_path).unwrap();
        assert!(!lat_bytes.is_empty());
        let last_idx = lat_bytes.len() - 1;
        lat_bytes[last_idx] ^= 0xFF;
        std::fs::write(&lat_path, &lat_bytes).unwrap();
        assert!(
            page_store.read_manifest("p_recover_1").is_ok(),
            "precondition: manifest JSON remains untouched and readable"
        );
        assert_eq!(
            sched.enqueue(req.clone()),
            AsyncCompileEnqueueOutcome::Enqueued,
            "corrupted .lat payload must NOT stay Deduped"
        );
        assert!(sched.wait_for_idle(Duration::from_secs(3)));
        assert_eq!(calls.load(Ordering::Acquire), 5);
        assert_eq!(sched.telemetry().completed, prev_completed_lat + 1);
        assert_eq!(
            sched.telemetry().failed,
            prev_failed_lat,
            "corrupted .lat auto-recovery must succeed without failure: {:?}",
            sched.last_error()
        );
        assert!(page_store
            .load_verified(
                "p_recover_1",
                TOK_FP,
                MODEL_FP,
                mindfall::memory_page::PageTransport::Latent
            )
            .is_ok());
        assert_eq!(
            sched.enqueue(req.clone()),
            AsyncCompileEnqueueOutcome::Deduped
        );
    }

    // P2-03 v5 (c): Manifest metadata corruption (`shape: [999, 999, 999]` AND
    // `representation_kind: "raw_text"` with `.lat` present) MUST NOT remain `Deduped` forever
    // and MUST auto-quarantine + republish verified files!
    for (label, mutate_fn, expected_call) in [
        (
            "corrupt shape",
            (|v: &mut serde_json::Value| {
                v["shape"] = serde_json::json!([999, 999, 999]);
            }) as fn(&mut serde_json::Value),
            6usize,
        ),
        (
            "corrupt representation_kind",
            (|v: &mut serde_json::Value| {
                v["representation_kind"] = serde_json::Value::String("raw_text".into());
            }) as fn(&mut serde_json::Value),
            7usize,
        ),
    ] {
        let prev_c = sched.telemetry().completed;
        let prev_f = sched.telemetry().failed;
        let man_path = page_store.root().join("p_recover_1.manifest.json");
        let mut man_val: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&man_path).unwrap()).unwrap();
        mutate_fn(&mut man_val);
        std::fs::write(&man_path, serde_json::to_vec_pretty(&man_val).unwrap()).unwrap();
        assert!(page_store.read_manifest("p_recover_1").is_ok());
        assert_eq!(
            sched.enqueue(req.clone()),
            AsyncCompileEnqueueOutcome::Enqueued,
            "{label} must NOT remain Deduped"
        );
        assert!(sched.wait_for_idle(Duration::from_secs(3)));
        assert_eq!(calls.load(Ordering::Acquire), expected_call);
        assert_eq!(sched.telemetry().completed, prev_c + 1);
        assert_eq!(
            sched.telemetry().failed,
            prev_f,
            "{label} auto-recovery failed: {:?}",
            sched.last_error()
        );
        assert!(page_store
            .load_verified(
                "p_recover_1",
                TOK_FP,
                MODEL_FP,
                mindfall::memory_page::PageTransport::Latent
            )
            .is_ok());
        assert_eq!(
            sched.enqueue(req.clone()),
            AsyncCompileEnqueueOutcome::Deduped
        );
    }

    // P2-02: Same page_ref with different policy_generation MUST fail identity check AND NEVER
    // delete the valid readable manifest on disk (strict immutability preserved)!
    let prev_failed = sched.telemetry().failed;
    let req_pol2 = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        sched.scope_epoch(1, 1),
        2,
        std::slice::from_ref(&rec),
        Some(MODEL_FP.into()),
        Some(TOK_FP.into()),
        None,
    )
    .unwrap();
    assert_eq!(
        sched.enqueue(req_pol2),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    assert!(sched.wait_for_idle(Duration::from_secs(3)));
    assert_eq!(sched.telemetry().failed, prev_failed + 1);
    assert!(sched
        .last_error()
        .unwrap_or_default()
        .contains("identity mismatch"));
    assert_eq!(
        page_store
            .read_manifest("p_recover_1")
            .unwrap()
            .policy_generation,
        1,
        "valid readable manifest must remain untouched on disk after identity mismatch"
    );
    sched.shutdown();

    // P2-03 v2: Independent hybrid identity-field mismatch test (`enable_thinking`: None vs Some(false))!
    let id_store = Arc::new(MemoryPageStore::open(dir.path().join("id_pages")).unwrap());
    let hreq_id = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        1,
        1,
        std::slice::from_ref(&rec),
        Some(HYBRID_MODEL_FP_HEX.into()),
        Some(HYBRID_TOK_FP_HEX.into()),
        Some(HYBRID_ZERO_ADAPTER_HEX.into()),
    )
    .unwrap()
    .with_hybrid_context(
        HybridFamily::Qwen4,
        Some("sys".into()),
        sha256_bytes_hex(b"sys"),
        "␟MINDFALL-SPLIT␟".into(),
        Some("q".into()),
        Some(sha256_bytes_hex(b"q")),
        Some("packed".into()),
        Some(4096),
    )
    .unwrap();
    let mut existing_art = CompiledPageArtifact::from_hybrid_state(
        &hreq_id,
        "hs_qwen4_id_mismatch",
        make_valid_mhsp_v2_bytes(8, 4096),
        Some(HYBRID_TOK_FP_HEX),
        Some(HYBRID_MODEL_FP_HEX),
        Some(HYBRID_ZERO_ADAPTER_HEX),
        None,
    )
    .unwrap();
    // Existing page on disk has `enable_thinking: None` (valid composite schema, ineligible for serving).
    existing_art.manifest.enable_thinking = None;
    id_store
        .stage_and_publish(&existing_art.manifest, &existing_art.payload)
        .unwrap();
    struct FixedHybridCompiler(String);
    impl PageCompiler for FixedHybridCompiler {
        fn compile_page(
            &self,
            req: &AsyncPageCompileRequest,
        ) -> mindfall::Result<CompiledPageArtifact> {
            CompiledPageArtifact::from_hybrid_state(
                req,
                self.0.clone(),
                make_valid_mhsp_v2_bytes(8, 4096),
                Some(HYBRID_TOK_FP_HEX),
                Some(HYBRID_MODEL_FP_HEX),
                Some(HYBRID_ZERO_ADAPTER_HEX),
                None,
            )
        }
    }
    let id_sched = AsyncPageCompileScheduler::new(
        AsyncPageCompileConfig {
            enabled: true,
            ..Default::default()
        },
        Arc::new(FixedHybridCompiler("hs_qwen4_id_mismatch".into())),
        Some(Arc::clone(&store)),
        Some(Arc::clone(&id_store)),
        None,
    )
    .unwrap();
    let mut hreq_id_live = hreq_id.clone();
    hreq_id_live.scope_epoch = id_sched.scope_epoch(1, 1);
    assert_eq!(
        id_sched.enqueue(hreq_id_live),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    assert!(id_sched.wait_for_idle(Duration::from_secs(3)));
    assert_eq!(id_sched.telemetry().failed, 1);
    assert!(
        id_sched
            .last_error()
            .unwrap_or_default()
            .contains("identity mismatch"),
        "enable_thinking None vs Some(false) must reject idempotent reuse: {:?}",
        id_sched.last_error()
    );
    id_sched.shutdown();

    // P2-04 & P2-05 (a): True publication-boundary race test!
    // Synchronize AFTER `stage_and_publish()` writes all 3 files to disk, bump epoch inside the
    // post-publish hook, and assert all 3 files (.manifest.json, .raw, .lat) are quarantined!
    let race_store = Arc::new(MemoryPageStore::open(dir.path().join("race_pages")).unwrap());
    let race_sched = Arc::new(
        AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                ..Default::default()
            },
            Arc::new(FixedHybridCompiler("hs_qwen4_raced".into())),
            Some(Arc::clone(&store)),
            Some(Arc::clone(&race_store)),
            None,
        )
        .unwrap(),
    );
    let saw_published = Arc::new(AtomicUsize::new(0));
    let saw_published_c = Arc::clone(&saw_published);
    let race_store_c = Arc::clone(&race_store);
    let race_sched_w = Arc::downgrade(&race_sched);
    race_sched.set_after_publish_hook(Some(Arc::new(move |pref: &str| {
        assert!(race_store_c
            .root()
            .join(format!("{pref}.manifest.json"))
            .is_file());
        assert!(race_store_c.root().join(format!("{pref}.raw")).is_file());
        assert!(race_store_c.root().join(format!("{pref}.lat")).is_file());
        saw_published_c.fetch_add(1, Ordering::AcqRel);
        if let Some(sched) = race_sched_w.upgrade() {
            sched.bump_scope_epoch(1, 1);
        }
    })));
    let mut hreq_race = hreq_id.clone();
    hreq_race.scope_epoch = race_sched.scope_epoch(1, 1);
    assert_eq!(
        race_sched.enqueue(hreq_race),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    assert!(race_sched.wait_for_idle(Duration::from_secs(3)));
    race_sched.set_after_publish_hook(None);
    assert_eq!(
        saw_published.load(Ordering::Acquire),
        1,
        "precondition: stage_and_publish must actually have written all 3 files before epoch bump"
    );
    let race_tel = race_sched.telemetry();
    assert_eq!(race_tel.discarded_stale_epoch, 1);
    assert_eq!(race_tel.quarantine_failures, 0);
    assert_eq!(race_tel.failed, 0);
    for ext in ["manifest.json", "raw", "lat"] {
        assert!(
            !race_store
                .root()
                .join(format!("hs_qwen4_raced.{ext}"))
                .exists(),
            "post-publish quarantine must delete hs_qwen4_raced.{ext}"
        );
    }
    race_sched.shutdown();

    // P2-04 (b): Deterministic quarantine cleanup failure must be preserved in telemetry & last_error!
    // Uses a deterministic release channel (no fixed sleep) + Weak scheduler ref (no Arc cycle).
    let qfail_store = Arc::new(MemoryPageStore::open(dir.path().join("qfail_pages")).unwrap());
    let qfail_sched = Arc::new(
        AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                ..Default::default()
            },
            Arc::new(FixedHybridCompiler("hs_qwen4_qfail".into())),
            Some(Arc::clone(&store)),
            Some(Arc::clone(&qfail_store)),
            None,
        )
        .unwrap(),
    );
    let qfail_store_c = Arc::clone(&qfail_store);
    let qfail_sched_w = Arc::downgrade(&qfail_sched);
    let (tx_release, rx_release) = std::sync::mpsc::channel::<()>();
    let rx_release = Arc::new(Mutex::new(Some(rx_release)));
    let lock_holder: Arc<Mutex<Option<thread::JoinHandle<()>>>> = Arc::new(Mutex::new(None));
    let lock_holder_c = Arc::clone(&lock_holder);
    qfail_sched.set_after_publish_hook(Some(Arc::new(move |_pref: &str| {
        if let Some(sched) = qfail_sched_w.upgrade() {
            sched.bump_scope_epoch(1, 1);
        }
        let lock_path = qfail_store_c.root().join("_mindfall_pages.lock");
        let (tx_locked, rx_locked) = std::sync::mpsc::channel::<()>();
        let rx_rel = rx_release.lock().unwrap().take().expect("hook runs once");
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
            let _ = rx_rel.recv_timeout(Duration::from_secs(10));
            drop(f);
        });
        rx_locked
            .recv_timeout(Duration::from_secs(2))
            .expect("lock holder must acquire exclusive lock before hook returns");
        *lock_holder_c.lock().unwrap() = Some(h);
    })));
    let mut hreq_qfail = hreq_id.clone();
    hreq_qfail.scope_epoch = qfail_sched.scope_epoch(1, 1);
    assert_eq!(
        qfail_sched.enqueue(hreq_qfail),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    assert!(qfail_sched.wait_for_idle(Duration::from_secs(5)));
    qfail_sched.set_after_publish_hook(None);
    let _ = tx_release.send(());
    if let Some(h) = lock_holder.lock().unwrap().take() {
        h.join().unwrap();
    }
    let qf_tel = qfail_sched.telemetry();
    assert_eq!(qf_tel.discarded_stale_epoch, 1);
    assert_eq!(
        qf_tel.quarantine_failures, 1,
        "quarantine cleanup failure must increment quarantine_failures"
    );
    assert_eq!(qf_tel.failed, 1);
    assert!(
        qfail_sched
            .last_error()
            .unwrap_or_default()
            .contains("quarantine cleanup failed"),
        "unexpected last_error: {:?}",
        qfail_sched.last_error()
    );
    qfail_sched.shutdown();

    // P2-04 (c): Panicking after_publish_hook must NOT kill worker, bypass quarantine, or wedge
    // scheduler non-idle; worker must remain healthy for subsequent jobs!
    let panic_store = Arc::new(MemoryPageStore::open(dir.path().join("panic_pages")).unwrap());
    let panic_counter = Arc::new(AtomicUsize::new(0));
    struct SeqHybridCompiler(Arc<AtomicUsize>);
    impl PageCompiler for SeqHybridCompiler {
        fn compile_page(
            &self,
            req: &AsyncPageCompileRequest,
        ) -> mindfall::Result<CompiledPageArtifact> {
            let n = self.0.fetch_add(1, Ordering::AcqRel) + 1;
            CompiledPageArtifact::from_hybrid_state(
                req,
                format!("hs_qwen4_panic_{n}"),
                make_valid_mhsp_v2_bytes(8, 4096),
                Some(HYBRID_TOK_FP_HEX),
                Some(HYBRID_MODEL_FP_HEX),
                Some(HYBRID_ZERO_ADAPTER_HEX),
                None,
            )
        }
    }
    let panic_sched = Arc::new(
        AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                ..Default::default()
            },
            Arc::new(SeqHybridCompiler(Arc::clone(&panic_counter))),
            Some(Arc::clone(&store)),
            Some(Arc::clone(&panic_store)),
            None,
        )
        .unwrap(),
    );
    let panic_sched_w = Arc::downgrade(&panic_sched);
    panic_sched.set_after_publish_hook(Some(Arc::new(move |_pref: &str| {
        if let Some(sched) = panic_sched_w.upgrade() {
            sched.bump_scope_epoch(1, 1);
        }
        panic!("simulated hook panic after publish");
    })));
    let mut hreq_p1 = hreq_id.clone();
    hreq_p1.scope_epoch = panic_sched.scope_epoch(1, 1);
    assert_eq!(
        panic_sched.enqueue(hreq_p1),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    assert!(
        panic_sched.wait_for_idle(Duration::from_secs(3)),
        "panicking after_publish_hook must NOT wedge scheduler non-idle"
    );
    assert_eq!(panic_sched.telemetry().discarded_stale_epoch, 1);
    for ext in ["manifest.json", "raw", "lat"] {
        assert!(
            !panic_store
                .root()
                .join(format!("hs_qwen4_panic_1.{ext}"))
                .exists(),
            "raced files must still be quarantined even when hook panics"
        );
    }

    // Also test hook panic WITHOUT epoch bump: must quarantine newly published artifact,
    // record failure, remain idle, and allow a subsequent job to succeed!
    panic_sched.set_after_publish_hook(Some(Arc::new(|_pref: &str| {
        panic!("simulated non-raced hook panic");
    })));
    let mut hreq_p2 = hreq_id.clone();
    hreq_p2.scope_epoch = panic_sched.scope_epoch(1, 1);
    assert_eq!(
        panic_sched.enqueue(hreq_p2),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    assert!(panic_sched.wait_for_idle(Duration::from_secs(3)));
    assert_eq!(panic_sched.telemetry().failed, 1);
    assert!(panic_sched
        .last_error()
        .unwrap_or_default()
        .contains("after_publish_hook panicked"));
    assert!(!panic_store
        .root()
        .join("hs_qwen4_panic_2.manifest.json")
        .exists());

    // Clear hook and confirm the worker thread is still alive and completes job #3 cleanly!
    panic_sched.set_after_publish_hook(None);
    let mut hreq_p3 = hreq_id;
    hreq_p3.scope_epoch = panic_sched.scope_epoch(1, 1);
    assert_eq!(
        panic_sched.enqueue(hreq_p3),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    assert!(panic_sched.wait_for_idle(Duration::from_secs(3)));
    assert_eq!(panic_sched.telemetry().completed, 1);
    assert!(panic_store.manifest_exists("hs_qwen4_panic_3"));
    panic_sched.shutdown();
}

#[test]
fn milestone_a_p2_05_weighted_coverage_beats_raw_count_and_deduplicates_constituents() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path().join("db"), 32).unwrap());
    let insert_sparse = |id: i64, sym: &str, content: &str| {
        store
            .insert_memory(&MemoryInput {
                id,
                tenant_id: 1,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "code_chunk".into(),
                origin_lineage_id: id,
                symbol_path: sym.into(),
                content: content.into(),
                valid_from_ts: 1_000,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 1_000,
                dense_vec: None,
                sparse_terms: encode_boosted_sparse_terms(content, 2.5),
                superseded_by: None,
                trust_ring: mindfall::store::MemoryTrustRing::AssistantDerived,
            })
            .unwrap();
    };
    // 5 records ranked strictly [1, 2, 3, 4, 5] for query "covtoken"
    insert_sparse(
        1,
        "cov::a",
        "covtoken covtoken covtoken covtoken covtoken alpha",
    );
    insert_sparse(2, "cov::b", "covtoken covtoken covtoken covtoken beta");
    insert_sparse(3, "cov::c", "covtoken covtoken covtoken gamma");
    insert_sparse(4, "cov::d", "covtoken covtoken delta");
    insert_sparse(5, "cov::e", "covtoken epsilon");

    let page_store = Arc::new(MemoryPageStore::open(dir.path().join("pages")).unwrap());
    let blob = make_mkkv_v2_blob(2);
    // aaa_cde has higher raw match count (3 matches: C,D,E -> weighted ~783k) and lexically first ref
    publish_mkkv_page(&page_store, "aaa_cde", 3, vec![3, 4, 5], 1_000, &blob);
    // bbb_dup_c tries to inflate score via duplicate constituent IDs [3, 3, 3, 3]
    publish_mkkv_page(&page_store, "bbb_dup_c", 3, vec![3, 3, 3, 3], 1_000, &blob);
    // zzz_ab has fewer matches (2 matches: A,B -> weighted 1,500,000!) and lexically last ref
    publish_mkkv_page(&page_store, "zzz_ab", 1, vec![1, 2], 1_000, &blob);

    let sess = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget::default(),
        128,
        1_000_000.0,
    )));
    let mut rt = MindfallRuntime::new(
        Arc::clone(&store),
        ConfigurableKvBackend::new(vec!["Answer [mem:1]."], Some(true)),
        None,
        RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 2_000,
            default_query_limit: 5,
            kv_max_superpage_pages: 1,
            ..Default::default()
        },
    )
    .with_kv_page_session(Some(sess))
    .with_kv_page_store(Some(page_store));

    let out = rt.run_turn("covtoken").unwrap();
    assert_eq!(
        out.injected_page_ref.as_deref(),
        Some("zzz_ab"),
        "weighted coverage ([A,B]=1.5M) must beat higher raw match count ([C,D,E]=783k)"
    );

    // Independent deduplication test: `[2, 2, 2, 2]` would score 4 * 500k = 2,000,000 WITHOUT
    // dedup (beating `[1, 3]` = 1,333,333), whereas WITH dedup `[2, 2, 2, 2]` scores only 500k!
    let dedup_store = Arc::new(MemoryPageStore::open(dir.path().join("dedup_pages")).unwrap());
    publish_mkkv_page(
        &dedup_store,
        "aaa_dup_b4",
        2,
        vec![2, 2, 2, 2],
        1_000,
        &blob,
    );
    publish_mkkv_page(&dedup_store, "zzz_ac", 1, vec![1, 3], 1_000, &blob);
    let sess2 = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget::default(),
        128,
        1_000_000.0,
    )));
    let mut rt2 = MindfallRuntime::new(
        store,
        ConfigurableKvBackend::new(vec!["Answer [mem:1]."], Some(true)),
        None,
        RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 2_000,
            default_query_limit: 5,
            kv_max_superpage_pages: 1,
            ..Default::default()
        },
    )
    .with_kv_page_session(Some(sess2))
    .with_kv_page_store(Some(dedup_store));
    let out2 = rt2.run_turn("covtoken").unwrap();
    assert_eq!(
        out2.injected_page_ref.as_deref(),
        Some("zzz_ac"),
        "deduplicated [1,3] (1.33M) must beat duplicated [2,2,2,2] (500k deduped vs 2.0M raw)"
    );
}

#[test]
fn milestone_a_p2_03_resource_caps_enforced_before_allocation() {
    // 1. HTTP compiler rejects Content-Length exceeding MAX_HYBRID_PAGE_BYTES upfront BEFORE
    //    reading/allocating the body!
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let _ = read_http_request(&mut stream);
        let huge_len = mindfall::hybrid_state_page::MAX_HYBRID_PAGE_BYTES + 4096;
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {huge_len}\r\nConnection: close\r\n\r\n"
        );
        let _ = stream.write_all(hdr.as_bytes());
    });
    let compiler = HttpPageCompiler::from_url(
        &format!("http://{addr}/v1/mongrelkv/compile"),
        Duration::from_secs(5),
        HYBRID_TOK_FP_HEX,
        HYBRID_MODEL_FP_HEX,
        None,
        None,
    )
    .unwrap();
    let rec = MemoryRecord {
        id: 1,
        tenant_id: 1,
        repo_id: 1,
        state: "active".into(),
        memory_kind: "code_chunk".into(),
        origin_lineage_id: 1,
        symbol_path: "cap::test".into(),
        content: "cap check".into(),
        valid_from_ts: 100,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: 100,
        superseded_by: None,
        trust_ring: mindfall::store::MemoryTrustRing::UserAsserted,
    };
    let hreq = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        1,
        1,
        &[rec],
        Some(HYBRID_MODEL_FP_HEX.into()),
        Some(HYBRID_TOK_FP_HEX.into()),
        Some(HYBRID_ZERO_ADAPTER_HEX.into()),
    )
    .unwrap()
    .with_hybrid_context(
        HybridFamily::Qwen4,
        Some("sys".into()),
        sha256_bytes_hex(b"sys"),
        "␟MINDFALL-SPLIT␟".into(),
        Some("q".into()),
        Some(sha256_bytes_hex(b"q")),
        Some("packed".into()),
        Some(4096),
    )
    .unwrap();
    let err = compiler
        .compile_page(&hreq)
        .expect_err("Content-Length > MAX_HYBRID_PAGE_BYTES must fail upfront")
        .to_string();
    assert!(
        err.contains("Content-Length") && err.contains("exceeds allowed limit"),
        "unexpected error: {err}"
    );
    srv.join().unwrap();

    // 2. MongrelKvPageSession wire-only -> eager FP32 upgrade rejects BEFORE dequantization when
    //    estimated decoded size exceeds `max_decoded_cache_bytes`!
    let dir = tempfile::tempdir().unwrap();
    let page_store = MemoryPageStore::open(dir.path().join("cap_pages")).unwrap();
    let blob = make_mkkv_v2_blob(2);
    publish_mkkv_page(&page_store, "p_cap_upgrade", 1, vec![1], 1_000, &blob);
    let mut sess = MongrelKvPageSession::new(
        WorkingSetBudget {
            max_bytes: 16 * 1024 * 1024,
            max_entries: 16,
        },
        128,
        1_000_000.0,
    )
    // Large enough to admit the compact wire-only entry, smaller than full FP32 expansion!
    .with_max_decoded_cache_bytes(blob.len() + 256);
    let wire_page = sess
        .prepare_page_wire_only(
            &page_store,
            "p_cap_upgrade",
            1,
            1,
            1,
            1,
            2_000,
            TOK_FP,
            MODEL_FP,
            None,
            MongrelKvScope::Fa5To23GlobalOnly,
            mindfall::memory_page::ExpectedPageQuant::MixedV2,
            0,
            0,
        )
        .unwrap();
    assert!(!wire_page.tensors_materialized());
    let upg_err = sess
        .prepare_page(
            &page_store,
            "p_cap_upgrade",
            1,
            1,
            1,
            1,
            2_000,
            TOK_FP,
            MODEL_FP,
            None,
            MongrelKvScope::Fa5To23GlobalOnly,
            mindfall::memory_page::ExpectedPageQuant::MixedV2,
            0,
            0,
        )
        .expect_err("eager FP32 upgrade exceeding max_decoded_cache_bytes must fail closed")
        .to_string();
    assert!(
        upg_err.contains("estimated decoded size")
            && upg_err.contains("exceeds session decoded cache cap"),
        "unexpected upgrade error: {upg_err}"
    );
}

#[test]
fn milestone_a_p2_06_superpage_selected_evidence_ids_match_reordered_backend_order() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path().join("db"), 32).unwrap());
    let insert_sparse = |id: i64, sym: &str, content: &str| {
        store
            .insert_memory(&MemoryInput {
                id,
                tenant_id: 1,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "code_chunk".into(),
                origin_lineage_id: id,
                symbol_path: sym.into(),
                content: content.into(),
                valid_from_ts: 1_000,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 1_000,
                dense_vec: None,
                sparse_terms: encode_boosted_sparse_terms(content, 2.5),
                superseded_by: None,
                trust_ring: mindfall::store::MemoryTrustRing::AssistantDerived,
            })
            .unwrap();
    };
    insert_sparse(1, "sp::1", "superorder superorder superorder first");
    insert_sparse(2, "sp::2", "superorder superorder second");
    insert_sparse(3, "sp::3", "superorder third");

    let page_store = Arc::new(MemoryPageStore::open(dir.path().join("pages")).unwrap());
    let blob = make_mkkv_v2_blob(2);
    publish_mkkv_page(&page_store, "sp_p1", 1, vec![1], 1_000, &blob);
    publish_mkkv_page(&page_store, "sp_p2", 2, vec![2], 1_000, &blob);
    publish_mkkv_page(&page_store, "sp_p3", 3, vec![3], 1_000, &blob);

    let sess = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget::default(),
        128,
        1_000_000.0,
    )));
    let mut rt = MindfallRuntime::new(
        store,
        ConfigurableKvBackend::new(vec!["Superpage answer [mem:1]."], Some(true)),
        None,
        RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 2_000,
            default_query_limit: 3,
            kv_max_superpage_pages: 3,
            pack_order: mindfall::protocol::HitPackOrder::UShape,
            ..Default::default()
        },
    )
    .with_kv_page_session(Some(sess))
    .with_kv_page_store(Some(page_store));

    let out = rt.run_turn("superorder").unwrap();
    let expected_ushape =
        mindfall::protocol::reorder_hits(&[1i64, 2, 3], mindfall::protocol::HitPackOrder::UShape);
    assert_eq!(expected_ushape, vec![2, 3, 1]);
    assert_eq!(out.desired_evidence_ids, vec![1, 2, 3]);
    assert_eq!(
        out.selected_evidence_ids, expected_ushape,
        "superpage selected_evidence_ids must match the actual post-reorder_hits backend order"
    );
    assert_eq!(
        rt.backend().injected_constituents.first(),
        Some(&expected_ushape),
        "backend must physically receive the exact UShape composed order"
    );
    assert!(!out.partial_page_hit);
}

#[test]
fn milestone_a_p2_07_scip_direct_enrichment_preserves_reranked_order_under_1_block_budget() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path().join("db"), 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    // A (id=1) sorts lexically BEFORE B (id=2) (`a_lex_first` < `z_lex_second`),
    // yet reranker ranks `[B=2, A=1]`. Under a tight 1-block token budget, B MUST win!
    insert_mem(
        &store,
        &embedder,
        1,
        1,
        1,
        "a_lex_first",
        "pub fn a_lex_first() { let padding = \"alpha_filler_for_tight_scip_budget_overflow_0123456789\"; }",
        1_000,
    );
    insert_mem(
        &store,
        &embedder,
        2,
        1,
        1,
        "z_lex_second",
        "pub fn z_lex_second() { let winner = \"beta_reranked_first_must_survive_tight_budget_0123456789\"; }",
        1_000,
    );

    let direct_bundle = compile_evidence_bundle(
        &store,
        None,
        &EvidenceCompileRequest {
            query: "reranked order test".into(),
            tenant_id: 1,
            repo_id: Some(1),
            now_ns: 2_000,
            max_entries: 2,
            // Envelope (~100 B) + 1 block (~240 B) fits in ~95 tokens (380 B), 2 blocks (~580 B) do NOT!
            token_budget: 95,
            candidate_ids: Some(vec![2, 1]),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        direct_bundle.retained_ids,
        vec![2],
        "tight 1-block budget over reranked [B=2, A=1] must retain B and drop lexically earlier A"
    );
    assert_eq!(direct_bundle.blocks.len(), 1);
    assert_eq!(direct_bundle.blocks[0].memory_id, 2);
}

#[test]
fn milestone_a_nit_03_invalidation_outbox_lookup_error_fails_closed_and_records_telemetry() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("db");
    let store = Arc::new(MindfallStore::create(&db_path, 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    insert_mem(
        &store,
        &embedder,
        1,
        1,
        1,
        "inv::lookup_err",
        "invalidation lookup failure must skip post-turn compile fail-closed",
        1_000,
    );
    let page_store = Arc::new(MemoryPageStore::open(dir.path().join("pages")).unwrap());
    struct FailIfCalledCompiler;
    impl PageCompiler for FailIfCalledCompiler {
        fn compile_page(
            &self,
            _req: &AsyncPageCompileRequest,
        ) -> mindfall::Result<CompiledPageArtifact> {
            panic!("compiler must NOT be invoked when invalidation outbox lookup fails");
        }
    }
    let sched = Arc::new(
        AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                ..Default::default()
            },
            Arc::new(FailIfCalledCompiler),
            Some(Arc::clone(&store)),
            Some(Arc::clone(&page_store)),
            None,
        )
        .unwrap(),
    );

    // Exercise the hybrid miss path (`src/runtime.rs:6623-6636`) via TriPiBackend + FamilyContract!
    let contract_path = dir.path().join("inv_qwen4_contract.json");
    let contract_json = serde_json::json!({
        "family": "qwen4",
        "arch": "qwen4exp",
        "tripi_version": "1.16.2",
        "gguf_sha256": "gguf-sha",
        "tokenizer_sha256": "tok-sha",
        "renderer": "recorded-live",
        "use_jinja": false,
        "enable_thinking": false,
        "reasoning_effort": null,
        "separator": "␟MINDFALL-SPLIT␟",
        "model_fingerprint": HYBRID_MODEL_FP_HEX,
        "tokenizer_fingerprint": HYBRID_TOK_FP_HEX,
        "tripi_model_fp": "tripi-qwen4-fp",
        "max_hybrid_page_bytes": 8 * 1024 * 1024,
        "renderer_digest": "digest-qwen4-1",
        "user_content_verbatim": true,
        "add_special": false,
        "add_generation_prompt": true,
        "system_prompt": "You are a concise assistant.",
        "stop": ["</mem_query>", "<|im_end|>"],
        "assistant_prefix_utf8": "<|im_start|>assistant\n",
        "assistant_prefix_sha256": "prefix-sha",
        "continuation_sha256": "continuation-sha",
        "prompt_matrix": [
            {"name": "user_thinking_off", "sha256": "a", "utf8_path": "/tmp/a.txt"},
            {"name": "assistant_prefill", "sha256": "b", "utf8_path": "/tmp/b.txt"}
        ]
    });
    std::fs::write(
        &contract_path,
        serde_json::to_vec_pretty(&contract_json).unwrap(),
    )
    .unwrap();
    let contract = FamilyContract::load(&contract_path).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let store_c = Arc::clone(&store);
    let srv = thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().unwrap();
            let (first, _head, _body) = read_http_request(&mut stream);
            let resp = if first.starts_with("GET /health") {
                serde_json::json!({
                    "status": "ok",
                    "model": "qwen4-test",
                    "arch": "qwen4exp",
                    "supports_assistant_prefill": true,
                    "supports_qwen4_hybrid_state": true,
                    "supports_cascade_hybrid_state": false,
                    "supports_mongrel_kv_v2": false,
                    "supports_mongrel_kv_page_cache": false
                })
                .to_string()
            } else {
                // Inject a malformed row (`memory_id = 0`) into `kv_invalidation_outbox` right
                // AFTER `select_hybrid_page` has missed and BEFORE `src/runtime.rs:6623` queries
                // `pending_kv_invalidation_receipts` during post-turn compile staging!
                store_c
                    .db()
                    .create_table(
                        mindfall::schema::KV_INVALIDATION_OUTBOX_TABLE,
                        mindfall::schema::kv_invalidation_outbox_schema(),
                    )
                    .unwrap();
                let mut txn = store_c.db().begin();
                txn.put(
                    mindfall::schema::KV_INVALIDATION_OUTBOX_TABLE,
                    vec![
                        (
                            mindfall::schema::kv_inv_col::OUTBOX_ID,
                            mongreldb_core::Value::Int64(1),
                        ),
                        (
                            mindfall::schema::kv_inv_col::TENANT_ID,
                            mongreldb_core::Value::Int64(1),
                        ),
                        (
                            mindfall::schema::kv_inv_col::REPO_ID,
                            mongreldb_core::Value::Int64(1),
                        ),
                        (
                            mindfall::schema::kv_inv_col::MEMORY_ID,
                            mongreldb_core::Value::Int64(0),
                        ),
                        (
                            mindfall::schema::kv_inv_col::RECORDED_AT_NS,
                            mongreldb_core::Value::Int64(2_000),
                        ),
                        (
                            mindfall::schema::kv_inv_col::FLUSHED,
                            mongreldb_core::Value::Int64(0),
                        ),
                    ],
                )
                .unwrap();
                txn.commit().unwrap();
                serde_json::json!({
                    "choices": [{"message": {"content": "ok text fallback."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 4},
                    "tripi_stats": {"renderer_digest": "digest-qwen4-1", "prompt_sha256": "p0"}
                })
                .to_string()
            };
            let raw = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                resp.len()
            );
            stream.write_all(raw.as_bytes()).unwrap();
        }
    });

    let backend = TriPiBackend::new(TriPiConfig {
        mode: TriPiMode::Server {
            host: addr.ip().to_string(),
            port: addr.port(),
            model_name: "qwen4-test".into(),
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
        effective_context_window: Some(4096),
        extra_cli_args: Vec::new(),
    })
    .with_family_contract(Some(contract));

    let cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 2_000,
        allow_mutations: false,
        allow_retire: false,
        async_compile_pages: true,
        ..Default::default()
    };

    let mut rt = MindfallRuntime::new(Arc::clone(&store), backend, Some(embedder), cfg)
        .with_kv_page_store(Some(page_store))
        .with_async_page_compiler(Some(Arc::clone(&sched)));

    let _out = rt
        .run_turn_with_hybrid_routing("invalidation lookup failure")
        .unwrap();
    srv.join().unwrap();
    assert!(
        store.pending_kv_invalidation_receipts(1).is_err(),
        "postcondition: malformed kv_invalidation_outbox schema triggers lookup error"
    );
    assert!(sched.wait_for_idle(Duration::from_secs(2)));
    assert_eq!(
        sched.telemetry().enqueued,
        0,
        "must skip enqueue when invalidation outbox lookup fails"
    );
    assert_eq!(
        sched.telemetry().failed,
        1,
        "invalidation lookup failure must be recorded in scheduler telemetry"
    );
    assert!(
        sched
            .last_error()
            .unwrap_or_default()
            .contains("invalidation lookup failed"),
        "unexpected last_error: {:?}",
        sched.last_error()
    );
    sched.shutdown();
}

#[test]
fn milestone_a_v6_non_destructive_cap_hmac_rotation_and_mkkv_nullable_json() {
    let dir = tempfile::tempdir().unwrap();

    // 1. Rotated / wrong HMAC key MUST fail closed WITHOUT deleting authentic files!
    {
        let page_store = Arc::new(MemoryPageStore::open(dir.path().join("hmac_pages")).unwrap());
        let old_key = mindfall::runtime::PageHmacKey::new(b"old-hmac-key-0123456789abcdef01");
        let new_key = mindfall::runtime::PageHmacKey::new(b"new-hmac-key-fedcba9876543210fe");
        let rec = MemoryRecord {
            id: 401,
            tenant_id: 1,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "code_chunk".into(),
            origin_lineage_id: 401,
            symbol_path: "hmac::rot".into(),
            content: "authentic signed page must never be deleted on key rotation".into(),
            valid_from_ts: 1_000,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 1_000,
            superseded_by: None,
            trust_ring: mindfall::store::MemoryTrustRing::UserAsserted,
        };
        let req = AsyncPageCompileRequest::from_evidence_records(
            1,
            1,
            1,
            1,
            std::slice::from_ref(&rec),
            Some(MODEL_FP.into()),
            Some(TOK_FP.into()),
            None,
        )
        .unwrap();
        let art = CompiledPageArtifact::from_mongrel_kv_v2(
            &req,
            "p_hmac_auth_1",
            make_mkkv_v2_blob(2),
            TOK_FP,
            MODEL_FP,
            None,
            "zero_based_v1",
            Some(&old_key),
        )
        .unwrap();
        page_store
            .stage_and_publish(&art.manifest, &art.payload)
            .unwrap();

        // Quarantining with rotated/wrong key MUST return an HMAC error AND preserve all 3 files!
        let q_err = page_store
            .quarantine_corrupt_manifest_page("p_hmac_auth_1", Some(new_key.as_bytes()))
            .expect_err("wrong/rotated HMAC key must fail closed without deleting");
        assert!(
            q_err.to_string().to_ascii_lowercase().contains("hmac"),
            "expected HMAC error on rotated key, got: {q_err}"
        );
        for ext in ["manifest.json", "raw", "lat"] {
            assert!(
                page_store
                    .root()
                    .join(format!("p_hmac_auth_1.{ext}"))
                    .is_file(),
                "rotated HMAC key MUST NOT delete authentic p_hmac_auth_1.{ext}"
            );
        }
        // Original key still verifies the intact page cleanly!
        assert!(matches!(
            page_store.verify_completed_page("p_hmac_auth_1", None, Some(old_key.as_bytes())),
            mindfall::memory_page::CompletedPageProbe::Intact { .. }
        ));
    }

    // 2. Cap-parameterized inspector + lowered MONGRELKV_MAX_BLOB_BYTES MUST fail closed WITHOUT
    //    deleting valid immutable pages!
    {
        static ENV_LOCK: Mutex<()> = Mutex::new(());
        struct EnvGuard(&'static str, Option<String>);
        impl Drop for EnvGuard {
            fn drop(&mut self) {
                match &self.1 {
                    Some(prev) => std::env::set_var(self.0, prev),
                    None => std::env::remove_var(self.0),
                }
            }
        }
        let page_store = Arc::new(MemoryPageStore::open(dir.path().join("cap_pages")).unwrap());
        let big_blob = make_mkkv_v2_blob(128);
        let big_blob_len = big_blob.len();
        assert!(
            big_blob_len > 131_072,
            "precondition: 128-token blob ({big_blob_len} B) must exceed 128 KiB test ceiling"
        );
        let rec = MemoryRecord {
            id: 402,
            tenant_id: 1,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "code_chunk".into(),
            origin_lineage_id: 402,
            symbol_path: "cap::keep".into(),
            content: "valid large page must never be deleted when cap is lowered".into(),
            valid_from_ts: 1_000,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 1_000,
            superseded_by: None,
            trust_ring: mindfall::store::MemoryTrustRing::UserAsserted,
        };
        let req = AsyncPageCompileRequest::from_evidence_records(
            1,
            1,
            1,
            1,
            std::slice::from_ref(&rec),
            Some(MODEL_FP.into()),
            Some(TOK_FP.into()),
            None,
        )
        .unwrap();
        let art = CompiledPageArtifact::from_mongrel_kv_v2(
            &req,
            "p_cap_keep_1",
            big_blob,
            TOK_FP,
            MODEL_FP,
            None,
            "zero_based_v1",
            None,
        )
        .unwrap();
        page_store
            .stage_and_publish(&art.manifest, &art.payload)
            .unwrap();

        // Directly verify cap-parameterized inspector (`inspect_latent_metadata_with_len_and_cap`):
        // fails closed when cap < file_len, succeeds when cap >= file_len (including > 1 GiB).
        assert!(page_store
            .inspect_latent_metadata_with_len_and_cap("p_cap_keep_1", big_blob_len - 1)
            .is_err());
        let (_meta, inspected_len) = page_store
            .inspect_latent_metadata_with_len_and_cap("p_cap_keep_1", 2 * 1024 * 1024 * 1024)
            .expect("raised 2 GiB cap must be honored by inspect_latent_metadata_with_len_and_cap");
        assert_eq!(inspected_len, big_blob_len);

        let _env_lock = ENV_LOCK.lock().unwrap();
        let _env_guard = EnvGuard(
            "MONGRELKV_MAX_BLOB_BYTES",
            std::env::var("MONGRELKV_MAX_BLOB_BYTES").ok(),
        );
        // 128 KiB is well above every other 2-token (~18 KiB) test fixture in this binary,
        // yet below `p_cap_keep_1.lat`!
        std::env::set_var("MONGRELKV_MAX_BLOB_BYTES", "131072");

        let q_err = page_store
            .quarantine_corrupt_manifest_page("p_cap_keep_1", None)
            .expect_err("lowered MONGRELKV_MAX_BLOB_BYTES must fail closed without deleting");
        assert!(
            q_err.to_string().contains("exceeds configured cap"),
            "unexpected cap error: {q_err}"
        );
        assert!(matches!(
            page_store.verify_completed_page("p_cap_keep_1", None, None),
            mindfall::memory_page::CompletedPageProbe::NonDestructiveError(_)
        ));
        for ext in ["manifest.json", "raw", "lat"] {
            assert!(
                page_store
                    .root()
                    .join(format!("p_cap_keep_1.{ext}"))
                    .is_file(),
                "lowered byte cap MUST NOT delete valid p_cap_keep_1.{ext}"
            );
        }
        drop(_env_guard);
        drop(_env_lock);
        assert!(matches!(
            page_store.verify_completed_page("p_cap_keep_1", None, None),
            mindfall::memory_page::CompletedPageProbe::Intact { .. }
        ));
    }

    // 4. Hybrid `tmax` divergence and stripped `enable_thinking` must NOT stay Deduped!
    {
        let h_store = Arc::new(MemoryPageStore::open(dir.path().join("hyb_compat")).unwrap());
        let h_calls = Arc::new(AtomicUsize::new(0));
        struct TmaxHybridCompiler(Arc<AtomicUsize>);
        impl PageCompiler for TmaxHybridCompiler {
            fn compile_page(
                &self,
                req: &AsyncPageCompileRequest,
            ) -> mindfall::Result<CompiledPageArtifact> {
                let n = self.0.fetch_add(1, Ordering::AcqRel) + 1;
                let tmax = req.hybrid_tmax.unwrap_or(4096);
                CompiledPageArtifact::from_hybrid_state(
                    req,
                    format!("hs_qwen4_compat_{tmax}_{n}"),
                    make_valid_mhsp_v2_bytes(8, tmax),
                    Some(HYBRID_TOK_FP_HEX),
                    Some(HYBRID_MODEL_FP_HEX),
                    Some(HYBRID_ZERO_ADAPTER_HEX),
                    None,
                )
            }
        }
        let h_sched = AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                ..Default::default()
            },
            Arc::new(TmaxHybridCompiler(Arc::clone(&h_calls))),
            None,
            Some(Arc::clone(&h_store)),
            None,
        )
        .unwrap();
        let rec = MemoryRecord {
            id: 404,
            tenant_id: 1,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "code_chunk".into(),
            origin_lineage_id: 404,
            symbol_path: "hyb::compat".into(),
            content: "hybrid tmax and enable_thinking compatibility check".into(),
            valid_from_ts: 1_000,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 1_000,
            superseded_by: None,
            trust_ring: mindfall::store::MemoryTrustRing::UserAsserted,
        };
        let req_4096 = AsyncPageCompileRequest::from_evidence_records(
            1,
            1,
            h_sched.scope_epoch(1, 1),
            1,
            std::slice::from_ref(&rec),
            Some(HYBRID_MODEL_FP_HEX.into()),
            Some(HYBRID_TOK_FP_HEX.into()),
            Some(HYBRID_ZERO_ADAPTER_HEX.into()),
        )
        .unwrap()
        .with_hybrid_context(
            HybridFamily::Qwen4,
            Some("sys".into()),
            sha256_bytes_hex(b"sys"),
            "␟MINDFALL-SPLIT␟".into(),
            Some("q".into()),
            Some(sha256_bytes_hex(b"q")),
            Some("packed".into()),
            Some(4096),
        )
        .unwrap();
        let req_8192 = AsyncPageCompileRequest::from_evidence_records(
            1,
            1,
            h_sched.scope_epoch(1, 1),
            1,
            std::slice::from_ref(&rec),
            Some(HYBRID_MODEL_FP_HEX.into()),
            Some(HYBRID_TOK_FP_HEX.into()),
            Some(HYBRID_ZERO_ADAPTER_HEX.into()),
        )
        .unwrap()
        .with_hybrid_context(
            HybridFamily::Qwen4,
            Some("sys".into()),
            sha256_bytes_hex(b"sys"),
            "␟MINDFALL-SPLIT␟".into(),
            Some("q".into()),
            Some(sha256_bytes_hex(b"q")),
            Some("packed".into()),
            Some(8192),
        )
        .unwrap();
        assert_ne!(
            req_4096.prefix_key, req_8192.prefix_key,
            "different hybrid_tmax must yield distinct prefix_key"
        );
        assert_eq!(
            h_sched.enqueue(req_4096.clone()),
            AsyncCompileEnqueueOutcome::Enqueued
        );
        assert!(h_sched.wait_for_idle(Duration::from_secs(3)));
        assert_eq!(h_calls.load(Ordering::Acquire), 1);
        assert_eq!(
            h_sched.enqueue(req_8192),
            AsyncCompileEnqueueOutcome::Enqueued,
            "different tmax=8192 must NOT dedup against tmax=4096"
        );
        assert!(h_sched.wait_for_idle(Duration::from_secs(3)));
        assert_eq!(h_calls.load(Ordering::Acquire), 2);

        // Clearing `enable_thinking` to null on the published unsigned manifest must invalidate
        // `Deduped` and re-enqueue!
        let man_path = h_store.root().join("hs_qwen4_compat_4096_1.manifest.json");
        let mut man_val: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&man_path).unwrap()).unwrap();
        man_val["enable_thinking"] = serde_json::Value::Null;
        std::fs::write(&man_path, serde_json::to_vec_pretty(&man_val).unwrap()).unwrap();
        assert_eq!(
            h_sched.enqueue(req_4096),
            AsyncCompileEnqueueOutcome::Enqueued,
            "stripped enable_thinking must NOT remain Deduped"
        );
        assert!(h_sched.wait_for_idle(Duration::from_secs(3)));
        assert_eq!(h_calls.load(Ordering::Acquire), 3);
        h_sched.shutdown();
    }

    // 3. Explicit JSON `null` on optional non-hybrid MKKV metadata fields succeeds cleanly!
    {
        let mkkv = make_mkkv_v2_blob(2);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = read_http_request(&mut stream);
            let body = serde_json::json!({
                "format": "mkkv_v2",
                "page_ref": serde_json::Value::Null,
                "tokenizer_fingerprint": serde_json::Value::Null,
                "model_fingerprint": serde_json::Value::Null,
                "adapter_fingerprint": serde_json::Value::Null,
                "position_contract": serde_json::Value::Null,
                "mongrel_kv_v2_b64": b64_encode(&mkkv),
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(resp.as_bytes()).unwrap();
        });
        let compiler = HttpPageCompiler::from_url(
            &format!("http://{addr}/v1/mongrelkv/compile"),
            Duration::from_secs(5),
            TOK_FP,
            MODEL_FP,
            None,
            None,
        )
        .unwrap();
        let rec = MemoryRecord {
            id: 403,
            tenant_id: 1,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "code_chunk".into(),
            origin_lineage_id: 403,
            symbol_path: "mkkv::null_opts".into(),
            content: "mkkv nullable optional json fields".into(),
            valid_from_ts: 1_000,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 1_000,
            superseded_by: None,
            trust_ring: mindfall::store::MemoryTrustRing::UserAsserted,
        };
        let req = AsyncPageCompileRequest::from_evidence_records(
            1,
            1,
            1,
            1,
            &[rec],
            Some(MODEL_FP.into()),
            Some(TOK_FP.into()),
            None,
        )
        .unwrap();
        let art = compiler
            .compile_page(&req)
            .expect("optional MKKV JSON null fields must be accepted as absent");
        assert_eq!(art.format, CompiledPageFormat::MongrelKvV2);
        assert_eq!(art.manifest.tokenizer_fingerprint, TOK_FP);
        assert_eq!(art.manifest.model_fingerprint, MODEL_FP);
        srv.join().unwrap();
    }
}

#[test]
fn qwen35_hybrid_keep_resident_lease_probe_eviction_and_text_rag() {
    use mindfall::hybrid_state_page::HybridRecurrentQuant;
    use mindfall::model_family::FamilyContract;
    use mindfall::runtime::{
        HybridCaptureOutcome, RuntimeConfig, TriPiBackend, TriPiConfig, TriPiMode,
        TriPiServerEndpoint,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let page_dir = dir.path().join("pages");
    let store = Arc::new(MindfallStore::create(&db_dir, 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    insert_mem(
        &store,
        &embedder,
        1,
        1,
        1,
        "qwen35::beacon",
        "cobalt beacon port 9473 qwen35 mhsp resident lease test",
        1_000,
    );

    let contract_path = dir.path().join("qwen35_contract.json");
    let contract_json = serde_json::json!({
        "family": "qwen4",
        "arch": "qwen35",
        "tripi_version": "3.1.0",
        "gguf_sha256": "gguf-sha",
        "tokenizer_sha256": "tok-sha",
        "renderer": "recorded-live",
        "use_jinja": false,
        "enable_thinking": false,
        "reasoning_effort": null,
        "separator": "\u{241f}MINDFALL-SPLIT\u{241f}",
        "model_fingerprint": HYBRID_MODEL_FP_HEX,
        "tokenizer_fingerprint": HYBRID_TOK_FP_HEX,
        "tripi_model_fp": "tripi-qwen35-fp",
        "max_hybrid_page_bytes": 8 * 1024 * 1024,
        "renderer_digest": "digest-qwen35-1",
        "user_content_verbatim": true,
        "add_special": false,
        "add_generation_prompt": true,
        "system_prompt": "You are a concise assistant.",
        "stop": ["</mem_query>", "<|im_end|>"],
        "assistant_prefix_utf8": "<|im_start|>assistant\n",
        "assistant_prefix_sha256": "prefix-sha",
        "continuation_sha256": "continuation-sha",
        "prompt_matrix": [
            {"name": "user_thinking_off", "sha256": "a", "utf8_path": "/tmp/a.txt"},
            {"name": "assistant_prefill", "sha256": "b", "utf8_path": "/tmp/b.txt"}
        ]
    });
    std::fs::write(
        &contract_path,
        serde_json::to_vec_pretty(&contract_json).unwrap(),
    )
    .unwrap();
    let contract = FamilyContract::load(&contract_path).unwrap();
    let mhsp_v1 =
        mindfall::memory_page::expand_hybrid_page_to_v1_fp32(&make_valid_mhsp_v2_bytes(8, 4096))
            .unwrap()
            .into_owned();
    let mhsp_sha = sha256_bytes_hex(&mhsp_v1);
    let env = HybridEnvelope::decode(&mhsp_v1).unwrap();
    let prefix_sha: String = env
        .prefix_token_sha256
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let mhsp_for_srv = mhsp_v1.clone();
    let mhsp_sha_srv = mhsp_sha.clone();
    let prefix_sha_srv = prefix_sha.clone();
    let full_uploads = Arc::new(AtomicUsize::new(0));
    let lease_probes = Arc::new(AtomicUsize::new(0));
    let delete_calls = Arc::new(AtomicUsize::new(0));
    let text_rag_calls = Arc::new(AtomicUsize::new(0));
    let full_uploads_c = Arc::clone(&full_uploads);
    let lease_probes_c = Arc::clone(&lease_probes);
    let delete_calls_c = Arc::clone(&delete_calls);
    let text_rag_calls_c = Arc::clone(&text_rag_calls);

    let srv = thread::spawn(move || {
        let mut probe_count = 0usize;
        let mut uploaded_sha_by_handle: std::collections::HashMap<String, String> =
            std::collections::HashMap::new();
        for _ in 0..20 {
            let (mut stream, _) = match listener.accept() {
                Ok(s) => s,
                Err(_) => break,
            };
            let (first, head, body) = read_http_request(&mut stream);
            let hdr_val = |name: &str| -> Option<String> {
                head.lines().find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.trim()
                        .eq_ignore_ascii_case(name)
                        .then(|| v.trim().to_string())
                })
            };
            if first.starts_with("GET /health") {
                let resp = serde_json::json!({
                    "status": "ok",
                    "model": "minicpm-v-4.7-1b",
                    "arch": "qwen35",
                    "supports_assistant_prefill": true,
                    "supports_qwen4_hybrid_state": true,
                    "supports_cascade_hybrid_state": false,
                    "supports_mongrel_kv_v2": false,
                    "supports_mongrel_kv_page_cache": false
                })
                .to_string();
                let raw = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                    resp.len()
                );
                let _ = stream.write_all(raw.as_bytes());
            } else if first.starts_with("POST /v1/hybridstate/qwen4/capture") {
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nX-TriPi-Hybrid-Family: qwen4\r\nX-TriPi-Hybrid-Model: minicpm-v-4.7-1b\r\nX-TriPi-Hybrid-Sha256: {mhsp_sha_srv}\r\nX-TriPi-Hybrid-N-Pos: 8\r\nX-TriPi-Hybrid-Prefix-Sha256: {prefix_sha_srv}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    mhsp_for_srv.len()
                );
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(&mhsp_for_srv);
            } else if first.starts_with("POST /v1/hybridstate/qwen4/load") {
                let handle = hdr_val("x-tripi-hybrid-handle").unwrap();
                let lease = hdr_val("x-tripi-hybrid-lease").unwrap_or_default();
                assert_eq!(lease, "true");
                if body.is_empty() {
                    let renew = hdr_val("x-tripi-hybrid-renew").unwrap_or_default();
                    assert_eq!(
                        renew, "true",
                        "warm resident lease probe must send X-TriPi-Hybrid-Renew: true"
                    );
                    lease_probes_c.fetch_add(1, Ordering::AcqRel);
                    probe_count += 1;
                    if probe_count != 2 {
                        // Turn 2 & Turn 4 warm resident lease hit!
                        let resident_sha = uploaded_sha_by_handle
                            .get(&handle)
                            .cloned()
                            .unwrap_or_else(|| mhsp_sha_srv.clone());
                        let resp = serde_json::json!({
                            "stored": true,
                            "reused": true,
                            "page_handle": handle,
                            "sha256": resident_sha,
                            "n_pos": 8
                        })
                        .to_string();
                        let raw = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                            resp.len()
                        );
                        let _ = stream.write_all(raw.as_bytes());
                    } else {
                        // Turn 3 simulated eviction -> 404 forces seamless full re-upload!
                        let resp = "{\"error\":\"not resident\"}";
                        let raw = format!(
                            "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                            resp.len()
                        );
                        let _ = stream.write_all(raw.as_bytes());
                    }
                } else {
                    full_uploads_c.fetch_add(1, Ordering::AcqRel);
                    let sha = sha256_bytes_hex(&body);
                    uploaded_sha_by_handle.insert(handle.clone(), sha.clone());
                    let resp = serde_json::json!({
                        "stored": true,
                        "reused": false,
                        "page_handle": handle,
                        "sha256": sha,
                        "n_pos": 8
                    })
                    .to_string();
                    let raw = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                        resp.len()
                    );
                    let _ = stream.write_all(raw.as_bytes());
                }
            } else if first.starts_with("DELETE /v1/hybridstate/qwen4/pages/") {
                delete_calls_c.fetch_add(1, Ordering::AcqRel);
                let raw = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
                let _ = stream.write_all(raw.as_bytes());
            } else if first.starts_with("POST /v1/chat/completions") {
                let req_json: serde_json::Value = serde_json::from_slice(&body).unwrap();
                if req_json.get("hybrid_state_page_handle").is_some() {
                    let resp = serde_json::json!({
                        "choices": [{"message": {"content": "Port 9473 [mem:1]."}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 5},
                        "tripi_stats": {
                            "renderer_digest": "digest-qwen35-1",
                            "prompt_sha256": "p1",
                            "ttft_ms": 18.5,
                            "decode_tps": 84.2,
                            "pp_tps": 520.0,
                            "toks_per_pass": 3.1,
                            "hybrid_state_restored": true,
                            "hybrid_state_inject_ms": 11.25
                        },
                        "hybrid_state_restored": true
                    })
                    .to_string();
                    let raw = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                        resp.len()
                    );
                    let _ = stream.write_all(raw.as_bytes());
                } else {
                    text_rag_calls_c.fetch_add(1, Ordering::AcqRel);
                    let user_text = req_json["messages"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|m| m["role"] == "user")
                        .unwrap()["content"]
                        .as_str()
                        .unwrap();
                    assert!(
                        user_text.contains("9473"),
                        "text RAG must pack retrieved evidence"
                    );
                    let resp = serde_json::json!({
                        "choices": [{"message": {"content": "Port 9473 cold RAG."}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 64, "completion_tokens": 5},
                        "tripi_stats": {
                            "renderer_digest": "digest-qwen35-1",
                            "prompt_sha256": "p-rag",
                            "ttft_ms": 140.0,
                            "decode_tps": 81.0,
                            "pp_tps": 480.0
                        }
                    })
                    .to_string();
                    let raw = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                        resp.len()
                    );
                    let _ = stream.write_all(raw.as_bytes());
                    break;
                }
            }
        }
    });

    let page_store = Arc::new(MemoryPageStore::open(&page_dir).unwrap());
    let mk_backend = |keep_resident: bool| {
        TriPiBackend::new(TriPiConfig {
            mode: TriPiMode::Server {
                host: addr.ip().to_string(),
                port: addr.port(),
                model_name: "minicpm-v-4.7-1b".to_string(),
            },
            server_endpoint: TriPiServerEndpoint::ChatCompletions,
            system_prompt: contract.system_prompt.clone(),
            pin_prefix: false,
            conversation_id: Some("qwen35-resident-test".into()),
            drafter_path: None,
            drafter_k: None,
            mmproj_path: None,
            image_path: None,
            npu_cache_path: None,
            profile: None,
            max_tokens_per_step: 32,
            repeat_penalty: None,
            effective_context_window: Some(4096),
            extra_cli_args: Vec::new(),
        })
        .with_family_contract(Some(contract.clone()))
        .with_keep_hybrid_resident(keep_resident)
    };

    let mut cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        hybrid_disk_recurrent_quant: HybridRecurrentQuant::Int8Group32,
        ..Default::default()
    };
    let mut rt = MindfallRuntime::new(
        Arc::clone(&store),
        mk_backend(true),
        Some(Arc::clone(&embedder) as Arc<dyn mongreldb_core::embedding::EmbeddingProvider>),
        cfg.clone(),
    )
    .with_kv_page_store(Some(Arc::clone(&page_store)));

    // Capture & publish v2 int8_g32 MHSP page for qwen35
    let cap = rt
        .capture_hybrid_state_for_question(
            "What port is the cobalt beacon on?",
            contract.system_prompt.as_deref(),
            Some(contract.separator.as_str()),
            4096,
            Some(64),
            Some(32),
            None,
            &page_store,
            None,
        )
        .unwrap();
    let captured_page_ref = match cap {
        HybridCaptureOutcome::Published { page_ref, .. } => page_ref,
        other => panic!("expected Published, got {other:?}"),
    };

    // Turn 1: cold upload with X-TriPi-Hybrid-Lease: true, zero DELETE on exit
    let t1 = rt
        .run_turn_with_hybrid_routing("What port is the cobalt beacon on?")
        .unwrap();
    assert_eq!(
        t1.backend_injection_confirmation,
        mindfall::runtime::BackendInjectionConfirmation::Confirmed
    );
    let tel1 = t1.kv_telemetry.expect("turn 1 telemetry");
    assert!(!tel1.used_resident_handle);
    assert_eq!(tel1.hybrid_state_inject_ms, Some(11.25));
    assert!(tel1.retrieval_ms.unwrap() >= 0.0);
    assert!(tel1.page_resolution_ms.unwrap() >= 0.0);
    assert_eq!(tel1.ttft_ms, Some(18.5));
    assert_eq!(tel1.toks_per_pass, Some(3.1));

    // Turn 2: warm resident zero-body lease probe HIT!
    let t2 = rt
        .run_turn_with_hybrid_routing("What port is the cobalt beacon on?")
        .unwrap();
    let tel2 = t2.kv_telemetry.expect("turn 2 telemetry");
    assert!(tel2.used_resident_handle);
    assert_eq!(tel2.stage_hash_ms, 0.0);
    assert_eq!(tel2.hybrid_state_inject_ms, Some(11.25));

    // Turn 3: probe receives 404 eviction -> seamless fallback to full disk upload!
    let t3 = rt
        .run_turn_with_hybrid_routing("What port is the cobalt beacon on?")
        .unwrap();
    let tel3 = t3.kv_telemetry.expect("turn 3 telemetry");
    assert!(!tel3.used_resident_handle);

    assert_eq!(full_uploads.load(Ordering::Acquire), 2);
    assert_eq!(lease_probes.load(Ordering::Acquire), 2);
    assert_eq!(delete_calls.load(Ordering::Acquire), 0);

    // Negative security check (P1-01): tampering envelope-bound manifest field on disk while
    // keeping checksum/content_hash untouched (page_hmac_key == None) MUST miss the lease key,
    // emit ZERO lease probe, and fail closed in verify_manifest_and_hybrid_blob!
    let man_path = page_dir.join(format!("{captured_page_ref}.manifest.json"));
    let orig_man_bytes = std::fs::read(&man_path).unwrap();
    let mut tampered_man: serde_json::Value = serde_json::from_slice(&orig_man_bytes).unwrap();
    tampered_man["prefix_token_sha256"] = serde_json::json!("ff".repeat(32));
    std::fs::write(&man_path, serde_json::to_vec_pretty(&tampered_man).unwrap()).unwrap();
    let err_tamper = rt
        .run_turn_with_hybrid_routing("What port is the cobalt beacon on?")
        .expect_err("tampered manifest prefix_token_sha256 must fail closed");
    assert!(
        err_tamper.to_string().contains("prefix_token_sha256")
            || err_tamper.to_string().contains("mismatch")
            || err_tamper.to_string().contains("hybrid"),
        "unexpected tamper error: {err_tamper}"
    );
    assert_eq!(
        lease_probes.load(Ordering::Acquire),
        2,
        "tampered manifest must NOT emit a warm lease probe"
    );
    assert_eq!(
        full_uploads.load(Ordering::Acquire),
        2,
        "tampered manifest must NOT upload to server"
    );
    // Restore original manifest, then verify unauthorized policy_generation on the SAME
    // already-warm `rt` (which still holds the active resident lease!) emits ZERO lease probe
    // and fails closed before probing, then verify restoring min_policy_generation = 1 hits
    // that exact active resident lease on Turn 4 (proving the zero-probe check is non-vacuous!).
    std::fs::write(&man_path, &orig_man_bytes).unwrap();
    let mut rt = rt.with_kv_page_ref(Some(captured_page_ref.clone()));
    rt.config_mut().min_policy_generation = 99;
    let err_unauth = rt
        .run_turn_with_hybrid_state("What port is the cobalt beacon on?")
        .expect_err("policy_generation below floor must fail closed before probing");
    assert!(
        err_unauth.to_string().contains("policy_generation"),
        "expected policy_generation error, got: {err_unauth}"
    );
    assert_eq!(
        lease_probes.load(Ordering::Acquire),
        2,
        "unauthorized manifest on warm backend must NOT emit a warm lease probe"
    );
    assert_eq!(
        full_uploads.load(Ordering::Acquire),
        2,
        "unauthorized manifest on warm backend must NOT upload to server"
    );

    // Turn 4: restoring min_policy_generation = 1 immediately hits the active resident lease!
    rt.config_mut().min_policy_generation = 1;
    let t4 = rt
        .run_turn_with_hybrid_routing("What port is the cobalt beacon on?")
        .unwrap();
    let tel4 = t4.kv_telemetry.expect("turn 4 telemetry");
    assert!(tel4.used_resident_handle);
    assert_eq!(lease_probes.load(Ordering::Acquire), 3);
    assert_eq!(full_uploads.load(Ordering::Acquire), 2);

    // Arm 1: cold hybrid_text_rag sends exact packed evidence without page handle
    cfg.hybrid_text_rag = true;
    let mut rt_rag = MindfallRuntime::new(
        Arc::clone(&store),
        mk_backend(false),
        Some(Arc::clone(&embedder) as Arc<dyn mongreldb_core::embedding::EmbeddingProvider>),
        cfg,
    );
    let tr = rt_rag
        .run_turn_with_hybrid_routing("What port is the cobalt beacon on?")
        .unwrap();
    assert_eq!(
        tr.execution_route,
        Some(mindfall::adaptive_router::ExecutionRoute::ExplicitAuditPath)
    );
    assert!(tr.final_answer.contains("9473"));
    let telr = tr.kv_telemetry.expect("text RAG telemetry");
    assert!(!telr.mongrel_kv_injected);
    assert_eq!(telr.ttft_ms, Some(140.0));
    assert!(telr.retrieval_ms.unwrap() >= 0.0);
    assert_eq!(text_rag_calls.load(Ordering::Acquire), 1);

    srv.join().unwrap();
}
