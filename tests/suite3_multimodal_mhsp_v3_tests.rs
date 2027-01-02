//! Suite 3 Persistent Multimodal Memory (Arm E) integration & unit tests:
//! - `MHSP v3` (272 B) codec round-trip (`fp32`, `int8_g32`, `bf16`) and fail-closed validation
//! - `MemoryPageManifest` backward-compatible HMAC stability and v3 header cross-checks
//! - Direct native `v2`/`v3` upload bytes (zero client FP32 expansion bloat)
//! - Idempotent `X-TriPi-Hybrid-Renew: true` lease renewal (zero `lease_count` leak)
//! - Byte-aware `HTTP 507` LRU revoke-and-retry without silent fallback to cold execution
//! - Arm E `multimodal_evidence` -> `MHSP v3` v2 catalog selection, suffix-only restore,
//!   1-byte changed-image invalidation (`kv_invalidation_outbox`), and cold-restart reload.

use std::collections::{HashMap, HashSet};
use std::io::{Read as _, Write as _};
use std::net::TcpListener;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use mindfall::async_page_compile::{AsyncPageCompileRequest, CompiledPageArtifact};
use mindfall::hybrid_state_page::{
    HybridEnvelope, HybridFamily, HybridRecurrentQuant, CHSP_MAGIC, HYBRID_ENVELOPE_BYTES,
    HYBRID_FINGERPRINT_BYTES, HYBRID_STATE_PAGE_VERSION_V3, MAX_HYBRID_PAGE_BYTES,
};
use mindfall::memory_page::{
    compute_combined_checksum, sha256_bytes_hex, verify_manifest_and_hybrid_blob,
    MemoryPageManifest, MemoryPageStore, OrderedRevision, PagePayload, COMPOSITE_MANIFEST_SCHEMA,
};
use mindfall::model_family::FamilyContract;
use mindfall::multimodal_evidence::{
    archive_multimodal_evidence, query_multimodal_evidence, MediaModality, MultimodalEvidenceInput,
};
use mindfall::qwen4_state_page::{
    compute_mhsp_prefix_token_sha256, estimate_mhsp_budget_geometry,
    estimate_mhsp_budget_geometry_with_version, estimate_mhsp_page_sizes_with_version,
    MhspMultimodalExt, Qwen4GdnState, Qwen4Header, Qwen4IndexerState, Qwen4KvType, Qwen4LayerRow,
    Qwen4LayerState, Qwen4StatePage, MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_QSA, MHSP_MM_EXT_BYTES,
    MHSP_MM_FLAG_HAS_CANVAS_MROPE, MHSP_MM_FLAG_HAS_MEDIA, MHSP_PRESENCE_CONV, MHSP_PRESENCE_GDN,
    MHSP_PRESENCE_INDEXER, MHSP_PRESENCE_KV, MHSP_V1_V2_HEADER_BYTES, MHSP_V3_HEADER_BYTES,
};
use mindfall::runtime::{
    BackendInjectionConfirmation, HashEmbeddingProvider, HybridCaptureOutcome, HybridLoadOutcome,
    HybridMultimodalImageInput, LlamaBackend, MindfallRuntime, MultimodalHybridTurnOutcome,
    PageHmacKey, RuntimeConfig, TriPiBackend, TriPiConfig, TriPiMode, TriPiServerEndpoint,
};
use mindfall::schema::VALID_OPEN_END;
use mindfall::store::{MemoryInput, MindfallStore};
use mindfall::tokenizer::encode_boosted_sparse_terms;
use mongreldb_core::EmbeddingProvider as _;
use tempfile::tempdir;

const TEST_MODEL_FP: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const TEST_TOK_FP: &str = "2222222222222222222222222222222222222222222222222222222222222222";
const TEST_MMPROJ_FP: &str = "3333333333333333333333333333333333333333333333333333333333333333";
const TEST_MMPROJ_FP_OTHER: &str =
    "4444444444444444444444444444444444444444444444444444444444444444";
const TEST_SYS_PROMPT: &str = "You are a concise multimodal assistant.";

fn hex32(hex: &str) -> [u8; HYBRID_FINGERPRINT_BYTES] {
    let mut out = [0u8; HYBRID_FINGERPRINT_BYTES];
    for (i, pair) in hex.as_bytes().chunks(2).enumerate() {
        let hi = (pair[0] as char).to_digit(16).unwrap() as u8;
        let lo = (pair[1] as char).to_digit(16).unwrap() as u8;
        out[i] = (hi << 4) | lo;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn make_mhsp_v3_bytes(
    n_pos: u32,
    tmax: u32,
    mrope_delta: i32,
    mrope_sec: [u16; 3],
    next_image_idx: u8,
    media_digest: [u8; HYBRID_FINGERPRINT_BYTES],
    quant: HybridRecurrentQuant,
    seed: u8,
) -> Vec<u8> {
    let header = Qwen4Header {
        hidden: 16,
        n_layers: 2,
        n_qsa: 1,
        n_gdn: 1,
        n_kv_heads: 2,
        head_dim: 64,
        idx_hd: 4,
        idx_kpool: 2,
        ple_index: 0,
        hc: 2,
        gdn_nk: 2,
        gdn_nv: 4,
        gdn_dk: 8,
        gdn_dv: 32, // 1024 FP32 elements -> clear compression under Int8Group32
        gdn_dconv: 4,
        ple_conv_k: 2,
        ple_ngram: 1,
        vocab: 248_320,
        kv_type: Qwen4KvType::Q8_0,
        has_mtp: 0,
        enable_thinking: 0,
        reserved: 0,
    };
    let kv_bytes = header.kv_tensor_bytes(n_pos).unwrap();
    let ring_el = header.indexer_ring_elements().unwrap();
    let conv_el = header.gdn_conv_elements().unwrap();
    let state_el = header.gdn_state_elements().unwrap();
    let n_pool = n_pos / header.idx_kpool;
    let pooled_el = (n_pool as usize) * (header.idx_hd as usize);
    let tok_hist: Vec<i32> = (0..n_pos as i32)
        .map(|i| 10 + ((i + i32::from(seed)) % 1000))
        .collect();
    let prefix_sha = compute_mhsp_prefix_token_sha256(&tok_hist);

    let ext = MhspMultimodalExt {
        mrope_delta,
        mrope_sec,
        mm_flags: MHSP_MM_FLAG_HAS_MEDIA | MHSP_MM_FLAG_HAS_CANVAS_MROPE,
        next_image_idx,
        media_digest,
    };
    let page = Qwen4StatePage {
        envelope: HybridEnvelope::new_mhsp_v3_with_quant(
            n_pos,
            tmax,
            hex32(TEST_MODEL_FP),
            hex32(TEST_TOK_FP),
            [0u8; HYBRID_FINGERPRINT_BYTES],
            prefix_sha,
            quant,
        ),
        header: header.clone(),
        multimodal_ext: Some(ext),
        layers: vec![
            Qwen4LayerState {
                row: Qwen4LayerRow {
                    layer_id: 0,
                    layer_type: MHSP_LAYER_TYPE_QSA,
                    presence: MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                    pool_stride: header.idx_kpool,
                    n_pool,
                    reserved: 0,
                },
                k_bytes: Some(vec![seed.wrapping_add(1); kv_bytes]),
                v_bytes: Some(vec![seed.wrapping_add(2); kv_bytes]),
                indexer: Some(Qwen4IndexerState {
                    ring: vec![0.25; ring_el],
                    pooled_keys: vec![0.5; pooled_el],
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
                    conv_state: Some(vec![0.125; conv_el]),
                    state: Some(
                        (0..state_el)
                            .map(|i| (((i + usize::from(seed)) as f32) * 0.037).sin() * 1.5)
                            .collect(),
                    ),
                }),
            },
        ],
        ple_conv: vec![0.0; header.ple_conv_elements().unwrap()],
        tok_hist,
        last_h_nextn: vec![0.5; header.nextn_elements().unwrap()],
    };
    page.encode_v3(quant).expect("encode MHSP v3")
}

fn write_test_contract(dir: &Path, mmproj_fp: Option<&str>, sys_prompt: &str) -> FamilyContract {
    write_test_contract_opt(dir, mmproj_fp, Some(sys_prompt))
}

fn write_test_contract_opt(
    dir: &Path,
    mmproj_fp: Option<&str>,
    sys_prompt: Option<&str>,
) -> FamilyContract {
    let path = dir.join("minicpmv47_contract.json");
    let mut json = serde_json::json!({
        "family": "qwen4",
        "arch": "qwen35",
        "tripi_version": "3.3.0-dev",
        "gguf_sha256": TEST_MODEL_FP,
        "tokenizer_sha256": TEST_TOK_FP,
        "renderer": "qwen35-minicpm",
        "use_jinja": false,
        "enable_thinking": false,
        "reasoning_effort": "off",
        "separator": "\u{241f}MINDFALL-SPLIT\u{241f}",
        "model_fingerprint": TEST_MODEL_FP,
        "tokenizer_fingerprint": TEST_TOK_FP,
        "tripi_model_fp": "minicpmv47-fp",
        "max_hybrid_page_bytes": MAX_HYBRID_PAGE_BYTES as u64,
        "hybrid_fixed_expanded_bytes": 20_205_904u64,
        "hybrid_expanded_bytes_per_token": 6_532u64,
        "renderer_digest": "digest-minicpm-v47",
        "user_content_verbatim": true,
        "add_special": false,
        "add_generation_prompt": true,
        "system_prompt": sys_prompt,
        "stop": ["</mem_query>", "<|im_end|>"],
        "assistant_prefix_utf8": "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "assistant_prefix_sha256": "prefix-sha",
        "continuation_sha256": "continuation-sha",
        "prompt_matrix": [
            {"name": "user_thinking_off", "sha256": "a", "utf8_path": "/tmp/a.txt"},
            {"name": "assistant_prefill", "sha256": "b", "utf8_path": "/tmp/b.txt"}
        ]
    });
    if let Some(fp) = mmproj_fp {
        json["mmproj_fingerprint"] = serde_json::Value::String(fp.to_string());
    }
    std::fs::write(&path, serde_json::to_vec_pretty(&json).unwrap()).unwrap();
    FamilyContract::load(&path).unwrap()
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
    let content_len = head
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.trim()
                .eq_ignore_ascii_case("content-length")
                .then(|| v.trim().parse::<usize>().ok())
                .flatten()
        })
        .unwrap_or(0);
    let mut body = if header_end + 4 <= buf.len() {
        buf[header_end + 4..].to_vec()
    } else {
        Vec::new()
    };
    while body.len() < content_len {
        let n = stream.read(&mut tmp).unwrap_or(0);
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_len);
    let first = head.lines().next().unwrap_or("").to_string();
    (first, head, body)
}

fn hdr_val(head: &str, name: &str) -> Option<String> {
    head.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        k.trim()
            .eq_ignore_ascii_case(name)
            .then(|| v.trim().to_string())
    })
}

fn make_tripi_backend(
    addr: std::net::SocketAddr,
    contract: &FamilyContract,
    keep_resident: bool,
) -> TriPiBackend {
    TriPiBackend::new(TriPiConfig {
        mode: TriPiMode::Server {
            host: addr.ip().to_string(),
            port: addr.port(),
            model_name: "minicpm-v-4.7-1b".to_string(),
        },
        server_endpoint: TriPiServerEndpoint::ChatCompletions,
        system_prompt: contract.system_prompt.clone(),
        pin_prefix: false,
        conversation_id: Some("suite3-mm-test".into()),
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
    .with_family_contract(Some(contract.clone()))
    .with_keep_hybrid_resident(keep_resident)
}

#[test]
fn mhsp_v3_codec_sizes_round_trip_and_fail_closed_invariants() {
    let digest_384 = hex32("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
    let digest_512 = hex32("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb");

    // 384x384 (n_pos=73, delta=-58, 1 image) and 512x512 (n_pos=210, delta=-191, 2 images).
    for (n_pos, delta, next_img, digest) in [
        (73u32, -58i32, 1u8, digest_384),
        (210u32, -191i32, 2u8, digest_512),
    ] {
        let fp32 = make_mhsp_v3_bytes(
            n_pos,
            4096,
            delta,
            [11, 11, 10],
            next_img,
            digest,
            HybridRecurrentQuant::Fp32,
            1,
        );
        let int8 = make_mhsp_v3_bytes(
            n_pos,
            4096,
            delta,
            [11, 11, 10],
            next_img,
            digest,
            HybridRecurrentQuant::Int8Group32,
            1,
        );
        let bf16 = make_mhsp_v3_bytes(
            n_pos,
            4096,
            delta,
            [11, 11, 10],
            next_img,
            digest,
            HybridRecurrentQuant::Bf16,
            1,
        );
        assert!(int8.len() < bf16.len() && bf16.len() < fp32.len());

        for (raw, expected_q) in [
            (&fp32, HybridRecurrentQuant::Fp32),
            (&int8, HybridRecurrentQuant::Int8Group32),
            (&bf16, HybridRecurrentQuant::Bf16),
        ] {
            let env = HybridEnvelope::decode(raw).unwrap();
            assert_eq!(env.version, HYBRID_STATE_PAGE_VERSION_V3);
            assert_eq!(env.header_bytes as usize, MHSP_V3_HEADER_BYTES);
            assert_eq!(env.recurrent_quant().unwrap(), expected_q);
            let dec = Qwen4StatePage::decode(raw).unwrap();
            let ext = dec.multimodal_ext.expect("v3 must carry multimodal_ext");
            assert_eq!(ext.mrope_delta, delta);
            assert_eq!(ext.mrope_sec, [11, 11, 10]);
            assert_eq!(ext.next_image_idx, next_img);
            assert_eq!(ext.media_digest, digest);
            assert!(ext.has_media());
            assert!(ext.has_canvas_mrope());

            let rows: Vec<_> = dec.layers.iter().map(|l| l.row).collect();
            let est =
                estimate_mhsp_page_sizes_with_version(&dec.header, &rows, n_pos, expected_q, true)
                    .unwrap();
            assert_eq!(est.header_bytes as usize, MHSP_V3_HEADER_BYTES);
            assert_eq!(est.wire_total_bytes as usize, raw.len());
            let est_v2 =
                estimate_mhsp_page_sizes_with_version(&dec.header, &rows, n_pos, expected_q, false)
                    .unwrap();
            assert_eq!(est_v2.header_bytes as usize, MHSP_V1_V2_HEADER_BYTES);
            assert_eq!(
                est.wire_total_bytes - est_v2.wire_total_bytes,
                MHSP_MM_EXT_BYTES as u64
            );
        }
    }

    // Fail-closed negative checks on v3 wire bytes:
    let mut base = make_mhsp_v3_bytes(
        73,
        4096,
        -58,
        [11, 11, 10],
        1,
        digest_384,
        HybridRecurrentQuant::Int8Group32,
        7,
    );
    assert!(Qwen4StatePage::decode(&base[..HYBRID_ENVELOPE_BYTES]).is_err());
    assert!(Qwen4StatePage::decode(&base[..MHSP_V1_V2_HEADER_BYTES]).is_err());
    assert!(Qwen4StatePage::decode(&base[..MHSP_V3_HEADER_BYTES - 1]).is_err());

    // CHSP magic stamped onto v3 fails closed.
    let mut chsp = base.clone();
    chsp[0..4].copy_from_slice(b"CHSP");
    assert!(HybridEnvelope::decode(&chsp).is_err());

    // Reserved mm_flags bit fails closed.
    let mut bad_mm = base.clone();
    bad_mm[238] |= 0x04;
    assert!(Qwen4StatePage::decode(&bad_mm).is_err());

    // next_image_idx = 0 with HAS_MEDIA fails closed.
    let mut zero_idx = base.clone();
    zero_idx[239] = 0;
    assert!(Qwen4StatePage::decode(&zero_idx).is_err());

    // mrope_delta out of bounds (-74 < -73) fails closed.
    base[228..232].copy_from_slice(&(-74i32).to_le_bytes());
    assert!(Qwen4StatePage::decode(&base).is_err());
}

#[test]
fn manifest_hmac_backward_compat_v3_crosscheck_and_v2_catalog_index() {
    // 1. Frozen Bolt manifest JSON without multimodal fields must stay bit-for-bit identical.
    let frozen_json = r#"{"memory_id":7,"revision_id":7,"parent_id":null,"lineage_id":3,"principal_scope":[1,2],"policy_generation":4,"transaction_generation":5,"valid_from_ts":100,"valid_to_ts":0,"content_hash":"abc","source_byte_ranges":[[0,10]],"tokenizer_fingerprint":"tok","token_ids":[1,2],"byte_token_map":[],"embedder_fingerprint":"emb","representation_kind":"mongrel_kv","model_fingerprint":"bolt","adapter_fingerprint":null,"layer_set":[0,1],"shape":[2,3,4],"dtype":"bf16","quantization":"none","position_contract":"rope","payload_reference":"p_frozen","checksum":"sum"}"#;
    let bolt_man: MemoryPageManifest = serde_json::from_str(frozen_json).unwrap();
    assert_eq!(
        serde_json::to_vec(&bolt_man).unwrap(),
        frozen_json.as_bytes()
    );
    assert!(bolt_man.media_digest.is_none());
    assert!(bolt_man.mrope_delta.is_none());
    assert!(bolt_man.mrope_sec.is_none());
    assert!(bolt_man.next_image_idx.is_none());
    assert!(bolt_man.mmproj_fingerprint.is_none());

    // 2. MHSP v3 manifest cross-check & tamper rejection + O(1) v2 catalog lookup.
    let dir = tempdir().unwrap();
    let store = MemoryPageStore::open(dir.path().join("pages")).unwrap();
    let media_hex = "abababababababababababababababababababababababababababababababab";
    let lat = make_mhsp_v3_bytes(
        73,
        4096,
        -58,
        [11, 11, 10],
        1,
        hex32(media_hex),
        HybridRecurrentQuant::Int8Group32,
        2,
    );
    let env = HybridEnvelope::decode(&lat).unwrap();
    let prefix_hex: String = env
        .prefix_token_sha256
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let raw = b"multimodal evidence body".to_vec();
    let geom =
        mindfall::memory_page::hybrid_manifest_geometry(HybridFamily::Qwen4, &lat, 73).unwrap();
    let mut man = MemoryPageManifest {
        memory_id: 10,
        revision_id: 10,
        lineage_id: 10,
        principal_scope: (1, 1),
        policy_generation: 2,
        transaction_generation: 1,
        valid_from_ts: 100,
        valid_to_ts: mindfall::schema::VALID_OPEN_END,
        content_hash: sha256_bytes_hex(&raw),
        source_byte_ranges: vec![(0, raw.len())],
        tokenizer_fingerprint: TEST_TOK_FP.into(),
        embedder_fingerprint: "hash".into(),
        representation_kind: "qwen4_hybrid_state".into(),
        model_fingerprint: TEST_MODEL_FP.into(),
        adapter_fingerprint: Some("0".repeat(64)),
        layer_set: geom.layer_set,
        shape: geom.shape,
        dtype: geom.dtype,
        quantization: geom.quantization,
        position_contract: geom.position_contract,
        payload_reference: "hs_mm_v3_test".into(),
        checksum: mindfall::memory_page::compute_combined_checksum(&raw, Some(&lat)),
        manifest_schema: Some(COMPOSITE_MANIFEST_SCHEMA),
        ordered_revisions: vec![OrderedRevision {
            memory_id: 10,
            revision_id: 10,
            lineage_id: 10,
            content_hash: sha256_bytes_hex(&raw),
            valid_from_ts: 100,
            valid_to_ts: mindfall::schema::VALID_OPEN_END,
            repo_id: 1,
        }],
        prefix_token_sha256: Some(prefix_hex),
        n_pos: Some(73),
        tmax: Some(4096),
        enable_thinking: Some(false),
        separator: Some("\n".into()),
        family: Some("qwen4".into()),
        system_prompt_sha256: Some(sha256_bytes_hex(TEST_SYS_PROMPT.as_bytes())),
        media_digest: Some(media_hex.into()),
        mrope_delta: Some(-58),
        mrope_sec: Some([11, 11, 10]),
        next_image_idx: Some(1),
        mmproj_fingerprint: Some(TEST_MMPROJ_FP.into()),
        ..Default::default()
    };
    let hmac_key = b"suite3-v3-manifest-hmac-key-01234";
    man.sign_hmac(hmac_key).unwrap();
    man.verify_hmac(hmac_key).unwrap();

    let summary = verify_manifest_and_hybrid_blob(&man, &lat).unwrap();
    assert_eq!(summary.wire_version, HYBRID_STATE_PAGE_VERSION_V3);
    assert_eq!(summary.recurrent_quant, HybridRecurrentQuant::Int8Group32);
    assert_eq!(summary.multimodal_ext.unwrap().mrope_delta, -58);

    // Tampering any v3 multimodal field breaks both HMAC and blob cross-check!
    let mut bad_digest = man.clone();
    bad_digest.media_digest =
        Some("cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd".into());
    assert!(bad_digest.verify_hmac(hmac_key).is_err());
    assert!(verify_manifest_and_hybrid_blob(&bad_digest, &lat).is_err());

    let mut bad_delta = man.clone();
    bad_delta.mrope_delta = Some(-57);
    assert!(bad_delta.verify_hmac(hmac_key).is_err());
    assert!(verify_manifest_and_hybrid_blob(&bad_delta, &lat).is_err());

    let mut bad_sec = man.clone();
    bad_sec.mrope_sec = Some([10, 10, 10]);
    assert!(verify_manifest_and_hybrid_blob(&bad_sec, &lat).is_err());

    let mut bad_idx = man.clone();
    bad_idx.next_image_idx = Some(2);
    assert!(verify_manifest_and_hybrid_blob(&bad_idx, &lat).is_err());

    // Publish and verify O(1) v2 catalog lookup by (tenant_id, media_digest) across cold reopen.
    store
        .stage_and_publish(
            &man,
            &PagePayload {
                raw_bytes: raw,
                latent_blob: Some(lat),
            },
        )
        .unwrap();
    let reopened = MemoryPageStore::open(dir.path().join("pages")).unwrap();
    let empty_stale = std::collections::HashSet::new();
    let hit = reopened
        .scan_hybrid_multimodal_candidates(HybridFamily::Qwen4, 1, media_hex, &empty_stale)
        .unwrap();
    assert_eq!(hit.candidates, vec!["hs_mm_v3_test".to_string()]);
    // Cross-tenant lookup must miss (fail closed).
    let cross_tenant = reopened
        .scan_hybrid_multimodal_candidates(HybridFamily::Qwen4, 2, media_hex, &empty_stale)
        .unwrap();
    assert!(cross_tenant.candidates.is_empty());
    // Inspect surfaces full MHSP v3 metadata.
    let inspected = reopened.inspect_hybrid_page("hs_mm_v3_test").unwrap();
    assert_eq!(inspected.wire_version, HYBRID_STATE_PAGE_VERSION_V3);
    assert_eq!(
        inspected.multimodal_ext.unwrap().media_digest_hex(),
        media_hex
    );
}

type MockResidentEntry = (Vec<u8>, String, u32, u32, String);

#[derive(Default)]
struct MockTriPiMmState {
    /// Strict byte cap on resident server cache (enforces real HTTP 507 backpressure!).
    cache_cap_bytes: usize,
    /// Resident entries: (tenant_id, handle) -> (bytes, sha256, n_pos, lease_count, media_digest_hex)
    resident: HashMap<(String, String), MockResidentEntry>,
    capture_calls: usize,
    load_uploads: usize,
    renew_probes: usize,
    max_observed_lease_count: u32,
    http_507_responses: usize,
    revoke_deletes: Vec<String>,
    /// All DELETE requests observed: (tenant_id, handle, revoke_header_is_true).
    delete_requests: Vec<(String, String, bool)>,
    /// Handles for which DELETE returns HTTP 500 (simulating failed remote revoke).
    fail_delete_handles: HashSet<String>,
    /// When Some(n), POST /load returns HTTP 200 with mismatched `n_pos = n`.
    override_load_n_pos: Option<u32>,
    /// When true, POST /load returns HTTP 200 with malformed JSON body.
    override_load_bad_json: bool,
    /// When Some(Some(b)), chat completions sets `hybrid_state_restored: b`;
    /// when Some(None), chat completions omits `hybrid_state_restored` completely.
    override_chat_restored: Option<Option<bool>>,
    /// Optional custom assistant content returned by mock `/v1/chat/completions`.
    override_chat_content: Option<String>,
    /// Optional custom `usage.completion_tokens` returned by mock `/v1/chat/completions`.
    override_chat_completion_tokens: Option<usize>,
    /// When true, mock `/v1/chat/completions` omits the `usage` object completely.
    override_chat_omit_usage: bool,
    uploaded_versions: Vec<u16>,
    uploaded_quants: Vec<HybridRecurrentQuant>,
    uploaded_byte_lens: Vec<usize>,
    chat_payloads: Vec<serde_json::Value>,
    capture_payloads: Vec<serde_json::Value>,
    /// Pre-user message prefix (every message before the first `user` message) of the capture
    /// request that produced each page, keyed by page SHA-256. Mirrors real tripi-server, which
    /// re-renders the restore request's pre-user prefix and rejects it with HTTP 400 unless it
    /// matches the tokens captured in the MHSP v3 page.
    captured_pre_user: HashMap<String, Vec<serde_json::Value>>,
    /// Suffix-only restore requests rejected because their pre-user prefix did not match.
    prefix_mismatch_rejections: usize,
}

/// Every message before the first `user` message (system prompt / chat template prefix).
fn pre_user_prefix(messages: &serde_json::Value) -> Vec<serde_json::Value> {
    messages
        .as_array()
        .map(|msgs| {
            msgs.iter()
                .take_while(|m| m["role"] != "user")
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

impl MockTriPiMmState {
    fn used_bytes(&self) -> usize {
        self.resident.values().map(|(b, _, _, _, _)| b.len()).sum()
    }
}

fn spawn_mock_tripi_mm_server(
    state: Arc<Mutex<MockTriPiMmState>>,
    stop: Arc<AtomicBool>,
) -> (std::net::SocketAddr, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        while !stop.load(Ordering::Acquire) {
            let (mut stream, _) = match listener.accept() {
                Ok(s) => s,
                Err(_) => break,
            };
            if stop.load(Ordering::Acquire) {
                break;
            }
            let (first, head, body) = read_http_request(&mut stream);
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
                let req: serde_json::Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(
                    req.get("capture_mode").and_then(|v| v.as_str()),
                    Some("multimodal_prefix"),
                    "capture request must set capture_mode=multimodal_prefix"
                );
                let q_str = req
                    .get("recurrent_quant")
                    .and_then(|v| v.as_str())
                    .unwrap_or("int8_g32");
                let quant = HybridRecurrentQuant::from_cli_str(q_str).unwrap();
                let msgs = req["messages"].as_array().unwrap();
                let user_parts = msgs.iter().find(|m| m["role"] == "user").unwrap()["content"]
                    .as_array()
                    .unwrap();
                let n_imgs = user_parts.len() as u8;
                // Deterministic canonical 32-byte media digest derived from exact image URLs.
                let canonical_input = serde_json::to_vec(user_parts).unwrap();
                let media_hex = sha256_bytes_hex(&canonical_input);
                let media_digest = hex32(&media_hex);
                let mut st = state.lock().unwrap();
                st.capture_calls += 1;
                st.capture_payloads.push(req.clone());
                let seed = st.capture_calls as u8;
                drop(st);

                let n_pos = 73u32;
                let delta = -58i32;
                let page_bytes = make_mhsp_v3_bytes(
                    n_pos,
                    4096,
                    delta,
                    [11, 11, 10],
                    n_imgs,
                    media_digest,
                    quant,
                    seed,
                );
                let page_sha = sha256_bytes_hex(&page_bytes);
                state
                    .lock()
                    .unwrap()
                    .captured_pre_user
                    .insert(page_sha.clone(), pre_user_prefix(&req["messages"]));
                let env = HybridEnvelope::decode(&page_bytes).unwrap();
                let prefix_hex: String = env
                    .prefix_token_sha256
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect();
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\n\
                     Content-Type: application/octet-stream\r\n\
                     X-TriPi-Hybrid-Family: qwen4\r\n\
                     X-TriPi-Hybrid-Model: minicpm-v-4.7-1b\r\n\
                     X-TriPi-Hybrid-Sha256: {page_sha}\r\n\
                     X-TriPi-Hybrid-N-Pos: {n_pos}\r\n\
                     X-TriPi-Hybrid-Prefix-Sha256: {prefix_hex}\r\n\
                     X-TriPi-Hybrid-Mrope-Delta: {delta}\r\n\
                     X-TriPi-Hybrid-Media-Digest: {media_hex}\r\n\
                     X-TriPi-Hybrid-Next-Image-Idx: {n_imgs}\r\n\
                     Content-Length: {}\r\n\
                     Connection: close\r\n\r\n",
                    page_bytes.len()
                );
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(&page_bytes);
            } else if first.starts_with("POST /v1/hybridstate/qwen4/load") {
                let handle = hdr_val(&head, "x-tripi-hybrid-handle").unwrap();
                let tenant = hdr_val(&head, "x-tenant-id").unwrap_or_default();
                let lease = hdr_val(&head, "x-tripi-hybrid-lease").unwrap_or_default();
                let renew = hdr_val(&head, "x-tripi-hybrid-renew").unwrap_or_default();
                let mut st = state.lock().unwrap();
                let res_key = (tenant.clone(), handle.clone());
                if body.is_empty() {
                    assert_eq!(lease, "true");
                    assert_eq!(
                        renew, "true",
                        "warm resident probe MUST send X-TriPi-Hybrid-Renew: true"
                    );
                    st.renew_probes += 1;
                    if let Some((_, sha, n_pos, lease_cnt, _)) = st.resident.get(&res_key).cloned()
                    {
                        // Idempotent renew: does NOT increment lease_count!
                        st.max_observed_lease_count = st.max_observed_lease_count.max(lease_cnt);
                        let resp = serde_json::json!({
                            "stored": true,
                            "reused": true,
                            "page_handle": handle,
                            "sha256": sha,
                            "n_pos": n_pos,
                            "lease_count": lease_cnt
                        })
                        .to_string();
                        let raw = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                            resp.len()
                        );
                        let _ = stream.write_all(raw.as_bytes());
                    } else {
                        let resp = "{\"error\":\"not resident\"}";
                        let raw = format!(
                            "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                            resp.len()
                        );
                        let _ = stream.write_all(raw.as_bytes());
                    }
                } else {
                    let dec = Qwen4StatePage::decode(&body).expect("server accepts native MHSP");
                    let quant = dec.recurrent_quant().unwrap();
                    let sha = sha256_bytes_hex(&body);
                    let media_hex = dec
                        .multimodal_ext
                        .map(|e| e.media_digest_hex())
                        .unwrap_or_default();

                    if !st.resident.contains_key(&res_key)
                        && st.cache_cap_bytes > 0
                        && st.used_bytes() + body.len() > st.cache_cap_bytes
                    {
                        st.http_507_responses += 1;
                        let resp = "{\"error\":\"hybrid cache full\"}";
                        let raw = format!(
                            "HTTP/1.1 507 Insufficient Storage\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                            resp.len()
                        );
                        let _ = stream.write_all(raw.as_bytes());
                    } else {
                        st.load_uploads += 1;
                        st.uploaded_versions.push(dec.envelope.version);
                        st.uploaded_quants.push(quant);
                        st.uploaded_byte_lens.push(body.len());
                        let new_lease_cnt = if lease == "true" { 1 } else { 0 };
                        st.max_observed_lease_count =
                            st.max_observed_lease_count.max(new_lease_cnt);
                        st.resident.insert(
                            res_key,
                            (
                                body,
                                sha.clone(),
                                dec.envelope.n_pos,
                                new_lease_cnt,
                                media_hex,
                            ),
                        );
                        if st.override_load_bad_json {
                            let resp = "{not-valid-json";
                            let raw = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                                resp.len()
                            );
                            let _ = stream.write_all(raw.as_bytes());
                        } else {
                            let reported_n_pos =
                                st.override_load_n_pos.unwrap_or(dec.envelope.n_pos);
                            let resp = serde_json::json!({
                                "stored": true,
                                "reused": false,
                                "page_handle": handle,
                                "sha256": sha,
                                "n_pos": reported_n_pos,
                                "lease_count": new_lease_cnt
                            })
                            .to_string();
                            let raw = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                                resp.len()
                            );
                            let _ = stream.write_all(raw.as_bytes());
                        }
                    }
                }
            } else if first.starts_with("DELETE /v1/hybridstate/qwen4/pages/") {
                let target = first
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("")
                    .strip_prefix("/v1/hybridstate/qwen4/pages/")
                    .unwrap_or("")
                    .to_string();
                let tenant = hdr_val(&head, "x-tenant-id").unwrap_or_default();
                let revoke = hdr_val(&head, "x-tripi-hybrid-revoke").unwrap_or_default();
                let mut st = state.lock().unwrap();
                st.delete_requests
                    .push((tenant.clone(), target.clone(), revoke == "true"));
                if st.fail_delete_handles.contains(&target) {
                    let resp = "{\"error\":\"simulated revoke failure\"}";
                    let raw = format!(
                        "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                        resp.len()
                    );
                    let _ = stream.write_all(raw.as_bytes());
                } else {
                    if revoke == "true" {
                        st.revoke_deletes.push(target.clone());
                    }
                    let existed = st.resident.remove(&(tenant, target.clone())).is_some();
                    let resp = serde_json::json!({
                        "deleted": existed,
                        "page_handle": target,
                        "remaining_leases": 0
                    })
                    .to_string();
                    let raw = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                        resp.len()
                    );
                    let _ = stream.write_all(raw.as_bytes());
                }
            } else if first.starts_with("POST /v1/chat/completions") {
                let req: serde_json::Value = serde_json::from_slice(&body).unwrap();
                let handle = req["hybrid_state_page_handle"].as_str().unwrap_or("");
                let tenant = req["tenant_id"].as_str().unwrap_or("");
                let suffix_mode = req["hybrid_state_suffix_mode"].as_bool().unwrap_or(false);
                let pin_digest = req["hybrid_state_media_digest"].as_str().unwrap_or("");
                let mut st = state.lock().unwrap();
                st.chat_payloads.push(req.clone());
                let resident = st
                    .resident
                    .get(&(tenant.to_string(), handle.to_string()))
                    .map(|(_, sha, _, _, d)| (sha.clone(), d.clone()));
                let matched_digest = resident
                    .as_ref()
                    .map(|(_, d)| d.clone())
                    .unwrap_or_default();
                let prefix_mismatch = resident
                    .as_ref()
                    .and_then(|(sha, _)| st.captured_pre_user.get(sha))
                    .is_some_and(|captured| *captured != pre_user_prefix(&req["messages"]));
                if prefix_mismatch {
                    st.prefix_mismatch_rejections += 1;
                }
                let restored_override = st.override_chat_restored;
                let content_override = st.override_chat_content.clone();
                let completion_tokens_override = st.override_chat_completion_tokens;
                let omit_usage = st.override_chat_omit_usage;
                drop(st);

                if prefix_mismatch {
                    let resp = "{\"error\":\"system prompt or chat template prefix does not match captured MHSP v3 page\"}";
                    let raw = format!(
                        "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                        resp.len()
                    );
                    let _ = stream.write_all(raw.as_bytes());
                } else if !suffix_mode
                    || pin_digest.is_empty()
                    || !pin_digest.eq_ignore_ascii_case(&matched_digest)
                {
                    let resp = "{\"error\":\"media_digest or suffix_mode mismatch\"}";
                    let raw = format!(
                        "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                        resp.len()
                    );
                    let _ = stream.write_all(raw.as_bytes());
                } else {
                    let q_text = req["messages"]
                        .as_array()
                        .and_then(|msgs| msgs.iter().find(|m| m["role"] == "user"))
                        .and_then(|m| m["content"].as_str())
                        .unwrap_or("");
                    let mut tripi_stats = serde_json::json!({
                        "renderer_digest": "digest-minicpm-v47",
                        "prompt_sha256": "p-mm-suffix",
                        "ttft_ms": 108.4,
                        "decode_tps": 74.5,
                        "pp_tps": 588.0,
                        "hybrid_state_inject_ms": 5.4
                    });
                    let content_str = content_override.unwrap_or_else(|| {
                        format!(
                            "Restored suffix answer for: {q_text} [digest:{}]",
                            &pin_digest[..8]
                        )
                    });
                    let completion_toks = completion_tokens_override.unwrap_or(9);
                    let mut resp_json = serde_json::json!({
                        "choices": [{
                            "message": {
                                "content": content_str
                            },
                            "finish_reason": "stop"
                        }],
                    });
                    if !omit_usage {
                        resp_json["usage"] = serde_json::json!({
                            "prompt_tokens": 18,
                            "completion_tokens": completion_toks
                        });
                    }
                    match restored_override {
                        None => {
                            tripi_stats["hybrid_state_restored"] = serde_json::Value::Bool(true);
                            resp_json["hybrid_state_restored"] = serde_json::Value::Bool(true);
                        }
                        Some(Some(val)) => {
                            tripi_stats["hybrid_state_restored"] = serde_json::Value::Bool(val);
                            resp_json["hybrid_state_restored"] = serde_json::Value::Bool(val);
                        }
                        Some(None) => {}
                    }
                    resp_json["tripi_stats"] = tripi_stats;
                    let resp = resp_json.to_string();
                    let raw = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                        resp.len()
                    );
                    let _ = stream.write_all(raw.as_bytes());
                }
            }
        }
    });
    (addr, handle)
}

#[test]
fn direct_v3_upload_idempotent_renew_and_http_507_lru_eviction_retry() {
    let dir = tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let page_dir = dir.path().join("pages");
    let store = Arc::new(MindfallStore::create(&db_dir, 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    let page_store = Arc::new(MemoryPageStore::open(&page_dir).unwrap());
    let contract = write_test_contract(dir.path(), Some(TEST_MMPROJ_FP), TEST_SYS_PROMPT);

    // Measure exact native v3 int8_g32 size and set mock server cache cap to hold AT MOST 2 pages!
    let sample_v3_int8 = make_mhsp_v3_bytes(
        73,
        4096,
        -58,
        [11, 11, 10],
        1,
        hex32("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
        HybridRecurrentQuant::Int8Group32,
        1,
    );
    let sample_v3_fp32 = make_mhsp_v3_bytes(
        73,
        4096,
        -58,
        [11, 11, 10],
        1,
        hex32("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
        HybridRecurrentQuant::Fp32,
        1,
    );
    assert!(sample_v3_int8.len() < sample_v3_fp32.len());
    let two_page_cap = sample_v3_int8.len() * 2 + 128;

    let srv_state = Arc::new(Mutex::new(MockTriPiMmState {
        cache_cap_bytes: two_page_cap,
        ..Default::default()
    }));
    let srv_stop = Arc::new(AtomicBool::new(false));
    let (addr, srv_handle) =
        spawn_mock_tripi_mm_server(Arc::clone(&srv_state), Arc::clone(&srv_stop));

    let cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 10_000,
        hybrid_disk_recurrent_quant: HybridRecurrentQuant::Int8Group32,
        mmproj_fingerprint: Some(TEST_MMPROJ_FP.into()),
        page_hmac_key: Some(PageHmacKey::new(
            b"suite3-507-test-hmac-key-0123456".to_vec(),
        )),
        ..Default::default()
    };
    let mut rt = MindfallRuntime::new(
        Arc::clone(&store),
        make_tripi_backend(addr, &contract, true),
        Some(Arc::clone(&embedder) as Arc<dyn mongreldb_core::embedding::EmbeddingProvider>),
        cfg,
    )
    .with_kv_page_store(Some(Arc::clone(&page_store)));

    // Archive 4 distinct images and capture 4 MHSP v3 int8_g32 pages.
    let mut mem_ids = Vec::new();
    let specs = [
        (
            "alpha_invoice.png",
            b"PNG-ALPHA-INVOICE-1001".to_vec(),
            "alpha invoice total 1001",
        ),
        (
            "beta_chart.png",
            b"PNG-BETA-CHART-2002".to_vec(),
            "beta chart latency 2002",
        ),
        (
            "gamma_diagram.png",
            b"PNG-GAMMA-DIAGRAM-3003".to_vec(),
            "gamma diagram pipeline 3003",
        ),
        (
            "delta_terminal.png",
            b"PNG-DELTA-TERMINAL-4004".to_vec(),
            "delta terminal error 4004",
        ),
    ];
    for (idx, (name, bytes, ocr)) in specs.iter().enumerate() {
        let rec = archive_multimodal_evidence(
            &store,
            embedder.as_ref(),
            &MultimodalEvidenceInput {
                tenant_id: 1,
                repo_id: 1,
                modality: MediaModality::Image,
                media_ref: (*name).into(),
                media_bytes: bytes.clone(),
                transcript_or_ocr: (*ocr).into(),
                captured_at_ns: 1_000 + (idx as i64) * 10,
                source_revision: format!("rev-{idx}"),
            },
        )
        .unwrap();
        let cap = rt
            .capture_multimodal_hybrid_page(
                &[HybridMultimodalImageInput {
                    memory_id: rec.memory_id,
                    mime_type: "image/png".into(),
                    media_bytes: bytes.clone(),
                }],
                None,
                None,
                4096,
                Some(64),
                Some(64),
                None,
                &page_store,
                None,
            )
            .unwrap();
        assert!(matches!(
            cap,
            HybridCaptureOutcome::Published { n_pos: 73, .. }
        ));
        mem_ids.push(rec.memory_id);
    }

    // Turn 1 (img 0) and Turn 2 (img 1): fill the 2-page resident cache natively.
    let out0 = match rt
        .run_multimodal_turn_with_hybrid_state_for_memories(
            "What is the alpha invoice total?",
            &[mem_ids[0]],
            None,
            None,
        )
        .unwrap()
    {
        MultimodalHybridTurnOutcome::Restored(o) => o,
        other => panic!("expected Restored for img 0, got {other:?}"),
    };
    assert_eq!(
        out0.backend_injection_confirmation,
        BackendInjectionConfirmation::Confirmed
    );
    assert!(!out0.kv_telemetry.as_ref().unwrap().used_resident_handle);

    let out1 = match rt
        .run_multimodal_turn_with_hybrid_state_for_memories(
            "What is the beta chart latency?",
            &[mem_ids[1]],
            None,
            None,
        )
        .unwrap()
    {
        MultimodalHybridTurnOutcome::Restored(o) => o,
        other => panic!("expected Restored for img 1, got {other:?}"),
    };
    assert!(!out1.kv_telemetry.as_ref().unwrap().used_resident_handle);

    // Repeat 3 warm probes on img 0 -> MUST send X-TriPi-Hybrid-Renew: true, NOT leak lease_count,
    // AND refresh img 0's LRU position so img 1 becomes the LRU victim!
    for q_idx in 0..3 {
        let warm = match rt
            .run_multimodal_turn_with_hybrid_state_for_memories(
                &format!("Follow-up {q_idx} on alpha invoice"),
                &[mem_ids[0]],
                None,
                None,
            )
            .unwrap()
        {
            MultimodalHybridTurnOutcome::Restored(o) => o,
            other => panic!("expected warm Restored for img 0, got {other:?}"),
        };
        assert!(warm.kv_telemetry.as_ref().unwrap().used_resident_handle);
    }

    // Turn 6 (img 2): cache is full (2/2)! Must hit HTTP 507, revoke LRU img 1 via
    // X-TriPi-Hybrid-Revoke: true, retry POST /load, and succeed WITHOUT falling back!
    let out2 = match rt
        .run_multimodal_turn_with_hybrid_state_for_memories(
            "Describe gamma diagram pipeline",
            &[mem_ids[2]],
            None,
            None,
        )
        .unwrap()
    {
        MultimodalHybridTurnOutcome::Restored(o) => o,
        other => panic!("expected Restored after 507 LRU eviction for img 2, got {other:?}"),
    };
    assert_eq!(
        out2.backend_injection_confirmation,
        BackendInjectionConfirmation::Confirmed
    );

    // Img 0 MUST still be resident (because its LRU seq was bumped by warm probes, while img 1 was evicted!).
    let warm0_after_evict = match rt
        .run_multimodal_turn_with_hybrid_state_for_memories(
            "Final check on alpha invoice",
            &[mem_ids[0]],
            None,
            None,
        )
        .unwrap()
    {
        MultimodalHybridTurnOutcome::Restored(o) => o,
        other => {
            panic!("expected img 0 to remain resident after img 1 LRU eviction, got {other:?}")
        }
    };
    assert!(
        warm0_after_evict
            .kv_telemetry
            .as_ref()
            .unwrap()
            .used_resident_handle,
        "img 0 must still be warm resident because warm probes refreshed its LRU order"
    );

    // Turn 8 (img 3): triggers a second HTTP 507 -> evicts LRU img 2 and succeeds cleanly!
    let out3 = match rt
        .run_multimodal_turn_with_hybrid_state_for_memories(
            "Read delta terminal error code",
            &[mem_ids[3]],
            None,
            None,
        )
        .unwrap()
    {
        MultimodalHybridTurnOutcome::Restored(o) => o,
        other => panic!("expected Restored after second 507 LRU eviction for img 3, got {other:?}"),
    };
    assert_eq!(
        out3.backend_injection_confirmation,
        BackendInjectionConfirmation::Confirmed
    );

    assert_eq!(rt.backend().resident_hybrid_evictions(), 2);
    assert_eq!(rt.backend().resident_hybrid_lease_count(), 2);
    assert_eq!(
        rt.backend().resident_hybrid_tracked_bytes(),
        sample_v3_int8.len() * 2
    );

    let st = srv_state.lock().unwrap();
    assert_eq!(st.capture_calls, 4);
    assert_eq!(st.load_uploads, 4);
    assert_eq!(st.renew_probes, 4);
    assert_eq!(
        st.max_observed_lease_count, 1,
        "repeated X-TriPi-Hybrid-Renew probes must NEVER leak lease_count > 1"
    );
    assert_eq!(st.http_507_responses, 2);
    assert_eq!(st.revoke_deletes.len(), 2);
    // Every single upload MUST be native MHSP v3 Int8Group32 (zero client FP32 expansion!).
    assert!(st
        .uploaded_versions
        .iter()
        .all(|&v| v == HYBRID_STATE_PAGE_VERSION_V3));
    assert!(st
        .uploaded_quants
        .iter()
        .all(|&q| q == HybridRecurrentQuant::Int8Group32));
    assert!(st
        .uploaded_byte_lens
        .iter()
        .all(|&len| len == sample_v3_int8.len() && len < sample_v3_fp32.len()));
    // Every chat payload MUST use suffix-only mode with text-only user message and pinned media_digest!
    assert_eq!(st.chat_payloads.len(), 8);
    for chat in &st.chat_payloads {
        assert_eq!(chat["hybrid_state_suffix_mode"].as_bool(), Some(true));
        assert_eq!(
            chat["hybrid_state_media_digest"].as_str().map(str::len),
            Some(64)
        );
        let msgs = chat["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(
            msgs[0],
            serde_json::json!({"role": "system", "content": TEST_SYS_PROMPT}),
            "suffix-only restore must carry the contract system prompt exactly as captured"
        );
        assert_eq!(msgs[1]["role"].as_str(), Some("user"));
        assert!(
            msgs[1]["content"].is_string(),
            "suffix-only chat request must carry text-only question (zero image payload)"
        );
    }
    assert_eq!(st.capture_payloads.len(), 4);
    for cap in &st.capture_payloads {
        assert_eq!(
            pre_user_prefix(&cap["messages"]),
            vec![serde_json::json!({"role": "system", "content": TEST_SYS_PROMPT})]
        );
    }
    for chat in &st.chat_payloads {
        assert_eq!(
            pre_user_prefix(&chat["messages"]),
            pre_user_prefix(&st.capture_payloads[0]["messages"]),
            "capture and suffix-only restore must share an identical pre-user prefix"
        );
    }
    assert_eq!(st.prefix_mismatch_rejections, 0);
    drop(st);
    drop(rt);
    srv_stop.store(true, Ordering::Release);
    let _ = std::net::TcpStream::connect(addr);
    srv_handle.join().unwrap();
}

#[test]
fn arm_e_retrieval_changed_image_invalidation_and_cold_restart_reload() {
    let dir = tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let page_dir = dir.path().join("pages");
    let hmac_bytes = b"suite3-arm-e-hmac-secret-98765432".to_vec();

    let srv_state = Arc::new(Mutex::new(MockTriPiMmState {
        cache_cap_bytes: 64 * 1024 * 1024,
        ..Default::default()
    }));
    let srv_stop = Arc::new(AtomicBool::new(false));
    let (addr, srv_handle) =
        spawn_mock_tripi_mm_server(Arc::clone(&srv_state), Arc::clone(&srv_stop));
    let contract = write_test_contract(dir.path(), Some(TEST_MMPROJ_FP), TEST_SYS_PROMPT);

    let (invoice_ref, chart_page_ref, chart_media_digest) = {
        let store = Arc::new(MindfallStore::create(&db_dir, 32).unwrap());
        let embedder = Arc::new(HashEmbeddingProvider::new(32));
        let page_store = Arc::new(MemoryPageStore::open(&page_dir).unwrap());

        let inv_bytes = b"\x89PNG\r\n\x1a\nINVOICE-ZEPHYR-9041".to_vec();
        let inv_rec = archive_multimodal_evidence(
            &store,
            embedder.as_ref(),
            &MultimodalEvidenceInput {
                tenant_id: 1,
                repo_id: 1,
                modality: MediaModality::Image,
                media_ref: "invoice_zephyr.png".into(),
                media_bytes: inv_bytes.clone(),
                transcript_or_ocr: "zephyr invoice number 9041 subtotal 4820 USD".into(),
                captured_at_ns: 1_000,
                source_revision: "rev-1".into(),
            },
        )
        .unwrap();

        let chart_bytes_v1 = b"\x89PNG\r\n\x1a\nCHART-QUASAR-V1-PIXEL-0".to_vec();
        let chart_rec_v1 = archive_multimodal_evidence(
            &store,
            embedder.as_ref(),
            &MultimodalEvidenceInput {
                tenant_id: 1,
                repo_id: 1,
                modality: MediaModality::Image,
                media_ref: "chart_quasar.png".into(),
                media_bytes: chart_bytes_v1.clone(),
                transcript_or_ocr: "quasar throughput benchmark plot latency breakdown".into(),
                captured_at_ns: 2_000,
                source_revision: "rev-1".into(),
            },
        )
        .unwrap();

        let cfg = RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 10_000,
            hybrid_disk_recurrent_quant: HybridRecurrentQuant::Int8Group32,
            mmproj_fingerprint: Some(TEST_MMPROJ_FP.into()),
            page_hmac_key: Some(PageHmacKey::new(hmac_bytes.clone())),
            ..Default::default()
        };
        let mut rt = MindfallRuntime::new(
            Arc::clone(&store),
            make_tripi_backend(addr, &contract, false),
            Some(Arc::clone(&embedder) as Arc<dyn mongreldb_core::embedding::EmbeddingProvider>),
            cfg,
        )
        .with_kv_page_store(Some(Arc::clone(&page_store)));

        // Integrity check: capturing with mismatched image bytes fails closed!
        let bad_bytes = b"\x89PNG\r\n\x1a\nWRONG-IMAGE-BYTES".to_vec();
        assert!(rt
            .capture_multimodal_hybrid_page(
                &[HybridMultimodalImageInput {
                    memory_id: inv_rec.memory_id,
                    mime_type: "image/png".into(),
                    media_bytes: bad_bytes,
                }],
                None,
                None,
                4096,
                None,
                None,
                None,
                &page_store,
                None,
            )
            .is_err());

        let inv_cap = rt
            .capture_multimodal_hybrid_page(
                &[HybridMultimodalImageInput {
                    memory_id: inv_rec.memory_id,
                    mime_type: "image/png".into(),
                    media_bytes: inv_bytes,
                }],
                None,
                None,
                4096,
                None,
                None,
                None,
                &page_store,
                None,
            )
            .unwrap();
        let inv_page_ref = match inv_cap {
            HybridCaptureOutcome::Published { page_ref, .. } => page_ref,
            other => panic!("expected Published, got {other:?}"),
        };

        let chart_cap = rt
            .capture_multimodal_hybrid_page(
                &[HybridMultimodalImageInput {
                    memory_id: chart_rec_v1.memory_id,
                    mime_type: "image/png".into(),
                    media_bytes: chart_bytes_v1,
                }],
                None,
                None,
                4096,
                None,
                None,
                None,
                &page_store,
                None,
            )
            .unwrap();
        let chart_page_ref = match chart_cap {
            HybridCaptureOutcome::Published { page_ref, .. } => page_ref,
            other => panic!("expected Published, got {other:?}"),
        };
        let chart_man = page_store.read_manifest(&chart_page_ref).unwrap();
        let chart_digest = chart_man.media_digest.clone().unwrap();

        // 1. Arm E retrieval selects chart_quasar.png from MongrelDB and restores its MHSP v3 page!
        let chart_turn = rt
            .run_multimodal_turn_with_hybrid_state(
                "What does the quasar throughput benchmark plot show?",
                None,
                None,
            )
            .unwrap();
        match chart_turn {
            MultimodalHybridTurnOutcome::Restored(out) => {
                assert_eq!(
                    out.injected_page_ref.as_deref(),
                    Some(chart_page_ref.as_str())
                );
                assert_eq!(out.selected_evidence_ids, vec![chart_rec_v1.memory_id]);
                assert_eq!(
                    out.backend_injection_confirmation,
                    BackendInjectionConfirmation::Confirmed
                );
            }
            other => panic!("expected Restored for chart_quasar, got {other:?}"),
        }

        // 2a. Contradictory or empty mmproj override against pinned contract MUST fail closed!
        assert!(
            rt.run_multimodal_turn_with_hybrid_state(
                "What does the quasar throughput benchmark plot show?",
                None,
                Some(TEST_MMPROJ_FP_OTHER),
            )
            .is_err(),
            "conflicting mmproj_fingerprint override must fail closed against contract"
        );
        assert!(
            rt.run_multimodal_turn_with_hybrid_state(
                "What does the quasar throughput benchmark plot show?",
                None,
                Some(""),
            )
            .is_err(),
            "empty mmproj_fingerprint override must fail closed instead of bypassing contract"
        );

        // 2b. A runtime serving a different projector contract MUST deterministically miss!
        let other_mmproj_contract =
            write_test_contract(dir.path(), Some(TEST_MMPROJ_FP_OTHER), TEST_SYS_PROMPT);
        let mut other_mmproj_rt = MindfallRuntime::new(
            Arc::clone(&store),
            make_tripi_backend(addr, &other_mmproj_contract, false),
            Some(Arc::clone(&embedder) as Arc<dyn mongreldb_core::embedding::EmbeddingProvider>),
            RuntimeConfig {
                tenant_id: 1,
                default_repo_id: 1,
                now_ns: 10_000,
                mmproj_fingerprint: Some(TEST_MMPROJ_FP_OTHER.into()),
                page_hmac_key: Some(PageHmacKey::new(hmac_bytes.clone())),
                ..Default::default()
            },
        )
        .with_kv_page_store(Some(Arc::clone(&page_store)));
        let mmproj_miss = other_mmproj_rt
            .run_multimodal_turn_with_hybrid_state(
                "What does the quasar throughput benchmark plot show?",
                None,
                None,
            )
            .unwrap();
        assert!(
            matches!(mmproj_miss, MultimodalHybridTurnOutcome::CacheMiss { .. }),
            "different serving mmproj_fingerprint must deterministically miss"
        );

        // 3. Text-only select_hybrid_page MUST NEVER match an MHSP v3 multimodal page!
        let snap = store.begin_turn_snapshot();
        if let Some(packed) = mindfall::runtime::pack_ordered_hybrid_prefix(
            &store,
            rt.config(),
            Some(&(Arc::clone(&embedder) as Arc<dyn mongreldb_core::embedding::EmbeddingProvider>)),
            "quasar throughput benchmark plot",
            Some(TEST_SYS_PROMPT),
            "\u{241f}MINDFALL-SPLIT\u{241f}",
            snap.snapshot(),
            3_000,
        )
        .unwrap()
        {
            assert!(
                rt.select_hybrid_page(HybridFamily::Qwen4, &packed, &page_store)
                    .unwrap()
                    .is_none(),
                "text-only hybrid selection must NEVER select a multimodal MHSP v3 page"
            );
        }

        // 4. Changed image control (1-byte pixel edit with IDENTICAL OCR text!):
        //    archive_multimodal_evidence supersedes chart_rec_v1 and records a kv_invalidation_outbox
        //    receipt -> deterministic CacheMiss on BOTH retrieval AND explicit media_digest lookup!
        let chart_bytes_v2 = b"\x89PNG\r\n\x1a\nCHART-QUASAR-V1-PIXEL-1".to_vec();
        let chart_rec_v2 = archive_multimodal_evidence(
            &store,
            embedder.as_ref(),
            &MultimodalEvidenceInput {
                tenant_id: 1,
                repo_id: 1,
                modality: MediaModality::Image,
                media_ref: "chart_quasar.png".into(),
                media_bytes: chart_bytes_v2,
                transcript_or_ocr: "quasar throughput benchmark plot latency breakdown".into(),
                captured_at_ns: 3_000,
                source_revision: "rev-2".into(),
            },
        )
        .unwrap();
        assert_ne!(chart_rec_v2.memory_id, chart_rec_v1.memory_id);
        assert_ne!(chart_rec_v2.media_sha256, chart_rec_v1.media_sha256);

        // Historical as_of query still sees v1 at ts=2500, while active query only sees v2.
        let active_charts =
            query_multimodal_evidence(&store, 1, 1, Some(MediaModality::Image), None).unwrap();
        assert!(active_charts
            .iter()
            .any(|r| r.memory_id == chart_rec_v2.memory_id));
        assert!(!active_charts
            .iter()
            .any(|r| r.memory_id == chart_rec_v1.memory_id));
        let hist_charts =
            query_multimodal_evidence(&store, 1, 1, Some(MediaModality::Image), Some(2_500))
                .unwrap();
        assert!(hist_charts
            .iter()
            .any(|r| r.memory_id == chart_rec_v1.memory_id));

        // Outbox MUST contain a pending invalidation receipt for chart_rec_v1.
        let pending = store.pending_kv_invalidation_receipts(1).unwrap();
        assert!(
            pending
                .iter()
                .any(|&(_, mid)| mid == chart_rec_v1.memory_id),
            "superseding changed image must emit kv_invalidation_outbox receipt"
        );

        // Arm E retrieval turn -> deterministic CacheMiss (NEVER reuses stale v1 page!).
        let miss_after_edit = rt
            .run_multimodal_turn_with_hybrid_state(
                "What does the quasar throughput benchmark plot show?",
                None,
                None,
            )
            .unwrap();
        assert!(
            matches!(
                miss_after_edit,
                MultimodalHybridTurnOutcome::CacheMiss { .. }
            ),
            "changed image must produce deterministic CacheMiss, got {miss_after_edit:?}"
        );

        // Even pinning the old v1 media_digest directly -> deterministic CacheMiss!
        let miss_old_digest = rt
            .run_multimodal_turn_with_hybrid_state(
                "What does the quasar throughput benchmark plot show?",
                Some(&chart_digest),
                None,
            )
            .unwrap();
        assert!(
            matches!(
                miss_old_digest,
                MultimodalHybridTurnOutcome::CacheMiss { .. }
            ),
            "stale media_digest after image change must NEVER be reused"
        );

        // Explicit --kv-page pointing at invalidated v1 page fails closed!
        let mut rt_explicit = rt.with_kv_page_ref(Some(chart_page_ref.clone()));
        assert!(
            rt_explicit
                .run_multimodal_turn_with_hybrid_state(
                    "What does the quasar throughput benchmark plot show?",
                    Some(&chart_digest),
                    None,
                )
                .is_err(),
            "explicit --kv-page against invalidated MHSP v3 page must fail closed"
        );

        (inv_page_ref, chart_page_ref, chart_digest)
    };

    // 5. Cold-restart reload: completely fresh MindfallStore, MemoryPageStore, and TriPiBackend
    //    (empty resident map + cold server cache) MUST restore unchanged invoice_zephyr.png from
    //    disk cleanly while keeping invalidated chart_quasar.png permanently stale!
    {
        let mut st = srv_state.lock().unwrap();
        st.resident.clear(); // simulate server cold restart!
    }
    let cold_store = Arc::new(MindfallStore::open(&db_dir).unwrap());
    let cold_embedder = Arc::new(HashEmbeddingProvider::new(32));
    let cold_pages = Arc::new(MemoryPageStore::open(&page_dir).unwrap());
    let cold_cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 10_000,
        hybrid_disk_recurrent_quant: HybridRecurrentQuant::Int8Group32,
        mmproj_fingerprint: Some(TEST_MMPROJ_FP.into()),
        page_hmac_key: Some(PageHmacKey::new(hmac_bytes)),
        ..Default::default()
    };
    let mut cold_rt = MindfallRuntime::new(
        Arc::clone(&cold_store),
        make_tripi_backend(addr, &contract, true),
        Some(Arc::clone(&cold_embedder) as Arc<dyn mongreldb_core::embedding::EmbeddingProvider>),
        cold_cfg,
    )
    .with_kv_page_store(Some(Arc::clone(&cold_pages)));

    // Cold-restart turn on unchanged invoice_zephyr.png -> succeeds cleanly from disk!
    let cold_hit = cold_rt
        .run_multimodal_turn_with_hybrid_state(
            "What is the zephyr invoice 9041 subtotal?",
            None,
            None,
        )
        .unwrap();
    match cold_hit {
        MultimodalHybridTurnOutcome::Restored(out) => {
            assert_eq!(out.injected_page_ref.as_deref(), Some(invoice_ref.as_str()));
            assert_eq!(
                out.backend_injection_confirmation,
                BackendInjectionConfirmation::Confirmed
            );
            assert!(!out.kv_telemetry.as_ref().unwrap().used_resident_handle);
        }
        other => panic!("expected cold-restart Restored for invoice_zephyr, got {other:?}"),
    }

    // Invalidated chart_quasar.png remains deterministically missed even after cold restart!
    let cold_stale_miss = cold_rt
        .run_multimodal_turn_with_hybrid_state(
            "What does the quasar throughput benchmark plot show?",
            Some(&chart_media_digest),
            None,
        )
        .unwrap();
    assert!(
        matches!(
            cold_stale_miss,
            MultimodalHybridTurnOutcome::CacheMiss { .. }
        ),
        "persisted stale invalidation for {chart_page_ref} must survive cold restart"
    );

    // Different system prompt on cold restart -> deterministic CacheMiss!
    let other_sys_contract =
        write_test_contract(dir.path(), Some(TEST_MMPROJ_FP), "Different system prompt.");
    let mut other_sys_rt = MindfallRuntime::new(
        Arc::clone(&cold_store),
        make_tripi_backend(addr, &other_sys_contract, false),
        Some(Arc::clone(&cold_embedder) as Arc<dyn mongreldb_core::embedding::EmbeddingProvider>),
        RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 10_000,
            mmproj_fingerprint: Some(TEST_MMPROJ_FP.into()),
            ..Default::default()
        },
    )
    .with_kv_page_store(Some(Arc::clone(&cold_pages)));
    let sys_miss = other_sys_rt
        .run_multimodal_turn_with_hybrid_state(
            "What is the zephyr invoice 9041 subtotal?",
            None,
            None,
        )
        .unwrap();
    assert!(
        matches!(sys_miss, MultimodalHybridTurnOutcome::CacheMiss { .. }),
        "different system_prompt_sha256 must deterministically miss"
    );

    srv_stop.store(true, Ordering::Release);
    let _ = std::net::TcpStream::connect(addr);
    srv_handle.join().unwrap();
}

#[test]
fn arm_e_multi_image_bundle_order_sensitivity_and_explicit_kv_page_fail_closed() {
    let dir = tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let page_dir = dir.path().join("pages");
    let store = Arc::new(MindfallStore::create(&db_dir, 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    let page_store = Arc::new(MemoryPageStore::open(&page_dir).unwrap());
    let contract = write_test_contract(dir.path(), Some(TEST_MMPROJ_FP), TEST_SYS_PROMPT);

    let srv_state = Arc::new(Mutex::new(MockTriPiMmState {
        cache_cap_bytes: 64 * 1024 * 1024,
        ..Default::default()
    }));
    let srv_stop = Arc::new(AtomicBool::new(false));
    let (addr, srv_handle) =
        spawn_mock_tripi_mm_server(Arc::clone(&srv_state), Arc::clone(&srv_stop));

    let img_a_bytes = b"\x89PNG\r\n\x1a\nMULTI-IMG-A".to_vec();
    let img_b_bytes = b"\x89PNG\r\n\x1a\nMULTI-IMG-B".to_vec();
    let rec_a = archive_multimodal_evidence(
        &store,
        embedder.as_ref(),
        &MultimodalEvidenceInput {
            tenant_id: 1,
            repo_id: 1,
            modality: MediaModality::Image,
            media_ref: "pair_a.png".into(),
            media_bytes: img_a_bytes.clone(),
            transcript_or_ocr: "before architecture diagram".into(),
            captured_at_ns: 1_000,
            source_revision: "rev-1".into(),
        },
    )
    .unwrap();
    let rec_b = archive_multimodal_evidence(
        &store,
        embedder.as_ref(),
        &MultimodalEvidenceInput {
            tenant_id: 1,
            repo_id: 1,
            modality: MediaModality::Image,
            media_ref: "pair_b.png".into(),
            media_bytes: img_b_bytes.clone(),
            transcript_or_ocr: "after architecture diagram".into(),
            captured_at_ns: 1_100,
            source_revision: "rev-1".into(),
        },
    )
    .unwrap();

    let cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 10_000,
        hybrid_disk_recurrent_quant: HybridRecurrentQuant::Int8Group32,
        mmproj_fingerprint: Some(TEST_MMPROJ_FP.into()),
        ..Default::default()
    };
    let mut rt = MindfallRuntime::new(
        Arc::clone(&store),
        make_tripi_backend(addr, &contract, true),
        Some(Arc::clone(&embedder) as Arc<dyn mongreldb_core::embedding::EmbeddingProvider>),
        cfg,
    )
    .with_kv_page_store(Some(Arc::clone(&page_store)));

    // Capture ordered 2-image bundle [imgA, imgB] -> next_image_idx == 2!
    let cap = rt
        .capture_multimodal_hybrid_page(
            &[
                HybridMultimodalImageInput {
                    memory_id: rec_a.memory_id,
                    mime_type: "image/png".into(),
                    media_bytes: img_a_bytes,
                },
                HybridMultimodalImageInput {
                    memory_id: rec_b.memory_id,
                    mime_type: "image/png".into(),
                    media_bytes: img_b_bytes,
                },
            ],
            None,
            None,
            4096,
            None,
            None,
            None,
            &page_store,
            None,
        )
        .unwrap();
    let bundle_ref = match cap {
        HybridCaptureOutcome::Published {
            page_ref,
            ordered_revisions: 2,
            ..
        } => page_ref,
        other => panic!("expected Published bundle with 2 revisions, got {other:?}"),
    };
    let man = page_store.read_manifest(&bundle_ref).unwrap();
    assert_eq!(man.next_image_idx, Some(2));
    assert_eq!(man.mrope_delta, Some(-58));
    assert_eq!(man.mrope_sec, Some([11, 11, 10]));

    // Matching order [A, B] -> Restored cleanly!
    let hit_ab = rt
        .run_multimodal_turn_with_hybrid_state_for_memories(
            "Compare pair_a and pair_b",
            &[rec_a.memory_id, rec_b.memory_id],
            None,
            None,
        )
        .unwrap();
    assert!(matches!(hit_ab, MultimodalHybridTurnOutcome::Restored(_)));

    // Reordered [B, A] -> deterministic CacheMiss (order matters for Canvas M-RoPE & GDN!).
    let miss_ba = rt
        .run_multimodal_turn_with_hybrid_state_for_memories(
            "Compare pair_b and pair_a",
            &[rec_b.memory_id, rec_a.memory_id],
            None,
            None,
        )
        .unwrap();
    assert!(matches!(
        miss_ba,
        MultimodalHybridTurnOutcome::CacheMiss { .. }
    ));

    // Explicit --kv-page with mismatched order [B, A] MUST fail closed (Err), never CacheMiss!
    let mut rt_explicit = rt.with_kv_page_ref(Some(bundle_ref));
    assert!(rt_explicit
        .run_multimodal_turn_with_hybrid_state_for_memories(
            "Compare pair_b and pair_a",
            &[rec_b.memory_id, rec_a.memory_id],
            None,
            None,
        )
        .is_err());

    srv_stop.store(true, Ordering::Release);
    let _ = std::net::TcpStream::connect(addr);
    srv_handle.join().unwrap();
}

#[test]
fn chsp_v3_enable_thinking_precedence_and_v3_budget_geometry() {
    // 1. CHSP v3 + ENABLE_THINKING=1 MUST fail closed with unsupported-version precedence
    //    (not an enable_thinking error).
    let mut raw = [0u8; HYBRID_ENVELOPE_BYTES];
    raw[0..4].copy_from_slice(&CHSP_MAGIC);
    raw[4..6].copy_from_slice(&HYBRID_STATE_PAGE_VERSION_V3.to_le_bytes());
    raw[6..8].copy_from_slice(&0x0001u16.to_le_bytes()); // ENABLE_THINKING=1
    raw[8..12].copy_from_slice(&(MHSP_V3_HEADER_BYTES as u32).to_le_bytes());
    raw[12..16].copy_from_slice(&128u32.to_le_bytes());
    raw[16..20].copy_from_slice(&8u32.to_le_bytes());
    raw[20..24].copy_from_slice(&4096u32.to_le_bytes());
    let err = HybridEnvelope::decode(&raw)
        .expect_err("CHSP v3 + enable_thinking=1 must fail closed")
        .to_string();
    assert!(
        err.contains("version") || err.contains("MHSP"),
        "expected unsupported-version error, got: {err}"
    );
    assert!(
        !err.contains("enable_thinking"),
        "version check must precede enable_thinking check, got: {err}"
    );

    // 2. estimate_mhsp_budget_geometry accounts conservatively for the 44 B v3 header.
    let hdr = Qwen4Header {
        hidden: 16,
        n_layers: 2,
        n_qsa: 1,
        n_gdn: 1,
        n_kv_heads: 2,
        head_dim: 64,
        idx_hd: 4,
        idx_kpool: 2,
        ple_index: 0,
        hc: 2,
        gdn_nk: 2,
        gdn_nv: 4,
        gdn_dk: 8,
        gdn_dv: 32,
        gdn_dconv: 4,
        ple_conv_k: 2,
        ple_ngram: 1,
        vocab: 248_320,
        kv_type: Qwen4KvType::Q8_0,
        has_mtp: 0,
        enable_thinking: 0,
        reserved: 0,
    };
    let rows = vec![
        Qwen4LayerRow {
            layer_id: 0,
            layer_type: MHSP_LAYER_TYPE_QSA,
            presence: MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
            pool_stride: 2,
            n_pool: 0,
            reserved: 0,
        },
        Qwen4LayerRow {
            layer_id: 1,
            layer_type: MHSP_LAYER_TYPE_GDN,
            presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
            pool_stride: 1,
            n_pool: 0,
            reserved: 0,
        },
    ];
    let g_default = estimate_mhsp_budget_geometry(&hdr, &rows).unwrap();
    let g_v1 = estimate_mhsp_budget_geometry_with_version(&hdr, &rows, false).unwrap();
    let g_v3 = estimate_mhsp_budget_geometry_with_version(&hdr, &rows, true).unwrap();
    assert_eq!(g_default, g_v3);
    assert_eq!(
        g_v3.fixed_expanded_bytes,
        g_v1.fixed_expanded_bytes + MHSP_MM_EXT_BYTES as u64
    );
}

#[test]
fn hmac_multimodal_tamper_frozen_bolt_vector_and_streaming_on_disk_v3_tamper() {
    let key = PageHmacKey::new([0x5au8; 32]);

    // 1. Frozen Bolt/text manifest HMAC vector: verify omitting all 5 optional multimodal fields
    //    produces byte-identical canonical JSON and exact HMAC-SHA256 matching legacy v1.2.0.
    let mut bolt = MemoryPageManifest {
        memory_id: 7,
        revision_id: 7,
        parent_id: None,
        lineage_id: 7,
        principal_scope: (1, 1),
        policy_generation: 1,
        transaction_generation: 1,
        valid_from_ts: 100,
        valid_to_ts: VALID_OPEN_END,
        content_hash: "aa".repeat(32),
        source_byte_ranges: vec![(0, 12)],
        tokenizer_fingerprint: TEST_TOK_FP.into(),
        token_ids: vec![1, 2, 3],
        byte_token_map: vec![(0, 12)],
        embedder_fingerprint: "hash-32".into(),
        representation_kind: "mongrel_kv".into(),
        model_fingerprint: TEST_MODEL_FP.into(),
        adapter_fingerprint: None,
        layer_set: vec![0, 1],
        shape: vec![3, 2, 64],
        dtype: "f16".into(),
        quantization: "mixed_v2".into(),
        position_contract: "prefix_restore:n_pos=3:tmax=4096".into(),
        payload_reference: "bolt_frozen_test".into(),
        checksum: "bb".repeat(32),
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
        constituent_memory_ids: vec![7],
        captured_token_origin: None,
        media_digest: None,
        mrope_delta: None,
        mrope_sec: None,
        next_image_idx: None,
        mmproj_fingerprint: None,
    };
    let bolt_json = serde_json::to_string(&bolt).unwrap();
    for forbidden in [
        "media_digest",
        "mrope_delta",
        "mrope_sec",
        "next_image_idx",
        "mmproj_fingerprint",
    ] {
        assert!(
            !bolt_json.contains(forbidden),
            "frozen Bolt JSON must omit optional multimodal key '{forbidden}'"
        );
    }
    bolt.sign_hmac(key.as_bytes()).unwrap();
    let expected_bolt_hmac = bolt.manifest_hmac_hex.clone().unwrap();
    // Frozen pre-Suite-3 Bolt/text HMAC vector (computed from canonical legacy JSON omitting all 5
    // optional multimodal fields): any accidental non-empty serialization breaks this exact hex!
    assert_eq!(
        expected_bolt_hmac,
        "475eee7f2c7f0b7b234f28b1072d02ad80541a84f57f7ba6a63fad3f3430b54a"
    );
    let mut legacy_roundtrip: MemoryPageManifest = serde_json::from_str(&bolt_json).unwrap();
    legacy_roundtrip.manifest_hmac_hex = Some(expected_bolt_hmac);
    legacy_roundtrip.verify_hmac(key.as_bytes()).unwrap();

    // Non-composite manifest with any multimodal field fails validate_composite_schema!
    let mut bad_non_comp = bolt.clone();
    bad_non_comp.mrope_delta = Some(-58);
    assert!(bad_non_comp.validate_composite_schema().is_err());

    // 2. Multimodal manifest HMAC tamper detection across EVERY multimodal field + stripping.
    let media_hex = "99".repeat(32);
    let lat = make_mhsp_v3_bytes(
        73,
        4096,
        -58,
        [11, 11, 10],
        1,
        hex32(&media_hex),
        HybridRecurrentQuant::Int8Group32,
        1,
    );
    let raw = b"mm-raw-payload".to_vec();
    let env = HybridEnvelope::decode(&lat).unwrap();
    let prefix_hex: String = env
        .prefix_token_sha256
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let geom =
        mindfall::memory_page::hybrid_manifest_geometry(HybridFamily::Qwen4, &lat, 73).unwrap();
    let mut mm = MemoryPageManifest {
        memory_id: 11,
        revision_id: 11,
        parent_id: None,
        lineage_id: 11,
        principal_scope: (1, 1),
        policy_generation: 1,
        transaction_generation: 1,
        valid_from_ts: 100,
        valid_to_ts: VALID_OPEN_END,
        content_hash: sha256_bytes_hex(&raw),
        source_byte_ranges: vec![(0, raw.len())],
        tokenizer_fingerprint: TEST_TOK_FP.into(),
        token_ids: Vec::new(),
        byte_token_map: Vec::new(),
        embedder_fingerprint: "hash-32".into(),
        representation_kind: "qwen4_hybrid_state".into(),
        model_fingerprint: TEST_MODEL_FP.into(),
        adapter_fingerprint: Some("00".repeat(32)),
        layer_set: geom.layer_set,
        shape: geom.shape,
        dtype: geom.dtype,
        quantization: geom.quantization,
        position_contract: geom.position_contract,
        payload_reference: "hs_mm_qwen4_tamper_test".into(),
        checksum: compute_combined_checksum(&raw, Some(&lat)),
        manifest_hmac_hex: None,
        manifest_schema: Some(COMPOSITE_MANIFEST_SCHEMA),
        ordered_revisions: vec![OrderedRevision {
            memory_id: 11,
            revision_id: 11,
            lineage_id: 11,
            content_hash: "cc".repeat(32),
            valid_from_ts: 100,
            valid_to_ts: VALID_OPEN_END,
            repo_id: 1,
        }],
        prefix_token_sha256: Some(prefix_hex),
        n_pos: Some(73),
        tmax: Some(4096),
        enable_thinking: Some(false),
        separator: Some("\n".into()),
        family: Some("qwen4".into()),
        question_sha256: None,
        system_prompt_sha256: Some(sha256_bytes_hex(b"")),
        chunk_spans: Vec::new(),
        rank0_chunk_id: None,
        chunk_layout_unknown: false,
        constituent_memory_ids: Vec::new(),
        captured_token_origin: None,
        media_digest: Some(media_hex.clone()),
        mrope_delta: Some(-58),
        mrope_sec: Some([11, 11, 10]),
        next_image_idx: Some(1),
        mmproj_fingerprint: Some(TEST_MMPROJ_FP.into()),
    };
    mm.sign_hmac(key.as_bytes()).unwrap();
    mm.verify_hmac(key.as_bytes()).unwrap();

    // Tamper mmproj_fingerprint, mrope_sec, next_image_idx, and strip fields -> ALL fail HMAC!
    let mut t_mmproj = mm.clone();
    t_mmproj.mmproj_fingerprint = Some(TEST_MMPROJ_FP_OTHER.into());
    assert!(t_mmproj.verify_hmac(key.as_bytes()).is_err());

    let mut t_sec = mm.clone();
    t_sec.mrope_sec = Some([12, 10, 10]);
    assert!(t_sec.verify_hmac(key.as_bytes()).is_err());

    let mut t_idx = mm.clone();
    t_idx.next_image_idx = Some(2);
    assert!(t_idx.verify_hmac(key.as_bytes()).is_err());

    let mut t_strip = mm.clone();
    t_strip.media_digest = None;
    t_strip.next_image_idx = None;
    t_strip.mmproj_fingerprint = None;
    assert!(t_strip.verify_hmac(key.as_bytes()).is_err());

    // Incomplete multimodal schema combos MUST fail validate_composite_schema!
    let mut inc1 = mm.clone();
    inc1.next_image_idx = None;
    assert!(inc1.validate_composite_schema().is_err());

    let mut inc2 = mm.clone();
    inc2.mrope_sec = None;
    assert!(inc2.validate_composite_schema().is_err());

    let mut inc3 = mm.clone();
    inc3.mrope_delta = None;
    assert!(inc3.validate_composite_schema().is_err());

    let mut inc4 = mm.clone();
    inc4.media_digest = None;
    inc4.next_image_idx = None;
    assert!(inc4.validate_composite_schema().is_err());

    // 3. Streaming on-disk v3 tamper & .raw tamper detection in MemoryPageStore!
    let dir = tempdir().unwrap();
    let ps = MemoryPageStore::open(dir.path()).unwrap();
    ps.stage_and_publish(
        &mm,
        &PagePayload {
            raw_bytes: raw.clone(),
            latent_blob: Some(lat.clone()),
        },
    )
    .unwrap();
    assert!(ps.inspect_hybrid_page(&mm.payload_reference).is_ok());

    // 3a. Streaming on-disk integrity (verify_on_disk_page_integrity via quarantine_corrupt_manifest_page):
    //     intact MHSP v3 page MUST NOT be quarantined (Ok(false)), whereas tampering 1 byte inside
    //     [228..272) v3 ext in .lat causes load_verified_for_cartridge, inspect_hybrid_page, AND
    //     streaming on-disk integrity to detect corruption (Ok(true) quarantined)!
    assert!(
        !ps.quarantine_corrupt_manifest_page(&mm.payload_reference, Some(key.as_bytes()))
            .unwrap(),
        "intact MHSP v3 page must pass streaming verify_on_disk_page_integrity without quarantine"
    );
    let lat_path = dir.path().join(format!("{}.lat", mm.payload_reference));
    let mut bad_lat = lat.clone();
    bad_lat[240] ^= 0x01;
    std::fs::write(&lat_path, &bad_lat).unwrap();
    assert!(ps
        .load_verified_for_cartridge(&mm.payload_reference, Some(key.as_bytes()))
        .is_err());
    assert!(ps.inspect_hybrid_page(&mm.payload_reference).is_err());
    // Also verify streaming on-disk v3 header cross-check detects corrupt .lat (even before unlinking):
    assert!(
        ps.quarantine_corrupt_manifest_page(&mm.payload_reference, Some(key.as_bytes()))
            .unwrap(),
        "tampered MHSP v3 [228..272) ext must fail streaming verify_on_disk_page_integrity"
    );
    // Also verify streaming on-disk v3 header cross-check detects a mismatched MHSP v3 header
    // even when .raw + .lat checksums match the manifest!
    let mut mismatch_man = mm.clone();
    mismatch_man.payload_reference = "hs_mm_qwen4_stream_hdr_mismatch".into();
    let other_lat = make_mhsp_v3_bytes(
        73,
        4096,
        -57, // different mrope_delta vs manifest (-58)!
        [11, 11, 10],
        1,
        hex32(&media_hex),
        HybridRecurrentQuant::Int8Group32,
        1,
    );
    mismatch_man.checksum = compute_combined_checksum(&raw, Some(&other_lat));
    mismatch_man.sign_hmac(key.as_bytes()).unwrap();
    std::fs::write(
        dir.path()
            .join(format!("{}.raw", mismatch_man.payload_reference)),
        &raw,
    )
    .unwrap();
    std::fs::write(
        dir.path()
            .join(format!("{}.lat", mismatch_man.payload_reference)),
        &other_lat,
    )
    .unwrap();
    std::fs::write(
        dir.path()
            .join(format!("{}.manifest.json", mismatch_man.payload_reference)),
        serde_json::to_vec_pretty(&mismatch_man).unwrap(),
    )
    .unwrap();
    assert!(
        ps.quarantine_corrupt_manifest_page(&mismatch_man.payload_reference, Some(key.as_bytes()))
            .unwrap(),
        "streaming verify_on_disk_page_integrity must catch MHSP v3 header-vs-manifest mismatch even with matching checksum and HMAC"
    );

    // Re-publish clean page, then tamper .raw -> inspect_hybrid_page MUST fail (never mask raw tamper)!
    ps.stage_and_publish(
        &mm,
        &PagePayload {
            raw_bytes: raw.clone(),
            latent_blob: Some(lat.clone()),
        },
    )
    .unwrap();
    let raw_path = dir.path().join(format!("{}.raw", mm.payload_reference));
    std::fs::write(&raw_path, b"corrupted-raw").unwrap();
    assert!(
        ps.inspect_hybrid_page(&mm.payload_reference).is_err(),
        "inspect_hybrid_page must reject tampered .raw payload"
    );
    let report = ps.inspect_all_pages().unwrap();
    assert_eq!(report.invalid_pages, 1);

    // 3b. Malformed manifest on disk is excluded from BOTH multimodal and text catalog lookups!
    let dir_bad = tempdir().unwrap();
    let ps_bad = MemoryPageStore::open(dir_bad.path()).unwrap();
    let mut bad_man = mm.clone();
    bad_man.payload_reference = "hs_mm_qwen4_malformed_cat".into();
    bad_man.media_digest = Some("not-hex-64".into());
    assert!(ps_bad
        .stage_and_publish(
            &bad_man,
            &PagePayload {
                raw_bytes: raw.clone(),
                latent_blob: Some(lat.clone()),
            },
        )
        .is_err());
    std::fs::write(
        dir_bad
            .path()
            .join(format!("{}.manifest.json", bad_man.payload_reference)),
        serde_json::to_vec_pretty(&bad_man).unwrap(),
    )
    .unwrap();
    let scan_mm = ps_bad
        .scan_hybrid_multimodal_candidates(HybridFamily::Qwen4, 1, &media_hex, &HashSet::new())
        .unwrap();
    assert!(scan_mm.candidates.is_empty());
    let scan_txt = ps_bad
        .scan_hybrid_exact_bundle_candidates(
            HybridFamily::Qwen4,
            1,
            &bad_man.ordered_revisions,
            &HashSet::new(),
        )
        .unwrap();
    assert!(scan_txt.candidates.is_empty());
}

#[test]
fn cross_tenant_507_non_eviction_failed_delete_persistent_507_and_orphan_revoke() {
    let dir = tempdir().unwrap();
    let contract = write_test_contract(dir.path(), Some(TEST_MMPROJ_FP), TEST_SYS_PROMPT);

    let p1 = make_mhsp_v3_bytes(
        73,
        4096,
        -58,
        [11, 11, 10],
        1,
        hex32("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
        HybridRecurrentQuant::Int8Group32,
        1,
    );
    let p2 = make_mhsp_v3_bytes(
        73,
        4096,
        -58,
        [11, 11, 10],
        1,
        hex32("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
        HybridRecurrentQuant::Int8Group32,
        2,
    );
    let p3 = make_mhsp_v3_bytes(
        73,
        4096,
        -58,
        [11, 11, 10],
        1,
        hex32("cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"),
        HybridRecurrentQuant::Int8Group32,
        3,
    );

    let srv_state = Arc::new(Mutex::new(MockTriPiMmState {
        cache_cap_bytes: p1.len() * 2 + 128,
        ..Default::default()
    }));
    let srv_stop = Arc::new(AtomicBool::new(false));
    let (addr, srv_handle) =
        spawn_mock_tripi_mm_server(Arc::clone(&srv_state), Arc::clone(&srv_stop));

    let mut backend = make_tripi_backend(addr, &contract, true);
    backend.ensure_capabilities_discovered();

    // 1. Direct raw load_hybrid_state structural validation rejects truncated v3 BEFORE HTTP!
    let truncated_v3 = &p1[..p1.len() - 8];
    assert!(
        backend
            .load_hybrid_state(HybridFamily::Qwen4, truncated_v3, "mf_t1", None)
            .is_err(),
        "direct load_hybrid_state must reject truncated MHSP v3 payload before upload"
    );
    assert_eq!(srv_state.lock().unwrap().load_uploads, 0);

    // 2. Cross-tenant 507 non-eviction: tenant B occupies 2/2 slots; tenant A loads p3 ->
    //    HTTP 507 MUST NEVER evict tenant B's warm resident leases!
    assert!(matches!(
        backend
            .load_hybrid_state(HybridFamily::Qwen4, &p1, "mf_t2", None)
            .unwrap(),
        HybridLoadOutcome::Stored { n_pos: 73 }
    ));
    backend.record_resident_hybrid_page(HybridFamily::Qwen4, "ref_b1", &[1u8; 32], "mf_t2");
    assert!(matches!(
        backend
            .load_hybrid_state(HybridFamily::Qwen4, &p2, "mf_t2", None)
            .unwrap(),
        HybridLoadOutcome::Stored { n_pos: 73 }
    ));
    backend.record_resident_hybrid_page(HybridFamily::Qwen4, "ref_b2", &[2u8; 32], "mf_t2");
    assert_eq!(backend.resident_hybrid_lease_count(), 2);

    let outcome_t1 = backend
        .load_hybrid_state(HybridFamily::Qwen4, &p3, "mf_t1", None)
        .unwrap();
    assert!(
        matches!(outcome_t1, HybridLoadOutcome::CacheFull),
        "tenant A must get CacheFull rather than evicting tenant B"
    );
    {
        let st = srv_state.lock().unwrap();
        assert!(
            st.delete_requests.iter().all(|(t, _, _)| t != "mf_t2"),
            "tenant A 507 must NEVER send DELETE for tenant B: {:?}",
            st.delete_requests
        );
        assert_eq!(st.resident.len(), 2);
    }
    assert_eq!(backend.resident_hybrid_lease_count(), 2);
    assert_eq!(backend.resident_hybrid_evictions(), 0);

    // 3. Failed DELETE handling + persistent 507 termination:
    //    Oldest H1 fails DELETE (HTTP 500) -> NOT dropped, NOT counted -> skips to H2 (200) ->
    //    H3 loads cleanly!
    let h1 = format!("hs_{}", &sha256_bytes_hex(&p1)[..32]);
    let h2 = format!("hs_{}", &sha256_bytes_hex(&p2)[..32]);
    let h3 = format!("hs_{}", &sha256_bytes_hex(&p3)[..32]);
    {
        let mut st = srv_state.lock().unwrap();
        st.fail_delete_handles.insert(h1.clone());
    }
    let outcome_b3 = backend
        .load_hybrid_state(HybridFamily::Qwen4, &p3, "mf_t2", None)
        .unwrap();
    assert!(
        matches!(outcome_b3, HybridLoadOutcome::Stored { n_pos: 73 }),
        "skipping failed-DELETE victim H1 to revoke H2 must let H3 load cleanly"
    );
    backend.record_resident_hybrid_page(HybridFamily::Qwen4, "ref_b3", &[3u8; 32], "mf_t2");
    assert_eq!(
        backend.resident_hybrid_evictions(),
        1,
        "only verified 200/404 DELETE (H2) may increment resident_hybrid_evictions"
    );
    assert_eq!(
        backend.resident_hybrid_lease_count(),
        2,
        "failed-DELETE H1 must remain tracked alongside newly stored H3"
    );
    {
        let st = srv_state.lock().unwrap();
        assert!(st.resident.contains_key(&("mf_t2".into(), h1.clone())));
        assert!(!st.resident.contains_key(&("mf_t2".into(), h2)));
        assert!(st.resident.contains_key(&("mf_t2".into(), h3.clone())));
    }

    // All remaining victims fail DELETE -> terminates cleanly with CacheFull (no infinite loop!).
    {
        let mut st = srv_state.lock().unwrap();
        st.fail_delete_handles.insert(h3);
    }
    let p4 = make_mhsp_v3_bytes(
        73,
        4096,
        -58,
        [11, 11, 10],
        1,
        hex32("dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"),
        HybridRecurrentQuant::Int8Group32,
        4,
    );
    let persistent_507 = backend
        .load_hybrid_state(HybridFamily::Qwen4, &p4, "mf_t2", None)
        .unwrap();
    assert!(matches!(persistent_507, HybridLoadOutcome::CacheFull));
    assert_eq!(backend.resident_hybrid_evictions(), 1);

    // 4. Orphaned remote lease revoke on error paths even when keep_hybrid_resident == false!
    {
        let mut st = srv_state.lock().unwrap();
        st.resident.clear();
        st.fail_delete_handles.clear();
        st.delete_requests.clear();
        st.cache_cap_bytes = 64 * 1024 * 1024;
        st.override_load_n_pos = Some(999);
    }
    let mut non_res_backend = make_tripi_backend(addr, &contract, false);
    non_res_backend.ensure_capabilities_discovered();
    assert!(non_res_backend
        .load_hybrid_state(HybridFamily::Qwen4, &p1, "mf_t1", None)
        .is_err());
    {
        let st = srv_state.lock().unwrap();
        assert!(
            st.delete_requests
                .iter()
                .any(|(t, h, rev)| t == "mf_t1" && h == &h1 && *rev),
            "n_pos mismatch must unconditionally revoke server page even when keep_hybrid_resident=false"
        );
        assert!(st.resident.is_empty());
    }

    // 4b. Malformed JSON after HTTP 200 admission also revokes unconditionally!
    {
        let mut st = srv_state.lock().unwrap();
        st.delete_requests.clear();
        st.override_load_n_pos = None;
        st.override_load_bad_json = true;
    }
    assert!(non_res_backend
        .load_hybrid_state(HybridFamily::Qwen4, &p1, "mf_t1", None)
        .is_err());
    {
        let st = srv_state.lock().unwrap();
        assert!(
            st.delete_requests
                .iter()
                .any(|(t, h, rev)| t == "mf_t1" && h == &h1 && *rev),
            "200 response parse failure must revoke admitted remote handle"
        );
        assert!(st.resident.is_empty());
    }

    srv_stop.store(true, Ordering::Release);
    let _ = std::net::TcpStream::connect(addr);
    srv_handle.join().unwrap();
}

#[test]
fn suffix_restore_denied_or_omitted_confirmation_fails_closed() {
    let dir = tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path().join("db"), 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    let page_store = Arc::new(MemoryPageStore::open(dir.path().join("pages")).unwrap());
    let contract = write_test_contract(dir.path(), Some(TEST_MMPROJ_FP), TEST_SYS_PROMPT);

    let srv_state = Arc::new(Mutex::new(MockTriPiMmState {
        cache_cap_bytes: 64 * 1024 * 1024,
        ..Default::default()
    }));
    let srv_stop = Arc::new(AtomicBool::new(false));
    let (addr, srv_handle) =
        spawn_mock_tripi_mm_server(Arc::clone(&srv_state), Arc::clone(&srv_stop));

    let img = b"\x89PNG\r\n\x1a\nCONFIRM-GUARD-IMG".to_vec();
    let rec = archive_multimodal_evidence(
        &store,
        embedder.as_ref(),
        &MultimodalEvidenceInput {
            tenant_id: 1,
            repo_id: 1,
            modality: MediaModality::Image,
            media_ref: "confirm_guard.png".into(),
            media_bytes: img.clone(),
            transcript_or_ocr: "confirm guard dashboard metric".into(),
            captured_at_ns: 1_000,
            source_revision: "rev-1".into(),
        },
    )
    .unwrap();
    let mut rt = MindfallRuntime::new(
        Arc::clone(&store),
        make_tripi_backend(addr, &contract, true),
        Some(Arc::clone(&embedder) as Arc<dyn mongreldb_core::embedding::EmbeddingProvider>),
        RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 10_000,
            mmproj_fingerprint: Some(TEST_MMPROJ_FP.into()),
            ..Default::default()
        },
    )
    .with_kv_page_store(Some(Arc::clone(&page_store)));

    rt.capture_multimodal_hybrid_page(
        &[HybridMultimodalImageInput {
            memory_id: rec.memory_id,
            mime_type: "image/png".into(),
            media_bytes: img,
        }],
        None,
        None,
        4096,
        None,
        None,
        None,
        &page_store,
        None,
    )
    .unwrap();

    // Explicit hybrid_state_restored: false -> MUST fail closed (Err), never Restored!
    srv_state.lock().unwrap().override_chat_restored = Some(Some(false));
    let err_denied = rt
        .run_multimodal_turn_with_hybrid_state("What is the confirm guard metric?", None, None)
        .expect_err("denied suffix restore must fail closed");
    assert!(
        err_denied.to_string().contains("Denied"),
        "expected Denied error, got: {err_denied}"
    );

    // Omitted hybrid_state_restored (Unknown) -> MUST fail closed (Err), never Restored!
    srv_state.lock().unwrap().override_chat_restored = Some(None);
    let err_unknown = rt
        .run_multimodal_turn_with_hybrid_state("What is the confirm guard metric?", None, None)
        .expect_err("unconfirmed suffix restore must fail closed");
    assert!(
        err_unknown.to_string().contains("Unknown"),
        "expected Unknown error, got: {err_unknown}"
    );

    srv_stop.store(true, Ordering::Release);
    let _ = std::net::TcpStream::connect(addr);
    srv_handle.join().unwrap();
}

#[test]
fn concurrent_archive_multimodal_evidence_and_prefix_collision_supersession() {
    let dir = tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path().join("db"), 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));

    // 1. Six concurrent threads archiving updates to the exact same (tenant, repo, Image, media_ref)
    //    must serialize atomically under mutation_lock: strictly 1 active row and 5 invalidations!
    let mut handles = Vec::new();
    for i in 0..6usize {
        let s = Arc::clone(&store);
        let e = Arc::clone(&embedder);
        handles.push(thread::spawn(move || {
            archive_multimodal_evidence(
                &s,
                e.as_ref(),
                &MultimodalEvidenceInput {
                    tenant_id: 1,
                    repo_id: 1,
                    modality: MediaModality::Image,
                    media_ref: "race_target.png".into(),
                    media_bytes: format!("IMG-BYTES-WORKER-{i}").into_bytes(),
                    transcript_or_ocr: format!("concurrent ocr worker {i}"),
                    captured_at_ns: 2_000,
                    source_revision: format!("rev-{i}"),
                },
            )
            .unwrap()
        }));
    }
    let mut ids = Vec::new();
    for h in handles {
        ids.push(h.join().unwrap().memory_id);
    }
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(
        ids.len(),
        6,
        "all 6 concurrent archives must get distinct IDs"
    );

    let active = query_multimodal_evidence(&store, 1, 1, Some(MediaModality::Image), None).unwrap();
    let active_for_ref: Vec<_> = active
        .iter()
        .filter(|r| r.media_ref == "race_target.png")
        .collect();
    assert_eq!(
        active_for_ref.len(),
        1,
        "concurrent archive must leave strictly ONE active row (zero TOCTOU duplicates)"
    );
    let pending: HashSet<i64> = store
        .pending_kv_invalidation_receipts(1)
        .unwrap()
        .into_iter()
        .map(|(_, mid)| mid)
        .collect();
    for &id in &ids {
        if id != active_for_ref[0].memory_id {
            assert!(
                pending.contains(&id),
                "superseded concurrent revision {id} must have a kv_invalidation_outbox receipt"
            );
        }
    }

    // 2. Prefix-collision test (>1,024 rows matching FmContains("media/image/pfx")) on a store
    //    WITHOUT symbol_path bitmap index: exact "pfx" MUST still be discovered and superseded!
    let dir_nobmp = tempdir().unwrap();
    let store_nobmp = MindfallStore::create_for_bench(
        dir_nobmp.path().join("db_nobmp"),
        32,
        mongreldb_core::schema::AnnQuantization::Dense,
    )
    .unwrap();
    let mut batch = Vec::with_capacity(1_050);
    for i in 0..1_050i64 {
        let id = store_nobmp.try_next_memory_id().unwrap();
        let content = format!(
            "modality=image media_ref=pfx_{i:04} media_sha256={} media_bytes=4 captured_at_ns=100 source_revision=r1 redactions=0\nfiller",
            "11".repeat(32)
        );
        batch.push(MemoryInput {
            id,
            tenant_id: 1,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "multimodal_evidence".into(),
            origin_lineage_id: id,
            symbol_path: format!("media/image/pfx_{i:04}"),
            sparse_terms: vec![(1, 1.0)],
            content,
            dense_vec: None,
            valid_from_ts: 100,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 100,
            superseded_by: None,
            trust_ring: Default::default(),
        });
    }
    store_nobmp.insert_memory_batch(&batch).unwrap();

    let pfx_v1 = archive_multimodal_evidence(
        &store_nobmp,
        embedder.as_ref(),
        &MultimodalEvidenceInput {
            tenant_id: 1,
            repo_id: 1,
            modality: MediaModality::Image,
            media_ref: "pfx".into(),
            media_bytes: b"PFX-V1".to_vec(),
            transcript_or_ocr: "exact prefix target v1".into(),
            captured_at_ns: 200,
            source_revision: "v1".into(),
        },
    )
    .unwrap();
    let pfx_v2 = archive_multimodal_evidence(
        &store_nobmp,
        embedder.as_ref(),
        &MultimodalEvidenceInput {
            tenant_id: 1,
            repo_id: 1,
            modality: MediaModality::Image,
            media_ref: "pfx".into(),
            media_bytes: b"PFX-V2".to_vec(),
            transcript_or_ocr: "exact prefix target v2".into(),
            captured_at_ns: 300,
            source_revision: "v2".into(),
        },
    )
    .unwrap();
    assert_ne!(pfx_v1.memory_id, pfx_v2.memory_id);
    let rec_v1 = store_nobmp.get_memory(pfx_v1.memory_id).unwrap().unwrap();
    assert_eq!(
        rec_v1.state, "superseded",
        "exact symbol_path past 1,024 FmContains collisions must still be superseded"
    );
    let inv_nobmp = store_nobmp.pending_kv_invalidation_receipts(1).unwrap();
    assert!(inv_nobmp.iter().any(|&(_, mid)| mid == pfx_v1.memory_id));
}

#[test]
fn page_ref_non_collision_public_select_auth_canvas_only_isolation_async_compile_and_crowded_text()
{
    let dir = tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path().join("db"), 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    let page_store = Arc::new(MemoryPageStore::open(dir.path().join("pages")).unwrap());
    let contract = write_test_contract(dir.path(), Some(TEST_MMPROJ_FP), TEST_SYS_PROMPT);

    let srv_state = Arc::new(Mutex::new(MockTriPiMmState {
        cache_cap_bytes: 64 * 1024 * 1024,
        ..Default::default()
    }));
    let srv_stop = Arc::new(AtomicBool::new(false));
    let (addr, srv_handle) =
        spawn_mock_tripi_mm_server(Arc::clone(&srv_state), Arc::clone(&srv_stop));

    let same_img = b"\x89PNG\r\n\x1a\nIDENTICAL-MEDIA-BYTES".to_vec();
    let rec_t1_r1 = archive_multimodal_evidence(
        &store,
        embedder.as_ref(),
        &MultimodalEvidenceInput {
            tenant_id: 1,
            repo_id: 1,
            modality: MediaModality::Image,
            media_ref: "shared.png".into(),
            media_bytes: same_img.clone(),
            transcript_or_ocr: "nebula quantum telemetry chart".into(),
            captured_at_ns: 1_000,
            source_revision: "r1".into(),
        },
    )
    .unwrap();
    let rec_t1_r2 = archive_multimodal_evidence(
        &store,
        embedder.as_ref(),
        &MultimodalEvidenceInput {
            tenant_id: 1,
            repo_id: 2,
            modality: MediaModality::Image,
            media_ref: "shared.png".into(),
            media_bytes: same_img.clone(),
            transcript_or_ocr: "secret repo2 telemetry chart".into(),
            captured_at_ns: 1_000,
            source_revision: "r1".into(),
        },
    )
    .unwrap();
    let rec_t2_r1 = archive_multimodal_evidence(
        &store,
        embedder.as_ref(),
        &MultimodalEvidenceInput {
            tenant_id: 2,
            repo_id: 1,
            modality: MediaModality::Image,
            media_ref: "shared.png".into(),
            media_bytes: same_img.clone(),
            transcript_or_ocr: "tenant2 telemetry chart".into(),
            captured_at_ns: 1_000,
            source_revision: "r1".into(),
        },
    )
    .unwrap();

    let mk_rt = |tenant_id: i64, repo_id: i64, allowed_repos: Option<HashSet<i64>>| {
        MindfallRuntime::new(
            Arc::clone(&store),
            make_tripi_backend(addr, &contract, false),
            Some(Arc::clone(&embedder) as Arc<dyn mongreldb_core::embedding::EmbeddingProvider>),
            RuntimeConfig {
                tenant_id,
                default_repo_id: repo_id,
                allowed_repos,
                now_ns: 10_000,
                hybrid_disk_recurrent_quant: HybridRecurrentQuant::Int8Group32,
                mmproj_fingerprint: Some(TEST_MMPROJ_FP.into()),
                ..Default::default()
            },
        )
        .with_kv_page_store(Some(Arc::clone(&page_store)))
    };

    // 1. Identical media across (t1,r1), (t1,r2), (t2,r1), and re-archived (t1,r1) publish
    //    into the SAME MemoryPageStore with 4 distinct non-colliding page_refs!
    let mut rt_t1_r1 = mk_rt(1, 1, Some(HashSet::from([1])));
    let ref_t1_r1 = match rt_t1_r1
        .capture_multimodal_hybrid_page(
            &[HybridMultimodalImageInput {
                memory_id: rec_t1_r1.memory_id,
                mime_type: "image/png".into(),
                media_bytes: same_img.clone(),
            }],
            None,
            None,
            4096,
            None,
            None,
            None,
            &page_store,
            None,
        )
        .unwrap()
    {
        HybridCaptureOutcome::Published { page_ref, .. } => page_ref,
        other => panic!("expected Published, got {other:?}"),
    };

    let mut rt_t1_r2 = mk_rt(1, 2, Some(HashSet::from([2])));
    let ref_t1_r2 = match rt_t1_r2
        .capture_multimodal_hybrid_page(
            &[HybridMultimodalImageInput {
                memory_id: rec_t1_r2.memory_id,
                mime_type: "image/png".into(),
                media_bytes: same_img.clone(),
            }],
            None,
            None,
            4096,
            None,
            None,
            None,
            &page_store,
            None,
        )
        .unwrap()
    {
        HybridCaptureOutcome::Published { page_ref, .. } => page_ref,
        other => panic!("expected Published for repo 2, got {other:?}"),
    };

    let mut rt_t2_r1 = mk_rt(2, 1, Some(HashSet::from([1])));
    let ref_t2_r1 = match rt_t2_r1
        .capture_multimodal_hybrid_page(
            &[HybridMultimodalImageInput {
                memory_id: rec_t2_r1.memory_id,
                mime_type: "image/png".into(),
                media_bytes: same_img.clone(),
            }],
            None,
            None,
            4096,
            None,
            None,
            None,
            &page_store,
            None,
        )
        .unwrap()
    {
        HybridCaptureOutcome::Published { page_ref, .. } => page_ref,
        other => panic!("expected Published for tenant 2, got {other:?}"),
    };

    // 2. Public select_multimodal_hybrid_page() MUST enforce allowed_repos & active authorization!
    let repo2_digest = page_store
        .read_manifest(&ref_t1_r2)
        .unwrap()
        .media_digest
        .unwrap();
    let rec_t1_r1_v2 = archive_multimodal_evidence(
        &store,
        embedder.as_ref(),
        &MultimodalEvidenceInput {
            tenant_id: 1,
            repo_id: 1,
            modality: MediaModality::Image,
            media_ref: "shared.png".into(),
            media_bytes: same_img.clone(),
            transcript_or_ocr: "nebula quantum telemetry chart".into(),
            captured_at_ns: 2_000,
            source_revision: "r2".into(),
        },
    )
    .unwrap();
    let leaked = rt_t1_r1
        .select_multimodal_hybrid_page(
            None,
            Some(&repo2_digest),
            None,
            Some(TEST_SYS_PROMPT),
            &page_store,
        )
        .unwrap();
    assert!(
        leaked.is_none(),
        "public select_multimodal_hybrid_page for repo 1 must NEVER return repo 2's page or superseded repo 1 page"
    );

    let ref_t1_r1_v2 = match rt_t1_r1
        .capture_multimodal_hybrid_page(
            &[HybridMultimodalImageInput {
                memory_id: rec_t1_r1_v2.memory_id,
                mime_type: "image/png".into(),
                media_bytes: same_img.clone(),
            }],
            None,
            None,
            4096,
            None,
            None,
            None,
            &page_store,
            None,
        )
        .unwrap()
    {
        HybridCaptureOutcome::Published { page_ref, .. } => page_ref,
        other => panic!("expected Published for re-archived identical image, got {other:?}"),
    };
    let all_refs = HashSet::from([
        ref_t1_r1.clone(),
        ref_t1_r2.clone(),
        ref_t2_r1.clone(),
        ref_t1_r1_v2.clone(),
    ]);
    assert_eq!(
        all_refs.len(),
        4,
        "identical media across tenants/repos/re-archives must produce 4 distinct page_refs"
    );

    // 3. Crowded text retrieval (P2-6): 90 matching text `note` memories MUST NOT crowd out
    //    `multimodal_evidence` because MEMORY_KIND is filtered inside MongrelDB!
    let mut text_batch = Vec::with_capacity(90);
    for i in 0..90usize {
        let id = store.try_next_memory_id().unwrap();
        let text = format!("nebula quantum telemetry chart exact text note number {i}");
        let ctrl = mongreldb_core::ExecutionControl::new(None);
        let vec = embedder
            .embed(mongreldb_core::EmbeddingRequest {
                texts: &[text.as_str()],
                control: &ctrl,
                trace_id: "crowd-text",
            })
            .unwrap()
            .vectors
            .into_iter()
            .next();
        text_batch.push(MemoryInput {
            id,
            tenant_id: 1,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "note".into(),
            origin_lineage_id: id,
            symbol_path: format!("notes/crowd_{i}.md"),
            sparse_terms: encode_boosted_sparse_terms(&text, 2.5),
            content: text,
            dense_vec: vec,
            valid_from_ts: 1_500,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 1_500,
            superseded_by: None,
            trust_ring: Default::default(),
        });
    }
    store.insert_memory_batch(&text_batch).unwrap();
    let crowded_turn = rt_t1_r1
        .run_multimodal_turn_with_hybrid_state(
            "What does the nebula quantum telemetry chart show?",
            None,
            None,
        )
        .unwrap();
    match crowded_turn {
        MultimodalHybridTurnOutcome::Restored(out) => {
            assert_eq!(out.injected_page_ref.as_deref(), Some(ref_t1_r1_v2.as_str()));
            assert_eq!(out.selected_evidence_ids, vec![rec_t1_r1_v2.memory_id]);
        }
        other => panic!("DB-side memory_kind filter must find multimodal_evidence despite 90 matching text notes, got {other:?}"),
    }

    // 4. Canvas-only (HAS_CANVAS_MROPE=0x02, HAS_MEDIA=0) MHSP v3 page MUST be rejected by
    //    text-only select_hybrid_page (P1-5)!
    let canvas_only_bytes = {
        let mut dec = Qwen4StatePage::decode(&make_mhsp_v3_bytes(
            73,
            4096,
            -58,
            [11, 11, 10],
            1,
            hex32("eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"),
            HybridRecurrentQuant::Int8Group32,
            7,
        ))
        .unwrap();
        dec.multimodal_ext = Some(MhspMultimodalExt {
            mrope_delta: -58,
            mrope_sec: [11, 11, 10],
            mm_flags: MHSP_MM_FLAG_HAS_CANVAS_MROPE,
            next_image_idx: 0,
            media_digest: [0u8; 32],
        });
        dec.encode_v3(HybridRecurrentQuant::Int8Group32).unwrap()
    };
    let text_rec = store.get_memory(text_batch[0].id).unwrap().unwrap();
    let canvas_raw = b"canvas-only-raw".to_vec();
    let canvas_env = HybridEnvelope::decode(&canvas_only_bytes).unwrap();
    let canvas_prefix: String = canvas_env
        .prefix_token_sha256
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let canvas_geom = mindfall::memory_page::hybrid_manifest_geometry(
        HybridFamily::Qwen4,
        &canvas_only_bytes,
        73,
    )
    .unwrap();
    let canvas_ref = "hs_qwen4_canvas_only_test";
    let canvas_man = MemoryPageManifest {
        memory_id: text_rec.id,
        revision_id: text_rec.id,
        parent_id: None,
        lineage_id: text_rec.origin_lineage_id,
        principal_scope: (1, 1),
        policy_generation: 1,
        transaction_generation: 1,
        valid_from_ts: text_rec.valid_from_ts,
        valid_to_ts: text_rec.valid_to_ts,
        content_hash: sha256_bytes_hex(&canvas_raw),
        source_byte_ranges: vec![(0, canvas_raw.len())],
        tokenizer_fingerprint: TEST_TOK_FP.into(),
        token_ids: Vec::new(),
        byte_token_map: Vec::new(),
        embedder_fingerprint: "hash-32".into(),
        representation_kind: "qwen4_hybrid_state".into(),
        model_fingerprint: TEST_MODEL_FP.into(),
        adapter_fingerprint: Some("00".repeat(32)),
        layer_set: canvas_geom.layer_set,
        shape: canvas_geom.shape,
        dtype: canvas_geom.dtype,
        quantization: canvas_geom.quantization,
        position_contract: canvas_geom.position_contract,
        payload_reference: canvas_ref.into(),
        checksum: compute_combined_checksum(&canvas_raw, Some(&canvas_only_bytes)),
        manifest_hmac_hex: None,
        manifest_schema: Some(COMPOSITE_MANIFEST_SCHEMA),
        ordered_revisions: vec![OrderedRevision {
            memory_id: text_rec.id,
            revision_id: text_rec.id,
            lineage_id: text_rec.origin_lineage_id,
            content_hash: sha256_bytes_hex(text_rec.content.as_bytes()),
            valid_from_ts: text_rec.valid_from_ts,
            valid_to_ts: text_rec.valid_to_ts,
            repo_id: text_rec.repo_id,
        }],
        prefix_token_sha256: Some(canvas_prefix),
        n_pos: Some(73),
        tmax: Some(4096),
        enable_thinking: Some(false),
        separator: Some("\n\n".into()),
        family: Some("qwen4".into()),
        question_sha256: None,
        system_prompt_sha256: Some(sha256_bytes_hex(TEST_SYS_PROMPT.as_bytes())),
        chunk_spans: Vec::new(),
        rank0_chunk_id: None,
        chunk_layout_unknown: false,
        constituent_memory_ids: Vec::new(),
        captured_token_origin: None,
        media_digest: None,
        mrope_delta: Some(-58),
        mrope_sec: Some([11, 11, 10]),
        next_image_idx: None,
        mmproj_fingerprint: None,
    };
    page_store
        .stage_and_publish(
            &canvas_man,
            &PagePayload {
                raw_bytes: canvas_raw,
                latent_blob: Some(canvas_only_bytes),
            },
        )
        .unwrap();
    let packed_for_text = mindfall::runtime::PackedHybridPrefix {
        packed_evidence: String::new(),
        ordered_revisions: canvas_man.ordered_revisions.clone(),
        raw_bytes: Vec::new(),
        question: "q".into(),
        system_prompt: Some(TEST_SYS_PROMPT.into()),
        system_prompt_sha256: sha256_bytes_hex(TEST_SYS_PROMPT.as_bytes()),
        question_sha256: sha256_bytes_hex(b"q"),
        messages: Vec::new(),
        separator: "\n\n".into(),
    };
    assert!(
        rt_t1_r1
            .select_hybrid_page(HybridFamily::Qwen4, &packed_for_text, &page_store)
            .unwrap()
            .is_none(),
        "text-only select_hybrid_page must reject Canvas-only MHSP v3 pages"
    );
    let rt_exp_canvas =
        mk_rt(1, 1, Some(HashSet::from([1]))).with_kv_page_ref(Some(canvas_ref.into()));
    assert!(
        rt_exp_canvas
            .select_hybrid_page(HybridFamily::Qwen4, &packed_for_text, &page_store)
            .is_err(),
        "explicit --kv-page pointing at Canvas-only MHSP v3 must fail closed on text-only select"
    );

    // 5. CompiledPageArtifact::from_hybrid_state propagates hybrid_mmproj_fingerprint and checks
    //    next_image_idx == evidence_items.len() (P1-10)!
    let mm_rec = store.get_memory(rec_t1_r1_v2.memory_id).unwrap().unwrap();
    let v3_one_img = make_mhsp_v3_bytes(
        73,
        4096,
        -58,
        [11, 11, 10],
        1,
        hex32("abababababababababababababababababababababababababababababababab"),
        HybridRecurrentQuant::Int8Group32,
        9,
    );
    let req_ok = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        1,
        1,
        std::slice::from_ref(&mm_rec),
        Some(TEST_MODEL_FP.into()),
        Some(TEST_TOK_FP.into()),
        None,
    )
    .unwrap()
    .with_hybrid_mmproj_fingerprint(Some(TEST_MMPROJ_FP.into()))
    .unwrap();
    let art = CompiledPageArtifact::from_hybrid_state(
        &req_ok,
        "hs_mm_async_ok",
        v3_one_img,
        Some(TEST_TOK_FP),
        Some(TEST_MODEL_FP),
        None,
        None,
    )
    .unwrap();
    assert_eq!(
        art.manifest.mmproj_fingerprint.as_deref(),
        Some(TEST_MMPROJ_FP)
    );
    assert_eq!(art.manifest.next_image_idx, Some(1));

    let v3_two_img = make_mhsp_v3_bytes(
        73,
        4096,
        -58,
        [11, 11, 10],
        2,
        hex32("cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd"),
        HybridRecurrentQuant::Int8Group32,
        10,
    );
    assert!(
        CompiledPageArtifact::from_hybrid_state(
            &req_ok,
            "hs_mm_async_bad_idx",
            v3_two_img,
            Some(TEST_TOK_FP),
            Some(TEST_MODEL_FP),
            None,
            None,
        )
        .is_err(),
        "async compile must fail closed when MHSP v3 next_image_idx != evidence_items.len()"
    );

    srv_stop.store(true, Ordering::Release);
    let _ = std::net::TcpStream::connect(addr);
    srv_handle.join().unwrap();
}

#[test]
fn clear_hybrid_state_tenant_binding_and_cross_tenant_stage_guard() {
    let dir = tempdir().unwrap();
    let contract = write_test_contract(dir.path(), Some(TEST_MMPROJ_FP), TEST_SYS_PROMPT);
    let srv_state = Arc::new(Mutex::new(MockTriPiMmState {
        cache_cap_bytes: 64 * 1024 * 1024,
        ..Default::default()
    }));
    let srv_stop = Arc::new(AtomicBool::new(false));
    let (addr, srv_handle) =
        spawn_mock_tripi_mm_server(Arc::clone(&srv_state), Arc::clone(&srv_stop));

    let page = make_mhsp_v3_bytes(
        73,
        4096,
        -58,
        [11, 11, 10],
        1,
        hex32("1212121212121212121212121212121212121212121212121212121212121212"),
        HybridRecurrentQuant::Int8Group32,
        1,
    );
    let handle = format!("hs_{}", &sha256_bytes_hex(&page)[..32]);

    // Seed tenant A's resident page on server via a separate backend.
    let mut backend_a = make_tripi_backend(addr, &contract, true);
    backend_a.ensure_capabilities_discovered();
    assert!(matches!(
        backend_a
            .load_hybrid_state(HybridFamily::Qwen4, &page, "mf_t1", None)
            .unwrap(),
        HybridLoadOutcome::Stored { n_pos: 73 }
    ));

    // Shared non-resident backend whose runtime_tenant_id is "mf_t1" loads identical bytes
    // for tenant "mf_t2", then clears BEFORE calling stage_* -> MUST revoke strictly "mf_t2"!
    let mut shared = make_tripi_backend(addr, &contract, false);
    shared.ensure_capabilities_discovered();
    shared.set_tenant_id("mf_t1".into());
    assert!(matches!(
        shared
            .load_hybrid_state(HybridFamily::Qwen4, &page, "mf_t2", None)
            .unwrap(),
        HybridLoadOutcome::Stored { n_pos: 73 }
    ));
    // Staging under the wrong tenant ("mf_t1") MUST fail closed!
    assert!(
        shared
            .stage_hybrid_restore(
                "mf_t1",
                vec![serde_json::json!({"role":"user","content":"q"})]
            )
            .is_err(),
        "staging hybrid restore under different tenant must fail closed"
    );
    assert!(
        shared
            .stage_multimodal_hybrid_restore(
                "mf_t1",
                vec![serde_json::json!({"role":"user","content":"q"})],
                "1212121212121212121212121212121212121212121212121212121212121212",
            )
            .is_err(),
        "staging multimodal hybrid restore under different tenant must fail closed"
    );

    shared.clear_hybrid_state();
    {
        let st = srv_state.lock().unwrap();
        assert!(
            st.delete_requests
                .iter()
                .any(|(t, h, rev)| t == "mf_t2" && h == &handle && *rev),
            "clear_hybrid_state must revoke the bound tenant mf_t2"
        );
        assert!(
            st.delete_requests.iter().all(|(t, _, _)| t != "mf_t1"),
            "clear_hybrid_state must NEVER fall back to runtime_tenant_id mf_t1: {:?}",
            st.delete_requests
        );
        assert!(
            st.resident.contains_key(&("mf_t1".into(), handle.clone())),
            "tenant mf_t1 resident page on server must remain untouched"
        );
        assert!(
            !st.resident.contains_key(&("mf_t2".into(), handle)),
            "tenant mf_t2 page must be removed"
        );
    }

    srv_stop.store(true, Ordering::Release);
    let _ = std::net::TcpStream::connect(addr);
    srv_handle.join().unwrap();
}

#[test]
fn direct_load_wire_validation_rejects_nonfinite_i8min_bad_tok_hist_and_prefix_sha() {
    let dir = tempdir().unwrap();
    let contract = write_test_contract(dir.path(), Some(TEST_MMPROJ_FP), TEST_SYS_PROMPT);
    let srv_state = Arc::new(Mutex::new(MockTriPiMmState {
        cache_cap_bytes: 64 * 1024 * 1024,
        ..Default::default()
    }));
    let srv_stop = Arc::new(AtomicBool::new(false));
    let (addr, srv_handle) =
        spawn_mock_tripi_mm_server(Arc::clone(&srv_state), Arc::clone(&srv_stop));

    let mut backend = make_tripi_backend(addr, &contract, false);
    backend.ensure_capabilities_discovered();

    let valid = make_mhsp_v3_bytes(
        73,
        4096,
        -58,
        [11, 11, 10],
        1,
        hex32("3434343434343434343434343434343434343434343434343434343434343434"),
        HybridRecurrentQuant::Int8Group32,
        1,
    );
    let dec = Qwen4StatePage::decode(&valid).unwrap();
    let sizes = estimate_mhsp_page_sizes_with_version(
        &dec.header,
        &dec.layers.iter().map(|l| l.row).collect::<Vec<_>>(),
        73,
        HybridRecurrentQuant::Int8Group32,
        true,
    )
    .unwrap();
    let tail_start = (sizes.wire_total_bytes - sizes.tail_bytes) as usize;
    let ple_bytes = dec.header.ple_conv_elements().unwrap() * 4;
    let tok_hist_start = tail_start + ple_bytes;
    let nextn_start = tok_hist_start + 73 * 4;
    let gdn_state_bytes = HybridRecurrentQuant::Int8Group32
        .encoded_byte_len(dec.header.gdn_state_elements().unwrap(), "gdn")
        .unwrap();
    let gdn_state_start = tail_start - gdn_state_bytes;

    // 1. Non-finite FP32 (NaN) in last_h_nextn -> rejected before HTTP upload!
    let mut bad_nan = valid.clone();
    bad_nan[nextn_start..nextn_start + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(backend
        .load_hybrid_state(HybridFamily::Qwen4, &bad_nan, "mf_t1", None)
        .is_err());

    // 2. Non-canonical Int8Group32 value -128 (0x80) in GDN state -> rejected!
    let mut bad_i8min = valid.clone();
    bad_i8min[gdn_state_start + 2] = 0x80u8;
    assert!(backend
        .load_hybrid_state(HybridFamily::Qwen4, &bad_i8min, "mf_t1", None)
        .is_err());

    // 3. Negative FP16 scale in Int8Group32 GDN state -> rejected!
    let mut bad_neg_scale = valid.clone();
    bad_neg_scale[gdn_state_start..gdn_state_start + 2].copy_from_slice(&0xBC00u16.to_le_bytes());
    assert!(backend
        .load_hybrid_state(HybridFamily::Qwen4, &bad_neg_scale, "mf_t1", None)
        .is_err());

    // 4. Zero scale with non-zero quantized element -> rejected!
    let mut bad_zero_scale = valid.clone();
    bad_zero_scale[gdn_state_start..gdn_state_start + 2].copy_from_slice(&0x0000u16.to_le_bytes());
    bad_zero_scale[gdn_state_start + 2] = 1u8;
    assert!(backend
        .load_hybrid_state(HybridFamily::Qwen4, &bad_zero_scale, "mf_t1", None)
        .is_err());

    // 5. Out-of-vocab tok_hist entry -> rejected!
    let mut bad_tok = valid.clone();
    let oov = (dec.header.vocab as i32) + 5;
    bad_tok[tok_hist_start..tok_hist_start + 4].copy_from_slice(&oov.to_le_bytes());
    assert!(backend
        .load_hybrid_state(HybridFamily::Qwen4, &bad_tok, "mf_t1", None)
        .is_err());

    // 6. Valid tok_hist that disagrees with envelope.prefix_token_sha256 -> rejected!
    let mut bad_pfx = valid.clone();
    bad_pfx[tok_hist_start..tok_hist_start + 4].copy_from_slice(&42i32.to_le_bytes());
    assert!(backend
        .load_hybrid_state(HybridFamily::Qwen4, &bad_pfx, "mf_t1", None)
        .is_err());

    assert_eq!(
        srv_state.lock().unwrap().load_uploads,
        0,
        "all 6 malformed direct uploads must be rejected client-side before any HTTP POST"
    );

    srv_stop.store(true, Ordering::Release);
    let _ = std::net::TcpStream::connect(addr);
    srv_handle.join().unwrap();
}

#[test]
fn seeded_multi_duplicate_retirement_lock_free_embedder_64_cap_and_mmproj_prefix_key() {
    struct StoreTouchingEmbedder {
        store: Arc<MindfallStore>,
        inner: HashEmbeddingProvider,
    }
    impl mongreldb_core::EmbeddingProvider for StoreTouchingEmbedder {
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
        fn normalization(&self) -> mongreldb_core::EmbeddingNormalization {
            self.inner.normalization()
        }
        fn preprocessing_version(&self) -> &str {
            self.inner.preprocessing_version()
        }
        fn embed(
            &self,
            req: mongreldb_core::EmbeddingRequest<'_>,
        ) -> std::result::Result<mongreldb_core::EmbeddingResponse, mongreldb_core::EmbeddingError>
        {
            // Execute a real write on `store` (which acquires `mutation_lock`!) from inside
            // `embed()` to prove `archive_multimodal_evidence` does NOT hold `mutation_lock`
            // across `embedder.embed(...)` (would immediately deadlock if held!).
            let probe_id = self.store.try_next_memory_id().unwrap();
            let _ = self.store.insert_memory(&MemoryInput {
                id: probe_id,
                tenant_id: 99,
                repo_id: 99,
                state: "active".into(),
                memory_kind: "note".into(),
                origin_lineage_id: probe_id,
                symbol_path: format!("embedder_lock_probe/{probe_id}"),
                sparse_terms: vec![(1, 1.0)],
                content: "lock-free embedder probe".into(),
                dense_vec: None,
                valid_from_ts: 1,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 1,
                superseded_by: None,
                trust_ring: Default::default(),
            });
            self.inner.embed(req)
        }
    }

    let dir = tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path().join("db"), 32).unwrap());

    // 1. Seed 3 pre-existing active duplicate multimodal_evidence rows with identical symbol_path.
    let mut seeded_ids = Vec::new();
    let mut seed_batch = Vec::new();
    for (idx, ts) in [100i64, 200, 300].into_iter().enumerate() {
        let id = store.try_next_memory_id().unwrap();
        seeded_ids.push(id);
        seed_batch.push(MemoryInput {
            id,
            tenant_id: 1,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "multimodal_evidence".into(),
            origin_lineage_id: seeded_ids[0],
            symbol_path: "media/image/dup_seed.png".into(),
            sparse_terms: vec![(1, 1.0)],
            content: format!(
                "modality=image media_ref=dup_seed.png media_sha256={} media_bytes=4 captured_at_ns={ts} source_revision=seed-{idx} redactions=0\nseed {idx}",
                "aa".repeat(32)
            ),
            dense_vec: None,
            valid_from_ts: ts,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: ts,
            superseded_by: None,
            trust_ring: Default::default(),
        });
    }
    store.insert_memory_batch(&seed_batch).unwrap();

    let lock_free_embedder = StoreTouchingEmbedder {
        store: Arc::clone(&store),
        inner: HashEmbeddingProvider::new(32),
    };
    let replaced = archive_multimodal_evidence(
        &store,
        &lock_free_embedder,
        &MultimodalEvidenceInput {
            tenant_id: 1,
            repo_id: 1,
            modality: MediaModality::Image,
            media_ref: "dup_seed.png".into(),
            media_bytes: b"NEW-DUP-REPLACE".to_vec(),
            transcript_or_ocr: "replacement caption".into(),
            captured_at_ns: 150, // intentionally older than ts=300 to test monotonic bump!
            source_revision: "rev-final".into(),
        },
    )
    .unwrap();
    assert_eq!(replaced.captured_at_ns, 301);

    // Primary newest duplicate (ts=300) is superseded; both older duplicates (ts=100,200) are
    // retired; ALL 3 seeded duplicates have pending kv_invalidation_outbox receipts!
    assert_eq!(
        store.get_memory(seeded_ids[2]).unwrap().unwrap().state,
        "superseded"
    );
    assert_eq!(
        store.get_memory(seeded_ids[0]).unwrap().unwrap().state,
        "retired"
    );
    assert_eq!(
        store.get_memory(seeded_ids[1]).unwrap().unwrap().state,
        "retired"
    );
    let pending: HashSet<i64> = store
        .pending_kv_invalidation_receipts(1)
        .unwrap()
        .into_iter()
        .map(|(_, mid)| mid)
        .collect();
    for &sid in &seeded_ids {
        assert!(
            pending.contains(&sid),
            "every superseded/retired duplicate {sid} must emit a kv_invalidation_outbox receipt"
        );
    }

    // 2. Shared validate_multimodal_fields() & stage_and_publish() enforce
    //    next_image_idx == ordered_revisions.len() (P1-4)!
    let page_store = MemoryPageStore::open(dir.path().join("pages")).unwrap();
    let lat_1 = make_mhsp_v3_bytes(
        73,
        4096,
        -58,
        [11, 11, 10],
        1,
        hex32("5656565656565656565656565656565656565656565656565656565656565656"),
        HybridRecurrentQuant::Int8Group32,
        1,
    );
    let raw_1 = b"card-check".to_vec();
    let env_1 = HybridEnvelope::decode(&lat_1).unwrap();
    let pfx_1: String = env_1
        .prefix_token_sha256
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let geom_1 =
        mindfall::memory_page::hybrid_manifest_geometry(HybridFamily::Qwen4, &lat_1, 73).unwrap();
    let bad_card_man = MemoryPageManifest {
        memory_id: replaced.memory_id,
        revision_id: replaced.memory_id,
        parent_id: None,
        lineage_id: replaced.memory_id,
        principal_scope: (1, 1),
        policy_generation: 1,
        transaction_generation: 1,
        valid_from_ts: 301,
        valid_to_ts: VALID_OPEN_END,
        content_hash: sha256_bytes_hex(&raw_1),
        source_byte_ranges: vec![(0, raw_1.len())],
        tokenizer_fingerprint: TEST_TOK_FP.into(),
        token_ids: Vec::new(),
        byte_token_map: Vec::new(),
        embedder_fingerprint: "hash-32".into(),
        representation_kind: "qwen4_hybrid_state".into(),
        model_fingerprint: TEST_MODEL_FP.into(),
        adapter_fingerprint: Some("00".repeat(32)),
        layer_set: geom_1.layer_set,
        shape: geom_1.shape,
        dtype: geom_1.dtype,
        quantization: geom_1.quantization,
        position_contract: geom_1.position_contract,
        payload_reference: "hs_mm_card_mismatch".into(),
        checksum: compute_combined_checksum(&raw_1, Some(&lat_1)),
        manifest_hmac_hex: None,
        manifest_schema: Some(COMPOSITE_MANIFEST_SCHEMA),
        ordered_revisions: vec![OrderedRevision {
            memory_id: replaced.memory_id,
            revision_id: replaced.memory_id,
            lineage_id: replaced.memory_id,
            content_hash: "cc".repeat(32),
            valid_from_ts: 301,
            valid_to_ts: VALID_OPEN_END,
            repo_id: 1,
        }],
        prefix_token_sha256: Some(pfx_1),
        n_pos: Some(73),
        tmax: Some(4096),
        enable_thinking: Some(false),
        separator: Some("\n".into()),
        family: Some("qwen4".into()),
        question_sha256: None,
        system_prompt_sha256: Some(sha256_bytes_hex(b"")),
        chunk_spans: Vec::new(),
        rank0_chunk_id: None,
        chunk_layout_unknown: false,
        constituent_memory_ids: Vec::new(),
        captured_token_origin: None,
        media_digest: Some("56".repeat(32)),
        mrope_delta: Some(-58),
        mrope_sec: Some([11, 11, 10]),
        next_image_idx: Some(2), // mismatches ordered_revisions.len() == 1!
        mmproj_fingerprint: Some(TEST_MMPROJ_FP.into()),
    };
    assert!(bad_card_man.validate_multimodal_fields().is_err());
    assert!(page_store
        .stage_and_publish(
            &bad_card_man,
            &PagePayload {
                raw_bytes: raw_1,
                latent_blob: Some(lat_1),
            },
        )
        .is_err());

    // 3. with_hybrid_mmproj_fingerprint recomputes prefix_key and reusable_hybrid_prefix_sha256!
    let rec = store.get_memory(replaced.memory_id).unwrap().unwrap();
    let req_a = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        1,
        1,
        std::slice::from_ref(&rec),
        Some(TEST_MODEL_FP.into()),
        Some(TEST_TOK_FP.into()),
        None,
    )
    .unwrap()
    .with_hybrid_mmproj_fingerprint(Some(TEST_MMPROJ_FP.into()))
    .unwrap();
    let req_b = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        1,
        1,
        std::slice::from_ref(&rec),
        Some(TEST_MODEL_FP.into()),
        Some(TEST_TOK_FP.into()),
        None,
    )
    .unwrap()
    .with_hybrid_mmproj_fingerprint(Some(TEST_MMPROJ_FP_OTHER.into()))
    .unwrap();
    let req_none = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        1,
        1,
        std::slice::from_ref(&rec),
        Some(TEST_MODEL_FP.into()),
        Some(TEST_TOK_FP.into()),
        None,
    )
    .unwrap();
    assert_ne!(req_a.prefix_key, req_b.prefix_key);
    assert_ne!(req_a.prefix_key, req_none.prefix_key);
    assert_ne!(
        req_a.reusable_hybrid_prefix_sha256(),
        req_b.reusable_hybrid_prefix_sha256()
    );

    // 4. 64-entry local cap + alias registration LRU + failed admission revoke retains tracking!
    let contract = write_test_contract(dir.path(), Some(TEST_MMPROJ_FP), TEST_SYS_PROMPT);
    let srv_state = Arc::new(Mutex::new(MockTriPiMmState {
        cache_cap_bytes: 64 * 1024 * 1024,
        ..Default::default()
    }));
    let srv_stop = Arc::new(AtomicBool::new(false));
    let (addr, srv_handle) =
        spawn_mock_tripi_mm_server(Arc::clone(&srv_state), Arc::clone(&srv_stop));

    let mut backend = make_tripi_backend(addr, &contract, true);
    backend.ensure_capabilities_discovered();
    let p_alias = make_mhsp_v3_bytes(
        73,
        4096,
        -58,
        [11, 11, 10],
        1,
        hex32("7878787878787878787878787878787878787878787878787878787878787878"),
        HybridRecurrentQuant::Int8Group32,
        1,
    );
    let h_alias = format!("hs_{}", &sha256_bytes_hex(&p_alias)[..32]);
    assert!(matches!(
        backend
            .load_hybrid_state(HybridFamily::Qwen4, &p_alias, "mf_t1", None)
            .unwrap(),
        HybridLoadOutcome::Stored { n_pos: 73 }
    ));
    // Record 70 distinct manifest aliases for the exact same resident handle -> map MUST stay <= 64!
    for i in 0..70u8 {
        let md = [i; 32];
        backend.record_resident_hybrid_page(
            HybridFamily::Qwen4,
            &format!("alias_ref_{i}"),
            &md,
            "mf_t1",
        );
        assert!(
            backend.resident_hybrid_lease_count() <= 64,
            "resident_hybrid_leases must never exceed 64 entries (got {})",
            backend.resident_hybrid_lease_count()
        );
    }
    assert_eq!(backend.resident_hybrid_lease_count(), 64);

    // Failed admission revoke on n_pos mismatch MUST NOT drop live resident tracking when DELETE fails!
    {
        let mut st = srv_state.lock().unwrap();
        st.fail_delete_handles.insert(h_alias);
        st.override_load_n_pos = Some(999);
    }
    assert!(backend
        .load_hybrid_state(HybridFamily::Qwen4, &p_alias, "mf_t1", None)
        .is_err());
    assert_eq!(
        backend.resident_hybrid_lease_count(),
        64,
        "failed DELETE during admission-error cleanup must preserve existing resident tracking"
    );

    srv_stop.store(true, Ordering::Release);
    let _ = std::net::TcpStream::connect(addr);
    srv_handle.join().unwrap();
}

/// Capture one image page and run one suffix-only restore turn under a contract whose
/// `system_prompt` is `sys_prompt`, then assert both requests carry an identical pre-user
/// prefix: a single system message with the exact contract content iff `sys_prompt` is set.
fn assert_capture_and_suffix_restore_share_pre_user_prefix(sys_prompt: Option<&str>) {
    let dir = tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path().join("db"), 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    let page_store = Arc::new(MemoryPageStore::open(dir.path().join("pages")).unwrap());
    let contract = write_test_contract_opt(dir.path(), Some(TEST_MMPROJ_FP), sys_prompt);
    assert_eq!(contract.system_prompt.as_deref(), sys_prompt);

    let srv_state = Arc::new(Mutex::new(MockTriPiMmState {
        cache_cap_bytes: 64 * 1024 * 1024,
        ..Default::default()
    }));
    let srv_stop = Arc::new(AtomicBool::new(false));
    let (addr, srv_handle) =
        spawn_mock_tripi_mm_server(Arc::clone(&srv_state), Arc::clone(&srv_stop));

    let img = b"\x89PNG\r\n\x1a\nSYSPROMPT-PREFIX-IMG".to_vec();
    let rec = archive_multimodal_evidence(
        &store,
        embedder.as_ref(),
        &MultimodalEvidenceInput {
            tenant_id: 1,
            repo_id: 1,
            modality: MediaModality::Image,
            media_ref: "sysprompt_prefix.png".into(),
            media_bytes: img.clone(),
            transcript_or_ocr: "sysprompt prefix receipt total 5005".into(),
            captured_at_ns: 1_000,
            source_revision: "rev-1".into(),
        },
    )
    .unwrap();
    let mut rt = MindfallRuntime::new(
        Arc::clone(&store),
        make_tripi_backend(addr, &contract, true),
        Some(Arc::clone(&embedder) as Arc<dyn mongreldb_core::embedding::EmbeddingProvider>),
        RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 10_000,
            mmproj_fingerprint: Some(TEST_MMPROJ_FP.into()),
            ..Default::default()
        },
    )
    .with_kv_page_store(Some(Arc::clone(&page_store)));

    let cap = rt
        .capture_multimodal_hybrid_page(
            &[HybridMultimodalImageInput {
                memory_id: rec.memory_id,
                mime_type: "image/png".into(),
                media_bytes: img,
            }],
            None,
            None,
            4096,
            None,
            None,
            None,
            &page_store,
            None,
        )
        .unwrap();
    assert!(matches!(cap, HybridCaptureOutcome::Published { .. }));

    let question = "What is the sysprompt prefix receipt total?";
    let out = match rt
        .run_multimodal_turn_with_hybrid_state_for_memories(question, &[rec.memory_id], None, None)
        .unwrap()
    {
        MultimodalHybridTurnOutcome::Restored(o) => o,
        other => panic!("expected Restored with system_prompt={sys_prompt:?}, got {other:?}"),
    };
    assert_eq!(
        out.backend_injection_confirmation,
        BackendInjectionConfirmation::Confirmed
    );
    assert!(out.final_answer.contains(question));

    let expected_prefix: Vec<serde_json::Value> = sys_prompt
        .filter(|s| !s.is_empty())
        .map(|sys| serde_json::json!({"role": "system", "content": sys}))
        .into_iter()
        .collect();
    let st = srv_state.lock().unwrap();
    assert_eq!(st.prefix_mismatch_rejections, 0);
    assert_eq!(st.capture_payloads.len(), 1);
    assert_eq!(st.chat_payloads.len(), 1);
    let capture_msgs = &st.capture_payloads[0]["messages"];
    let restore_msgs = &st.chat_payloads[0]["messages"];
    assert_eq!(pre_user_prefix(capture_msgs), expected_prefix);
    assert_eq!(
        pre_user_prefix(restore_msgs),
        pre_user_prefix(capture_msgs),
        "capture and suffix-only restore must share an identical pre-user prefix"
    );
    let restore_arr = restore_msgs.as_array().unwrap();
    assert_eq!(restore_arr.len(), expected_prefix.len() + 1);
    let user = restore_arr.last().unwrap();
    assert_eq!(user["role"].as_str(), Some("user"));
    assert_eq!(user["content"].as_str(), Some(question));
    assert_eq!(
        restore_arr.iter().filter(|m| m["role"] == "system").count(),
        usize::from(sys_prompt.is_some_and(|s| !s.is_empty())),
        "restore carries a system message iff the contract sets a non-empty system_prompt"
    );
    drop(st);
    drop(rt);
    srv_stop.store(true, Ordering::Release);
    let _ = std::net::TcpStream::connect(addr);
    srv_handle.join().unwrap();
}

#[test]
fn suffix_restore_pre_user_prefix_matches_capture_with_system_prompt() {
    assert_capture_and_suffix_restore_share_pre_user_prefix(Some(TEST_SYS_PROMPT));
}

#[test]
fn suffix_restore_pre_user_prefix_matches_capture_without_system_prompt() {
    assert_capture_and_suffix_restore_share_pre_user_prefix(None);
}

#[test]
fn suffix_restore_pre_user_prefix_matches_capture_with_empty_system_prompt() {
    assert_capture_and_suffix_restore_share_pre_user_prefix(Some(""));
}

#[test]
fn mock_rejects_suffix_restore_with_mismatched_pre_user_prefix() {
    let dir = tempdir().unwrap();
    let contract = write_test_contract(dir.path(), Some(TEST_MMPROJ_FP), TEST_SYS_PROMPT);
    let srv_state = Arc::new(Mutex::new(MockTriPiMmState {
        cache_cap_bytes: 64 * 1024 * 1024,
        ..Default::default()
    }));
    let srv_stop = Arc::new(AtomicBool::new(false));
    let (addr, srv_handle) =
        spawn_mock_tripi_mm_server(Arc::clone(&srv_state), Arc::clone(&srv_stop));

    let media_hex = "5656565656565656565656565656565656565656565656565656565656565656";
    let page = make_mhsp_v3_bytes(
        73,
        4096,
        -58,
        [11, 11, 10],
        1,
        hex32(media_hex),
        HybridRecurrentQuant::Int8Group32,
        9,
    );
    let system_msg = serde_json::json!({"role": "system", "content": TEST_SYS_PROMPT});
    srv_state
        .lock()
        .unwrap()
        .captured_pre_user
        .insert(sha256_bytes_hex(&page), vec![system_msg.clone()]);

    let mut backend = make_tripi_backend(addr, &contract, false);
    backend.ensure_capabilities_discovered();
    backend.set_tenant_id("mf_t1".into());

    // User-only suffix against a page captured with a system prompt: HTTP 400, fail closed.
    assert!(matches!(
        backend
            .load_hybrid_state(HybridFamily::Qwen4, &page, "mf_t1", None)
            .unwrap(),
        HybridLoadOutcome::Stored { n_pos: 73 }
    ));
    backend
        .stage_multimodal_hybrid_restore(
            "mf_t1",
            vec![serde_json::json!({"role": "user", "content": "q"})],
            media_hex,
        )
        .unwrap();
    backend.begin_hybrid_generation().unwrap();
    let err = backend.sample_next_token().unwrap_err().to_string();
    assert!(
        err.contains("system prompt or chat template prefix does not match"),
        "unexpected error: {err}"
    );
    assert_eq!(srv_state.lock().unwrap().prefix_mismatch_rejections, 1);

    // Identical pre-user prefix: accepted and confirmed.
    backend.clear_hybrid_state();
    assert!(matches!(
        backend
            .load_hybrid_state(HybridFamily::Qwen4, &page, "mf_t1", None)
            .unwrap(),
        HybridLoadOutcome::Stored { n_pos: 73 }
    ));
    backend
        .stage_multimodal_hybrid_restore(
            "mf_t1",
            vec![
                system_msg,
                serde_json::json!({"role": "user", "content": "q"}),
            ],
            media_hex,
        )
        .unwrap();
    backend.begin_hybrid_generation().unwrap();
    backend.sample_next_token().unwrap();
    assert_eq!(backend.confirmed_hybrid_state_restore(), Some(true));
    assert_eq!(srv_state.lock().unwrap().prefix_mismatch_rejections, 1);

    drop(backend);
    srv_stop.store(true, Ordering::Release);
    let _ = std::net::TcpStream::connect(addr);
    srv_handle.join().unwrap();
}

#[test]
fn multimodal_hybrid_turn_max_tokens_96_preserves_full_250_char_and_utf8_answer() {
    let dir = tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let page_dir = dir.path().join("pages");
    let store = Arc::new(MindfallStore::create(&db_dir, 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    let page_store = Arc::new(MemoryPageStore::open(&page_dir).unwrap());
    let contract = write_test_contract(dir.path(), Some(TEST_MMPROJ_FP), TEST_SYS_PROMPT);

    let srv_state = Arc::new(Mutex::new(MockTriPiMmState {
        cache_cap_bytes: 16 * 1024 * 1024,
        ..Default::default()
    }));
    let srv_stop = Arc::new(AtomicBool::new(false));
    let (addr, srv_handle) =
        spawn_mock_tripi_mm_server(Arc::clone(&srv_state), Arc::clone(&srv_stop));

    let backend = TriPiBackend::new(TriPiConfig {
        mode: TriPiMode::Server {
            host: addr.ip().to_string(),
            port: addr.port(),
            model_name: "minicpm-v-4.7-1b".to_string(),
        },
        server_endpoint: TriPiServerEndpoint::ChatCompletions,
        system_prompt: contract.system_prompt.clone(),
        pin_prefix: false,
        conversation_id: Some("suite3-mm-tokcap".into()),
        drafter_path: None,
        drafter_k: None,
        mmproj_path: None,
        image_path: None,
        npu_cache_path: None,
        profile: None,
        max_tokens_per_step: 96,
        repeat_penalty: None,
        effective_context_window: Some(4096),
        extra_cli_args: Vec::new(),
    })
    .with_family_contract(Some(contract.clone()))
    .with_keep_hybrid_resident(true);

    let cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 20_000,
        max_tokens: 96,
        hybrid_disk_recurrent_quant: HybridRecurrentQuant::Int8Group32,
        mmproj_fingerprint: Some(TEST_MMPROJ_FP.into()),
        ..Default::default()
    };
    let mut rt = MindfallRuntime::new(
        Arc::clone(&store),
        backend,
        Some(Arc::clone(&embedder) as Arc<dyn mongreldb_core::embedding::EmbeddingProvider>),
        cfg,
    )
    .with_kv_page_store(Some(Arc::clone(&page_store)));

    let rec = archive_multimodal_evidence(
        &store,
        embedder.as_ref(),
        &MultimodalEvidenceInput {
            tenant_id: 1,
            repo_id: 1,
            modality: MediaModality::Image,
            media_ref: "suite3_receipt_tokcap.png".into(),
            media_bytes: b"PNG-SUITE3-RECEIPT-TOKCAP-96".to_vec(),
            transcript_or_ocr: "suite3 invoice total 4820.50 USD benchmark receipt".into(),
            captured_at_ns: 10_000,
            source_revision: "rev-tokcap-1".into(),
        },
    )
    .unwrap();
    let cap = rt
        .capture_multimodal_hybrid_page(
            &[HybridMultimodalImageInput {
                memory_id: rec.memory_id,
                mime_type: "image/png".into(),
                media_bytes: b"PNG-SUITE3-RECEIPT-TOKCAP-96".to_vec(),
            }],
            None,
            None,
            4096,
            Some(64),
            Some(64),
            None,
            &page_store,
            None,
        )
        .unwrap();
    assert!(matches!(cap, HybridCaptureOutcome::Published { .. }));

    // 1. 260+ char multi-byte UTF-8 (~50 BPE token) completion with max_tokens=96 must return intact.
    let expected_answer = concat!(
        "Résumé of suite3 invoice receipt: total billed amount is 4820.50 USD, ",
        "latency ≤ 63.8 ms, verified against archived multimodal MHSP v3 state ",
        "(日本語テスト・中文检验・éàü 🚀) with zero 96-char truncation across the ",
        "complete assistant completion. Tail sentinel: MM_250_CHARS_INTACT."
    );
    assert!(
        expected_answer.chars().count() >= 250,
        "expected answer must exceed 250 UTF-8 chars (got {})",
        expected_answer.chars().count()
    );
    {
        let mut st = srv_state.lock().unwrap();
        st.override_chat_content = Some(expected_answer.to_string());
        st.override_chat_completion_tokens = Some(50);
    }

    let out = match rt
        .run_multimodal_turn_with_hybrid_state("What is the suite3 invoice total?", None, None)
        .unwrap()
    {
        MultimodalHybridTurnOutcome::Restored(o) => o,
        other => panic!("expected Restored, got {other:?}"),
    };
    assert_eq!(out.final_answer, expected_answer);
    assert_eq!(out.tokens_generated, 50);
    assert_eq!(
        out.backend_injection_confirmation,
        BackendInjectionConfirmation::Confirmed
    );
    assert_eq!(rt.backend().raw_max_tokens_per_step_override(), None);
    {
        let st = srv_state.lock().unwrap();
        let last_payload = st.chat_payloads.last().expect("chat payload");
        assert_eq!(last_payload["max_tokens"], serde_json::json!(96));
    }

    // 2. Late <mem_query> past char 96 in multimodal hybrid turn MUST still fail closed.
    let late_tag = format!(
        "{} <mem_query mode=\"hybrid\">disallowed</mem_query> end",
        "Prefix text intentionally longer than ninety-six UTF-8 characters before tag. ".repeat(2)
    );
    assert!(late_tag.find("<mem_query").unwrap() > 120);
    {
        let mut st = srv_state.lock().unwrap();
        st.override_chat_content = Some(late_tag);
        st.override_chat_completion_tokens = Some(42);
    }
    let err = rt
        .run_multimodal_turn_with_hybrid_state("What is the suite3 invoice total?", None, None)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("<mem_query>/<mem_load> during a multimodal hybrid-state turn"),
        "expected fail-closed validation error for late <mem_query>, got: {err}"
    );

    // 3. Empty assistant completion drains cleanly without error.
    {
        let mut st = srv_state.lock().unwrap();
        st.override_chat_content = Some(String::new());
        st.override_chat_completion_tokens = Some(0);
    }
    let out_empty = match rt
        .run_multimodal_turn_with_hybrid_state("What is the suite3 invoice total?", None, None)
        .unwrap()
    {
        MultimodalHybridTurnOutcome::Restored(o) => o,
        other => panic!("expected Restored for empty completion, got {other:?}"),
    };
    assert!(out_empty.final_answer.is_empty());
    assert_eq!(out_empty.tokens_generated, 0);

    // 4. Omitted server `usage` returns full 260+ char answer and estimates BPE tokens (not char count).
    {
        let mut st = srv_state.lock().unwrap();
        st.override_chat_content = Some(expected_answer.to_string());
        st.override_chat_omit_usage = true;
    }
    let out_no_usage = match rt
        .run_multimodal_turn_with_hybrid_state("What is the suite3 invoice total?", None, None)
        .unwrap()
    {
        MultimodalHybridTurnOutcome::Restored(o) => o,
        other => panic!("expected Restored for omitted usage, got {other:?}"),
    };
    assert_eq!(out_no_usage.final_answer, expected_answer);
    assert_eq!(rt.backend().last_usage(), None);
    let expected_est = mindfall::protocol::estimate_model_tokens(expected_answer).max(1);
    assert_eq!(out_no_usage.tokens_generated, expected_est);
    assert!(out_no_usage.tokens_generated < expected_answer.chars().count());

    // 5. Rogue server returning > max_tokens * 128 chars with finish_reason="stop" is capped
    //    locally and forced to finish_reason="length".
    {
        let mut st = srv_state.lock().unwrap();
        st.override_chat_content = Some("Q".repeat(1_500));
        st.override_chat_omit_usage = false;
        st.override_chat_completion_tokens = Some(4);
    }
    rt.backend_mut().set_max_tokens_per_step(Some(4));
    let out_capped = match rt
        .run_multimodal_turn_with_hybrid_state("What is the suite3 invoice total?", None, None)
        .unwrap()
    {
        MultimodalHybridTurnOutcome::Restored(o) => o,
        other => panic!("expected Restored for safety-capped turn, got {other:?}"),
    };
    rt.backend_mut().set_max_tokens_per_step(None);
    assert_eq!(out_capped.final_answer.chars().count(), 4 * 128);
    assert_eq!(out_capped.finish_reason, "length");

    srv_stop.store(true, Ordering::Release);
    let _ = std::net::TcpStream::connect(addr);
    srv_handle.join().unwrap();
}
