//! Sprint 1B cross-codec conformance tests for Qwen4 `MHSP` v1/v2 decoded-byte accounting.
//!
//! Verifies 100% byte-for-byte parity between:
//! - Mindfall (`src/qwen4_state_page.rs`: `estimate_mhsp_page_sizes`, `encode_with_quant`, `decode`)
//! - Canonical MongrelKV Rust (`mongrelkv/rust/src/mhsp.rs:724-822,932-1009`) and Python
//!   (`mongrelkv/python/mongrelkv/mhsp.py:555-619,702-752`)
//! - Canonical llama.cpp inference server (`llama.cpp/tools/server/server-mongrelkv.cpp:2556-2578,2833-2854`)

use mindfall::cascade_state_page::{
    CascadeAttnLayer, CascadeHeader, CascadeKvType, CascadeMambaLayer, CascadeStatePage,
    CHSP_MAX_LAYERS,
};
use mindfall::hybrid_state_page::{
    HybridEnvelope, HybridFamily, HybridRecurrentQuant, HYBRID_ENVELOPE_BYTES,
    HYBRID_FINGERPRINT_BYTES, HYBRID_RECURRENT_GROUP_SIZE, MAX_HYBRID_PAGE_BYTES, MHSP_MAGIC,
};
use mindfall::memory_page::sha256_bytes_hex;
use mindfall::qwen4_state_page::{
    compute_mhsp_prefix_token_sha256, estimate_mhsp_page_sizes, validate_mhsp_topology,
    Qwen4GdnState, Qwen4Header, Qwen4IndexerState, Qwen4KvType, Qwen4LayerRow, Qwen4LayerState,
    Qwen4StatePage, MHSP_FIXED_HEADER_BYTES, MHSP_INDEXER_RING_ENTRIES, MHSP_LAYER_ROW_BYTES,
    MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_MTP, MHSP_LAYER_TYPE_QSA, MHSP_MAX_LAYERS_NO_MTP,
    MHSP_MAX_LAYERS_WITH_MTP, MHSP_PRESENCE_CONV, MHSP_PRESENCE_GDN, MHSP_PRESENCE_INDEXER,
    MHSP_PRESENCE_KV,
};

fn fp(seed: u8) -> [u8; HYBRID_FINGERPRINT_BYTES] {
    [seed; HYBRID_FINGERPRINT_BYTES]
}

/// Streaming SHA-256 of `n_pos` zero little-endian `u32` tokens without allocating `4 * n_pos` bytes.
fn zero_tok_hist_sha256(n_pos: u32) -> [u8; HYBRID_FINGERPRINT_BYTES] {
    use sha2::{Digest as _, Sha256};
    let mut hasher = Sha256::new();
    let zeros = [0u8; 4096];
    let mut rem = (n_pos as usize) * 4;
    while rem > 0 {
        let take = rem.min(zeros.len());
        hasher.update(&zeros[..take]);
        rem -= take;
    }
    hasher.finalize().into()
}

/// Canonical formula from `mongrelkv/rust/src/mhsp.rs:724-822,932-1009` and
/// `mongrelkv/python/mongrelkv/mhsp.py:555-619,702-752`.
///
/// Returns `(wire_total_bytes, expanded_total_bytes)`.
fn mongrelkv_reference_sizes(
    h: &Qwen4Header,
    rows: &[Qwen4LayerRow],
    n_pos: u32,
    rec_quant: HybridRecurrentQuant,
) -> (u64, u64) {
    let header_bytes = (HYBRID_ENVELOPE_BYTES + MHSP_FIXED_HEADER_BYTES) as u64;
    let row_table_bytes = (rows.len() as u64) * (MHSP_LAYER_ROW_BYTES as u64);

    let kv_head_wire = match h.kv_type {
        Qwen4KvType::F16 => (h.head_dim as u64) * 2,
        Qwen4KvType::Q8_0 => ((h.head_dim / 32) as u64) * 34,
    };
    let kv_wire_pair = 2 * (n_pos as u64) * (h.n_kv_heads as u64) * kv_head_wire;
    let kv_f32_pair = 2 * (n_pos as u64) * (h.n_kv_heads as u64) * (h.head_dim as u64) * 4;

    let ring_bytes = (MHSP_INDEXER_RING_ENTRIES as u64) * (h.idx_hd as u64) * 4;
    let gdn_c = 2 * (h.gdn_nk as u64) * (h.gdn_dk as u64) + (h.gdn_nv as u64) * (h.gdn_dv as u64);
    let conv_bytes = ((h.gdn_dconv - 1) as u64) * gdn_c * 4;

    let state_el = (h.gdn_nv as u64) * (h.gdn_dk as u64) * (h.gdn_dv as u64);
    let state_wire_bytes = match rec_quant {
        HybridRecurrentQuant::Fp32 => state_el * 4,
        HybridRecurrentQuant::Bf16 => state_el * 2,
        HybridRecurrentQuant::Int8Group32 => {
            state_el.div_ceil(HYBRID_RECURRENT_GROUP_SIZE as u64) * 2 + state_el
        }
    };
    let state_f32_bytes = state_el * 4;

    let mut wire_body = 0u64;
    let mut expanded_body = 0u64;
    for row in rows {
        if row.presence & MHSP_PRESENCE_KV != 0 {
            wire_body += kv_wire_pair;
            expanded_body += kv_f32_pair;
        }
        if row.presence & MHSP_PRESENCE_INDEXER != 0 {
            let pool_bytes = (row.n_pool as u64) * (h.idx_hd as u64) * 4;
            wire_body += ring_bytes + pool_bytes;
            expanded_body += ring_bytes + pool_bytes;
        }
        if row.presence & MHSP_PRESENCE_CONV != 0 {
            wire_body += conv_bytes;
            expanded_body += conv_bytes;
        }
        if row.presence & MHSP_PRESENCE_GDN != 0 {
            wire_body += state_wire_bytes;
            expanded_body += state_f32_bytes;
        }
    }

    let ple_bytes =
        ((h.ple_conv_k - 1) as u64) * (h.ple_ngram as u64) * (h.hc as u64) * (h.hidden as u64) * 4;
    let tok_bytes = (n_pos as u64) * 4;
    let nextn_bytes = (h.hc as u64) * (h.hidden as u64) * 4;
    let tail_bytes = ple_bytes + tok_bytes + nextn_bytes;

    (
        header_bytes + row_table_bytes + wire_body + tail_bytes,
        header_bytes + row_table_bytes + expanded_body + tail_bytes,
    )
}

/// Canonical delta formula from `llama.cpp/tools/server/server-mongrelkv.cpp:2556-2578,2833-2854`.
///
/// Computes `wire_total + n_gdn_state_rows * (state_f32 - state_wire) + n_kv_rows * (kv_f32_pair - kv_wire_pair)`.
fn llama_cpp_reference_expanded(
    wire_total: u64,
    h: &Qwen4Header,
    rows: &[Qwen4LayerRow],
    n_pos: u32,
    rec_quant: HybridRecurrentQuant,
) -> u64 {
    let n_kv_rows = rows
        .iter()
        .filter(|r| r.presence & MHSP_PRESENCE_KV != 0)
        .count() as u64;
    let n_gdn_state_rows = rows
        .iter()
        .filter(|r| r.presence & MHSP_PRESENCE_GDN != 0)
        .count() as u64;

    let kv_head_wire = match h.kv_type {
        Qwen4KvType::F16 => (h.head_dim as u64) * 2,
        Qwen4KvType::Q8_0 => ((h.head_dim / 32) as u64) * 34,
    };
    let kv_wire_pair = 2 * (n_pos as u64) * (h.n_kv_heads as u64) * kv_head_wire;
    let kv_f32_pair = 2 * (n_pos as u64) * (h.n_kv_heads as u64) * (h.head_dim as u64) * 4;

    let state_el = (h.gdn_nv as u64) * (h.gdn_dk as u64) * (h.gdn_dv as u64);
    let state_wire = match rec_quant {
        HybridRecurrentQuant::Fp32 => state_el * 4,
        HybridRecurrentQuant::Bf16 => state_el * 2,
        HybridRecurrentQuant::Int8Group32 => {
            state_el.div_ceil(HYBRID_RECURRENT_GROUP_SIZE as u64) * 2 + state_el
        }
    };
    let state_f32 = state_el * 4;

    wire_total
        + n_gdn_state_rows * (state_f32 - state_wire)
        + n_kv_rows * (kv_f32_pair - kv_wire_pair)
}

/// Pre-Sprint-1B buggy Mindfall formula that expanded GDN recurrent state to FP32 but
/// erroneously counted attention KV at its compressed wire size.
fn old_buggy_mindfall_expanded(
    wire_total: u64,
    h: &Qwen4Header,
    rows: &[Qwen4LayerRow],
    rec_quant: HybridRecurrentQuant,
) -> u64 {
    let n_gdn_state_rows = rows
        .iter()
        .filter(|r| r.presence & MHSP_PRESENCE_GDN != 0)
        .count() as u64;
    let state_el = (h.gdn_nv as u64) * (h.gdn_dk as u64) * (h.gdn_dv as u64);
    let state_wire = match rec_quant {
        HybridRecurrentQuant::Fp32 => state_el * 4,
        HybridRecurrentQuant::Bf16 => state_el * 2,
        HybridRecurrentQuant::Int8Group32 => {
            state_el.div_ceil(HYBRID_RECURRENT_GROUP_SIZE as u64) * 2 + state_el
        }
    };
    wire_total + n_gdn_state_rows * (state_el * 4 - state_wire)
}

/// Build an in-memory `Qwen4StatePage` populated with valid finite data matching `(header, rows, n_pos)`.
fn build_page(header: Qwen4Header, rows: Vec<Qwen4LayerRow>, n_pos: u32) -> Qwen4StatePage {
    let kv_bytes = if rows.iter().any(|r| r.presence & MHSP_PRESENCE_KV != 0) {
        header.kv_tensor_bytes(n_pos).expect("kv_bytes")
    } else {
        0
    };
    let ring_el = header.indexer_ring_elements().expect("ring_el");
    let conv_el = header.gdn_conv_elements().expect("conv_el");
    let state_el = header.gdn_state_elements().expect("state_el");
    let layers = rows
        .into_iter()
        .map(|row| {
            let has_kv = row.presence & MHSP_PRESENCE_KV != 0;
            let has_idx = row.presence & MHSP_PRESENCE_INDEXER != 0;
            let has_conv = row.presence & MHSP_PRESENCE_CONV != 0;
            let has_gdn = row.presence & MHSP_PRESENCE_GDN != 0;
            Qwen4LayerState {
                row,
                k_bytes: has_kv.then(|| vec![0u8; kv_bytes]),
                v_bytes: has_kv.then(|| vec![0u8; kv_bytes]),
                indexer: has_idx.then(|| Qwen4IndexerState {
                    ring: vec![0.0; ring_el],
                    pooled_keys: vec![0.0; (row.n_pool as usize) * (header.idx_hd as usize)],
                }),
                gdn: (has_conv || has_gdn).then(|| Qwen4GdnState {
                    conv_state: has_conv.then(|| vec![0.0; conv_el]),
                    state: has_gdn.then(|| vec![0.0; state_el]),
                }),
            }
        })
        .collect();
    let tok_hist = vec![0i32; n_pos as usize];
    let prefix_sha = compute_mhsp_prefix_token_sha256(&tok_hist);
    Qwen4StatePage {
        envelope: HybridEnvelope::new(
            HybridFamily::Qwen4,
            n_pos,
            n_pos.max(16_384),
            fp(1),
            fp(2),
            fp(3),
            prefix_sha,
        ),
        multimodal_ext: None,
        ple_conv: vec![0.0; header.ple_conv_elements().expect("ple_el")],
        tok_hist,
        last_h_nextn: vec![0.0; header.nextn_elements().expect("nextn_el")],
        header,
        layers,
    }
}

/// Assemble a structurally valid raw `MHSP` v1/v2 wire blob directly without going through
/// `encode_with_quant`, allowing tests to exercise `Qwen4StatePage::decode` on compressed blobs
/// whose wire size fits in 256 MiB while their expanded FP32 footprint exceeds 256 MiB.
fn build_raw_mhsp_wire_blob(
    h: &Qwen4Header,
    rows: &[Qwen4LayerRow],
    n_pos: u32,
    rec_quant: HybridRecurrentQuant,
) -> Vec<u8> {
    let est = estimate_mhsp_page_sizes(h, rows, n_pos, rec_quant).expect("estimate");
    let total = usize::try_from(est.wire_total_bytes).expect("wire fits usize");
    assert!(
        total <= MAX_HYBRID_PAGE_BYTES,
        "raw wire blob helper requires wire size ({total}) <= 256 MiB"
    );
    let header_bytes = (HYBRID_ENVELOPE_BYTES + MHSP_FIXED_HEADER_BYTES) as u32;
    let payload_bytes = (total - header_bytes as usize) as u32;

    let mut env = HybridEnvelope::new_with_quant(
        HybridFamily::Qwen4,
        n_pos,
        n_pos.max(16_384),
        fp(1),
        fp(2),
        fp(3),
        zero_tok_hist_sha256(n_pos),
        rec_quant,
    );
    env.magic = MHSP_MAGIC;
    env.header_bytes = header_bytes;
    env.payload_bytes = payload_bytes;

    let mut blob = Vec::with_capacity(total);
    env.encode_into(&mut blob).expect("envelope encode");
    for v in [
        h.hidden,
        h.n_layers,
        h.n_qsa,
        h.n_gdn,
        h.n_kv_heads,
        h.head_dim,
        h.idx_hd,
        h.idx_kpool,
        h.ple_index,
        h.hc,
        h.gdn_nk,
        h.gdn_nv,
        h.gdn_dk,
        h.gdn_dv,
        h.gdn_dconv,
        h.ple_conv_k,
        h.ple_ngram,
        h.vocab,
    ] {
        blob.extend_from_slice(&v.to_le_bytes());
    }
    blob.push(h.kv_type.as_u8());
    blob.push(h.has_mtp);
    blob.push(h.enable_thinking);
    blob.push(h.reserved);
    for row in rows {
        blob.extend_from_slice(&row.layer_id.to_le_bytes());
        blob.push(row.layer_type);
        blob.push(row.presence);
        blob.extend_from_slice(&row.pool_stride.to_le_bytes());
        blob.extend_from_slice(&row.n_pool.to_le_bytes());
        blob.extend_from_slice(&row.reserved.to_le_bytes());
    }
    // Zero-filled body + tail is valid canonical wire data across F16/Q8_0 KV, FP32
    // indexer/conv/ple/nextn, FP32/BF16/Int8Group32 GDN state, and token ID 0 in tok_hist.
    blob.resize(total, 0u8);
    blob
}

/// Build Qwen4-35B-A3B geometry: 10 QSA layers (2 KV heads, head_dim 256) + 30 GDN layers
/// (nv=32, dk=128, dv=128, nk=16, dconv=4), optional indexer (`idx_hd > 0`) and optional MTP.
fn qwen4_35b_geometry(
    kv_type: Qwen4KvType,
    n_pos: u32,
    idx_hd: u32,
    has_mtp: u8,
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
        has_mtp,
        enable_thinking: 0,
        reserved: 0,
    };
    let mut rows = Vec::with_capacity(40 + has_mtp as usize);
    // 3 GDN + 1 QSA repeating 10 times (40 decoder layers)
    let qsa_presence = if idx_hd > 0 {
        MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER
    } else {
        MHSP_PRESENCE_KV
    };
    for block in 0..10u16 {
        for sub in 0..3u16 {
            let layer_id = block * 4 + sub;
            rows.push(Qwen4LayerRow {
                layer_id,
                layer_type: MHSP_LAYER_TYPE_GDN,
                presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                pool_stride: 1,
                n_pool: n_pos,
                reserved: 0,
            });
        }
        let qsa_id = block * 4 + 3;
        rows.push(Qwen4LayerRow {
            layer_id: qsa_id,
            layer_type: MHSP_LAYER_TYPE_QSA,
            presence: qsa_presence,
            pool_stride: idx_kpool,
            n_pool: n_pos / idx_kpool,
            reserved: 0,
        });
    }
    if has_mtp == 1 {
        rows.push(Qwen4LayerRow {
            layer_id: 40,
            layer_type: MHSP_LAYER_TYPE_MTP,
            presence: MHSP_PRESENCE_KV,
            pool_stride: 1,
            n_pool: n_pos,
            reserved: 0,
        });
    }
    (h, rows)
}

#[test]
fn mhsp_accounting_matches_mongrelkv_and_llama_cpp_across_all_quant_combos() {
    let kv_types = [Qwen4KvType::F16, Qwen4KvType::Q8_0];
    let rec_quants = [
        HybridRecurrentQuant::Fp32,
        HybridRecurrentQuant::Bf16,
        HybridRecurrentQuant::Int8Group32,
    ];

    for kv_type in kv_types {
        for rec_quant in rec_quants {
            // Geometry with non-multiple-of-32 GDN state elements (5 * 7 * 3 = 105 elems ->
            // 4 Int8Group32 groups with partial tail group), indexer, PLE conv, and MTP.
            let n_pos = 19u32;
            let header = Qwen4Header {
                hidden: 16,
                n_layers: 3,
                n_qsa: 1,
                n_gdn: 2,
                n_kv_heads: 2,
                head_dim: 64,
                idx_hd: 8,
                idx_kpool: 4,
                ple_index: 1,
                hc: 2,
                gdn_nk: 3,
                gdn_nv: 5,
                gdn_dk: 7,
                gdn_dv: 3,
                gdn_dconv: 4,
                ple_conv_k: 3,
                ple_ngram: 2,
                vocab: 1024,
                kv_type,
                has_mtp: 1,
                enable_thinking: 0,
                reserved: 0,
            };
            let rows = vec![
                Qwen4LayerRow {
                    layer_id: 0,
                    layer_type: MHSP_LAYER_TYPE_GDN,
                    presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                    pool_stride: 1,
                    n_pool: n_pos,
                    reserved: 0,
                },
                Qwen4LayerRow {
                    layer_id: 1,
                    layer_type: MHSP_LAYER_TYPE_QSA,
                    presence: MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                    pool_stride: 4,
                    n_pool: n_pos / 4,
                    reserved: 0,
                },
                Qwen4LayerRow {
                    layer_id: 2,
                    layer_type: MHSP_LAYER_TYPE_GDN,
                    presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                    pool_stride: 1,
                    n_pool: n_pos,
                    reserved: 0,
                },
                Qwen4LayerRow {
                    layer_id: 3,
                    layer_type: MHSP_LAYER_TYPE_MTP,
                    presence: MHSP_PRESENCE_KV,
                    pool_stride: 1,
                    n_pool: n_pos,
                    reserved: 0,
                },
            ];

            let est =
                estimate_mhsp_page_sizes(&header, &rows, n_pos, rec_quant).expect("estimate sizes");
            let (ref_wire, ref_exp) = mongrelkv_reference_sizes(&header, &rows, n_pos, rec_quant);
            let llama_exp =
                llama_cpp_reference_expanded(ref_wire, &header, &rows, n_pos, rec_quant);

            assert_eq!(est.wire_total_bytes, ref_wire, "{kv_type:?}+{rec_quant:?}");
            assert_eq!(
                est.expanded_total_bytes, ref_exp,
                "{kv_type:?}+{rec_quant:?} must match mongrelkv/rust/src/mhsp.rs"
            );
            assert_eq!(
                est.expanded_total_bytes, llama_exp,
                "{kv_type:?}+{rec_quant:?} must match llama.cpp/server-mongrelkv.cpp"
            );
            assert_eq!(
                header.kv_f32_bytes(n_pos).unwrap() as u64,
                (n_pos as u64) * (header.n_kv_heads as u64) * (header.head_dim as u64) * 4
            );
            assert!(est.fits_budget());

            let page = build_page(header, rows, n_pos);
            assert_eq!(page.estimate_sizes(rec_quant).unwrap(), est);
            let encoded = page
                .encode_with_quant(rec_quant)
                .expect("encode should succeed");
            assert_eq!(encoded.len() as u64, est.wire_total_bytes);

            let decoded = Qwen4StatePage::decode(&encoded).expect("decode should succeed");
            assert_eq!(decoded.recurrent_quant().unwrap(), rec_quant);
            assert_eq!(decoded.header.kv_type, kv_type);
            assert_eq!(decoded.estimate_sizes(rec_quant).unwrap(), est);
        }
    }
}

#[test]
fn mhsp_unsupported_kv_types_including_q4_0_and_f32_fail_closed() {
    // MHSP wire specification across Mindfall, MongrelKV, and llama.cpp only allows
    // kv_type 0 (F16) and 1 (Q8_0); Q4_0 / FP32 / unknown codes must fail closed.
    for invalid_kv_type in [2u8, 3u8, 4u8, 0xFFu8] {
        assert!(
            Qwen4KvType::from_u8(invalid_kv_type).is_err(),
            "MHSP kv_type {invalid_kv_type} must fail closed"
        );
    }

    let (header, rows) = qwen4_35b_geometry(Qwen4KvType::Q8_0, 8, 64, 0);
    let mut raw = build_raw_mhsp_wire_blob(&header, &rows, 8, HybridRecurrentQuant::Int8Group32);
    // kv_type sits at offset HYBRID_ENVELOPE_BYTES + 18 * 4 = 152 + 72 = 224.
    raw[HYBRID_ENVELOPE_BYTES + 72] = 2;
    let err = Qwen4StatePage::decode(&raw).expect_err("kv_type=2 must fail closed in decode");
    assert!(err.to_string().contains("kv_type"), "{err}");
}

#[test]
fn mhsp_exact_256mib_boundary_accepts_and_4_bytes_over_rejects() {
    // Test exact 256 MiB (`MAX_HYBRID_PAGE_BYTES = 268_435_456`) acceptance and +4-byte
    // rejection for both compressed KV formats (Q8_0 + Int8Group32 and F16 + Bf16).
    for (kv_type, rec_quant) in [
        (Qwen4KvType::Q8_0, HybridRecurrentQuant::Int8Group32),
        (Qwen4KvType::F16, HybridRecurrentQuant::Bf16),
    ] {
        // 1 QSA KV layer + 1 small GDN layer, ple_conv_k=1 (0 ple bytes), hc=1 ->
        // every +1 in `hidden` changes expanded_total_bytes by exactly 4 bytes.
        // With n_pos = 32_700, n_kv_heads = 2, head_dim = 512:
        //   kv_f32_pair = 2 * 32_700 * 2 * 512 * 4 = 267_878_400 B (~255.47 MiB)
        //   leaving ~557 KiB to fill cleanly with `hidden` so expanded_total == 268_435_456!
        let n_pos = 32_700u32;
        let mut h = Qwen4Header {
            hidden: 1,
            n_layers: 2,
            n_qsa: 1,
            n_gdn: 1,
            n_kv_heads: 2,
            head_dim: 512,
            idx_hd: 0,
            idx_kpool: 1,
            ple_index: 0,
            hc: 1,
            gdn_nk: 2,
            gdn_nv: 4,
            gdn_dk: 16,
            gdn_dv: 16,
            gdn_dconv: 4,
            ple_conv_k: 1,
            ple_ngram: 1,
            vocab: 256,
            kv_type,
            has_mtp: 0,
            enable_thinking: 0,
            reserved: 0,
        };
        let rows = vec![
            Qwen4LayerRow {
                layer_id: 0,
                layer_type: MHSP_LAYER_TYPE_QSA,
                presence: MHSP_PRESENCE_KV,
                pool_stride: 1,
                n_pool: n_pos,
                reserved: 0,
            },
            Qwen4LayerRow {
                layer_id: 1,
                layer_type: MHSP_LAYER_TYPE_GDN,
                presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                pool_stride: 1,
                n_pool: n_pos,
                reserved: 0,
            },
        ];

        let base_est = estimate_mhsp_page_sizes(&h, &rows, n_pos, rec_quant).unwrap();
        let remaining = (MAX_HYBRID_PAGE_BYTES as u64) - base_est.expanded_total_bytes;
        assert_eq!(remaining % 4, 0, "remaining bytes must be 4-byte aligned");
        h.hidden = 1 + (remaining / 4) as u32;

        // 1. Exactly 256 MiB (268,435,456 bytes) -> MUST BE ACCEPTED by encode AND decode!
        let exact_est = estimate_mhsp_page_sizes(&h, &rows, n_pos, rec_quant).unwrap();
        let (ref_wire, ref_exp) = mongrelkv_reference_sizes(&h, &rows, n_pos, rec_quant);
        let llama_exp = llama_cpp_reference_expanded(ref_wire, &h, &rows, n_pos, rec_quant);
        assert_eq!(exact_est.expanded_total_bytes, MAX_HYBRID_PAGE_BYTES as u64);
        assert_eq!(exact_est.expanded_total_bytes, ref_exp);
        assert_eq!(exact_est.expanded_total_bytes, llama_exp);
        assert_eq!(exact_est.wire_total_bytes, ref_wire);
        assert!(
            exact_est.wire_total_bytes < MAX_HYBRID_PAGE_BYTES as u64,
            "compressed wire must be strictly below 256 MiB"
        );
        assert!(exact_est.fits_budget());

        let exact_page = build_page(h.clone(), rows.clone(), n_pos);
        let encoded = exact_page
            .encode_with_quant(rec_quant)
            .expect("page at exact 256 MiB expanded cap must encode");
        assert_eq!(encoded.len() as u64, exact_est.wire_total_bytes);
        let decoded = Qwen4StatePage::decode(&encoded)
            .expect("page at exact 256 MiB expanded cap must decode");
        assert_eq!(decoded.header.hidden, h.hidden);

        // 2. +4 bytes over 256 MiB (268,435,460 bytes) -> MUST BE REJECTED by encode AND decode!
        h.hidden += 1;
        let over_est = estimate_mhsp_page_sizes(&h, &rows, n_pos, rec_quant).unwrap();
        assert_eq!(
            over_est.expanded_total_bytes,
            (MAX_HYBRID_PAGE_BYTES as u64) + 4
        );
        assert!(
            over_est.wire_total_bytes < MAX_HYBRID_PAGE_BYTES as u64,
            "compressed wire is still well under 256 MiB"
        );
        assert!(!over_est.fits_budget());

        let over_page = build_page(h.clone(), rows.clone(), n_pos);
        let enc_err = over_page
            .encode_with_quant(rec_quant)
            .expect_err("+4 bytes over 256 MiB must fail encode");
        assert!(
            enc_err.to_string().contains("expanded FP32 size"),
            "{enc_err}"
        );

        let raw_over = build_raw_mhsp_wire_blob(&h, &rows, n_pos, rec_quant);
        let dec_err =
            Qwen4StatePage::decode(&raw_over).expect_err("+4 bytes over 256 MiB must fail decode");
        assert!(
            dec_err.to_string().contains("expanded FP32 size"),
            "{dec_err}"
        );
    }
}

#[test]
fn mhsp_plus_one_token_and_plus_one_layer_over_256mib_rejected() {
    // --- A. +1 token boundary ---
    let make_single_qsa = |kv_type: Qwen4KvType, n_pos: u32| {
        let h = Qwen4Header {
            hidden: 64,
            n_layers: 2,
            n_qsa: 1,
            n_gdn: 1,
            n_kv_heads: 2,
            head_dim: 512,
            idx_hd: 0,
            idx_kpool: 1,
            ple_index: 0,
            hc: 1,
            gdn_nk: 2,
            gdn_nv: 4,
            gdn_dk: 16,
            gdn_dv: 16,
            gdn_dconv: 4,
            ple_conv_k: 1,
            ple_ngram: 1,
            vocab: 256,
            kv_type,
            has_mtp: 0,
            enable_thinking: 0,
            reserved: 0,
        };
        let rows = vec![
            Qwen4LayerRow {
                layer_id: 0,
                layer_type: MHSP_LAYER_TYPE_QSA,
                presence: MHSP_PRESENCE_KV,
                pool_stride: 1,
                n_pool: n_pos,
                reserved: 0,
            },
            Qwen4LayerRow {
                layer_id: 1,
                layer_type: MHSP_LAYER_TYPE_GDN,
                presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                pool_stride: 1,
                n_pool: n_pos,
                reserved: 0,
            },
        ];
        (h, rows)
    };

    // Per token expanded = 2 * 2 * 512 * 4 (KV FP32 = 8192) + 4 (tok_hist) = 8196 B/tok.
    // Fixed expanded = 228 + 32 + 240 (conv) + 4096 (gdn state) + 256 (nextn) = 4852 B.
    // Max n_pos = (268_435_456 - 4852) / 8196 = 32_751.
    let max_n_pos = 32_751u32;
    let (h_fit, rows_fit) = make_single_qsa(Qwen4KvType::Q8_0, max_n_pos);
    let est_fit = estimate_mhsp_page_sizes(
        &h_fit,
        &rows_fit,
        max_n_pos,
        HybridRecurrentQuant::Int8Group32,
    )
    .unwrap();
    assert!(est_fit.fits_budget());
    assert!(est_fit.expanded_total_bytes <= MAX_HYBRID_PAGE_BYTES as u64);
    assert!(est_fit.expanded_total_bytes + 8_196 > MAX_HYBRID_PAGE_BYTES as u64);

    let fit_bytes = build_page(h_fit, rows_fit, max_n_pos)
        .encode_with_quant(HybridRecurrentQuant::Int8Group32)
        .expect("max_n_pos must encode");
    Qwen4StatePage::decode(&fit_bytes).expect("max_n_pos must decode");

    let (h_over_tok, rows_over_tok) = make_single_qsa(Qwen4KvType::Q8_0, max_n_pos + 1);
    let est_over_tok = estimate_mhsp_page_sizes(
        &h_over_tok,
        &rows_over_tok,
        max_n_pos + 1,
        HybridRecurrentQuant::Int8Group32,
    )
    .unwrap();
    assert!(!est_over_tok.fits_budget());
    assert!(est_over_tok.wire_total_bytes < MAX_HYBRID_PAGE_BYTES as u64);
    assert!(est_over_tok.expanded_total_bytes > MAX_HYBRID_PAGE_BYTES as u64);
    assert!(
        build_page(h_over_tok.clone(), rows_over_tok.clone(), max_n_pos + 1)
            .encode_with_quant(HybridRecurrentQuant::Int8Group32)
            .is_err()
    );
    let raw_over_tok = build_raw_mhsp_wire_blob(
        &h_over_tok,
        &rows_over_tok,
        max_n_pos + 1,
        HybridRecurrentQuant::Int8Group32,
    );
    assert!(Qwen4StatePage::decode(&raw_over_tok).is_err());

    // --- B. +1 layer boundary ---
    let make_n_qsa = |n_qsa: u32, n_pos: u32| {
        let h = Qwen4Header {
            hidden: 64,
            n_layers: n_qsa + 1,
            n_qsa,
            n_gdn: 1,
            n_kv_heads: 2,
            head_dim: 256,
            idx_hd: 0,
            idx_kpool: 1,
            ple_index: 0,
            hc: 1,
            gdn_nk: 2,
            gdn_nv: 4,
            gdn_dk: 16,
            gdn_dv: 16,
            gdn_dconv: 4,
            ple_conv_k: 1,
            ple_ngram: 1,
            vocab: 256,
            kv_type: Qwen4KvType::Q8_0,
            has_mtp: 0,
            enable_thinking: 0,
            reserved: 0,
        };
        let mut rows = Vec::with_capacity((n_qsa + 1) as usize);
        for id in 0..n_qsa as u16 {
            rows.push(Qwen4LayerRow {
                layer_id: id,
                layer_type: MHSP_LAYER_TYPE_QSA,
                presence: MHSP_PRESENCE_KV,
                pool_stride: 1,
                n_pool: n_pos,
                reserved: 0,
            });
        }
        rows.push(Qwen4LayerRow {
            layer_id: n_qsa as u16,
            layer_type: MHSP_LAYER_TYPE_GDN,
            presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
            pool_stride: 1,
            n_pool: n_pos,
            reserved: 0,
        });
        (h, rows)
    };

    // Per QSA layer at n_pos = 9_400: kv_f32_pair = 2 * 9_400 * 2 * 256 * 4 = 38_502_400 B (~36.7 MiB).
    // 6 QSA layers -> ~231.0 MiB expanded (<= 256 MiB); 7 QSA layers -> ~269.5 MiB (> 256 MiB)
    // while Q8_0 wire is only ~71.6 MiB!
    let n_pos_layers = 9_400u32;
    let (h6, r6) = make_n_qsa(6, n_pos_layers);
    let bytes6 = build_page(h6, r6, n_pos_layers)
        .encode_with_quant(HybridRecurrentQuant::Int8Group32)
        .expect("6 QSA layers must encode");
    Qwen4StatePage::decode(&bytes6).expect("6 QSA layers must decode");

    let (h7, r7) = make_n_qsa(7, n_pos_layers);
    let est7 = estimate_mhsp_page_sizes(&h7, &r7, n_pos_layers, HybridRecurrentQuant::Int8Group32)
        .unwrap();
    assert!(!est7.fits_budget());
    assert!(est7.wire_total_bytes < 80 * 1024 * 1024);
    assert!(est7.expanded_total_bytes > MAX_HYBRID_PAGE_BYTES as u64);
    assert!(build_page(h7.clone(), r7.clone(), n_pos_layers)
        .encode_with_quant(HybridRecurrentQuant::Int8Group32)
        .is_err());
    let raw7 = build_raw_mhsp_wire_blob(&h7, &r7, n_pos_layers, HybridRecurrentQuant::Int8Group32);
    assert!(Qwen4StatePage::decode(&raw7).is_err());
}

#[test]
fn mhsp_all_six_quant_combos_reject_compressed_over_cap_in_encode_and_decode() {
    // Every supported (KV quant, recurrent quant) pair can pack > 256 MiB of expanded FP32 state
    // into < 256 MiB on wire (even v1 F16+Fp32 compresses KV by 2x). Verify ALL 6 combinations
    // reject such pages in BOTH `encode_with_quant` and `decode` and match the reference oracles.
    let kv_types = [Qwen4KvType::F16, Qwen4KvType::Q8_0];
    let rec_quants = [
        HybridRecurrentQuant::Fp32,
        HybridRecurrentQuant::Bf16,
        HybridRecurrentQuant::Int8Group32,
    ];

    // 1 QSA KV layer (2 heads, head_dim 512) + 1 small GDN layer at n_pos = 34_000:
    //   kv_f32_pair = 2 * 34_000 * 2 * 512 * 4 = 278_528_000 B (~265.625 MiB > 256 MiB)
    //   F16 wire    = ~132.9 MiB < 256 MiB
    //   Q8_0 wire   = ~70.7 MiB < 256 MiB
    let n_pos = 34_000u32;
    for kv_type in kv_types {
        for rec_quant in rec_quants {
            let h = Qwen4Header {
                hidden: 64,
                n_layers: 2,
                n_qsa: 1,
                n_gdn: 1,
                n_kv_heads: 2,
                head_dim: 512,
                idx_hd: 0,
                idx_kpool: 1,
                ple_index: 0,
                hc: 1,
                gdn_nk: 2,
                gdn_nv: 4,
                gdn_dk: 16,
                gdn_dv: 16,
                gdn_dconv: 4,
                ple_conv_k: 1,
                ple_ngram: 1,
                vocab: 256,
                kv_type,
                has_mtp: 0,
                enable_thinking: 0,
                reserved: 0,
            };
            let rows = vec![
                Qwen4LayerRow {
                    layer_id: 0,
                    layer_type: MHSP_LAYER_TYPE_QSA,
                    presence: MHSP_PRESENCE_KV,
                    pool_stride: 1,
                    n_pool: n_pos,
                    reserved: 0,
                },
                Qwen4LayerRow {
                    layer_id: 1,
                    layer_type: MHSP_LAYER_TYPE_GDN,
                    presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                    pool_stride: 1,
                    n_pool: n_pos,
                    reserved: 0,
                },
            ];

            let est = estimate_mhsp_page_sizes(&h, &rows, n_pos, rec_quant).unwrap();
            let (ref_wire, ref_exp) = mongrelkv_reference_sizes(&h, &rows, n_pos, rec_quant);
            let llama_exp = llama_cpp_reference_expanded(ref_wire, &h, &rows, n_pos, rec_quant);
            let old_buggy = old_buggy_mindfall_expanded(ref_wire, &h, &rows, rec_quant);

            assert_eq!(est.wire_total_bytes, ref_wire);
            assert_eq!(est.expanded_total_bytes, ref_exp);
            assert_eq!(est.expanded_total_bytes, llama_exp);
            assert!(
                est.wire_total_bytes < MAX_HYBRID_PAGE_BYTES as u64,
                "{kv_type:?}+{rec_quant:?} wire must fit in 256 MiB"
            );
            assert!(
                old_buggy < MAX_HYBRID_PAGE_BYTES as u64,
                "{kv_type:?}+{rec_quant:?} old buggy Mindfall formula ({old_buggy}) would have false-accepted!"
            );
            assert!(
                est.expanded_total_bytes > MAX_HYBRID_PAGE_BYTES as u64,
                "{kv_type:?}+{rec_quant:?} true expanded FP32 must exceed 256 MiB"
            );
            assert!(!est.fits_budget());

            let enc_err = build_page(h.clone(), rows.clone(), n_pos)
                .encode_with_quant(rec_quant)
                .expect_err("over-cap compressed page must fail encode");
            assert!(
                enc_err.to_string().contains("expanded FP32 size"),
                "{kv_type:?}+{rec_quant:?}: {enc_err}"
            );

            let raw = build_raw_mhsp_wire_blob(&h, &rows, n_pos, rec_quant);
            let dec_err = Qwen4StatePage::decode(&raw)
                .expect_err("over-cap compressed page must fail decode");
            assert!(
                dec_err.to_string().contains("expanded FP32 size"),
                "{kv_type:?}+{rec_quant:?}: {dec_err}"
            );
        }
    }
}

#[test]
fn mhsp_qwen4_35b_4850_tokens_critical_regression_rejected() {
    // Critical regression case on full Qwen4-35B-A3B geometry:
    //   10 QSA attention layers (2 KV heads, head_dim 256 -> 40 KiB/tok FP32, 10.625 KiB/tok Q8_0)
    // + 30 GDN recurrent layers (nv=32, dk=128, dv=128 -> 60 MiB FP32 / 15.94 MiB Int8Group32 + 2.81 MiB conv)
    //
    // Case A: 4,850 tokens, idx_hd=128, has_mtp=0 -> wire 78,990,380 B (~75.33 MiB), old buggy
    //         Mindfall 125,193,260 B (~119.39 MiB, would have FALSE-ACCEPTED!), true expanded FP32
    //         271,081,260 B (~258.52 MiB > 256 MiB -> REJECT!).
    let (h_a, rows_a) = qwen4_35b_geometry(Qwen4KvType::Q8_0, 4_850, 128, 0);
    let est_a =
        estimate_mhsp_page_sizes(&h_a, &rows_a, 4_850, HybridRecurrentQuant::Int8Group32).unwrap();
    let (ref_wire_a, ref_exp_a) =
        mongrelkv_reference_sizes(&h_a, &rows_a, 4_850, HybridRecurrentQuant::Int8Group32);
    let llama_exp_a = llama_cpp_reference_expanded(
        ref_wire_a,
        &h_a,
        &rows_a,
        4_850,
        HybridRecurrentQuant::Int8Group32,
    );
    let old_buggy_a =
        old_buggy_mindfall_expanded(ref_wire_a, &h_a, &rows_a, HybridRecurrentQuant::Int8Group32);

    assert_eq!(est_a.wire_total_bytes, ref_wire_a);
    assert_eq!(est_a.expanded_total_bytes, ref_exp_a);
    assert_eq!(est_a.expanded_total_bytes, llama_exp_a);
    assert_eq!(est_a.wire_total_bytes, 78_990_380);
    assert_eq!(old_buggy_a, 125_193_260);
    assert_eq!(est_a.expanded_total_bytes, 271_081_260);
    assert!(est_a.wire_total_bytes < 110 * 1024 * 1024);
    assert!(old_buggy_a < MAX_HYBRID_PAGE_BYTES as u64);
    assert!(est_a.expanded_total_bytes > MAX_HYBRID_PAGE_BYTES as u64);
    assert!(!est_a.fits_budget());

    // Pre-allocation validation rejects immediately in `encode_with_quant`.
    let page_a = build_page(h_a.clone(), rows_a.clone(), 4_850);
    let enc_err_a = page_a
        .encode_with_quant(HybridRecurrentQuant::Int8Group32)
        .expect_err("Qwen4-35B 4850-tok compressed page must fail encode");
    assert!(
        enc_err_a.to_string().contains("271081260"),
        "expected exact expanded byte count in error: {enc_err_a}"
    );

    // Crafted valid wire blob (75.33 MiB) MUST ALSO fail `decode` before per-layer allocation.
    let raw_a = build_raw_mhsp_wire_blob(&h_a, &rows_a, 4_850, HybridRecurrentQuant::Int8Group32);
    assert_eq!(raw_a.len(), 78_990_380);
    let dec_err_a = Qwen4StatePage::decode(&raw_a)
        .expect_err("Qwen4-35B 4850-tok compressed wire blob must fail decode");
    assert!(
        dec_err_a.to_string().contains("271081260"),
        "expected exact expanded byte count in error: {dec_err_a}"
    );

    // Case B: 4,850 tokens with MTP enabled (`has_mtp = 1`, 10 QSA + 1 MTP = 11 KV layers, idx_hd = 64)
    // proves MTP KV rows are also expanded to FP32.
    let (h_b, rows_b) = qwen4_35b_geometry(Qwen4KvType::Q8_0, 4_850, 64, 1);
    let est_b =
        estimate_mhsp_page_sizes(&h_b, &rows_b, 4_850, HybridRecurrentQuant::Int8Group32).unwrap();
    let (ref_wire_b, ref_exp_b) =
        mongrelkv_reference_sizes(&h_b, &rows_b, 4_850, HybridRecurrentQuant::Int8Group32);
    let old_buggy_b =
        old_buggy_mindfall_expanded(ref_wire_b, &h_b, &rows_b, HybridRecurrentQuant::Int8Group32);
    assert_eq!(est_b.wire_total_bytes, ref_wire_b);
    assert_eq!(est_b.expanded_total_bytes, ref_exp_b);
    assert!(est_b.wire_total_bytes < 110 * 1024 * 1024);
    assert!(old_buggy_b < MAX_HYBRID_PAGE_BYTES as u64);
    assert!(est_b.expanded_total_bytes > MAX_HYBRID_PAGE_BYTES as u64);
    let raw_b = build_raw_mhsp_wire_blob(&h_b, &rows_b, 4_850, HybridRecurrentQuant::Int8Group32);
    assert!(Qwen4StatePage::decode(&raw_b).is_err());

    // Case C: Exact 1-token cliff on Qwen4-35B-A3B (`idx_hd = 64, has_mtp = 0`):
    //   n_pos = 4,864 -> 268,398,436 B (<= 256 MiB, fits!)
    //   n_pos = 4,865 -> 268,439,400 B (>  256 MiB, rejected!)
    let (h_c_ok, rows_c_ok) = qwen4_35b_geometry(Qwen4KvType::Q8_0, 4_864, 64, 0);
    let est_c_ok = estimate_mhsp_page_sizes(
        &h_c_ok,
        &rows_c_ok,
        4_864,
        HybridRecurrentQuant::Int8Group32,
    )
    .unwrap();
    assert_eq!(est_c_ok.expanded_total_bytes, 268_398_436);
    assert!(est_c_ok.fits_budget());

    let (h_c_over, rows_c_over) = qwen4_35b_geometry(Qwen4KvType::Q8_0, 4_865, 64, 0);
    let est_c_over = estimate_mhsp_page_sizes(
        &h_c_over,
        &rows_c_over,
        4_865,
        HybridRecurrentQuant::Int8Group32,
    )
    .unwrap();
    assert_eq!(est_c_over.expanded_total_bytes, 268_439_400);
    assert!(!est_c_over.fits_budget());
    let raw_c_over = build_raw_mhsp_wire_blob(
        &h_c_over,
        &rows_c_over,
        4_865,
        HybridRecurrentQuant::Int8Group32,
    );
    assert!(Qwen4StatePage::decode(&raw_c_over).is_err());
}

#[test]
fn mhsp_size_accounting_overflow_and_invalid_inputs_fail_closed() {
    // 1. n_pos == 0 fails closed.
    let (h, rows) = qwen4_35b_geometry(Qwen4KvType::Q8_0, 4, 64, 0);
    assert!(estimate_mhsp_page_sizes(&h, &rows, 0, HybridRecurrentQuant::Int8Group32).is_err());

    // 2. Q8_0 head_dim not a multiple of 32 fails closed.
    let mut bad_hd = h.clone();
    bad_hd.head_dim = 48;
    assert!(
        estimate_mhsp_page_sizes(&bad_hd, &rows, 4, HybridRecurrentQuant::Int8Group32).is_err()
    );

    // 3. u64 multiplication overflow in expanded KV calculation fails closed without wrapping.
    let mut ovf = Qwen4Header {
        hidden: 4,
        n_layers: 1,
        n_qsa: 1,
        n_gdn: 0,
        n_kv_heads: u32::MAX,
        head_dim: 512,
        idx_hd: 0,
        idx_kpool: 1,
        ple_index: 0,
        hc: 1,
        gdn_nk: 1,
        gdn_nv: 1,
        gdn_dk: 1,
        gdn_dv: 1,
        gdn_dconv: 2,
        ple_conv_k: 1,
        ple_ngram: 1,
        vocab: 16,
        kv_type: Qwen4KvType::Q8_0,
        has_mtp: 0,
        enable_thinking: 0,
        reserved: 0,
    };
    let ovf_rows = vec![Qwen4LayerRow {
        layer_id: 0,
        layer_type: MHSP_LAYER_TYPE_QSA,
        presence: MHSP_PRESENCE_KV,
        pool_stride: 1,
        n_pool: u32::MAX,
        reserved: 0,
    }];
    let err = estimate_mhsp_page_sizes(&ovf, &ovf_rows, u32::MAX, HybridRecurrentQuant::Fp32)
        .expect_err("u64 overflow must fail closed");
    assert!(err.to_string().contains("overflow"), "{err}");

    // 3b. Overflow ONLY in expanded FP32 KV product while Q8_0 wire KV product fits in u64:
    //     wire = 2 * u32::MAX * 3_000_000 * 272 = 7.01e18 (< u64::MAX ~ 1.84e19),
    //     expanded = 2 * u32::MAX * 3_000_000 * 1024 = 2.64e19 (> u64::MAX).
    ovf.n_kv_heads = 3_000_000;
    ovf.head_dim = 256;
    let err_exp_only =
        estimate_mhsp_page_sizes(&ovf, &ovf_rows, u32::MAX, HybridRecurrentQuant::Fp32)
            .expect_err("expanded-only u64 overflow must fail closed");
    assert!(
        err_exp_only.to_string().contains("overflow"),
        "{err_exp_only}"
    );

    // 4. Single huge KV layer whose kv_f32_pair alone exceeds 256 MiB (~547 MiB) while its Q8_0
    //    wire representation fits (~145 MiB): estimator returns exact overshoot, encode & decode reject!
    ovf.n_kv_heads = 2;
    ovf.head_dim = 256;
    let n_pos_huge = 140_000u32;
    let huge_rows = vec![Qwen4LayerRow {
        layer_id: 0,
        layer_type: MHSP_LAYER_TYPE_QSA,
        presence: MHSP_PRESENCE_KV,
        pool_stride: 1,
        n_pool: n_pos_huge,
        reserved: 0,
    }];
    let huge_est =
        estimate_mhsp_page_sizes(&ovf, &huge_rows, n_pos_huge, HybridRecurrentQuant::Fp32)
            .expect("estimator must report exact >256 MiB overshoot without erroring");
    let (ref_wire, ref_exp) =
        mongrelkv_reference_sizes(&ovf, &huge_rows, n_pos_huge, HybridRecurrentQuant::Fp32);
    assert_eq!(huge_est.wire_total_bytes, ref_wire);
    assert_eq!(huge_est.expanded_total_bytes, ref_exp);
    assert!(huge_est.wire_total_bytes < MAX_HYBRID_PAGE_BYTES as u64);
    assert!(huge_est.expanded_total_bytes > 500 * 1024 * 1024);
    assert!(!huge_est.fits_budget());

    let raw_huge =
        build_raw_mhsp_wire_blob(&ovf, &huge_rows, n_pos_huge, HybridRecurrentQuant::Fp32);
    assert!(Qwen4StatePage::decode(&raw_huge).is_err());
    assert!(build_page(ovf, huge_rows, n_pos_huge).encode().is_err());
}

fn encode_raw_chsp_wire_unchecked(h: &CascadeHeader, n_pos: u32, payload_len: usize) -> Vec<u8> {
    let mut fam = Vec::new();
    for v in [
        h.hidden,
        h.n_mamba,
        h.n_attn,
        h.n_heads,
        h.n_kv_heads,
        h.head_dim,
        h.rope_dim,
        h.ssm_conv_kernel,
        h.ssm_inner_size,
        h.ssm_n_groups,
        h.ssm_state_size,
        h.ssm_n_heads,
        h.ssm_head_dim,
    ] {
        fam.extend_from_slice(&v.to_le_bytes());
    }
    fam.push(h.kv_type.as_u8());
    fam.push(h.last_hidden_valid);
    fam.extend_from_slice(&(h.position_contract.len() as u16).to_le_bytes());
    fam.extend_from_slice(&(h.layer_pattern.len() as u16).to_le_bytes());
    fam.extend_from_slice(&h.position_contract);
    fam.extend_from_slice(&h.layer_pattern);

    let mut env = HybridEnvelope::new(
        HybridFamily::Cascade,
        n_pos,
        n_pos.max(16),
        fp(1),
        fp(2),
        fp(3),
        fp(4),
    );
    env.header_bytes = (HYBRID_ENVELOPE_BYTES + fam.len()) as u32;
    env.payload_bytes = payload_len as u32;
    let mut blob = Vec::with_capacity(HYBRID_ENVELOPE_BYTES + fam.len() + payload_len);
    env.encode_into(&mut blob).expect("envelope encodes");
    blob.extend_from_slice(&fam);
    blob.resize(HYBRID_ENVELOPE_BYTES + fam.len() + payload_len, 0u8);
    blob
}

fn encode_raw_mhsp_wire_unchecked(
    h: &Qwen4Header,
    rows: &[Qwen4LayerRow],
    n_pos: u32,
    extra_tail_zeros: usize,
) -> Vec<u8> {
    let mut fam = Vec::with_capacity(MHSP_FIXED_HEADER_BYTES);
    for v in [
        h.hidden,
        h.n_layers,
        h.n_qsa,
        h.n_gdn,
        h.n_kv_heads,
        h.head_dim,
        h.idx_hd,
        h.idx_kpool,
        h.ple_index,
        h.hc,
        h.gdn_nk,
        h.gdn_nv,
        h.gdn_dk,
        h.gdn_dv,
        h.gdn_dconv,
        h.ple_conv_k,
        h.ple_ngram,
        h.vocab,
    ] {
        fam.extend_from_slice(&v.to_le_bytes());
    }
    fam.push(h.kv_type.as_u8());
    fam.push(h.has_mtp);
    fam.push(h.enable_thinking);
    fam.push(h.reserved);

    let payload_len = rows.len() * MHSP_LAYER_ROW_BYTES + extra_tail_zeros;
    let mut env = HybridEnvelope::new(
        HybridFamily::Qwen4,
        n_pos,
        n_pos.max(16),
        fp(1),
        fp(2),
        fp(3),
        zero_tok_hist_sha256(n_pos),
    );
    env.magic = MHSP_MAGIC;
    env.header_bytes = (HYBRID_ENVELOPE_BYTES + fam.len()) as u32;
    env.payload_bytes = payload_len as u32;
    let mut blob = Vec::with_capacity(HYBRID_ENVELOPE_BYTES + fam.len() + payload_len);
    env.encode_into(&mut blob).expect("envelope encodes");
    blob.extend_from_slice(&fam);
    for row in rows {
        blob.extend_from_slice(&row.layer_id.to_le_bytes());
        blob.push(row.layer_type);
        blob.push(row.presence);
        blob.extend_from_slice(&row.pool_stride.to_le_bytes());
        blob.extend_from_slice(&row.n_pool.to_le_bytes());
        blob.extend_from_slice(&row.reserved.to_le_bytes());
    }
    blob.resize(HYBRID_ENVELOPE_BYTES + fam.len() + payload_len, 0u8);
    blob
}

#[test]
fn chsp_pathological_zero_ssm_dim_and_layer_cap_rejected_before_alloc() {
    // 1. Pathological zero-SSM-dim CHSP header with ssm_conv_kernel = 1 and huge n_mamba
    //    (0 payload bytes per Mamba layer) must be rejected BEFORE any Vec allocation!
    let zero_ssm = CascadeHeader {
        hidden: 8,
        n_mamba: 1_000_000,
        n_attn: 0,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 64,
        rope_dim: 0,
        ssm_conv_kernel: 1,
        ssm_inner_size: 0,
        ssm_n_groups: 0,
        ssm_state_size: 0,
        ssm_n_heads: 0,
        ssm_head_dim: 0,
        kv_type: CascadeKvType::F16,
        last_hidden_valid: 1,
        position_contract: b"engine_nope".to_vec(),
        layer_pattern: Vec::new(),
    };
    assert!(zero_ssm.validate().is_err());
    let raw_huge = encode_raw_chsp_wire_unchecked(&zero_ssm, 4, 32);
    let err_huge = CascadeStatePage::decode(&raw_huge)
        .expect_err("huge n_mamba with zero SSM dims must fail before alloc");
    assert!(err_huge.to_string().contains("exceed limit"), "{err_huge}");

    // 2. Same zero-SSM-dim attack right at CHSP_MAX_LAYERS (65,536) must ALSO fail on positive
    //    SSM dimension validation BEFORE allocating 65,536 CascadeMambaLayer structs!
    let mut zero_ssm_at_cap = zero_ssm.clone();
    zero_ssm_at_cap.n_mamba = CHSP_MAX_LAYERS;
    let raw_at_cap = encode_raw_chsp_wire_unchecked(&zero_ssm_at_cap, 4, 32);
    let err_zero = CascadeStatePage::decode(&raw_at_cap)
        .expect_err("zero SSM dims with n_mamba > 0 must fail closed");
    assert!(err_zero.to_string().contains("n_mamba > 0"), "{err_zero}");

    // 3. Mismatched ssm_inner_size != ssm_n_heads * ssm_head_dim (e.g., 6 != 2*2) fails closed.
    let bad_inner = CascadeHeader {
        hidden: 8,
        n_mamba: 1,
        n_attn: 1,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 64,
        rope_dim: 32,
        ssm_conv_kernel: 3,
        ssm_inner_size: 6,
        ssm_n_groups: 1,
        ssm_state_size: 2,
        ssm_n_heads: 2,
        ssm_head_dim: 2,
        kv_type: CascadeKvType::F16,
        last_hidden_valid: 1,
        position_contract: b"engine_post_rope".to_vec(),
        layer_pattern: b"MA".to_vec(),
    };
    let err_inner = bad_inner
        .validate()
        .expect_err("ssm_inner_size 6 != 2*2 must fail closed");
    assert!(
        err_inner.to_string().contains("ssm_inner_size"),
        "{err_inner}"
    );
    let raw_bad_inner = encode_raw_chsp_wire_unchecked(&bad_inner, 4, 4096);
    assert!(CascadeStatePage::decode(&raw_bad_inner).is_err());

    // 4. n_attn > CHSP_MAX_LAYERS fails closed in both validate() and decode().
    let mut bad_attn_cap = bad_inner;
    bad_attn_cap.ssm_inner_size = 4;
    bad_attn_cap.n_attn = CHSP_MAX_LAYERS + 1;
    bad_attn_cap.layer_pattern.clear();
    assert!(bad_attn_cap.validate().is_err());
    let raw_bad_attn = encode_raw_chsp_wire_unchecked(&bad_attn_cap, 4, 64);
    assert!(CascadeStatePage::decode(&raw_bad_attn).is_err());
}

#[test]
fn mhsp_topology_validation_enforced_by_estimator_and_decoder_before_alloc() {
    // 1. 40-layer header with empty row slice MUST fail closed in `estimate_mhsp_page_sizes`
    //    (cannot report a small valid estimate or `fits_budget() == true`).
    let (h40, rows40) = qwen4_35b_geometry(Qwen4KvType::Q8_0, 8, 64, 0);
    let err_empty = estimate_mhsp_page_sizes(&h40, &[], 8, HybridRecurrentQuant::Int8Group32)
        .expect_err("40-layer header with 0 rows must fail closed in estimator");
    assert!(err_empty.to_string().contains("expected"), "{err_empty}");
    assert!(validate_mhsp_topology(&h40, &[], 8).is_err());

    // 2. Duplicate layer_id and mismatched QSA/GDN counts fail in estimator too.
    let mut dup_rows = rows40.clone();
    dup_rows[1].layer_id = dup_rows[0].layer_id;
    let err_dup = estimate_mhsp_page_sizes(&h40, &dup_rows, 8, HybridRecurrentQuant::Int8Group32)
        .expect_err("duplicate layer_id must fail closed in estimator");
    assert!(err_dup.to_string().contains("more than once"), "{err_dup}");

    let mut wrong_type_rows = rows40;
    wrong_type_rows[0].layer_type = MHSP_LAYER_TYPE_QSA;
    wrong_type_rows[0].presence = MHSP_PRESENCE_KV;
    let err_type =
        estimate_mhsp_page_sizes(&h40, &wrong_type_rows, 8, HybridRecurrentQuant::Int8Group32)
            .expect_err("QSA/GDN count mismatch must fail closed in estimator");
    assert!(err_type.to_string().contains("QSA rows"), "{err_type}");

    // 3. Layer caps: > 65,536 without MTP and > 65,535 with MTP must fail closed in header
    //    decode AND estimator BEFORE allocating any row table or layer state vector.
    let mut over_no_mtp = h40.clone();
    over_no_mtp.n_layers = MHSP_MAX_LAYERS_NO_MTP + 1;
    over_no_mtp.n_qsa = 1;
    over_no_mtp.n_gdn = MHSP_MAX_LAYERS_NO_MTP;
    over_no_mtp.has_mtp = 0;
    assert!(over_no_mtp.validate().is_err());
    assert!(estimate_mhsp_page_sizes(&over_no_mtp, &[], 4, HybridRecurrentQuant::Fp32).is_err());
    let raw_over_no_mtp = encode_raw_mhsp_wire_unchecked(&over_no_mtp, &[], 4, 64);
    let err_cap_no_mtp = Qwen4StatePage::decode(&raw_over_no_mtp)
        .expect_err("65,537 layers without MTP must fail closed before alloc");
    assert!(
        err_cap_no_mtp.to_string().contains("exceeds maximum"),
        "{err_cap_no_mtp}"
    );

    let mut over_with_mtp = h40.clone();
    over_with_mtp.n_layers = MHSP_MAX_LAYERS_WITH_MTP + 1;
    over_with_mtp.n_qsa = 0;
    over_with_mtp.n_gdn = MHSP_MAX_LAYERS_WITH_MTP + 1;
    over_with_mtp.has_mtp = 1;
    assert!(over_with_mtp.validate().is_err());
    let raw_over_with_mtp = encode_raw_mhsp_wire_unchecked(&over_with_mtp, &[], 4, 64);
    let err_cap_mtp = Qwen4StatePage::decode(&raw_over_with_mtp)
        .expect_err("65,536 layers with MTP must fail closed before alloc");
    assert!(
        err_cap_mtp.to_string().contains("exceeds maximum"),
        "{err_cap_mtp}"
    );

    // 4. Pathological empty-presence row table (4,096 empty rows all with duplicate layer_id = 0)
    //    must fail closed in topology validation BEFORE constructing `Vec<Qwen4LayerState>`!
    let mut empty_pres_hdr = Qwen4Header {
        hidden: 4,
        n_layers: 4_096,
        n_qsa: 0,
        n_gdn: 4_096,
        n_kv_heads: 2,
        head_dim: 64,
        idx_hd: 0,
        idx_kpool: 1,
        ple_index: 0,
        hc: 1,
        gdn_nk: 1,
        gdn_nv: 1,
        gdn_dk: 2,
        gdn_dv: 2,
        gdn_dconv: 2,
        ple_conv_k: 1,
        ple_ngram: 1,
        vocab: 16,
        kv_type: Qwen4KvType::F16,
        has_mtp: 0,
        enable_thinking: 0,
        reserved: 0,
    };
    let bad_empty_rows = vec![
        Qwen4LayerRow {
            layer_id: 0,
            layer_type: MHSP_LAYER_TYPE_GDN,
            presence: 0,
            pool_stride: 1,
            n_pool: 4,
            reserved: 0,
        };
        4_096
    ];
    let tail_bytes = empty_pres_hdr.ple_conv_elements().unwrap() * 4
        + 4 * 4
        + empty_pres_hdr.nextn_elements().unwrap() * 4;
    let raw_empty_pres =
        encode_raw_mhsp_wire_unchecked(&empty_pres_hdr, &bad_empty_rows, 4, tail_bytes);
    let err_empty_pres = Qwen4StatePage::decode(&raw_empty_pres)
        .expect_err("empty-presence duplicate-id row table must fail closed before layer alloc");
    assert!(
        err_empty_pres.to_string().contains("more than once"),
        "{err_empty_pres}"
    );

    // Also verify valid 0-layer header still passes `validate_mhsp_topology` (for zero-layer
    // decode tests guarding huge `tok_hist` without allocating).
    empty_pres_hdr.n_layers = 0;
    empty_pres_hdr.n_gdn = 0;
    validate_mhsp_topology(&empty_pres_hdr, &[], 4).expect("0-layer topology is valid");
}

#[test]
fn mhsp_wrong_prefix_token_sha256_rejected_in_encode_and_decode() {
    let (h, rows) = qwen4_35b_geometry(Qwen4KvType::Q8_0, 8, 64, 1);
    for rec_quant in [
        HybridRecurrentQuant::Fp32,
        HybridRecurrentQuant::Bf16,
        HybridRecurrentQuant::Int8Group32,
    ] {
        // 1. Wrong prefix_token_sha256 rejected by `encode_with_quant`.
        let mut page = build_page(h.clone(), rows.clone(), 8);
        page.envelope.prefix_token_sha256 = fp(4);
        let enc_err = page
            .encode_with_quant(rec_quant)
            .expect_err("wrong prefix_token_sha256 must fail encode");
        assert!(
            enc_err.to_string().contains("prefix_token_sha256"),
            "{rec_quant:?}: {enc_err}"
        );

        // 2. Valid wire page with 1 bit flipped in envelope prefix_token_sha256 (bytes 120..152)
        //    rejected by `decode`.
        let valid_page = build_page(h.clone(), rows.clone(), 8);
        let mut raw = valid_page
            .encode_with_quant(rec_quant)
            .expect("canonical page encodes");
        raw[120] ^= 0x80;
        let dec_err = Qwen4StatePage::decode(&raw)
            .expect_err("corrupted prefix_token_sha256 must fail decode");
        assert!(
            dec_err.to_string().contains("prefix_token_sha256"),
            "{rec_quant:?}: {dec_err}"
        );
    }
}

#[test]
fn canonical_chsp_and_mhsp_wire_interoperability_across_all_quant_families() {
    // Exact canonical golden lengths + SHA-256 digests independently generated and verified by
    // `/work/repos/visorcraft/mongrelkv/python/mongrelkv/{chsp,mhsp}.py` across all 12 codec x
    // quantization combinations (including non-multiple-of-32 Int8Group32 tail blocks: 40 elems).
    let chsp_goldens: &[(CascadeKvType, HybridRecurrentQuant, usize, &str)] = &[
        (
            CascadeKvType::F16,
            HybridRecurrentQuant::Fp32,
            2917,
            "bc4b059863593d89e20b37e94bffe19623199cabb1eee6bbea4b2e8ceea7ef8e",
        ),
        (
            CascadeKvType::F16,
            HybridRecurrentQuant::Bf16,
            2757,
            "ed62d68875e695c099c401c6963de547dd5e8a8448fbf554a1b672caac54ec17",
        ),
        (
            CascadeKvType::F16,
            HybridRecurrentQuant::Int8Group32,
            2685,
            "77549d2bc1b044f304b5c6f3792565e62021bb4f4aa737a9499b726ab2593a1e",
        ),
        (
            CascadeKvType::Q8_0,
            HybridRecurrentQuant::Fp32,
            1957,
            "3f4cdde4665e55375f096a181309ceb8371594332e3635092700a38fd94e3608",
        ),
        (
            CascadeKvType::Q8_0,
            HybridRecurrentQuant::Bf16,
            1797,
            "0486381f157418ac91d6bf991f00ac61c2cf63a62e044d292e461084fc4799c4",
        ),
        (
            CascadeKvType::Q8_0,
            HybridRecurrentQuant::Int8Group32,
            1725,
            "ab0baccd486bc823c9915b92b9ef2053191a103339fc4ff8b1fbbf3942178b2a",
        ),
    ];

    let mhsp_goldens: &[(Qwen4KvType, HybridRecurrentQuant, usize, &str)] = &[
        (
            Qwen4KvType::F16,
            HybridRecurrentQuant::Fp32,
            5316,
            "d4603f21d46ab2d8fd3fb9758df8be8f876f3090cf093771626509a9a68b02e4",
        ),
        (
            Qwen4KvType::F16,
            HybridRecurrentQuant::Bf16,
            5236,
            "cd5ac38c545d5533f2750bc58a4f7864dbc05557b177e7ae867aa3f64fd56b3b",
        ),
        (
            Qwen4KvType::F16,
            HybridRecurrentQuant::Int8Group32,
            5200,
            "204c008230e2eecb05d3235a3b414720df1d6924db673f4b1793357a4e17ece1",
        ),
        (
            Qwen4KvType::Q8_0,
            HybridRecurrentQuant::Fp32,
            3396,
            "d0e425a589b44c1dae50cfc1c5175824c47cfa71cc514bea71ef3ccd1663a9bf",
        ),
        (
            Qwen4KvType::Q8_0,
            HybridRecurrentQuant::Bf16,
            3316,
            "38859e3205de59b1e6130e15c7422f9beea0f6e6cd1a3b4cf591b6cc5af2bd1b",
        ),
        (
            Qwen4KvType::Q8_0,
            HybridRecurrentQuant::Int8Group32,
            3280,
            "61d4b404ff865b41586dabd7a6829ff97915a533265e9c67665139b49a869db0",
        ),
    ];

    let tmp_dir = tempfile::tempdir().expect("tempdir for interop blobs");
    let mut blob_specs: Vec<(String, std::path::PathBuf)> = Vec::new();

    // 1. Encode + decode all 6 CHSP golden combinations and assert exact canonical wire bytes.
    for &(kv_type, rec_quant, expected_len, expected_sha) in chsp_goldens {
        let h = CascadeHeader {
            hidden: 8,
            n_mamba: 2,
            n_attn: 1,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 64,
            rope_dim: 32,
            ssm_conv_kernel: 3,
            ssm_inner_size: 8,
            ssm_n_groups: 1,
            ssm_state_size: 5,
            ssm_n_heads: 2,
            ssm_head_dim: 4,
            kv_type,
            last_hidden_valid: 1,
            position_contract: b"engine_post_rope".to_vec(),
            layer_pattern: b"MMA".to_vec(),
        };
        let conv_el = h.conv_elements().unwrap();
        let ssm_el = h.ssm_elements().unwrap();
        let tensor_b = h.attn_tensor_bytes(4).unwrap();
        let page = CascadeStatePage {
            envelope: HybridEnvelope::new(HybridFamily::Cascade, 4, 64, fp(1), fp(2), fp(3), fp(4)),
            mamba_layers: (0..h.n_mamba)
                .map(|i| CascadeMambaLayer {
                    conv_state: (0..conv_el).map(|v| (v as f32 + i as f32) * 0.25).collect(),
                    ssm_state: (0..ssm_el)
                        .map(|v| (((v % 13) as f32) - 6.0) * 0.125 + (i as f32) * 0.5)
                        .collect(),
                })
                .collect(),
            attn_layers: vec![CascadeAttnLayer {
                k_bytes: vec![0x11; tensor_b],
                v_bytes: vec![0x22; tensor_b],
            }],
            last_hidden: (0..h.hidden).map(|v| (v as f32) * 0.125).collect(),
            header: h,
        };
        let bytes = page
            .encode_with_quant(rec_quant)
            .expect("encode CHSP golden");
        assert_eq!(bytes.len(), expected_len, "CHSP {kv_type:?}+{rec_quant:?}");
        assert_eq!(
            sha256_bytes_hex(&bytes),
            expected_sha,
            "CHSP {kv_type:?}+{rec_quant:?} wire bytes must match canonical mongrelkv bit-for-bit"
        );
        let decoded = CascadeStatePage::decode(&bytes).expect("decode CHSP golden");
        assert_eq!(decoded.header, page.header);
        assert_eq!(decoded.recurrent_quant().unwrap(), rec_quant);

        let path = tmp_dir.path().join(format!(
            "chsp_{}_{}.bin",
            kv_type.as_str(),
            rec_quant.as_str()
        ));
        std::fs::write(&path, &bytes).expect("write chsp blob");
        blob_specs.push(("chsp".into(), path));
    }

    // 2. Encode + decode all 6 MHSP golden combinations and assert exact canonical wire bytes.
    let tok_hist = vec![1i32, 7, 42, 99];
    let prefix_sha = compute_mhsp_prefix_token_sha256(&tok_hist);
    for &(kv_type, rec_quant, expected_len, expected_sha) in mhsp_goldens {
        let h = Qwen4Header {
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
            gdn_nv: 2,
            gdn_dk: 5,
            gdn_dv: 4,
            gdn_dconv: 3,
            ple_conv_k: 2,
            ple_ngram: 2,
            vocab: 100,
            kv_type,
            has_mtp: 1,
            enable_thinking: 0,
            reserved: 0,
        };
        let kv_b = h.kv_tensor_bytes(4).unwrap();
        let ring_el = h.indexer_ring_elements().unwrap();
        let conv_el = h.gdn_conv_elements().unwrap();
        let state_el = h.gdn_state_elements().unwrap();
        let page = Qwen4StatePage {
            envelope: HybridEnvelope::new(
                HybridFamily::Qwen4,
                4,
                128,
                fp(1),
                fp(2),
                fp(3),
                prefix_sha,
            ),
            multimodal_ext: None,
            layers: vec![
                Qwen4LayerState {
                    row: Qwen4LayerRow {
                        layer_id: 0,
                        layer_type: MHSP_LAYER_TYPE_QSA,
                        presence: MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                        pool_stride: 2,
                        n_pool: 2,
                        reserved: 0,
                    },
                    k_bytes: Some(vec![0x11; kv_b]),
                    v_bytes: Some(vec![0x22; kv_b]),
                    indexer: Some(Qwen4IndexerState {
                        ring: vec![0.25; ring_el],
                        pooled_keys: vec![0.5; 2 * h.idx_hd as usize],
                    }),
                    gdn: None,
                },
                Qwen4LayerState {
                    row: Qwen4LayerRow {
                        layer_id: 1,
                        layer_type: MHSP_LAYER_TYPE_GDN,
                        presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                        pool_stride: 1,
                        n_pool: 4,
                        reserved: 0,
                    },
                    k_bytes: None,
                    v_bytes: None,
                    indexer: None,
                    gdn: Some(Qwen4GdnState {
                        conv_state: Some((0..conv_el).map(|v| (v as f32) * 0.25).collect()),
                        state: Some(
                            (0..state_el)
                                .map(|v| (((v % 11) as f32) - 5.0) * 0.25)
                                .collect(),
                        ),
                    }),
                },
                Qwen4LayerState {
                    row: Qwen4LayerRow {
                        layer_id: 2,
                        layer_type: MHSP_LAYER_TYPE_MTP,
                        presence: MHSP_PRESENCE_KV,
                        pool_stride: 1,
                        n_pool: 4,
                        reserved: 0,
                    },
                    k_bytes: Some(vec![0x33; kv_b]),
                    v_bytes: Some(vec![0x44; kv_b]),
                    indexer: None,
                    gdn: None,
                },
            ],
            ple_conv: vec![0.125; h.ple_conv_elements().unwrap()],
            tok_hist: tok_hist.clone(),
            last_h_nextn: vec![2.0; h.nextn_elements().unwrap()],
            header: h,
        };
        let bytes = page
            .encode_with_quant(rec_quant)
            .expect("encode MHSP golden");
        assert_eq!(bytes.len(), expected_len, "MHSP {kv_type:?}+{rec_quant:?}");
        assert_eq!(
            sha256_bytes_hex(&bytes),
            expected_sha,
            "MHSP {kv_type:?}+{rec_quant:?} wire bytes must match canonical mongrelkv bit-for-bit"
        );
        let decoded = Qwen4StatePage::decode(&bytes).expect("decode MHSP golden");
        assert_eq!(decoded.header, page.header);
        assert_eq!(decoded.tok_hist, tok_hist);
        assert_eq!(decoded.recurrent_quant().unwrap(), rec_quant);

        let path = tmp_dir.path().join(format!(
            "mhsp_{}_{}.bin",
            kv_type.as_str(),
            rec_quant.as_str()
        ));
        std::fs::write(&path, &bytes).expect("write mhsp blob");
        blob_specs.push(("mhsp".into(), path));
    }

    // 3. When the canonical sibling `mongrelkv/python` repo is present on disk, live-verify
    //    every Mindfall-encoded CHSP & MHSP blob decodes cleanly through `mongrelkv.{chsp,mhsp}`
    //    and re-encodes identically.
    let mongrelkv_py = std::path::Path::new("/work/repos/visorcraft/mongrelkv/python");
    if mongrelkv_py.join("mongrelkv/mhsp.py").is_file()
        && mongrelkv_py.join("mongrelkv/chsp.py").is_file()
    {
        let script = r#"
import pathlib, sys
from mongrelkv.chsp import parse_chsp, encode_chsp
from mongrelkv.mhsp import parse_mhsp, encode_mhsp

for spec in sys.argv[1:]:
    kind, p = spec.split(":", 1)
    raw = pathlib.Path(p).read_bytes()
    if kind == "chsp":
        page = parse_chsp(raw)
        assert page.header.n_mamba == 2 and page.header.n_attn == 1
        assert page.header.ssm_inner_size == page.header.ssm_n_heads * page.header.ssm_head_dim
        reenc = encode_chsp(page, page.recurrent_quant)
        # Re-encoding decoded FP32 state under the same quant must decode cleanly.
        page2 = parse_chsp(reenc)
        assert page2.header == page.header
        if page.recurrent_quant.label == "fp32":
            assert reenc == raw
    elif kind == "mhsp":
        page = parse_mhsp(raw)
        assert page.header.n_layers == 2 and page.header.has_mtp == 1
        assert list(page.tok_hist) == [1, 7, 42, 99]
        reenc = encode_mhsp(page, page.recurrent_quant)
        page2 = parse_mhsp(reenc)
        assert page2.header == page.header
        assert list(page2.tok_hist) == [1, 7, 42, 99]
        if page.recurrent_quant.label == "fp32":
            assert reenc == raw
    else:
        raise SystemExit(f"unknown kind {kind}")
print(f"VERIFIED {len(sys.argv) - 1} BLOBS")
"#;
        let args: Vec<String> = blob_specs
            .iter()
            .map(|(k, p)| format!("{k}:{}", p.display()))
            .collect();
        let output = std::process::Command::new("python3")
            .env("PYTHONPATH", mongrelkv_py)
            .arg("-c")
            .arg(script)
            .args(&args)
            .output()
            .expect("invoke python3 for mongrelkv wire interop check");
        assert!(
            output.status.success(),
            "mongrelkv Python wire interop failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("VERIFIED 12 BLOBS"),
            "unexpected python output: {}",
            String::from_utf8_lossy(&output.stdout)
        );
    }
}
