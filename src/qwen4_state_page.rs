//! Qwen4 `MHSP` v1 / v2 self-describing hybrid-state page codec.
//!
//! `v1` stores all recurrent state in FP32. `v2` applies disk-only quantization (`Int8Group32`
//! or `Bf16`) to the large GDN recurrent `state` matrices while keeping QSA/MTP KV, indexer
//! state, `conv_state`, `ple_conv`, `tok_hist`, and `last_h_nextn` exact, restoring `gdn.state`
//! back to FP32 once on decode.
//!
//! The page is self-describing and is not the internal Qwen4 slot blob. Restore validates the
//! MHSP header and per-layer table before any copy into a live slot.

use std::collections::BTreeSet;

use crate::error::{MindfallError, Result};
use crate::hybrid_state_page::{
    checked_byte_len, detect_hybrid_family, push_f32_slice, push_recurrent_state,
    split_header_payload, HybridEnvelope, HybridFamily, HybridReader, HybridRecurrentQuant,
    HYBRID_ENVELOPE_BYTES, MAX_HYBRID_PAGE_BYTES,
};

/// `kv_type` 0: FP16 QSA/MTP KV.
pub const MHSP_KV_TYPE_F16: u8 = 0;
/// `kv_type` 1: Q8_0 QSA/MTP KV.
pub const MHSP_KV_TYPE_Q8_0: u8 = 1;
/// Fixed MHSP family-header size (18 `u32` geometry fields plus 4 trailing bytes).
pub const MHSP_FIXED_HEADER_BYTES: usize = 76;
/// Per-layer table row size in bytes.
pub const MHSP_LAYER_ROW_BYTES: usize = 16;
/// Raw indexer ring entry count.
pub const MHSP_INDEXER_RING_ENTRIES: usize = 64;

pub const MHSP_PRESENCE_KV: u8 = 0b0001;
pub const MHSP_PRESENCE_INDEXER: u8 = 0b0010;
pub const MHSP_PRESENCE_GDN: u8 = 0b0100;
pub const MHSP_PRESENCE_CONV: u8 = 0b1000;

const LAYER_TYPE_GDN: u8 = 1;
const LAYER_TYPE_QSA: u8 = 2;
const LAYER_TYPE_MTP: u8 = 3;

/// QSA / MTP KV element layout recorded in an MHSP page.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Qwen4KvType {
    F16,
    Q8_0,
}

impl Qwen4KvType {
    /// Decode `kv_type`; only `0` and `1` are accepted.
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            MHSP_KV_TYPE_F16 => Ok(Self::F16),
            MHSP_KV_TYPE_Q8_0 => Ok(Self::Q8_0),
            other => Err(MindfallError::Validation(format!(
                "unknown MHSP kv_type {other}"
            ))),
        }
    }

    /// Wire `kv_type` value.
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::F16 => MHSP_KV_TYPE_F16,
            Self::Q8_0 => MHSP_KV_TYPE_Q8_0,
        }
    }

    /// Manifest `dtype` / `quantization` label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
        }
    }

    /// Bytes per KV head row, following `v2_kv_head_bytes`. Q8_0 requires `head_dim % 32 == 0`.
    pub fn head_bytes(self, head_dim: u32) -> Result<usize> {
        let hd = head_dim as u64;
        match self {
            Self::F16 => checked_byte_len(&[hd, 2], "MHSP FP16 head bytes"),
            Self::Q8_0 => {
                if !head_dim.is_multiple_of(32) {
                    return Err(MindfallError::Validation(format!(
                        "MHSP Q8_0 head_dim ({head_dim}) must be a multiple of 32"
                    )));
                }
                checked_byte_len(&[hd / 32, 34], "MHSP Q8_0 head bytes")
            }
        }
    }
}

/// Fixed-size MHSP family header that follows the common envelope.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Header {
    pub hidden: u32,
    pub n_layers: u32,
    pub n_qsa: u32,
    pub n_gdn: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub idx_hd: u32,
    pub idx_kpool: u32,
    pub ple_index: u32,
    pub hc: u32,
    pub gdn_nk: u32,
    pub gdn_nv: u32,
    pub gdn_dk: u32,
    pub gdn_dv: u32,
    pub gdn_dconv: u32,
    pub ple_conv_k: u32,
    pub ple_ngram: u32,
    pub vocab: u32,
    pub kv_type: Qwen4KvType,
    pub has_mtp: u8,
    pub enable_thinking: u8,
    pub reserved: u8,
}

impl Qwen4Header {
    /// `gdn_c = 2 * gdn_nk * gdn_dk + gdn_nv * gdn_dv`.
    pub fn gdn_c(&self) -> Result<u64> {
        let keys = (self.gdn_nk as u64)
            .checked_mul(self.gdn_dk as u64)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| MindfallError::Validation("MHSP gdn_c overflow".into()))?;
        let values = (self.gdn_nv as u64)
            .checked_mul(self.gdn_dv as u64)
            .ok_or_else(|| MindfallError::Validation("MHSP gdn_c overflow".into()))?;
        keys.checked_add(values)
            .ok_or_else(|| MindfallError::Validation("MHSP gdn_c overflow".into()))
    }

    /// FP32 element count of one GDN layer's conv state.
    pub fn gdn_conv_elements(&self) -> Result<usize> {
        if self.gdn_dconv == 0 {
            return Err(MindfallError::Validation(
                "MHSP gdn_dconv must be >= 1".into(),
            ));
        }
        checked_byte_len(
            &[(self.gdn_dconv - 1) as u64, self.gdn_c()?],
            "MHSP GDN conv elements",
        )
    }

    /// FP32 element count of one GDN layer's recurrent state.
    pub fn gdn_state_elements(&self) -> Result<usize> {
        checked_byte_len(
            &[self.gdn_nv as u64, self.gdn_dk as u64, self.gdn_dv as u64],
            "MHSP GDN state elements",
        )
    }

    /// FP32 element count of the PLE conv state.
    pub fn ple_conv_elements(&self) -> Result<usize> {
        if self.ple_conv_k == 0 {
            return Err(MindfallError::Validation(
                "MHSP ple_conv_k must be >= 1".into(),
            ));
        }
        checked_byte_len(
            &[
                (self.ple_conv_k - 1) as u64,
                self.ple_ngram as u64,
                self.hc as u64,
                self.hidden as u64,
            ],
            "MHSP PLE conv elements",
        )
    }

    /// FP32 element count of `last_h_nextn`, which is always present.
    pub fn nextn_elements(&self) -> Result<usize> {
        checked_byte_len(&[self.hc as u64, self.hidden as u64], "MHSP last_h_nextn")
    }

    /// Byte length of one QSA/MTP K (or V) tensor.
    pub fn kv_tensor_bytes(&self, n_pos: u32) -> Result<usize> {
        checked_byte_len(
            &[
                n_pos as u64,
                self.n_kv_heads as u64,
                self.kv_type.head_bytes(self.head_dim)? as u64,
            ],
            "MHSP KV tensor bytes",
        )
    }

    /// FP32 element count of one indexer raw ring.
    pub fn indexer_ring_elements(&self) -> Result<usize> {
        checked_byte_len(
            &[MHSP_INDEXER_RING_ENTRIES as u64, self.idx_hd as u64],
            "MHSP indexer ring elements",
        )
    }

    /// Validate geometry, `kv_type`, `enable_thinking`, and reserved bytes.
    pub fn validate(&self) -> Result<()> {
        if self.enable_thinking != 0 {
            return Err(MindfallError::Validation(format!(
                "MHSP enable_thinking must be 0 (got {})",
                self.enable_thinking
            )));
        }
        if self.reserved != 0 {
            return Err(MindfallError::Validation(format!(
                "MHSP header reserved byte must be 0 (got {})",
                self.reserved
            )));
        }
        if self.has_mtp > 1 {
            return Err(MindfallError::Validation(format!(
                "MHSP has_mtp must be 0 or 1 (got {})",
                self.has_mtp
            )));
        }
        if self.hidden == 0 || self.head_dim == 0 || self.n_kv_heads == 0 || self.vocab == 0 {
            return Err(MindfallError::Validation(
                "MHSP hidden, head_dim, n_kv_heads, and vocab must be >= 1".into(),
            ));
        }
        self.kv_type.head_bytes(self.head_dim)?;
        self.gdn_conv_elements()?;
        self.gdn_state_elements()?;
        self.ple_conv_elements()?;
        self.nextn_elements()?;
        Ok(())
    }

    fn encode_into(&self, out: &mut Vec<u8>) -> Result<()> {
        self.validate()?;
        for v in [
            self.hidden,
            self.n_layers,
            self.n_qsa,
            self.n_gdn,
            self.n_kv_heads,
            self.head_dim,
            self.idx_hd,
            self.idx_kpool,
            self.ple_index,
            self.hc,
            self.gdn_nk,
            self.gdn_nv,
            self.gdn_dk,
            self.gdn_dv,
            self.gdn_dconv,
            self.ple_conv_k,
            self.ple_ngram,
            self.vocab,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.push(self.kv_type.as_u8());
        out.push(self.has_mtp);
        out.push(self.enable_thinking);
        out.push(self.reserved);
        Ok(())
    }

    fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != MHSP_FIXED_HEADER_BYTES {
            return Err(MindfallError::Validation(format!(
                "MHSP family header must be {MHSP_FIXED_HEADER_BYTES} bytes, got {}",
                bytes.len()
            )));
        }
        let mut r = HybridReader::new(bytes);
        let mut u32s = [0u32; 18];
        for (idx, slot) in u32s.iter_mut().enumerate() {
            *slot = r.u32(&format!("MHSP geometry field {idx}"))?;
        }
        let kv_type = Qwen4KvType::from_u8(r.u8("MHSP kv_type")?)?;
        let has_mtp = r.u8("MHSP has_mtp")?;
        let enable_thinking = r.u8("MHSP enable_thinking")?;
        let reserved = r.u8("MHSP reserved")?;
        r.expect_end("MHSP family header")?;
        let header = Self {
            hidden: u32s[0],
            n_layers: u32s[1],
            n_qsa: u32s[2],
            n_gdn: u32s[3],
            n_kv_heads: u32s[4],
            head_dim: u32s[5],
            idx_hd: u32s[6],
            idx_kpool: u32s[7],
            ple_index: u32s[8],
            hc: u32s[9],
            gdn_nk: u32s[10],
            gdn_nv: u32s[11],
            gdn_dk: u32s[12],
            gdn_dv: u32s[13],
            gdn_dconv: u32s[14],
            ple_conv_k: u32s[15],
            ple_ngram: u32s[16],
            vocab: u32s[17],
            kv_type,
            has_mtp,
            enable_thinking,
            reserved,
        };
        header.validate()?;
        Ok(header)
    }
}

/// One 16-byte per-layer table row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen4LayerRow {
    pub layer_id: u16,
    pub layer_type: u8,
    pub presence: u8,
    pub pool_stride: u32,
    pub n_pool: u32,
    pub reserved: u32,
}

impl Qwen4LayerRow {
    /// Validate one row against `n_pos`; reserved bytes must be zero.
    pub fn validate(&self, n_pos: u32) -> Result<()> {
        if !matches!(
            self.layer_type,
            LAYER_TYPE_GDN | LAYER_TYPE_QSA | LAYER_TYPE_MTP
        ) {
            return Err(MindfallError::Validation(format!(
                "MHSP layer {} has unknown layer_type {}",
                self.layer_id, self.layer_type
            )));
        }
        if self.reserved != 0 {
            return Err(MindfallError::Validation(format!(
                "MHSP layer {} reserved field must be 0",
                self.layer_id
            )));
        }
        if self.presence & !0b1111 != 0 {
            return Err(MindfallError::Validation(format!(
                "MHSP layer {} has unknown presence bits 0x{:02x}",
                self.layer_id, self.presence
            )));
        }
        if self.presence & MHSP_PRESENCE_KV != 0
            && !matches!(self.layer_type, LAYER_TYPE_QSA | LAYER_TYPE_MTP)
        {
            return Err(MindfallError::Validation(format!(
                "MHSP layer {} of type {} cannot carry KV",
                self.layer_id, self.layer_type
            )));
        }
        if self.pool_stride == 0 {
            return Err(MindfallError::Validation(format!(
                "MHSP layer {} pool_stride must be >= 1",
                self.layer_id
            )));
        }
        let expected_pool = n_pos / self.pool_stride;
        if self.n_pool != expected_pool {
            return Err(MindfallError::Validation(format!(
                "MHSP layer {} n_pool {} != n_pos / pool_stride ({expected_pool})",
                self.layer_id, self.n_pool
            )));
        }
        Ok(())
    }

    fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.layer_id.to_le_bytes());
        out.push(self.layer_type);
        out.push(self.presence);
        out.extend_from_slice(&self.pool_stride.to_le_bytes());
        out.extend_from_slice(&self.n_pool.to_le_bytes());
        out.extend_from_slice(&self.reserved.to_le_bytes());
    }

    fn decode(r: &mut HybridReader<'_>) -> Result<Self> {
        Ok(Self {
            layer_id: r.u16("MHSP layer_id")?,
            layer_type: r.u8("MHSP layer_type")?,
            presence: r.u8("MHSP presence")?,
            pool_stride: r.u32("MHSP pool_stride")?,
            n_pool: r.u32("MHSP n_pool")?,
            reserved: r.u32("MHSP layer reserved")?,
        })
    }
}

/// Indexer state for one QSA layer: 64-entry raw ring plus pooled keys.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4IndexerState {
    pub ring: Vec<f32>,
    pub pooled_keys: Vec<f32>,
}

/// GDN recurrent state for one layer.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4GdnState {
    pub conv_state: Option<Vec<f32>>,
    pub state: Option<Vec<f32>>,
}

/// Decoded state of one layer, gated by its presence bits.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4LayerState {
    pub row: Qwen4LayerRow,
    pub k_bytes: Option<Vec<u8>>,
    pub v_bytes: Option<Vec<u8>>,
    pub indexer: Option<Qwen4IndexerState>,
    pub gdn: Option<Qwen4GdnState>,
}

/// A complete, validated `MHSP` v1/v2 page (always materialized with FP32 recurrent state).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4StatePage {
    pub envelope: HybridEnvelope,
    pub header: Qwen4Header,
    pub layers: Vec<Qwen4LayerState>,
    pub ple_conv: Vec<f32>,
    pub tok_hist: Vec<i32>,
    pub last_h_nextn: Vec<f32>,
}

impl Qwen4StatePage {
    /// Recurrent-state disk layout recorded in this page's envelope.
    pub fn recurrent_quant(&self) -> Result<HybridRecurrentQuant> {
        self.envelope.recurrent_quant()
    }

    /// Validate every cross-field invariant of this page.
    pub fn validate(&self) -> Result<()> {
        self.envelope.validate()?;
        if self.envelope.family()? != HybridFamily::Qwen4 {
            return Err(MindfallError::Validation(
                "MHSP page envelope magic is not MHSP".into(),
            ));
        }
        self.header.validate()?;
        let expected_rows = (self.header.n_layers as usize)
            .checked_add(self.header.has_mtp as usize)
            .ok_or_else(|| {
                MindfallError::Validation("MHSP n_layers + has_mtp row count overflow".into())
            })?;
        if self.layers.len() != expected_rows {
            return Err(MindfallError::Validation(format!(
                "MHSP per-layer table has {} rows, expected n_layers + has_mtp = {expected_rows}",
                self.layers.len()
            )));
        }
        let n_pos = self.envelope.n_pos;
        let kv_bytes = self.header.kv_tensor_bytes(n_pos)?;
        let ring_el = self.header.indexer_ring_elements()?;
        let conv_el = self.header.gdn_conv_elements()?;
        let state_el = self.header.gdn_state_elements()?;
        for layer in &self.layers {
            layer.row.validate(n_pos)?;
            let p = layer.row.presence;
            if (p & MHSP_PRESENCE_KV != 0) != layer.k_bytes.is_some()
                || (p & MHSP_PRESENCE_KV != 0) != layer.v_bytes.is_some()
            {
                return Err(MindfallError::Validation(format!(
                    "MHSP layer {} KV presence does not match its presence bits",
                    layer.row.layer_id
                )));
            }
            if let (Some(k), Some(v)) = (&layer.k_bytes, &layer.v_bytes) {
                if k.len() != kv_bytes || v.len() != kv_bytes {
                    return Err(MindfallError::Validation(format!(
                        "MHSP layer {} K/V length ({}/{}) != {kv_bytes}",
                        layer.row.layer_id,
                        k.len(),
                        v.len()
                    )));
                }
            }
            if (p & MHSP_PRESENCE_INDEXER != 0) != layer.indexer.is_some() {
                return Err(MindfallError::Validation(format!(
                    "MHSP layer {} indexer presence does not match its presence bits",
                    layer.row.layer_id
                )));
            }
            if let Some(idx) = &layer.indexer {
                let pooled = checked_byte_len(
                    &[layer.row.n_pool as u64, self.header.idx_hd as u64],
                    "MHSP pooled indexer keys",
                )?;
                if idx.ring.len() != ring_el || idx.pooled_keys.len() != pooled {
                    return Err(MindfallError::Validation(format!(
                        "MHSP layer {} indexer ring/pooled length ({}/{}) != ({ring_el}/{pooled})",
                        layer.row.layer_id,
                        idx.ring.len(),
                        idx.pooled_keys.len()
                    )));
                }
            }
            if (p & (MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV) != 0) != layer.gdn.is_some() {
                return Err(MindfallError::Validation(format!(
                    "MHSP layer {} GDN presence does not match its presence bits",
                    layer.row.layer_id
                )));
            }
            if let Some(gdn) = &layer.gdn {
                if (p & MHSP_PRESENCE_CONV != 0) != gdn.conv_state.is_some()
                    || (p & MHSP_PRESENCE_GDN != 0) != gdn.state.is_some()
                {
                    return Err(MindfallError::Validation(format!(
                        "MHSP layer {} conv/state presence does not match its presence bits",
                        layer.row.layer_id
                    )));
                }
                if let Some(c) = &gdn.conv_state {
                    if c.len() != conv_el {
                        return Err(MindfallError::Validation(format!(
                            "MHSP layer {} conv length {} != {conv_el}",
                            layer.row.layer_id,
                            c.len()
                        )));
                    }
                }
                if let Some(s) = &gdn.state {
                    if s.len() != state_el {
                        return Err(MindfallError::Validation(format!(
                            "MHSP layer {} state length {} != {state_el}",
                            layer.row.layer_id,
                            s.len()
                        )));
                    }
                }
            }
        }
        // Cross-check the per-layer table against the header: per-type row counts, unique
        // in-range QSA/GDN layer ids, and exactly one MTP row (id == n_layers) iff has_mtp == 1.
        let mut qsa_rows = 0u32;
        let mut gdn_rows = 0u32;
        let mut mtp_rows = 0u32;
        let mut seen_layer_ids = BTreeSet::new();
        for layer in &self.layers {
            match layer.row.layer_type {
                LAYER_TYPE_QSA | LAYER_TYPE_GDN => {
                    if layer.row.layer_type == LAYER_TYPE_QSA {
                        qsa_rows += 1;
                    } else {
                        gdn_rows += 1;
                    }
                    if u32::from(layer.row.layer_id) >= self.header.n_layers {
                        return Err(MindfallError::Validation(format!(
                            "MHSP layer {} of type {} must have layer_id < n_layers {}",
                            layer.row.layer_id, layer.row.layer_type, self.header.n_layers
                        )));
                    }
                    if !seen_layer_ids.insert(layer.row.layer_id) {
                        return Err(MindfallError::Validation(format!(
                            "MHSP layer_id {} appears more than once in the per-layer table",
                            layer.row.layer_id
                        )));
                    }
                }
                LAYER_TYPE_MTP => mtp_rows += 1,
                other => {
                    return Err(MindfallError::Validation(format!(
                        "MHSP layer {} has unknown layer_type {other}",
                        layer.row.layer_id
                    )));
                }
            }
        }
        if qsa_rows != self.header.n_qsa {
            return Err(MindfallError::Validation(format!(
                "MHSP per-layer table has {qsa_rows} QSA rows, expected n_qsa {}",
                self.header.n_qsa
            )));
        }
        if gdn_rows != self.header.n_gdn {
            return Err(MindfallError::Validation(format!(
                "MHSP per-layer table has {gdn_rows} GDN rows, expected n_gdn {}",
                self.header.n_gdn
            )));
        }
        let expected_mtp_rows = u32::from(self.header.has_mtp);
        if mtp_rows != expected_mtp_rows {
            return Err(MindfallError::Validation(format!(
                "MHSP per-layer table has {mtp_rows} MTP rows, expected {expected_mtp_rows} (has_mtp={})",
                self.header.has_mtp
            )));
        }
        if let Some(mtp) = self
            .layers
            .iter()
            .find(|layer| layer.row.layer_type == LAYER_TYPE_MTP)
        {
            if u32::from(mtp.row.layer_id) != self.header.n_layers {
                return Err(MindfallError::Validation(format!(
                    "MHSP MTP row layer_id {} must equal n_layers {}",
                    mtp.row.layer_id, self.header.n_layers
                )));
            }
        }
        if self.ple_conv.len() != self.header.ple_conv_elements()? {
            return Err(MindfallError::Validation(format!(
                "MHSP PLE conv length {} != {}",
                self.ple_conv.len(),
                self.header.ple_conv_elements()?
            )));
        }
        if self.tok_hist.len() != n_pos as usize {
            return Err(MindfallError::Validation(format!(
                "MHSP tok_hist length {} != n_pos {n_pos}",
                self.tok_hist.len()
            )));
        }
        for (idx, tok) in self.tok_hist.iter().enumerate() {
            if *tok < 0 || (*tok as u64) >= self.header.vocab as u64 {
                return Err(MindfallError::Validation(format!(
                    "MHSP tok_hist[{idx}] = {tok} is outside [0, vocab={})",
                    self.header.vocab
                )));
            }
        }
        if self.last_h_nextn.len() != self.header.nextn_elements()? {
            return Err(MindfallError::Validation(format!(
                "MHSP last_h_nextn length {} != {}",
                self.last_h_nextn.len(),
                self.header.nextn_elements()?
            )));
        }
        Ok(())
    }

    /// Serialize this page as `MHSP` v1 (FP32 recurrent state); round-trips bit-identically
    /// through `decode`.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.encode_with_quant(HybridRecurrentQuant::Fp32)
    }

    /// Serialize this page as `MHSP` v1 (`Fp32`) or `MHSP` v2 (`Int8Group32` / `Bf16`),
    /// quantizing ONLY the GDN recurrent `state` matrices on disk.
    pub fn encode_with_quant(&self, quant: HybridRecurrentQuant) -> Result<Vec<u8>> {
        self.validate()?;
        let mut family_header = Vec::new();
        self.header.encode_into(&mut family_header)?;

        let mut payload = Vec::new();
        for layer in &self.layers {
            layer.row.encode_into(&mut payload);
        }
        for layer in &self.layers {
            if let (Some(k), Some(v)) = (&layer.k_bytes, &layer.v_bytes) {
                payload.extend_from_slice(k);
                payload.extend_from_slice(v);
            }
        }
        for layer in &self.layers {
            if let Some(idx) = &layer.indexer {
                push_f32_slice(&mut payload, &idx.ring, "MHSP indexer ring")?;
                push_f32_slice(&mut payload, &idx.pooled_keys, "MHSP pooled indexer keys")?;
            }
        }
        for layer in &self.layers {
            if let Some(gdn) = &layer.gdn {
                if let Some(c) = &gdn.conv_state {
                    push_f32_slice(&mut payload, c, "MHSP GDN conv state")?;
                }
                if let Some(s) = &gdn.state {
                    push_recurrent_state(&mut payload, s, quant, "MHSP GDN state")?;
                }
            }
        }
        push_f32_slice(&mut payload, &self.ple_conv, "MHSP PLE conv state")?;
        for tok in &self.tok_hist {
            payload.extend_from_slice(&tok.to_le_bytes());
        }
        push_f32_slice(&mut payload, &self.last_h_nextn, "MHSP last_h_nextn")?;

        let header_bytes = HYBRID_ENVELOPE_BYTES
            .checked_add(family_header.len())
            .ok_or_else(|| MindfallError::Validation("MHSP header size overflow".into()))?;
        let total = header_bytes
            .checked_add(payload.len())
            .ok_or_else(|| MindfallError::Validation("MHSP page size overflow".into()))?;
        if total > MAX_HYBRID_PAGE_BYTES {
            return Err(MindfallError::Validation(format!(
                "MHSP page {total} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
            )));
        }
        // Decompression-bomb guard: ensure expanded FP32 v1 size also fits in MAX_HYBRID_PAGE_BYTES.
        let n_gdn_state_rows = self
            .layers
            .iter()
            .filter(|l| l.row.presence & MHSP_PRESENCE_GDN != 0)
            .count();
        let extra_fp32 = if n_gdn_state_rows > 0 {
            let state_el = self.header.gdn_state_elements()?;
            let fp32_state_bytes =
                checked_byte_len(&[state_el as u64, 4], "MHSP expanded FP32 GDN state bytes")?;
            let wire_state_bytes = quant.encoded_byte_len(state_el, "MHSP GDN state bytes")?;
            fp32_state_bytes
                .saturating_sub(wire_state_bytes)
                .checked_mul(n_gdn_state_rows)
                .ok_or_else(|| {
                    MindfallError::Validation("MHSP expanded FP32 size overflow".into())
                })?
        } else {
            0
        };
        let expanded_total = total
            .checked_add(extra_fp32)
            .ok_or_else(|| MindfallError::Validation("MHSP expanded FP32 size overflow".into()))?;
        if expanded_total > MAX_HYBRID_PAGE_BYTES {
            return Err(MindfallError::Validation(format!(
                "MHSP expanded FP32 size {expanded_total} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
            )));
        }
        let mut env = self.envelope;
        env.magic = crate::hybrid_state_page::MHSP_MAGIC;
        env.version = quant.wire_version();
        env.flags = quant.wire_flags();
        env.header_bytes = header_bytes as u32;
        env.payload_bytes = payload.len() as u32;

        let mut out = Vec::with_capacity(total);
        env.encode_into(&mut out)?;
        out.extend_from_slice(&family_header);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Decode and validate an `MHSP` v1 or v2 page, restoring any v2 quantized `gdn.state`
    /// back to FP32 once on load. Any foreign magic fails closed.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let family = detect_hybrid_family(bytes)?;
        if family != HybridFamily::Qwen4 {
            return Err(MindfallError::Validation(format!(
                "expected an MHSP page, got {} magic",
                family.as_str()
            )));
        }
        let envelope = HybridEnvelope::decode(bytes)?;
        let recurrent_quant = envelope.recurrent_quant()?;
        let (header_bytes, payload_bytes) = split_header_payload(bytes, &envelope)?;
        let header = Qwen4Header::decode(header_bytes)?;

        let n_pos = envelope.n_pos;
        let kv_bytes = header.kv_tensor_bytes(n_pos)?;
        let ring_el = header.indexer_ring_elements()?;
        let conv_el = header.gdn_conv_elements()?;
        let state_el = header.gdn_state_elements()?;

        let mut r = HybridReader::new(payload_bytes);
        let expected_rows = (header.n_layers as usize)
            .checked_add(header.has_mtp as usize)
            .ok_or_else(|| {
                MindfallError::Validation("MHSP n_layers + has_mtp row count overflow".into())
            })?;
        // Bound the row table by the payload bytes that actually remain so a crafted header
        // can never pre-allocate an unbounded vector.
        let max_rows = r.remaining() / MHSP_LAYER_ROW_BYTES;
        if expected_rows > max_rows {
            return Err(MindfallError::Validation(format!(
                "MHSP per-layer table declares {expected_rows} rows but only {max_rows} fit in the {} remaining payload bytes",
                r.remaining()
            )));
        }
        let mut rows: Vec<Qwen4LayerRow> = Vec::new();
        rows.try_reserve_exact(expected_rows).map_err(|e| {
            MindfallError::Validation(format!("MHSP per-layer table allocation failed: {e}"))
        })?;
        for _ in 0..expected_rows {
            rows.push(Qwen4LayerRow::decode(&mut r)?);
        }
        for row in &rows {
            row.validate(n_pos)?;
        }

        // Pre-validate exact aggregate body bytes across every row, PLE conv, tok_hist, and
        // last_h_nextn BEFORE allocating per-layer payload vectors (computing per-presence sizes
        // lazily so zero-layer pages are not rejected on unused KV/GDN geometry).
        let ple_bytes = checked_byte_len(
            &[header.ple_conv_elements()? as u64, 4],
            "MHSP PLE conv bytes",
        )?;
        let tok_hist_bytes = checked_byte_len(&[n_pos as u64, 4], "MHSP tok_hist bytes")?;
        let nextn_bytes = checked_byte_len(
            &[header.nextn_elements()? as u64, 4],
            "MHSP last_h_nextn bytes",
        )?;
        let mut expected_body_bytes: usize = 0;
        let mut expanded_body_bytes: usize = 0;
        for row in &rows {
            if row.presence & MHSP_PRESENCE_KV != 0 {
                let kv_pair_bytes = checked_byte_len(&[2, kv_bytes as u64], "MHSP KV pair bytes")?;
                expected_body_bytes =
                    expected_body_bytes
                        .checked_add(kv_pair_bytes)
                        .ok_or_else(|| {
                            MindfallError::Validation("MHSP payload size overflow".into())
                        })?;
                expanded_body_bytes =
                    expanded_body_bytes
                        .checked_add(kv_pair_bytes)
                        .ok_or_else(|| {
                            MindfallError::Validation("MHSP expanded size overflow".into())
                        })?;
            }
            if row.presence & MHSP_PRESENCE_INDEXER != 0 {
                let ring_bytes = checked_byte_len(&[ring_el as u64, 4], "MHSP indexer ring bytes")?;
                let pooled_bytes = checked_byte_len(
                    &[row.n_pool as u64, header.idx_hd as u64, 4],
                    "MHSP pooled indexer bytes",
                )?;
                expected_body_bytes = expected_body_bytes
                    .checked_add(ring_bytes)
                    .and_then(|v| v.checked_add(pooled_bytes))
                    .ok_or_else(|| {
                        MindfallError::Validation("MHSP payload size overflow".into())
                    })?;
                expanded_body_bytes = expanded_body_bytes
                    .checked_add(ring_bytes)
                    .and_then(|v| v.checked_add(pooled_bytes))
                    .ok_or_else(|| {
                        MindfallError::Validation("MHSP expanded size overflow".into())
                    })?;
            }
            if row.presence & MHSP_PRESENCE_CONV != 0 {
                let conv_bytes = checked_byte_len(&[conv_el as u64, 4], "MHSP GDN conv bytes")?;
                expected_body_bytes =
                    expected_body_bytes.checked_add(conv_bytes).ok_or_else(|| {
                        MindfallError::Validation("MHSP payload size overflow".into())
                    })?;
                expanded_body_bytes =
                    expanded_body_bytes.checked_add(conv_bytes).ok_or_else(|| {
                        MindfallError::Validation("MHSP expanded size overflow".into())
                    })?;
            }
            if row.presence & MHSP_PRESENCE_GDN != 0 {
                let state_bytes =
                    recurrent_quant.encoded_byte_len(state_el, "MHSP GDN state bytes")?;
                let fp32_state_bytes =
                    checked_byte_len(&[state_el as u64, 4], "MHSP expanded FP32 GDN state bytes")?;
                expected_body_bytes =
                    expected_body_bytes
                        .checked_add(state_bytes)
                        .ok_or_else(|| {
                            MindfallError::Validation("MHSP payload size overflow".into())
                        })?;
                expanded_body_bytes = expanded_body_bytes
                    .checked_add(fp32_state_bytes)
                    .ok_or_else(|| {
                        MindfallError::Validation("MHSP expanded size overflow".into())
                    })?;
            }
        }
        expected_body_bytes = expected_body_bytes
            .checked_add(ple_bytes)
            .and_then(|v| v.checked_add(tok_hist_bytes))
            .and_then(|v| v.checked_add(nextn_bytes))
            .ok_or_else(|| MindfallError::Validation("MHSP payload size overflow".into()))?;
        if expected_body_bytes != r.remaining() {
            return Err(MindfallError::Validation(format!(
                "MHSP payload body length {} does not match header/row geometry ({expected_body_bytes} bytes expected, including tok_hist)",
                r.remaining()
            )));
        }
        let expanded_total = (envelope.header_bytes as usize)
            .checked_add(expected_rows * MHSP_LAYER_ROW_BYTES)
            .and_then(|v| v.checked_add(expanded_body_bytes))
            .and_then(|v| v.checked_add(ple_bytes))
            .and_then(|v| v.checked_add(tok_hist_bytes))
            .and_then(|v| v.checked_add(nextn_bytes))
            .ok_or_else(|| MindfallError::Validation("MHSP expanded FP32 size overflow".into()))?;
        if expanded_total > MAX_HYBRID_PAGE_BYTES {
            return Err(MindfallError::Validation(format!(
                "MHSP expanded FP32 size {expanded_total} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
            )));
        }

        let mut layers: Vec<Qwen4LayerState> = rows
            .iter()
            .map(|row| Qwen4LayerState {
                row: *row,
                k_bytes: None,
                v_bytes: None,
                indexer: None,
                gdn: None,
            })
            .collect();

        for (idx, row) in rows.iter().enumerate() {
            if row.presence & MHSP_PRESENCE_KV != 0 {
                let k = r.take(kv_bytes, &format!("MHSP layer {idx} K"))?.to_vec();
                let v = r.take(kv_bytes, &format!("MHSP layer {idx} V"))?.to_vec();
                layers[idx].k_bytes = Some(k);
                layers[idx].v_bytes = Some(v);
            }
        }
        for (idx, row) in rows.iter().enumerate() {
            if row.presence & MHSP_PRESENCE_INDEXER != 0 {
                let ring = r.f32_vec(ring_el, &format!("MHSP layer {idx} indexer ring"))?;
                let pooled_el = checked_byte_len(
                    &[row.n_pool as u64, header.idx_hd as u64],
                    "MHSP pooled indexer keys",
                )?;
                let pooled_keys = r.f32_vec(pooled_el, &format!("MHSP layer {idx} pooled keys"))?;
                layers[idx].indexer = Some(Qwen4IndexerState { ring, pooled_keys });
            }
        }
        for (idx, row) in rows.iter().enumerate() {
            if row.presence & (MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV) != 0 {
                let conv_state = if row.presence & MHSP_PRESENCE_CONV != 0 {
                    Some(r.f32_vec(conv_el, &format!("MHSP layer {idx} GDN conv"))?)
                } else {
                    None
                };
                let state = if row.presence & MHSP_PRESENCE_GDN != 0 {
                    Some(r.recurrent_state_vec(
                        state_el,
                        recurrent_quant,
                        &format!("MHSP layer {idx} GDN state"),
                    )?)
                } else {
                    None
                };
                layers[idx].gdn = Some(Qwen4GdnState { conv_state, state });
            }
        }

        let ple_conv = r.f32_vec(header.ple_conv_elements()?, "MHSP PLE conv state")?;
        // Bound tok_hist by the remaining payload bytes (4 bytes per token) before allocating.
        let max_tok_hist = r.remaining() / 4;
        if n_pos as usize > max_tok_hist {
            return Err(MindfallError::Validation(format!(
                "MHSP tok_hist declares {n_pos} tokens but only {max_tok_hist} fit in the {} remaining payload bytes",
                r.remaining()
            )));
        }
        let mut tok_hist: Vec<i32> = Vec::new();
        tok_hist.try_reserve_exact(n_pos as usize).map_err(|e| {
            MindfallError::Validation(format!("MHSP tok_hist allocation failed: {e}"))
        })?;
        for idx in 0..n_pos {
            let tok = r.i32(&format!("MHSP tok_hist[{idx}]"))?;
            if tok < 0 || (tok as u64) >= header.vocab as u64 {
                return Err(MindfallError::Validation(format!(
                    "MHSP tok_hist[{idx}] = {tok} is outside [0, vocab={})",
                    header.vocab
                )));
            }
            tok_hist.push(tok);
        }
        let last_h_nextn = r.f32_vec(header.nextn_elements()?, "MHSP last_h_nextn")?;
        r.expect_end("MHSP payload")?;

        let page = Self {
            envelope,
            header,
            layers,
            ple_conv,
            tok_hist,
            last_h_nextn,
        };
        page.validate()?;
        Ok(page)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hybrid_state_page::HYBRID_FINGERPRINT_BYTES;

    fn fp(seed: u8) -> [u8; HYBRID_FINGERPRINT_BYTES] {
        [seed; HYBRID_FINGERPRINT_BYTES]
    }

    fn header() -> Qwen4Header {
        Qwen4Header {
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
            has_mtp: 1,
            enable_thinking: 0,
            reserved: 0,
        }
    }

    fn page(n_pos: u32) -> Qwen4StatePage {
        let h = header();
        let kv_bytes = h.kv_tensor_bytes(n_pos).expect("kv bytes");
        let ring_el = h.indexer_ring_elements().expect("ring");
        let conv_el = h.gdn_conv_elements().expect("conv");
        let state_el = h.gdn_state_elements().expect("state");
        let pool_stride = 2u32;
        let n_pool = n_pos / pool_stride;
        let pooled_el = n_pool as usize * h.idx_hd as usize;
        let qsa_row = Qwen4LayerRow {
            layer_id: 0,
            layer_type: LAYER_TYPE_QSA,
            presence: MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
            pool_stride,
            n_pool,
            reserved: 0,
        };
        let gdn_row = Qwen4LayerRow {
            layer_id: 1,
            layer_type: LAYER_TYPE_GDN,
            presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
            pool_stride: 1,
            n_pool: n_pos,
            reserved: 0,
        };
        let mtp_row = Qwen4LayerRow {
            layer_id: 2,
            layer_type: LAYER_TYPE_MTP,
            presence: MHSP_PRESENCE_KV,
            pool_stride: 1,
            n_pool: n_pos,
            reserved: 0,
        };
        Qwen4StatePage {
            envelope: HybridEnvelope::new(
                HybridFamily::Qwen4,
                n_pos,
                128,
                fp(1),
                fp(2),
                fp(3),
                fp(4),
            ),
            layers: vec![
                Qwen4LayerState {
                    row: qsa_row,
                    k_bytes: Some(vec![0xAA; kv_bytes]),
                    v_bytes: Some(vec![0xBB; kv_bytes]),
                    indexer: Some(Qwen4IndexerState {
                        ring: vec![0.25; ring_el],
                        pooled_keys: vec![0.5; pooled_el],
                    }),
                    gdn: None,
                },
                Qwen4LayerState {
                    row: gdn_row,
                    k_bytes: None,
                    v_bytes: None,
                    indexer: None,
                    gdn: Some(Qwen4GdnState {
                        conv_state: Some(vec![1.0; conv_el]),
                        state: Some(vec![-1.0; state_el]),
                    }),
                },
                Qwen4LayerState {
                    row: mtp_row,
                    k_bytes: Some(vec![0xCC; kv_bytes]),
                    v_bytes: Some(vec![0xDD; kv_bytes]),
                    indexer: None,
                    gdn: None,
                },
            ],
            ple_conv: vec![0.125; h.ple_conv_elements().expect("ple")],
            tok_hist: (0..n_pos as i32).collect(),
            last_h_nextn: vec![2.0; h.nextn_elements().expect("nextn")],
            header: h,
        }
    }

    #[test]
    fn qwen4_state_page_round_trips_bit_identical() {
        let p = page(8);
        let bytes = p.encode().expect("encode MHSP");
        let decoded = Qwen4StatePage::decode(&bytes).expect("decode MHSP");
        let mut expected = p.clone();
        expected.envelope = decoded.envelope;
        assert_eq!(decoded, expected);
        assert_eq!(decoded.encode().expect("re-encode"), bytes);
        assert_eq!(decoded.layers.len(), 3, "n_layers + has_mtp rows");
    }

    #[test]
    fn qwen4_state_page_derived_lengths_match_plan() {
        let h = header();
        assert_eq!(h.gdn_c().expect("gdn_c"), 2 * 2 + 2);
        assert_eq!(h.gdn_conv_elements().expect("conv"), 2 * 6);
        assert_eq!(h.gdn_state_elements().expect("state"), 2 * 2);
        assert_eq!(h.ple_conv_elements().expect("ple"), 2 * 2 * 4);
        assert_eq!(h.nextn_elements().expect("nextn"), 2 * 4);
        assert_eq!(h.kv_tensor_bytes(8).expect("kv"), 8 * 2 * 128);
        assert_eq!(
            Qwen4KvType::Q8_0.head_bytes(64).expect("q8"),
            (64 / 32) * 34
        );
    }

    #[test]
    fn qwen4_state_page_rejects_thinking_and_reserved_bytes() {
        let mut p = page(8);
        p.header.enable_thinking = 1;
        let err = p.encode().expect_err("enable_thinking must fail");
        assert!(err.to_string().contains("enable_thinking"), "{err}");

        let mut p = page(8);
        p.header.reserved = 1;
        assert!(p.encode().is_err(), "non-zero header reserved must fail");

        let mut p = page(8);
        p.layers[0].row.reserved = 1;
        assert!(p.encode().is_err(), "non-zero row reserved must fail");

        let mut p = page(8);
        p.envelope.flags = 1;
        assert!(p.encode().is_err(), "envelope thinking bit must fail");
    }

    #[test]
    fn qwen4_state_page_rejects_pool_stride_and_n_pool_mismatch() {
        let mut p = page(8);
        p.layers[0].row.n_pool = 3;
        let err = p
            .encode()
            .expect_err("n_pool must equal n_pos / pool_stride");
        assert!(err.to_string().contains("n_pool"), "{err}");

        let mut p = page(8);
        p.layers[0].row.pool_stride = 0;
        assert!(p.encode().is_err(), "pool_stride 0 must fail closed");
    }

    #[test]
    fn qwen4_state_page_rejects_out_of_range_tok_hist() {
        let mut p = page(8);
        p.tok_hist[3] = -1;
        let err = p.encode().expect_err("negative token id must fail");
        assert!(err.to_string().contains("tok_hist"), "{err}");

        let mut p = page(8);
        p.tok_hist[0] = 100;
        assert!(p.encode().is_err(), "token id >= vocab must fail");

        let mut p = page(8);
        p.tok_hist[0] = 99;
        assert!(p.encode().is_ok(), "token id == vocab-1 is legal");
    }

    #[test]
    fn qwen4_state_page_requires_last_h_nextn_and_rejects_non_finite() {
        let mut p = page(8);
        p.last_h_nextn.clear();
        assert!(p.encode().is_err(), "last_h_nextn is always present");

        let mut p = page(8);
        p.ple_conv[0] = f32::NAN;
        assert!(p.encode().is_err(), "non-finite FP32 must fail closed");
    }

    #[test]
    fn qwen4_state_page_rejects_over_tmax_foreign_magic_and_truncation() {
        let mut p = page(8);
        p.envelope.tmax = 4;
        let err = p.encode().expect_err("n_pos > tmax must fail");
        assert!(err.to_string().contains("exceeds tmax"), "{err}");

        let p = page(8);
        let mut bytes = p.encode().expect("encode");
        for cut in [0usize, 100, HYBRID_ENVELOPE_BYTES, bytes.len() - 1] {
            assert!(
                Qwen4StatePage::decode(&bytes[..cut]).is_err(),
                "truncation at {cut} must fail closed"
            );
        }
        bytes[0..4].copy_from_slice(b"CHSP");
        let err = Qwen4StatePage::decode(&bytes).expect_err("CHSP must not decode as MHSP");
        assert!(err.to_string().contains("MHSP"), "{err}");
        bytes[0..4].copy_from_slice(b"MKKV"); // Bolt MongrelKV 4-byte wire magic
        assert!(Qwen4StatePage::decode(&bytes).is_err());
    }

    #[test]
    fn qwen4_state_page_rejects_q8_0_bad_head_dim() {
        let mut p = page(8);
        p.header.kv_type = Qwen4KvType::Q8_0;
        p.header.head_dim = 48;
        let err = p.encode().expect_err("Q8_0 head_dim 48 must fail");
        assert!(err.to_string().contains("multiple of 32"), "{err}");
    }

    #[test]
    fn qwen4_state_page_rejects_huge_layer_count_without_allocating() {
        let p = page(8);
        let mut bytes = p.encode().expect("encode MHSP");
        // n_layers is the second u32 of the family header that follows the common envelope.
        let n_layers_off = HYBRID_ENVELOPE_BYTES + 4;
        bytes[n_layers_off..n_layers_off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        let err = Qwen4StatePage::decode(&bytes)
            .expect_err("a declared row count larger than the payload must fail closed");
        assert!(err.to_string().contains("rows"), "{err}");
    }

    #[test]
    fn qwen4_state_page_rejects_huge_tok_hist_count_without_allocating() {
        // Zero layers, so the payload holds only PLE conv state: a huge declared n_pos must be
        // rejected against the remaining payload bytes before any allocation.
        let mut h = header();
        h.n_layers = 0;
        h.n_qsa = 0;
        h.n_gdn = 0;
        h.has_mtp = 0;
        let mut family_header = Vec::new();
        h.encode_into(&mut family_header).expect("header encodes");
        let mut payload = Vec::new();
        push_f32_slice(
            &mut payload,
            &vec![0.0f32; h.ple_conv_elements().expect("ple")],
            "MHSP PLE conv state",
        )
        .expect("ple encodes");
        let mut env = HybridEnvelope::new(
            HybridFamily::Qwen4,
            1_048_576,
            1_048_576,
            fp(1),
            fp(2),
            fp(3),
            fp(4),
        );
        env.header_bytes = (HYBRID_ENVELOPE_BYTES + family_header.len()) as u32;
        env.payload_bytes = payload.len() as u32;
        let mut bytes = Vec::new();
        env.encode_into(&mut bytes).expect("envelope encodes");
        bytes.extend_from_slice(&family_header);
        bytes.extend_from_slice(&payload);
        let err =
            Qwen4StatePage::decode(&bytes).expect_err("a huge declared tok_hist must fail closed");
        assert!(err.to_string().contains("tok_hist"), "{err}");
    }

    #[test]
    fn qwen4_state_page_rejects_row_count_and_layer_id_mismatches() {
        // Two QSA rows where the header declares n_qsa == 1.
        let mut p = page(8);
        p.layers[1].row.layer_type = LAYER_TYPE_QSA;
        let err = p.encode().expect_err("QSA row count must match n_qsa");
        assert!(err.to_string().contains("QSA rows"), "{err}");

        // A header declaring more GDN rows than the table carries.
        let mut p = page(8);
        p.header.n_gdn = 2;
        let err = p.encode().expect_err("GDN row count must match n_gdn");
        assert!(err.to_string().contains("GDN rows"), "{err}");

        // Duplicate layer_id among QSA/GDN rows.
        let mut p = page(8);
        p.layers[1].row.layer_id = 0;
        let err = p.encode().expect_err("duplicate layer_id must fail");
        assert!(err.to_string().contains("more than once"), "{err}");

        // A QSA/GDN layer_id must stay below n_layers.
        let mut p = page(8);
        p.layers[1].row.layer_id = 2;
        let err = p.encode().expect_err("layer_id >= n_layers must fail");
        assert!(err.to_string().contains("n_layers"), "{err}");

        // The single MTP row must be numbered n_layers.
        let mut p = page(8);
        p.layers[2].row.layer_id = 0;
        let err = p.encode().expect_err("MTP layer_id must equal n_layers");
        assert!(err.to_string().contains("MTP"), "{err}");

        // An MTP row present while has_mtp == 0 must fail closed.
        let mut p = page(8);
        p.header.has_mtp = 0;
        p.header.n_layers = 3;
        let err = p.encode().expect_err("MTP row without has_mtp must fail");
        assert!(err.to_string().contains("MTP"), "{err}");

        // A declared MTP row missing from the table must fail closed.
        let mut p = page(8);
        p.layers[2].row.layer_type = LAYER_TYPE_QSA;
        assert!(p.encode().is_err(), "missing MTP row must fail");
    }

    #[test]
    fn qwen4_state_page_v2_round_trips_accurately_and_keeps_non_gdn_exact() {
        let mut p = page(8);
        p.header.gdn_nv = 4;
        p.header.gdn_dk = 8;
        p.header.gdn_dv = 32; // 1024 FP32 elems (multiple of 32)
        let conv_el = p.header.gdn_conv_elements().unwrap();
        let state_el = p.header.gdn_state_elements().unwrap();
        p.layers[1].gdn = Some(Qwen4GdnState {
            conv_state: Some((0..conv_el).map(|i| (i as f32) * 0.05).collect()),
            state: Some(
                (0..state_el)
                    .map(|i| ((i as f32) * 0.041).cos() * 2.25 - 0.15)
                    .collect(),
            ),
        });
        let v1_bytes = p.encode().expect("encode v1");
        assert_eq!(
            Qwen4StatePage::decode(&v1_bytes).unwrap().encode().unwrap(),
            v1_bytes
        );

        for quant in [
            HybridRecurrentQuant::Int8Group32,
            HybridRecurrentQuant::Bf16,
        ] {
            let v2_bytes = p.encode_with_quant(quant).expect("encode v2");
            assert!(v2_bytes.len() < v1_bytes.len());
            let dec = Qwen4StatePage::decode(&v2_bytes).expect("decode v2");
            assert_eq!(dec.envelope.version, 2);
            assert_eq!(dec.recurrent_quant().unwrap(), quant);
            // Non-GDN-state fields must be bit-identical!
            assert_eq!(dec.header, p.header);
            assert_eq!(dec.ple_conv, p.ple_conv);
            assert_eq!(dec.tok_hist, p.tok_hist);
            assert_eq!(dec.last_h_nextn, p.last_h_nextn);
            assert_eq!(dec.layers[0], p.layers[0]);
            assert_eq!(dec.layers[2], p.layers[2]);
            let orig_gdn = p.layers[1].gdn.as_ref().unwrap();
            let got_gdn = dec.layers[1].gdn.as_ref().unwrap();
            assert_eq!(got_gdn.conv_state, orig_gdn.conv_state);
            let orig_s = orig_gdn.state.as_ref().unwrap();
            let got_s = got_gdn.state.as_ref().unwrap();
            let dot: f64 = orig_s
                .iter()
                .zip(got_s.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum();
            let na: f64 = orig_s
                .iter()
                .map(|&a| (a as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            let nb: f64 = got_s
                .iter()
                .map(|&b| (b as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(dot / (na * nb) > 0.9999);

            // Re-encoding as v1 restores canonical FP32 wire bytes.
            let restored_v1 = dec.encode().expect("re-encode v1");
            assert_eq!(restored_v1.len(), v1_bytes.len());
            assert_eq!(
                Qwen4StatePage::decode(&restored_v1).unwrap().layers[1],
                dec.layers[1]
            );
        }

        // Exact production Qwen4-35B compression ratio check (30 GDN + 10 QSA + MTP):
        // 30 * 32 * 128 * 128 FP32 = 62,914,560 B -> Int8Group32 = 16,711,680 B (3.76x on GDN
        // state alone; 67,058,316 B -> 20,855,436 B = 3.22x whole page @ 38 tok!).
        let gdn_el = 32usize * 128 * 128;
        let gdn_v1 = 30
            * HybridRecurrentQuant::Fp32
                .encoded_byte_len(gdn_el, "v1")
                .unwrap();
        let gdn_v2 = 30
            * HybridRecurrentQuant::Int8Group32
                .encoded_byte_len(gdn_el, "v2")
                .unwrap();
        assert_eq!(gdn_v1, 62_914_560);
        assert_eq!(gdn_v2, 16_711_680);
        let mhsp_v1_38 = 67_058_316usize;
        let mhsp_v2_38 = mhsp_v1_38 - gdn_v1 + gdn_v2;
        assert_eq!(mhsp_v2_38, 20_855_436);
        let ratio_38 = mhsp_v1_38 as f64 / mhsp_v2_38 as f64;
        assert!((3.20..=3.23).contains(&ratio_38), "ratio_38={ratio_38:.4}");
    }

    #[test]
    fn qwen4_state_page_v2_rejects_corrupt_scale_and_truncation() {
        let p = page(8);
        let bytes = p
            .encode_with_quant(HybridRecurrentQuant::Int8Group32)
            .expect("encode v2");
        assert!(Qwen4StatePage::decode(&bytes[..bytes.len() - 1]).is_err());

        // Locate layer 1's GDN state offset right after rows + KV + indexer + GDN conv.
        let env = HybridEnvelope::decode(&bytes).unwrap();
        let rows_b = p.layers.len() * MHSP_LAYER_ROW_BYTES;
        let kv_b = 2 * 2 * p.header.kv_tensor_bytes(8).unwrap(); // QSA + MTP K/V
        let idx_b = (p.header.indexer_ring_elements().unwrap()
            + p.layers[0].row.n_pool as usize * p.header.idx_hd as usize)
            * 4;
        let conv_b = p.header.gdn_conv_elements().unwrap() * 4;
        let state_off = env.header_bytes as usize + rows_b + kv_b + idx_b + conv_b;
        let mut bad = bytes.clone();
        bad[state_off..state_off + 2].copy_from_slice(&0x8001u16.to_le_bytes()); // negative scale
        assert!(Qwen4StatePage::decode(&bad).is_err());
    }
}
