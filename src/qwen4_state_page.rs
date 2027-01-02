//! Qwen4 `MHSP` v1 / v2 / v3 self-describing hybrid-state page codec.
//!
//! `v1` stores all recurrent state in FP32 (`header_bytes = 228`). `v2` applies disk-only
//! quantization (`Int8Group32` or `Bf16`) to the large GDN recurrent `state` matrices while
//! keeping QSA/MTP KV, indexer state, `conv_state`, `ple_conv`, `tok_hist`, and `last_h_nextn`
//! exact (`header_bytes = 228`). `v3` adds the 44-byte multimodal extension block `[228..272)`
//! carrying Canvas M-RoPE continuation state and the 256-bit canonical `media_digest`
//! (`header_bytes = 272`) for any recurrent layout (`Fp32`, `Int8Group32`, or `Bf16`).
//!
//! The page is self-describing and is not the internal Qwen4 slot blob. Restore validates the
//! MHSP header and per-layer table before any copy into a live slot.

use std::collections::BTreeSet;

use crate::error::{MindfallError, Result};
use crate::hybrid_state_page::{
    checked_byte_len, detect_hybrid_family, push_f32_slice, push_recurrent_state,
    split_header_payload, HybridEnvelope, HybridFamily, HybridPageBudgetGeometry, HybridReader,
    HybridRecurrentQuant, HYBRID_ENVELOPE_BYTES, HYBRID_FINGERPRINT_BYTES,
    HYBRID_MHSP_V3_HEADER_BYTES, HYBRID_RECURRENT_GROUP_SIZE, HYBRID_STATE_PAGE_VERSION_V3,
    MAX_HYBRID_PAGE_BYTES,
};

/// `kv_type` 0: FP16 QSA/MTP KV.
pub const MHSP_KV_TYPE_F16: u8 = 0;
/// `kv_type` 1: Q8_0 QSA/MTP KV.
pub const MHSP_KV_TYPE_Q8_0: u8 = 1;
/// Fixed MHSP family-header size (18 `u32` geometry fields plus 4 trailing bytes).
pub const MHSP_FIXED_HEADER_BYTES: usize = 76;
/// Fixed `MHSP` v3 multimodal extension block size in bytes (`[228..272)`).
pub const MHSP_MM_EXT_BYTES: usize = 44;
/// Total `MHSP` v1/v2 header size in bytes (`152 + 76`).
pub const MHSP_V1_V2_HEADER_BYTES: usize = HYBRID_ENVELOPE_BYTES + MHSP_FIXED_HEADER_BYTES;
/// Total `MHSP` v3 header size in bytes (`152 + 76 + 44`).
pub const MHSP_V3_HEADER_BYTES: usize = HYBRID_MHSP_V3_HEADER_BYTES;
/// `mm_flags` bit 0 (`0x01`): page carries persistent multimodal media state.
pub const MHSP_MM_FLAG_HAS_MEDIA: u8 = 0x01;
/// `mm_flags` bit 1 (`0x02`): page carries active Canvas M-RoPE continuation state.
pub const MHSP_MM_FLAG_HAS_CANVAS_MROPE: u8 = 0x02;
/// Valid bitmask for `MhspMultimodalExt::mm_flags` (bits `2..=7` must be `0`).
pub const MHSP_MM_FLAGS_ALLOWED_MASK: u8 = MHSP_MM_FLAG_HAS_MEDIA | MHSP_MM_FLAG_HAS_CANVAS_MROPE;
/// Maximum visual item count recorded in `MhspMultimodalExt::next_image_idx`.
pub const MHSP_MAX_NEXT_IMAGE_IDX: u8 = 16;
/// Per-layer table row size in bytes.
pub const MHSP_LAYER_ROW_BYTES: usize = 16;
/// Raw indexer ring entry count.
pub const MHSP_INDEXER_RING_ENTRIES: usize = 64;
/// Maximum supported PLE n-gram factor (bounds adapter staging memory).
pub const MHSP_MAX_PLE_NGRAM: u32 = 64;
/// Maximum representable decoder layers without MTP (`u16` IDs `0..=65535`).
pub const MHSP_MAX_LAYERS_NO_MTP: u32 = 65_536;
/// Maximum representable decoder layers with MTP (`layer_id == n_layers` fits in `u16`).
pub const MHSP_MAX_LAYERS_WITH_MTP: u32 = 65_535;

pub const MHSP_PRESENCE_KV: u8 = 0b0001;
pub const MHSP_PRESENCE_INDEXER: u8 = 0b0010;
pub const MHSP_PRESENCE_GDN: u8 = 0b0100;
pub const MHSP_PRESENCE_CONV: u8 = 0b1000;

pub const MHSP_LAYER_TYPE_GDN: u8 = 1;
pub const MHSP_LAYER_TYPE_QSA: u8 = 2;
pub const MHSP_LAYER_TYPE_MTP: u8 = 3;

const LAYER_TYPE_GDN: u8 = MHSP_LAYER_TYPE_GDN;
const LAYER_TYPE_QSA: u8 = MHSP_LAYER_TYPE_QSA;
const LAYER_TYPE_MTP: u8 = MHSP_LAYER_TYPE_MTP;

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

    /// Materialized FP32 byte length of one QSA/MTP K (or V) tensor
    /// (`n_pos * n_kv_heads * head_dim * 4`).
    pub fn kv_f32_bytes(&self, n_pos: u32) -> Result<usize> {
        checked_byte_len(
            &[
                n_pos as u64,
                self.n_kv_heads as u64,
                self.head_dim as u64,
                4,
            ],
            "MHSP materialized FP32 KV tensor bytes",
        )
    }

    /// FP32 element count of one indexer raw ring.
    pub fn indexer_ring_elements(&self) -> Result<usize> {
        checked_byte_len(
            &[MHSP_INDEXER_RING_ENTRIES as u64, self.idx_hd as u64],
            "MHSP indexer ring elements",
        )
    }

    /// Validate geometry, `kv_type`, layer caps, `enable_thinking`, and reserved bytes.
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
        let max_layers = if self.has_mtp == 1 {
            MHSP_MAX_LAYERS_WITH_MTP
        } else {
            MHSP_MAX_LAYERS_NO_MTP
        };
        if self.n_layers > max_layers {
            return Err(MindfallError::Validation(format!(
                "MHSP n_layers {} exceeds maximum representable u16 limit {max_layers} (has_mtp={})",
                self.n_layers, self.has_mtp
            )));
        }
        let typed_layers = self
            .n_qsa
            .checked_add(self.n_gdn)
            .ok_or_else(|| MindfallError::Validation("MHSP n_qsa + n_gdn overflow".into()))?;
        if typed_layers != self.n_layers {
            return Err(MindfallError::Validation(format!(
                "MHSP n_qsa ({}) + n_gdn ({}) != n_layers ({})",
                self.n_qsa, self.n_gdn, self.n_layers
            )));
        }
        if self.n_layers > 0 && self.ple_index >= self.n_layers {
            return Err(MindfallError::Validation(format!(
                "MHSP ple_index ({}) >= n_layers ({})",
                self.ple_index, self.n_layers
            )));
        }
        if self.ple_ngram > MHSP_MAX_PLE_NGRAM {
            return Err(MindfallError::Validation(format!(
                "MHSP ple_ngram ({}) exceeds maximum {MHSP_MAX_PLE_NGRAM}",
                self.ple_ngram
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

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self> {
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

/// 44-byte multimodal extension block (`[228..272)`) strictly present in `MHSP` v3 pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MhspMultimodalExt {
    /// Signed Canvas M-RoPE continuation offset (`-(n_pos as i64) <= mrope_delta <= tmax as i64`).
    /// Must be `0` when `(mm_flags & MHSP_MM_FLAG_HAS_CANVAS_MROPE) == 0`.
    pub mrope_delta: i32,
    /// M-RoPE dimension sections (e.g. `[11, 11, 10]`).
    /// Must be `[0, 0, 0]` when `(mm_flags & MHSP_MM_FLAG_HAS_CANVAS_MROPE) == 0`.
    pub mrope_sec: [u16; 3],
    /// Bit 0 (`0x01`): `HAS_MEDIA`; Bit 1 (`0x02`): `HAS_CANVAS_MROPE`; bits `2..=7` must be `0`.
    pub mm_flags: u8,
    /// Number of images already encoded in the prefix (`0..=16`).
    pub next_image_idx: u8,
    /// Full 256-bit SHA-256 canonical media identity. Non-zero iff `HAS_MEDIA` is set.
    pub media_digest: [u8; HYBRID_FINGERPRINT_BYTES],
}

impl MhspMultimodalExt {
    /// Whether `MHSP_MM_FLAG_HAS_MEDIA` is set.
    pub const fn has_media(&self) -> bool {
        (self.mm_flags & MHSP_MM_FLAG_HAS_MEDIA) != 0
    }

    /// Whether `MHSP_MM_FLAG_HAS_CANVAS_MROPE` is set.
    pub const fn has_canvas_mrope(&self) -> bool {
        (self.mm_flags & MHSP_MM_FLAG_HAS_CANVAS_MROPE) != 0
    }

    /// Lowercase 64-character hex encoding of `media_digest`.
    pub fn media_digest_hex(&self) -> String {
        let mut out = String::with_capacity(HYBRID_FINGERPRINT_BYTES * 2);
        for b in &self.media_digest {
            use std::fmt::Write as _;
            let _ = write!(out, "{b:02x}");
        }
        out
    }

    /// Fail-closed validation of all `MHSP v3` multimodal extension invariants.
    pub fn validate(&self, n_pos: u32, tmax: u32, head_dim: u32) -> Result<()> {
        if self.mm_flags & !MHSP_MM_FLAGS_ALLOWED_MASK != 0 {
            return Err(MindfallError::Validation(format!(
                "MHSP v3 mm_flags reserved bits must be 0 (got 0x{:02x})",
                self.mm_flags
            )));
        }
        if self.next_image_idx > MHSP_MAX_NEXT_IMAGE_IDX {
            return Err(MindfallError::Validation(format!(
                "MHSP v3 next_image_idx {} exceeds maximum {MHSP_MAX_NEXT_IMAGE_IDX}",
                self.next_image_idx
            )));
        }
        let digest_is_zero = self.media_digest.iter().all(|&b| b == 0);
        if self.has_media() {
            if self.next_image_idx == 0 {
                return Err(MindfallError::Validation(
                    "MHSP v3 with HAS_MEDIA set requires next_image_idx in 1..=16".into(),
                ));
            }
            if digest_is_zero {
                return Err(MindfallError::Validation(
                    "MHSP v3 with HAS_MEDIA set requires a non-zero 32-byte media_digest".into(),
                ));
            }
        } else {
            if self.next_image_idx != 0 {
                return Err(MindfallError::Validation(format!(
                    "MHSP v3 without HAS_MEDIA requires next_image_idx == 0 (got {})",
                    self.next_image_idx
                )));
            }
            if !digest_is_zero {
                return Err(MindfallError::Validation(
                    "MHSP v3 without HAS_MEDIA requires an all-zero media_digest".into(),
                ));
            }
        }
        if self.has_canvas_mrope() {
            let delta = i64::from(self.mrope_delta);
            let min_delta = -i64::from(n_pos);
            let max_delta = i64::from(tmax);
            if delta < min_delta || delta > max_delta {
                return Err(MindfallError::Validation(format!(
                    "MHSP v3 mrope_delta {} outside valid bounds [{min_delta}, {max_delta}]",
                    self.mrope_delta
                )));
            }
            if self.mrope_sec.contains(&0) {
                return Err(MindfallError::Validation(format!(
                    "MHSP v3 with HAS_CANVAS_MROPE requires all mrope_sec axes > 0 (got {:?})",
                    self.mrope_sec
                )));
            }
            let sec_sum: u64 = self.mrope_sec.iter().map(|&s| u64::from(s)).sum();
            if sec_sum.saturating_mul(2) > u64::from(head_dim) {
                return Err(MindfallError::Validation(format!(
                    "MHSP v3 mrope_sec {:?} rotary dims ({}) exceed head_dim ({head_dim})",
                    self.mrope_sec,
                    sec_sum.saturating_mul(2)
                )));
            }
        } else {
            if self.mrope_delta != 0 {
                return Err(MindfallError::Validation(format!(
                    "MHSP v3 without HAS_CANVAS_MROPE requires mrope_delta == 0 (got {})",
                    self.mrope_delta
                )));
            }
            if self.mrope_sec != [0, 0, 0] {
                return Err(MindfallError::Validation(format!(
                    "MHSP v3 without HAS_CANVAS_MROPE requires mrope_sec == [0, 0, 0] (got {:?})",
                    self.mrope_sec
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.mrope_delta.to_le_bytes());
        for s in self.mrope_sec {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out.push(self.mm_flags);
        out.push(self.next_image_idx);
        out.extend_from_slice(&self.media_digest);
    }

    pub(crate) fn decode(bytes: &[u8], n_pos: u32, tmax: u32, head_dim: u32) -> Result<Self> {
        if bytes.len() != MHSP_MM_EXT_BYTES {
            return Err(MindfallError::Validation(format!(
                "MHSP v3 multimodal extension must be {MHSP_MM_EXT_BYTES} bytes, got {}",
                bytes.len()
            )));
        }
        let mut r = HybridReader::new(bytes);
        let mrope_delta = r.i32("MHSP v3 mrope_delta")?;
        let mrope_sec = [
            r.u16("MHSP v3 mrope_sec[0]")?,
            r.u16("MHSP v3 mrope_sec[1]")?,
            r.u16("MHSP v3 mrope_sec[2]")?,
        ];
        let mm_flags = r.u8("MHSP v3 mm_flags")?;
        let next_image_idx = r.u8("MHSP v3 next_image_idx")?;
        let media_digest = r.fingerprint("MHSP v3 media_digest")?;
        r.expect_end("MHSP v3 multimodal extension")?;
        let ext = Self {
            mrope_delta,
            mrope_sec,
            mm_flags,
            next_image_idx,
            media_digest,
        };
        ext.validate(n_pos, tmax, head_dim)?;
        Ok(ext)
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
        let allowed_presence = match self.layer_type {
            LAYER_TYPE_GDN => MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
            LAYER_TYPE_QSA => MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
            LAYER_TYPE_MTP => MHSP_PRESENCE_KV,
            _ => 0,
        };
        if self.presence & !allowed_presence != 0 {
            return Err(MindfallError::Validation(format!(
                "MHSP layer {} of type {} has forbidden presence bits 0x{:02x}",
                self.layer_id, self.layer_type, self.presence
            )));
        }
        if self.pool_stride == 0 {
            return Err(MindfallError::Validation(format!(
                "MHSP layer {} pool_stride must be >= 1",
                self.layer_id
            )));
        }
        if self.presence & MHSP_PRESENCE_INDEXER != 0
            && self.pool_stride > MHSP_INDEXER_RING_ENTRIES as u32
        {
            return Err(MindfallError::Validation(format!(
                "MHSP layer {} indexer pool_stride {} exceeds ring capacity {}",
                self.layer_id, self.pool_stride, MHSP_INDEXER_RING_ENTRIES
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

/// Exact wire and materialized FP32 byte breakdown for an `MHSP` v1/v2 page.
///
/// Matches the canonical accounting in `mongrelkv/rust/src/mhsp.rs`,
/// `mongrelkv/python/mongrelkv/mhsp.py`, and `llama.cpp/tools/server/server-mongrelkv.cpp`:
/// - `wire_total_bytes = header_bytes + row_table_bytes + wire_body_bytes + tail_bytes`
/// - `expanded_total_bytes = header_bytes + row_table_bytes + expanded_body_bytes + tail_bytes`
///
/// where every KV layer contributes `2 * n_pos * n_kv_heads * head_dim * 4` bytes to
/// `expanded_body_bytes` (regardless of wire `F16` / `Q8_0` compression) and every GDN
/// recurrent state layer contributes `gdn_nv * gdn_dk * gdn_dv * 4` bytes (regardless of
/// wire `Fp32` / `Bf16` / `Int8Group32` compression).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4PageSizeEstimate {
    /// Common envelope (`HYBRID_ENVELOPE_BYTES = 152`) + MHSP fixed header (`MHSP_FIXED_HEADER_BYTES = 76`).
    pub header_bytes: u64,
    /// Per-layer table bytes (`rows.len() * MHSP_LAYER_ROW_BYTES`).
    pub row_table_bytes: u64,
    /// Serialized wire bytes of all per-layer sections (KV in wire `kv_type`, indexer, GDN conv, GDN state in `recurrent_quant`).
    pub wire_body_bytes: u64,
    /// Materialized FP32 bytes of all per-layer sections (KV expanded to FP32, indexer FP32, GDN conv FP32, GDN state expanded to FP32).
    pub expanded_body_bytes: u64,
    /// Tail section bytes (`ple_conv` FP32 + `tok_hist` i32 + `last_h_nextn` FP32).
    pub tail_bytes: u64,
    /// Total serialized wire page size (`header_bytes + row_table_bytes + wire_body_bytes + tail_bytes`).
    pub wire_total_bytes: u64,
    /// Total materialized FP32 page size (`header_bytes + row_table_bytes + expanded_body_bytes + tail_bytes`).
    pub expanded_total_bytes: u64,
}

impl Qwen4PageSizeEstimate {
    /// Returns `true` iff both the serialized wire size and materialized FP32 size fit within
    /// `MAX_HYBRID_PAGE_BYTES` (256 MiB).
    pub const fn fits_budget(&self) -> bool {
        self.wire_total_bytes <= MAX_HYBRID_PAGE_BYTES as u64
            && self.expanded_total_bytes <= MAX_HYBRID_PAGE_BYTES as u64
    }
}

fn checked_u64_product(factors: &[u64], what: &str) -> Result<u64> {
    let mut total: u64 = 1;
    for &f in factors {
        total = total
            .checked_mul(f)
            .ok_or_else(|| MindfallError::Validation(format!("{what} byte size overflow")))?;
    }
    Ok(total)
}

fn recurrent_wire_bytes_u64(
    n_elements: u64,
    quant: HybridRecurrentQuant,
    what: &str,
) -> Result<u64> {
    match quant {
        HybridRecurrentQuant::Fp32 => checked_u64_product(&[n_elements, 4], what),
        HybridRecurrentQuant::Bf16 => checked_u64_product(&[n_elements, 2], what),
        HybridRecurrentQuant::Int8Group32 => {
            let n_groups = n_elements.div_ceil(HYBRID_RECURRENT_GROUP_SIZE as u64);
            let scale_bytes = n_groups
                .checked_mul(2)
                .ok_or_else(|| MindfallError::Validation(format!("{what} byte size overflow")))?;
            scale_bytes
                .checked_add(n_elements)
                .ok_or_else(|| MindfallError::Validation(format!("{what} byte size overflow")))
        }
    }
}

/// Compute the canonical `MHSP` `prefix_token_sha256 = SHA-256(le32(tok_hist))`.
///
/// Matches `mongrelkv/rust/src/mhsp.rs`, `mongrelkv/python/mongrelkv/mhsp.py`, and
/// `llama.cpp/tools/server/server-mongrelkv.cpp`.
pub fn compute_mhsp_prefix_token_sha256(tok_hist: &[i32]) -> [u8; HYBRID_FINGERPRINT_BYTES] {
    use sha2::{Digest as _, Sha256};
    let mut hasher = Sha256::new();
    for &tok in tok_hist {
        hasher.update((tok as u32).to_le_bytes());
    }
    hasher.finalize().into()
}

fn ct_eq_32(a: &[u8; HYBRID_FINGERPRINT_BYTES], b: &[u8; HYBRID_FINGERPRINT_BYTES]) -> bool {
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Validate an `MHSP` header together with its per-layer table rows and `n_pos`.
///
/// Shared across `estimate_mhsp_page_sizes`, `Qwen4StatePage::validate` / `encode_with_quant`,
/// and `Qwen4StatePage::decode` (invoked before any `Vec<Qwen4LayerState>` payload allocation)
/// so all three entrypoints enforce identical canonical topology bounds.
pub fn validate_mhsp_topology(
    header: &Qwen4Header,
    rows: &[Qwen4LayerRow],
    n_pos: u32,
) -> Result<()> {
    if n_pos == 0 {
        return Err(MindfallError::Validation(
            "MHSP page n_pos must be >= 1".into(),
        ));
    }
    header.validate()?;
    let expected_rows = (header.n_layers as usize)
        .checked_add(header.has_mtp as usize)
        .ok_or_else(|| {
            MindfallError::Validation("MHSP n_layers + has_mtp row count overflow".into())
        })?;
    if rows.len() != expected_rows {
        return Err(MindfallError::Validation(format!(
            "MHSP per-layer table has {} rows, expected n_layers + has_mtp = {expected_rows}",
            rows.len()
        )));
    }
    let mut qsa_rows = 0u32;
    let mut gdn_rows = 0u32;
    let mut mtp_rows = 0u32;
    let mut seen_layer_ids = BTreeSet::new();
    for row in rows {
        row.validate(n_pos)?;
        if row.presence & MHSP_PRESENCE_INDEXER != 0 {
            if header.idx_hd == 0 {
                return Err(MindfallError::Validation(format!(
                    "MHSP layer {} has PRESENCE_INDEXER set but header idx_hd == 0",
                    row.layer_id
                )));
            }
            if row.pool_stride != header.idx_kpool {
                return Err(MindfallError::Validation(format!(
                    "MHSP layer {} indexer pool_stride {} != header idx_kpool {}",
                    row.layer_id, row.pool_stride, header.idx_kpool
                )));
            }
        }
        match row.layer_type {
            LAYER_TYPE_QSA | LAYER_TYPE_GDN => {
                if row.layer_type == LAYER_TYPE_QSA {
                    qsa_rows = qsa_rows.checked_add(1).ok_or_else(|| {
                        MindfallError::Validation("MHSP QSA row count overflow".into())
                    })?;
                } else {
                    gdn_rows = gdn_rows.checked_add(1).ok_or_else(|| {
                        MindfallError::Validation("MHSP GDN row count overflow".into())
                    })?;
                }
                if u32::from(row.layer_id) >= header.n_layers {
                    return Err(MindfallError::Validation(format!(
                        "MHSP layer {} of type {} must have layer_id < n_layers {}",
                        row.layer_id, row.layer_type, header.n_layers
                    )));
                }
                if !seen_layer_ids.insert(row.layer_id) {
                    return Err(MindfallError::Validation(format!(
                        "MHSP layer_id {} appears more than once in the per-layer table",
                        row.layer_id
                    )));
                }
            }
            LAYER_TYPE_MTP => {
                if header.has_mtp == 0 {
                    return Err(MindfallError::Validation(format!(
                        "MHSP per-layer table contains MTP row (layer_id={}) but header has_mtp=0",
                        row.layer_id
                    )));
                }
                mtp_rows = mtp_rows.checked_add(1).ok_or_else(|| {
                    MindfallError::Validation("MHSP MTP row count overflow".into())
                })?;
                if u32::from(row.layer_id) != header.n_layers {
                    return Err(MindfallError::Validation(format!(
                        "MHSP MTP row layer_id {} must equal n_layers {}",
                        row.layer_id, header.n_layers
                    )));
                }
            }
            other => {
                return Err(MindfallError::Validation(format!(
                    "MHSP layer {} has unknown layer_type {other}",
                    row.layer_id
                )));
            }
        }
    }
    if qsa_rows != header.n_qsa {
        return Err(MindfallError::Validation(format!(
            "MHSP per-layer table has {qsa_rows} QSA rows, expected n_qsa {}",
            header.n_qsa
        )));
    }
    if gdn_rows != header.n_gdn {
        return Err(MindfallError::Validation(format!(
            "MHSP per-layer table has {gdn_rows} GDN rows, expected n_gdn {}",
            header.n_gdn
        )));
    }
    let expected_mtp_rows = u32::from(header.has_mtp);
    if mtp_rows != expected_mtp_rows {
        return Err(MindfallError::Validation(format!(
            "MHSP per-layer table has {mtp_rows} MTP rows, expected {expected_mtp_rows} (has_mtp={})",
            header.has_mtp
        )));
    }
    Ok(())
}

/// Compute exact wire and materialized FP32 byte counts for an `MHSP` v1/v2 page from its
/// header, per-layer table, `n_pos`, and recurrent disk quantization without allocating any
/// payload buffers.
///
/// Fails closed on invalid header/row topology or `u64` arithmetic overflow; returns exact
/// byte totals even when they exceed `MAX_HYBRID_PAGE_BYTES` so callers can measure overshoot
/// before deciding admission.
pub fn estimate_mhsp_page_sizes(
    header: &Qwen4Header,
    rows: &[Qwen4LayerRow],
    n_pos: u32,
    recurrent_quant: HybridRecurrentQuant,
) -> Result<Qwen4PageSizeEstimate> {
    estimate_mhsp_page_sizes_with_version(header, rows, n_pos, recurrent_quant, false)
}

/// Version-aware variant of [`estimate_mhsp_page_sizes`]: accounts for the 272-byte header when
/// `is_v3` is `true` and the frozen 228-byte header when `is_v3` is `false`.
pub fn estimate_mhsp_page_sizes_with_version(
    header: &Qwen4Header,
    rows: &[Qwen4LayerRow],
    n_pos: u32,
    recurrent_quant: HybridRecurrentQuant,
    is_v3: bool,
) -> Result<Qwen4PageSizeEstimate> {
    validate_mhsp_topology(header, rows, n_pos)?;

    let header_bytes = if is_v3 {
        MHSP_V3_HEADER_BYTES as u64
    } else {
        MHSP_V1_V2_HEADER_BYTES as u64
    };
    let row_table_bytes = checked_u64_product(
        &[rows.len() as u64, MHSP_LAYER_ROW_BYTES as u64],
        "MHSP layer row table",
    )?;

    let mut kv_pair_sizes: Option<(u64, u64)> = None;
    let mut ring_bytes_cache: Option<u64> = None;
    let mut conv_bytes_cache: Option<u64> = None;
    let mut state_pair_sizes: Option<(u64, u64)> = None;

    let mut wire_body_bytes: u64 = 0;
    let mut expanded_body_bytes: u64 = 0;

    for row in rows {
        if row.presence & MHSP_PRESENCE_KV != 0 {
            let (kv_wire_pair, kv_f32_pair) = match kv_pair_sizes {
                Some(pair) => pair,
                None => {
                    let kv_head_bytes = header.kv_type.head_bytes(header.head_dim)? as u64;
                    let wire = checked_u64_product(
                        &[2, n_pos as u64, header.n_kv_heads as u64, kv_head_bytes],
                        "MHSP KV pair bytes",
                    )?;
                    let expanded = checked_u64_product(
                        &[
                            2,
                            n_pos as u64,
                            header.n_kv_heads as u64,
                            header.head_dim as u64,
                            4,
                        ],
                        "MHSP materialized FP32 KV pair bytes",
                    )?;
                    kv_pair_sizes = Some((wire, expanded));
                    (wire, expanded)
                }
            };
            wire_body_bytes = wire_body_bytes
                .checked_add(kv_wire_pair)
                .ok_or_else(|| MindfallError::Validation("MHSP payload size overflow".into()))?;
            expanded_body_bytes = expanded_body_bytes
                .checked_add(kv_f32_pair)
                .ok_or_else(|| MindfallError::Validation("MHSP expanded size overflow".into()))?;
        }
        if row.presence & MHSP_PRESENCE_INDEXER != 0 {
            let ring_bytes = match ring_bytes_cache {
                Some(b) => b,
                None => {
                    let ring_el = header.indexer_ring_elements()? as u64;
                    let b = checked_u64_product(&[ring_el, 4], "MHSP indexer ring bytes")?;
                    ring_bytes_cache = Some(b);
                    b
                }
            };
            let pooled_bytes = checked_u64_product(
                &[row.n_pool as u64, header.idx_hd as u64, 4],
                "MHSP pooled indexer bytes",
            )?;
            wire_body_bytes = wire_body_bytes
                .checked_add(ring_bytes)
                .and_then(|v| v.checked_add(pooled_bytes))
                .ok_or_else(|| MindfallError::Validation("MHSP payload size overflow".into()))?;
            expanded_body_bytes = expanded_body_bytes
                .checked_add(ring_bytes)
                .and_then(|v| v.checked_add(pooled_bytes))
                .ok_or_else(|| MindfallError::Validation("MHSP expanded size overflow".into()))?;
        }
        if row.presence & MHSP_PRESENCE_CONV != 0 {
            let conv_bytes = match conv_bytes_cache {
                Some(b) => b,
                None => {
                    let conv_el = header.gdn_conv_elements()? as u64;
                    let b = checked_u64_product(&[conv_el, 4], "MHSP GDN conv bytes")?;
                    conv_bytes_cache = Some(b);
                    b
                }
            };
            wire_body_bytes = wire_body_bytes
                .checked_add(conv_bytes)
                .ok_or_else(|| MindfallError::Validation("MHSP payload size overflow".into()))?;
            expanded_body_bytes = expanded_body_bytes
                .checked_add(conv_bytes)
                .ok_or_else(|| MindfallError::Validation("MHSP expanded size overflow".into()))?;
        }
        if row.presence & MHSP_PRESENCE_GDN != 0 {
            let (wire_state_bytes, fp32_state_bytes) = match state_pair_sizes {
                Some(pair) => pair,
                None => {
                    let state_el = header.gdn_state_elements()? as u64;
                    let wire = recurrent_wire_bytes_u64(
                        state_el,
                        recurrent_quant,
                        "MHSP GDN state bytes",
                    )?;
                    let fp32 =
                        checked_u64_product(&[state_el, 4], "MHSP expanded FP32 GDN state bytes")?;
                    state_pair_sizes = Some((wire, fp32));
                    (wire, fp32)
                }
            };
            wire_body_bytes = wire_body_bytes
                .checked_add(wire_state_bytes)
                .ok_or_else(|| MindfallError::Validation("MHSP payload size overflow".into()))?;
            expanded_body_bytes = expanded_body_bytes
                .checked_add(fp32_state_bytes)
                .ok_or_else(|| MindfallError::Validation("MHSP expanded size overflow".into()))?;
        }
    }

    let ple_bytes = checked_u64_product(
        &[header.ple_conv_elements()? as u64, 4],
        "MHSP PLE conv bytes",
    )?;
    let tok_hist_bytes = checked_u64_product(&[n_pos as u64, 4], "MHSP tok_hist bytes")?;
    let nextn_bytes = checked_u64_product(
        &[header.nextn_elements()? as u64, 4],
        "MHSP last_h_nextn bytes",
    )?;
    let tail_bytes = ple_bytes
        .checked_add(tok_hist_bytes)
        .and_then(|v| v.checked_add(nextn_bytes))
        .ok_or_else(|| MindfallError::Validation("MHSP tail size overflow".into()))?;

    let wire_total_bytes = header_bytes
        .checked_add(row_table_bytes)
        .and_then(|v| v.checked_add(wire_body_bytes))
        .and_then(|v| v.checked_add(tail_bytes))
        .ok_or_else(|| MindfallError::Validation("MHSP page size overflow".into()))?;
    let expanded_total_bytes = header_bytes
        .checked_add(row_table_bytes)
        .and_then(|v| v.checked_add(expanded_body_bytes))
        .and_then(|v| v.checked_add(tail_bytes))
        .ok_or_else(|| MindfallError::Validation("MHSP expanded FP32 size overflow".into()))?;

    Ok(Qwen4PageSizeEstimate {
        header_bytes,
        row_table_bytes,
        wire_body_bytes,
        expanded_body_bytes,
        tail_bytes,
        wire_total_bytes,
        expanded_total_bytes,
    })
}

/// Derive conservative linear expanded-FP32 budget geometry `(fixed_expanded_bytes,
/// expanded_bytes_per_token)` from a `Qwen4Header` and its per-layer table so callers can
/// bound hybrid prefix packing strictly inside `MAX_HYBRID_PAGE_BYTES` for any `n_kv_heads` /
/// `head_dim` / `n_qsa` / `n_gdn` configuration.
///
/// Accounts conservatively for the 272-byte `MHSP v3` multimodal header so both v1/v2 (228 B)
/// and v3 (272 B) pages stay strictly inside the configured byte cap.
pub fn estimate_mhsp_budget_geometry(
    header: &Qwen4Header,
    rows: &[Qwen4LayerRow],
) -> Result<HybridPageBudgetGeometry> {
    estimate_mhsp_budget_geometry_with_version(header, rows, true)
}

/// Version-aware variant of [`estimate_mhsp_budget_geometry`] accounting for the 228-byte
/// `MHSP v1/v2` header (`is_v3 = false`) or the 272-byte `MHSP v3` header (`is_v3 = true`).
pub fn estimate_mhsp_budget_geometry_with_version(
    header: &Qwen4Header,
    rows: &[Qwen4LayerRow],
    is_v3: bool,
) -> Result<HybridPageBudgetGeometry> {
    let mut one_rows = rows.to_vec();
    for r in &mut one_rows {
        r.n_pool = 1u32.checked_div(r.pool_stride).unwrap_or(0);
    }
    let at_one = estimate_mhsp_page_sizes_with_version(
        header,
        &one_rows,
        1,
        HybridRecurrentQuant::Fp32,
        is_v3,
    )?
    .expanded_total_bytes;
    let kv_f32_per_layer_per_tok = checked_u64_product(
        &[2, header.n_kv_heads as u64, header.head_dim as u64, 4],
        "MHSP per-token FP32 KV bytes",
    )?;
    let mut one_tok_var = 4u64; // tok_hist i32 at n_pos = 1
    let mut per_tok = 4u64; // tok_hist i32 per token
    for row in &one_rows {
        if row.presence & MHSP_PRESENCE_KV != 0 {
            one_tok_var = one_tok_var
                .checked_add(kv_f32_per_layer_per_tok)
                .ok_or_else(|| MindfallError::Validation("MHSP per-token size overflow".into()))?;
            per_tok = per_tok
                .checked_add(kv_f32_per_layer_per_tok)
                .ok_or_else(|| MindfallError::Validation("MHSP per-token size overflow".into()))?;
        }
        if row.presence & MHSP_PRESENCE_INDEXER != 0 && row.pool_stride > 0 {
            let pool_unit = checked_u64_product(
                &[header.idx_hd as u64, 4],
                "MHSP pooled indexer per-stride bytes",
            )?;
            if row.n_pool > 0 {
                let at_one_pool = checked_u64_product(
                    &[row.n_pool as u64, pool_unit],
                    "MHSP pooled indexer bytes at n_pos = 1",
                )?;
                one_tok_var = one_tok_var.checked_add(at_one_pool).ok_or_else(|| {
                    MindfallError::Validation("MHSP per-token size overflow".into())
                })?;
            }
            let pool_per_tok = pool_unit.div_ceil(row.pool_stride as u64);
            per_tok = per_tok
                .checked_add(pool_per_tok)
                .ok_or_else(|| MindfallError::Validation("MHSP per-token size overflow".into()))?;
        }
    }
    let fixed = at_one
        .checked_sub(one_tok_var)
        .ok_or_else(|| MindfallError::Validation("MHSP fixed expanded byte underflow".into()))?;
    let geom = HybridPageBudgetGeometry {
        fixed_expanded_bytes: fixed,
        expanded_bytes_per_token: per_tok,
    };
    geom.validate()?;
    Ok(geom)
}

/// A complete, validated `MHSP` v1/v2/v3 page (always materialized with FP32 recurrent state).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4StatePage {
    pub envelope: HybridEnvelope,
    pub header: Qwen4Header,
    /// Optional 44-byte multimodal extension block (`Some(...)` iff `MHSP v3`).
    pub multimodal_ext: Option<MhspMultimodalExt>,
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
        if self.envelope.version == HYBRID_STATE_PAGE_VERSION_V3 && self.multimodal_ext.is_none() {
            return Err(MindfallError::Validation(
                "MHSP v3 page requires a 44-byte multimodal_ext block".into(),
            ));
        }
        let n_pos = self.envelope.n_pos;
        let rows: Vec<Qwen4LayerRow> = self.layers.iter().map(|layer| layer.row).collect();
        validate_mhsp_topology(&self.header, &rows, n_pos)?;
        if let Some(ext) = self.multimodal_ext {
            ext.validate(n_pos, self.envelope.tmax, self.header.head_dim)?;
        }

        let kv_bytes = if rows.iter().any(|row| row.presence & MHSP_PRESENCE_KV != 0) {
            self.header.kv_tensor_bytes(n_pos)?
        } else {
            0
        };
        let ring_el = self.header.indexer_ring_elements()?;
        let conv_el = self.header.gdn_conv_elements()?;
        let state_el = self.header.gdn_state_elements()?;
        for layer in &self.layers {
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
        let computed_prefix_sha = compute_mhsp_prefix_token_sha256(&self.tok_hist);
        if !ct_eq_32(&computed_prefix_sha, &self.envelope.prefix_token_sha256) {
            return Err(MindfallError::Validation(
                "MHSP envelope prefix_token_sha256 does not match SHA-256(le32(tok_hist))".into(),
            ));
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

    /// Compute exact wire and materialized FP32 byte counts for this page under `quant`.
    pub fn estimate_sizes(&self, quant: HybridRecurrentQuant) -> Result<Qwen4PageSizeEstimate> {
        let rows: Vec<Qwen4LayerRow> = self.layers.iter().map(|layer| layer.row).collect();
        estimate_mhsp_page_sizes_with_version(
            &self.header,
            &rows,
            self.envelope.n_pos,
            quant,
            self.multimodal_ext.is_some(),
        )
    }

    /// Serialize this page as `MHSP` v1 (FP32 recurrent state) when `multimodal_ext` is `None`,
    /// or `MHSP` v3 (FP32 recurrent state) when `multimodal_ext` is `Some`; round-trips
    /// bit-identically through `decode`.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.encode_with_quant(HybridRecurrentQuant::Fp32)
    }

    /// Serialize this page as `MHSP` v3 (272-byte header with 44-byte multimodal extension)
    /// under `quant` (`Fp32`, `Int8Group32`, or `Bf16`). Fails closed if `multimodal_ext` is `None`.
    pub fn encode_v3(&self, quant: HybridRecurrentQuant) -> Result<Vec<u8>> {
        if self.multimodal_ext.is_none() {
            return Err(MindfallError::Validation(
                "MHSP v3 encoding requires multimodal_ext to be Some".into(),
            ));
        }
        self.encode_with_quant(quant)
    }

    /// Serialize this page as `MHSP` v1 (`Fp32`), `MHSP` v2 (`Int8Group32` / `Bf16`), or
    /// `MHSP` v3 (when `multimodal_ext` is `Some`), quantizing ONLY the GDN recurrent `state`
    /// matrices on disk.
    pub fn encode_with_quant(&self, quant: HybridRecurrentQuant) -> Result<Vec<u8>> {
        self.validate()?;
        let is_v3 = self.multimodal_ext.is_some();
        // Pre-validate BOTH serialized wire size AND materialized FP32 expanded size BEFORE
        // allocating payload buffers (matching canonical `mongrelkv` / `llama.cpp` accounting).
        let sizes = self.estimate_sizes(quant)?;
        if sizes.wire_total_bytes > MAX_HYBRID_PAGE_BYTES as u64 {
            return Err(MindfallError::Validation(format!(
                "MHSP page {} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling",
                sizes.wire_total_bytes
            )));
        }
        if sizes.expanded_total_bytes > MAX_HYBRID_PAGE_BYTES as u64 {
            return Err(MindfallError::Validation(format!(
                "MHSP expanded FP32 size {} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling",
                sizes.expanded_total_bytes
            )));
        }

        let mut family_header = Vec::with_capacity(if is_v3 {
            MHSP_FIXED_HEADER_BYTES + MHSP_MM_EXT_BYTES
        } else {
            MHSP_FIXED_HEADER_BYTES
        });
        self.header.encode_into(&mut family_header)?;
        if let Some(ext) = self.multimodal_ext {
            ext.encode_into(&mut family_header);
        }

        let header_bytes = HYBRID_ENVELOPE_BYTES
            .checked_add(family_header.len())
            .ok_or_else(|| MindfallError::Validation("MHSP header size overflow".into()))?;
        let expected_payload_len = usize::try_from(
            sizes
                .wire_total_bytes
                .checked_sub(sizes.header_bytes)
                .ok_or_else(|| MindfallError::Validation("MHSP payload size underflow".into()))?,
        )
        .map_err(|_| MindfallError::Validation("MHSP payload size overflow".into()))?;
        let mut payload = Vec::with_capacity(expected_payload_len);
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

        let total = header_bytes
            .checked_add(payload.len())
            .ok_or_else(|| MindfallError::Validation("MHSP page size overflow".into()))?;
        debug_assert_eq!(header_bytes as u64, sizes.header_bytes);
        debug_assert_eq!(total as u64, sizes.wire_total_bytes);
        if total > MAX_HYBRID_PAGE_BYTES {
            return Err(MindfallError::Validation(format!(
                "MHSP page {total} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
            )));
        }
        let mut env = self.envelope;
        env.magic = crate::hybrid_state_page::MHSP_MAGIC;
        env.version = if is_v3 {
            HYBRID_STATE_PAGE_VERSION_V3
        } else {
            quant.wire_version()
        };
        env.flags = quant.wire_flags();
        env.header_bytes = header_bytes as u32;
        env.payload_bytes = payload.len() as u32;

        let mut out = Vec::with_capacity(total);
        env.encode_into(&mut out)?;
        out.extend_from_slice(&family_header);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Validate the complete wire structure of an `MHSP` v1/v2/v3 page (envelope, family header,
    /// v3 multimodal extension, per-layer row table topology, exact wire payload length, and
    /// materialized FP32 byte ceiling) in `O(n_layers)` without allocating tensor payload buffers.
    pub fn validate_wire_structure(
        bytes: &[u8],
    ) -> Result<(
        HybridEnvelope,
        Qwen4PageSizeEstimate,
        Option<MhspMultimodalExt>,
    )> {
        let family = detect_hybrid_family(bytes)?;
        if family != HybridFamily::Qwen4 {
            return Err(MindfallError::Validation(format!(
                "expected an MHSP page, got {} magic",
                family.as_str()
            )));
        }
        let envelope = HybridEnvelope::decode(bytes)?;
        let recurrent_quant = envelope.recurrent_quant()?;
        let is_v3 = envelope.version == HYBRID_STATE_PAGE_VERSION_V3;
        let (header_bytes, payload_bytes) = split_header_payload(bytes, &envelope)?;
        let (header, multimodal_ext) = if is_v3 {
            let expected_inner = MHSP_FIXED_HEADER_BYTES + MHSP_MM_EXT_BYTES;
            if header_bytes.len() != expected_inner {
                return Err(MindfallError::Validation(format!(
                    "MHSP v3 inner header must be {expected_inner} bytes (header_bytes={MHSP_V3_HEADER_BYTES}), got {}",
                    header_bytes.len()
                )));
            }
            let h = Qwen4Header::decode(&header_bytes[..MHSP_FIXED_HEADER_BYTES])?;
            let ext = MhspMultimodalExt::decode(
                &header_bytes[MHSP_FIXED_HEADER_BYTES..],
                envelope.n_pos,
                envelope.tmax,
                h.head_dim,
            )?;
            (h, Some(ext))
        } else {
            let h = Qwen4Header::decode(header_bytes)?;
            (h, None)
        };

        let n_pos = envelope.n_pos;
        let mut r = HybridReader::new(payload_bytes);
        let expected_rows = (header.n_layers as usize)
            .checked_add(header.has_mtp as usize)
            .ok_or_else(|| {
                MindfallError::Validation("MHSP n_layers + has_mtp row count overflow".into())
            })?;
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

        validate_mhsp_topology(&header, &rows, n_pos)?;
        let sizes =
            estimate_mhsp_page_sizes_with_version(&header, &rows, n_pos, recurrent_quant, is_v3)?;
        if envelope.header_bytes as u64 != sizes.header_bytes {
            return Err(MindfallError::Validation(format!(
                "MHSP envelope header_bytes {} != computed header size {}",
                envelope.header_bytes, sizes.header_bytes
            )));
        }
        let expected_body_bytes = sizes
            .wire_body_bytes
            .checked_add(sizes.tail_bytes)
            .ok_or_else(|| MindfallError::Validation("MHSP payload size overflow".into()))?;
        if expected_body_bytes != r.remaining() as u64 {
            return Err(MindfallError::Validation(format!(
                "MHSP payload body length {} does not match header/row geometry ({expected_body_bytes} bytes expected, including tok_hist)",
                r.remaining()
            )));
        }
        if sizes.wire_total_bytes > MAX_HYBRID_PAGE_BYTES as u64 {
            return Err(MindfallError::Validation(format!(
                "MHSP page {} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling",
                sizes.wire_total_bytes
            )));
        }
        if sizes.expanded_total_bytes > MAX_HYBRID_PAGE_BYTES as u64 {
            return Err(MindfallError::Validation(format!(
                "MHSP expanded FP32 size {} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling",
                sizes.expanded_total_bytes
            )));
        }
        // Allocation-free full payload scan: validates every FP32/BF16/Int8Group32 tensor,
        // `tok_hist` vocab bounds, and `prefix_token_sha256` with 100% parity to `decode()`.
        let kv_bytes = if rows.iter().any(|row| row.presence & MHSP_PRESENCE_KV != 0) {
            header.kv_tensor_bytes(n_pos)?
        } else {
            0
        };
        let ring_el = header.indexer_ring_elements()?;
        let conv_el = header.gdn_conv_elements()?;
        let state_el = header.gdn_state_elements()?;

        for (idx, row) in rows.iter().enumerate() {
            if row.presence & MHSP_PRESENCE_KV != 0 {
                let _ = r.take(kv_bytes, &format!("MHSP layer {idx} K"))?;
                let _ = r.take(kv_bytes, &format!("MHSP layer {idx} V"))?;
            }
        }
        for (idx, row) in rows.iter().enumerate() {
            if row.presence & MHSP_PRESENCE_INDEXER != 0 {
                r.validate_f32_slice(ring_el, &format!("MHSP layer {idx} indexer ring"))?;
                let pooled_el = checked_byte_len(
                    &[row.n_pool as u64, header.idx_hd as u64],
                    "MHSP pooled indexer keys",
                )?;
                r.validate_f32_slice(pooled_el, &format!("MHSP layer {idx} pooled keys"))?;
            }
        }
        for (idx, row) in rows.iter().enumerate() {
            if row.presence & MHSP_PRESENCE_CONV != 0 {
                r.validate_f32_slice(conv_el, &format!("MHSP layer {idx} GDN conv"))?;
            }
            if row.presence & MHSP_PRESENCE_GDN != 0 {
                r.validate_recurrent_state(
                    state_el,
                    recurrent_quant,
                    &format!("MHSP layer {idx} GDN state"),
                )?;
            }
        }
        r.validate_f32_slice(header.ple_conv_elements()?, "MHSP PLE conv state")?;
        let max_tok_hist = r.remaining() / 4;
        if n_pos as usize > max_tok_hist {
            return Err(MindfallError::Validation(format!(
                "MHSP tok_hist declares {n_pos} tokens but only {max_tok_hist} fit in the {} remaining payload bytes",
                r.remaining()
            )));
        }
        {
            use sha2::{Digest as _, Sha256};
            let mut hasher = Sha256::new();
            for idx in 0..n_pos {
                let tok = r.i32(&format!("MHSP tok_hist[{idx}]"))?;
                if tok < 0 || (tok as u64) >= header.vocab as u64 {
                    return Err(MindfallError::Validation(format!(
                        "MHSP tok_hist[{idx}] = {tok} is outside [0, vocab={})",
                        header.vocab
                    )));
                }
                hasher.update((tok as u32).to_le_bytes());
            }
            let expected_prefix: [u8; crate::hybrid_state_page::HYBRID_FINGERPRINT_BYTES] =
                hasher.finalize().into();
            if !ct_eq_32(&expected_prefix, &envelope.prefix_token_sha256) {
                return Err(MindfallError::Validation(
                    "MHSP envelope prefix_token_sha256 disagrees with SHA-256(tok_hist)".into(),
                ));
            }
        }
        r.validate_f32_slice(header.nextn_elements()?, "MHSP last_h_nextn")?;
        r.expect_end("MHSP payload")?;
        Ok((envelope, sizes, multimodal_ext))
    }

    /// Decode and validate an `MHSP` v1, v2, or v3 page, restoring any quantized `gdn.state`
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
        let is_v3 = envelope.version == HYBRID_STATE_PAGE_VERSION_V3;
        let (header_bytes, payload_bytes) = split_header_payload(bytes, &envelope)?;
        let (header, multimodal_ext) = if is_v3 {
            let expected_inner = MHSP_FIXED_HEADER_BYTES + MHSP_MM_EXT_BYTES;
            if header_bytes.len() != expected_inner {
                return Err(MindfallError::Validation(format!(
                    "MHSP v3 inner header must be {expected_inner} bytes (header_bytes={MHSP_V3_HEADER_BYTES}), got {}",
                    header_bytes.len()
                )));
            }
            let h = Qwen4Header::decode(&header_bytes[..MHSP_FIXED_HEADER_BYTES])?;
            let ext = MhspMultimodalExt::decode(
                &header_bytes[MHSP_FIXED_HEADER_BYTES..],
                envelope.n_pos,
                envelope.tmax,
                h.head_dim,
            )?;
            (h, Some(ext))
        } else {
            let h = Qwen4Header::decode(header_bytes)?;
            (h, None)
        };

        let n_pos = envelope.n_pos;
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

        // Validate full layer-table topology (typed layer counts, unique layer_ids, MTP rules,
        // allowed presence bits) AND exact aggregate wire + expanded FP32 byte budgets BEFORE
        // allocating `Vec<Qwen4LayerState>` or any per-layer payload vectors.
        validate_mhsp_topology(&header, &rows, n_pos)?;
        let sizes =
            estimate_mhsp_page_sizes_with_version(&header, &rows, n_pos, recurrent_quant, is_v3)?;
        if envelope.header_bytes as u64 != sizes.header_bytes {
            return Err(MindfallError::Validation(format!(
                "MHSP envelope header_bytes {} != computed header size {}",
                envelope.header_bytes, sizes.header_bytes
            )));
        }
        let expected_body_bytes = sizes
            .wire_body_bytes
            .checked_add(sizes.tail_bytes)
            .ok_or_else(|| MindfallError::Validation("MHSP payload size overflow".into()))?;
        if expected_body_bytes != r.remaining() as u64 {
            return Err(MindfallError::Validation(format!(
                "MHSP payload body length {} does not match header/row geometry ({expected_body_bytes} bytes expected, including tok_hist)",
                r.remaining()
            )));
        }
        if sizes.wire_total_bytes > MAX_HYBRID_PAGE_BYTES as u64 {
            return Err(MindfallError::Validation(format!(
                "MHSP page {} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling",
                sizes.wire_total_bytes
            )));
        }
        if sizes.expanded_total_bytes > MAX_HYBRID_PAGE_BYTES as u64 {
            return Err(MindfallError::Validation(format!(
                "MHSP expanded FP32 size {} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling",
                sizes.expanded_total_bytes
            )));
        }
        let kv_bytes = if rows.iter().any(|row| row.presence & MHSP_PRESENCE_KV != 0) {
            header.kv_tensor_bytes(n_pos)?
        } else {
            0
        };

        let mut layers: Vec<Qwen4LayerState> = Vec::new();
        layers.try_reserve_exact(rows.len()).map_err(|e| {
            MindfallError::Validation(format!("MHSP layer state allocation failed: {e}"))
        })?;
        for &row in &rows {
            layers.push(Qwen4LayerState {
                row,
                k_bytes: None,
                v_bytes: None,
                indexer: None,
                gdn: None,
            });
        }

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
            multimodal_ext,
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
        let tok_hist: Vec<i32> = (0..n_pos as i32).collect();
        let prefix_sha = compute_mhsp_prefix_token_sha256(&tok_hist);
        Qwen4StatePage {
            envelope: HybridEnvelope::new(
                HybridFamily::Qwen4,
                n_pos,
                128,
                fp(1),
                fp(2),
                fp(3),
                prefix_sha,
            ),
            multimodal_ext: None,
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
            tok_hist,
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
        p.envelope.prefix_token_sha256 = compute_mhsp_prefix_token_sha256(&p.tok_hist);
        assert!(p.encode().is_ok(), "token id == vocab-1 is legal");

        // Mismatched prefix_token_sha256 must fail closed in encode and decode.
        let mut bad_fp = page(8);
        bad_fp.envelope.prefix_token_sha256[0] ^= 0x01;
        let err = bad_fp
            .encode()
            .expect_err("wrong prefix_token_sha256 must fail encode");
        assert!(err.to_string().contains("prefix_token_sha256"), "{err}");

        let mut raw = page(8).encode().expect("encode valid page");
        // prefix_token_sha256 occupies bytes 120..152 of the 152-byte common envelope.
        raw[120] ^= 0x01;
        let dec_err =
            Qwen4StatePage::decode(&raw).expect_err("wrong prefix_token_sha256 must fail decode");
        assert!(
            dec_err.to_string().contains("prefix_token_sha256"),
            "{dec_err}"
        );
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
        // 1. n_layers = u32::MAX (above MHSP_MAX_LAYERS_WITH_MTP = 65_535) must fail closed in
        //    header validation BEFORE any row-table allocation.
        let n_layers_off = HYBRID_ENVELOPE_BYTES + 4;
        bytes[n_layers_off..n_layers_off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        let err = Qwen4StatePage::decode(&bytes)
            .expect_err("a declared layer count above u16 capacity must fail closed");
        assert!(err.to_string().contains("exceeds maximum"), "{err}");

        // 2. n_layers = 10_000 (within u16 capacity, with n_qsa = 10_000, n_gdn = 0) in a tiny
        //    payload must fail closed on remaining-bytes row-table bound BEFORE allocation.
        let mut bytes2 = p.encode().expect("encode MHSP");
        bytes2[n_layers_off..n_layers_off + 4].copy_from_slice(&10_000u32.to_le_bytes());
        bytes2[n_layers_off + 4..n_layers_off + 8].copy_from_slice(&10_000u32.to_le_bytes());
        bytes2[n_layers_off + 8..n_layers_off + 12].copy_from_slice(&0u32.to_le_bytes());
        let err2 = Qwen4StatePage::decode(&bytes2)
            .expect_err("a declared row count larger than the payload must fail closed");
        assert!(err2.to_string().contains("rows"), "{err2}");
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
        // Forbidden presence bits for layer_type (GDN conv/state bits 0x0c on a QSA row).
        let mut p = page(8);
        p.layers[1].row.layer_type = LAYER_TYPE_QSA;
        let err = p
            .encode()
            .expect_err("QSA row carrying GDN presence bits must fail");
        assert!(err.to_string().contains("forbidden presence"), "{err}");

        // Two QSA rows where the header declares n_qsa == 1.
        let mut p = page(8);
        p.layers[1].row.layer_type = LAYER_TYPE_QSA;
        p.layers[1].row.presence = 0;
        p.layers[1].gdn = None;
        let err = p.encode().expect_err("QSA row count must match n_qsa");
        assert!(err.to_string().contains("QSA rows"), "{err}");

        // A header whose n_qsa + n_gdn != n_layers fails header validation immediately.
        let mut p = page(8);
        p.header.n_gdn = 2;
        let err = p.encode().expect_err("n_qsa + n_gdn != n_layers must fail");
        assert!(err.to_string().contains("n_qsa"), "{err}");

        // A valid header declaring 0 QSA / 2 GDN rows against a 1-QSA / 1-GDN table fails closed.
        let mut p = page(8);
        p.header.n_qsa = 0;
        p.header.n_gdn = 2;
        let err = p.encode().expect_err("row types must match n_qsa/n_gdn");
        assert!(err.to_string().contains("QSA rows"), "{err}");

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
        p.header.n_qsa = 2;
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

    #[test]
    fn qwen4_state_page_v3_multimodal_round_trip_and_fail_closed_validation() {
        let mut p = page(73);
        p.envelope.tmax = 4096;
        let digest = [0xABu8; HYBRID_FINGERPRINT_BYTES];
        let ext = MhspMultimodalExt {
            mrope_delta: -58,
            mrope_sec: [11, 11, 10],
            mm_flags: MHSP_MM_FLAG_HAS_MEDIA | MHSP_MM_FLAG_HAS_CANVAS_MROPE,
            next_image_idx: 1,
            media_digest: digest,
        };
        p.multimodal_ext = Some(ext);

        let v1_len = {
            let mut text_p = p.clone();
            text_p.multimodal_ext = None;
            text_p.encode().expect("v1 encode").len()
        };

        for quant in [
            HybridRecurrentQuant::Fp32,
            HybridRecurrentQuant::Int8Group32,
            HybridRecurrentQuant::Bf16,
        ] {
            let bytes = p.encode_v3(quant).expect("encode MHSP v3");
            if quant == HybridRecurrentQuant::Fp32 {
                // Exactly +44 bytes over v1 (272 vs 228 header).
                assert_eq!(bytes.len(), v1_len + MHSP_MM_EXT_BYTES);
            }
            // Verify raw wire offsets [228..272) match §2.4 byte-for-byte.
            assert_eq!(u16::from_le_bytes([bytes[4], bytes[5]]), 3);
            assert_eq!(
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                MHSP_V3_HEADER_BYTES
            );
            assert_eq!(
                i32::from_le_bytes([bytes[228], bytes[229], bytes[230], bytes[231]]),
                -58
            );
            assert_eq!(u16::from_le_bytes([bytes[232], bytes[233]]), 11);
            assert_eq!(u16::from_le_bytes([bytes[234], bytes[235]]), 11);
            assert_eq!(u16::from_le_bytes([bytes[236], bytes[237]]), 10);
            assert_eq!(bytes[238], 0x03);
            assert_eq!(bytes[239], 1);
            assert_eq!(&bytes[240..272], &digest);

            let dec = Qwen4StatePage::decode(&bytes).expect("decode MHSP v3");
            assert_eq!(dec.envelope.version, HYBRID_STATE_PAGE_VERSION_V3);
            assert_eq!(dec.envelope.header_bytes as usize, MHSP_V3_HEADER_BYTES);
            assert_eq!(dec.recurrent_quant().unwrap(), quant);
            assert_eq!(dec.multimodal_ext, Some(ext));
            assert_eq!(dec.tok_hist, p.tok_hist);
            if quant == HybridRecurrentQuant::Fp32 {
                assert_eq!(dec.encode().expect("re-encode v3 fp32"), bytes);
            }
        }

        // Negative fail-closed cases on raw v3 bytes and struct validation:
        let valid_v3 = p
            .encode_v3(HybridRecurrentQuant::Int8Group32)
            .expect("valid v3");

        // 1. Truncated v3 header (< 272 bytes) fails closed.
        assert!(Qwen4StatePage::decode(&valid_v3[..228]).is_err());
        assert!(Qwen4StatePage::decode(&valid_v3[..271]).is_err());

        // 2. Reserved mm_flags bits 2..=7 set -> fail closed.
        let mut bad_flags = valid_v3.clone();
        bad_flags[238] = 0x07;
        assert!(Qwen4StatePage::decode(&bad_flags).is_err());

        // 3. next_image_idx > 16 -> fail closed.
        let mut bad_idx_hi = valid_v3.clone();
        bad_idx_hi[239] = 17;
        assert!(Qwen4StatePage::decode(&bad_idx_hi).is_err());

        // 4. HAS_MEDIA set with next_image_idx == 0 -> fail closed.
        let mut bad_idx_zero = valid_v3.clone();
        bad_idx_zero[239] = 0;
        assert!(Qwen4StatePage::decode(&bad_idx_zero).is_err());

        // 5. HAS_MEDIA set with all-zero media_digest -> fail closed.
        let mut bad_zero_digest = valid_v3.clone();
        bad_zero_digest[240..272].fill(0);
        assert!(Qwen4StatePage::decode(&bad_zero_digest).is_err());

        // 6. HAS_MEDIA unset with non-zero media_digest or next_image_idx -> fail closed.
        let mut bad_no_media_digest = valid_v3.clone();
        bad_no_media_digest[238] = MHSP_MM_FLAG_HAS_CANVAS_MROPE;
        bad_no_media_digest[239] = 0;
        assert!(Qwen4StatePage::decode(&bad_no_media_digest).is_err());

        // 7. HAS_CANVAS_MROPE unset with non-zero mrope_delta or mrope_sec -> fail closed.
        let mut bad_no_mrope_delta = valid_v3.clone();
        bad_no_mrope_delta[238] = MHSP_MM_FLAG_HAS_MEDIA;
        assert!(Qwen4StatePage::decode(&bad_no_mrope_delta).is_err());

        // 8. mrope_delta < -n_pos (-74 < -73) or > tmax (4097 > 4096) -> fail closed.
        let mut bad_delta_lo = valid_v3.clone();
        bad_delta_lo[228..232].copy_from_slice(&(-74i32).to_le_bytes());
        assert!(Qwen4StatePage::decode(&bad_delta_lo).is_err());
        let mut bad_delta_hi = valid_v3.clone();
        bad_delta_hi[228..232].copy_from_slice(&(4097i32).to_le_bytes());
        assert!(Qwen4StatePage::decode(&bad_delta_hi).is_err());

        // 9. HAS_CANVAS_MROPE set with zero mrope_sec or rotary dims > head_dim -> fail closed.
        let mut bad_sec_zero = valid_v3.clone();
        bad_sec_zero[232..238].fill(0);
        assert!(Qwen4StatePage::decode(&bad_sec_zero).is_err());
        let mut bad_sec_wide = valid_v3.clone();
        bad_sec_wide[232..234].copy_from_slice(&33u16.to_le_bytes()); // 2*(33+11+10)=108 > 64
        assert!(Qwen4StatePage::decode(&bad_sec_wide).is_err());

        // 10. Valid v3 without HAS_CANVAS_MROPE (HAS_MEDIA only) succeeds when delta=0 & sec=[0,0,0].
        let mut media_only = valid_v3.clone();
        media_only[228..232].copy_from_slice(&0i32.to_le_bytes());
        media_only[232..238].fill(0);
        media_only[238] = MHSP_MM_FLAG_HAS_MEDIA;
        let dec_mo = Qwen4StatePage::decode(&media_only).expect("HAS_MEDIA only v3 valid");
        assert!(dec_mo.multimodal_ext.unwrap().has_media());
        assert!(!dec_mo.multimodal_ext.unwrap().has_canvas_mrope());

        // 11. encode_v3 fails closed when multimodal_ext is None.
        let mut text_only = page(8);
        text_only.multimodal_ext = None;
        assert!(text_only.encode_v3(HybridRecurrentQuant::Fp32).is_err());
    }
}
