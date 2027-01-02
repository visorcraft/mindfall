//! Cascade 3 `CHSP` v1 / v2 self-describing hybrid-state page codec.
//!
//! `v1` stores all recurrent state in FP32. `v2` applies disk-only quantization (`Int8Group32`
//! or `Bf16`) to the large Mamba-2 `ssm_state` matrices while keeping `conv_state`, attention
//! KV, and `last_hidden` exact, restoring `ssm_state` back to FP32 once on decode.
//!
//! Header order and payload order follow the recorded wire format exactly. Every length is
//! checked before a copy; no untrusted byte can panic this module.

use crate::error::{MindfallError, Result};
use crate::hybrid_state_page::{
    checked_byte_len, detect_hybrid_family, push_f32_slice, push_recurrent_state,
    split_header_payload, HybridEnvelope, HybridFamily, HybridPageBudgetGeometry, HybridReader,
    HybridRecurrentQuant, HYBRID_ENVELOPE_BYTES, MAX_HYBRID_PAGE_BYTES,
};

/// `kv_type` 0: FP16 attention KV.
pub const CHSP_KV_TYPE_F16: u8 = 0;
/// `kv_type` 1: Q8_0 attention KV (one FP16 scale plus 32 int8 values per block).
pub const CHSP_KV_TYPE_Q8_0: u8 = 1;
/// `kv_type` 2: FP32 attention KV, which this codec rejects.
pub const CHSP_KV_TYPE_F32_REJECTED: u8 = 2;
/// Fixed part of the CHSP family header (13 `u32` geometry fields plus 6 trailing bytes).
pub const CHSP_FIXED_HEADER_BYTES: usize = 58;
/// Maximum Mamba-2 or attention layer count (prevents metadata allocation amplification).
pub const CHSP_MAX_LAYERS: u32 = 65_536;

/// Attention KV element layout recorded in a CHSP page.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CascadeKvType {
    F16,
    Q8_0,
}

impl CascadeKvType {
    /// Decode `kv_type`; only `0` and `1` are accepted.
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            CHSP_KV_TYPE_F16 => Ok(Self::F16),
            CHSP_KV_TYPE_Q8_0 => Ok(Self::Q8_0),
            CHSP_KV_TYPE_F32_REJECTED => Err(MindfallError::Validation(
                "CHSP kv_type 2 (F32) is rejected; served Cascade KV is F16 or Q8_0".into(),
            )),
            other => Err(MindfallError::Validation(format!(
                "unknown CHSP kv_type {other}"
            ))),
        }
    }

    /// Wire `kv_type` value.
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::F16 => CHSP_KV_TYPE_F16,
            Self::Q8_0 => CHSP_KV_TYPE_Q8_0,
        }
    }

    /// Manifest `dtype` / `quantization` label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
        }
    }

    /// Bytes per attention head row. Q8_0 requires `head_dim % 32 == 0`.
    pub fn head_bytes(self, head_dim: u32) -> Result<usize> {
        let hd = head_dim as u64;
        match self {
            Self::F16 => checked_byte_len(&[hd, 2], "CHSP F16 head bytes"),
            Self::Q8_0 => {
                if !head_dim.is_multiple_of(32) {
                    return Err(MindfallError::Validation(format!(
                        "CHSP Q8_0 head_dim ({head_dim}) must be a multiple of 32"
                    )));
                }
                checked_byte_len(&[hd / 32, 34], "CHSP Q8_0 head bytes")
            }
        }
    }
}

/// Variable-length CHSP family header that follows the common envelope.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeHeader {
    pub hidden: u32,
    pub n_mamba: u32,
    pub n_attn: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub rope_dim: u32,
    pub ssm_conv_kernel: u32,
    pub ssm_inner_size: u32,
    pub ssm_n_groups: u32,
    pub ssm_state_size: u32,
    pub ssm_n_heads: u32,
    pub ssm_head_dim: u32,
    pub kv_type: CascadeKvType,
    pub last_hidden_valid: u8,
    pub position_contract: Vec<u8>,
    pub layer_pattern: Vec<u8>,
}

impl CascadeHeader {
    /// `conv_dim = ssm_inner_size + 2 * ssm_n_groups * ssm_state_size`.
    pub fn conv_dim(&self) -> Result<u64> {
        let groups = (self.ssm_n_groups as u64)
            .checked_mul(self.ssm_state_size as u64)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| MindfallError::Validation("CHSP conv_dim overflow".into()))?;
        (self.ssm_inner_size as u64)
            .checked_add(groups)
            .ok_or_else(|| MindfallError::Validation("CHSP conv_dim overflow".into()))
    }

    /// FP32 element count of one Mamba layer's conv state.
    pub fn conv_elements(&self) -> Result<usize> {
        if self.ssm_conv_kernel == 0 {
            return Err(MindfallError::Validation(
                "CHSP ssm_conv_kernel must be >= 1".into(),
            ));
        }
        checked_byte_len(
            &[(self.ssm_conv_kernel - 1) as u64, self.conv_dim()?],
            "CHSP conv elements",
        )
    }

    /// FP32 element count of one Mamba layer's SSM state.
    pub fn ssm_elements(&self) -> Result<usize> {
        checked_byte_len(
            &[
                self.ssm_n_heads as u64,
                self.ssm_head_dim as u64,
                self.ssm_state_size as u64,
            ],
            "CHSP SSM elements",
        )
    }

    /// Byte length of one attention K (or V) tensor on the wire.
    pub fn attn_tensor_bytes(&self, n_pos: u32) -> Result<usize> {
        checked_byte_len(
            &[
                n_pos as u64,
                self.n_kv_heads as u64,
                self.kv_type.head_bytes(self.head_dim)? as u64,
            ],
            "CHSP attention tensor bytes",
        )
    }

    /// Expanded FP32 byte length of one attention K (or V) tensor when materialized.
    pub fn attn_f32_tensor_bytes(&self, n_pos: u32) -> Result<usize> {
        checked_byte_len(
            &[
                n_pos as u64,
                self.n_kv_heads as u64,
                self.head_dim as u64,
                4,
            ],
            "CHSP materialized FP32 attention tensor bytes",
        )
    }

    fn expanded_fp32_linear_parts(&self) -> Result<(u64, u64)> {
        self.validate()?;
        let header_bytes = (HYBRID_ENVELOPE_BYTES as u64)
            .checked_add(self.encoded_len()? as u64)
            .ok_or_else(|| MindfallError::Validation("CHSP header size overflow".into()))?;
        let conv_el = self.conv_elements()? as u64;
        let ssm_el = self.ssm_elements()? as u64;
        let mamba_per_layer = conv_el
            .checked_add(ssm_el)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| MindfallError::Validation("CHSP mamba FP32 size overflow".into()))?;
        let mamba_total = (self.n_mamba as u64)
            .checked_mul(mamba_per_layer)
            .ok_or_else(|| MindfallError::Validation("CHSP total mamba FP32 overflow".into()))?;
        let last_hidden = (self.hidden as u64)
            .checked_mul(4)
            .ok_or_else(|| MindfallError::Validation("CHSP last_hidden overflow".into()))?;
        let fixed = header_bytes
            .checked_add(mamba_total)
            .and_then(|v| v.checked_add(last_hidden))
            .ok_or_else(|| MindfallError::Validation("CHSP fixed FP32 size overflow".into()))?;
        let per_tok = (self.n_attn as u64)
            .checked_mul(2)
            .and_then(|v| v.checked_mul(self.n_kv_heads as u64))
            .and_then(|v| v.checked_mul(self.head_dim as u64))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| MindfallError::Validation("CHSP per-token FP32 overflow".into()))?;
        Ok((fixed, per_tok))
    }

    /// Derive exact linear expanded-FP32 budget geometry `(fixed_expanded_bytes,
    /// expanded_bytes_per_token)` from this `CascadeHeader` so callers can bound hybrid prefix
    /// packing strictly inside `MAX_HYBRID_PAGE_BYTES` for any `n_attn` / `n_kv_heads` / `head_dim`.
    pub fn expanded_budget_geometry(&self) -> Result<HybridPageBudgetGeometry> {
        let (fixed, per_tok) = self.expanded_fp32_linear_parts()?;
        let geom = HybridPageBudgetGeometry {
            fixed_expanded_bytes: fixed,
            expanded_bytes_per_token: per_tok,
        };
        geom.validate()?;
        Ok(geom)
    }

    /// Exact materialized FP32 byte length of a `CHSP` page at `n_pos` tokens (supports both
    /// pure-Mamba `n_attn == 0` and hybrid `n_attn > 0` topologies).
    pub fn expanded_fp32_bytes(&self, n_pos: u32) -> Result<u64> {
        let (fixed, per_tok) = self.expanded_fp32_linear_parts()?;
        let variable = (n_pos as u64).checked_mul(per_tok).ok_or_else(|| {
            MindfallError::Validation("CHSP expanded FP32 variable overflow".into())
        })?;
        fixed
            .checked_add(variable)
            .ok_or_else(|| MindfallError::Validation("CHSP expanded FP32 size overflow".into()))
    }

    /// Serialized family-header byte length.
    pub fn encoded_len(&self) -> Result<usize> {
        let variable = self
            .position_contract
            .len()
            .checked_add(self.layer_pattern.len())
            .ok_or_else(|| MindfallError::Validation("CHSP header length overflow".into()))?;
        if self.position_contract.len() > u16::MAX as usize
            || self.layer_pattern.len() > u16::MAX as usize
        {
            return Err(MindfallError::Validation(
                "CHSP position contract / layer pattern exceeds the u16 length field".into(),
            ));
        }
        CHSP_FIXED_HEADER_BYTES
            .checked_add(variable)
            .ok_or_else(|| MindfallError::Validation("CHSP header length overflow".into()))
    }

    /// Validate geometry, `kv_type`, layer bounds, SSM dimensions, and `last_hidden_valid`.
    pub fn validate(&self) -> Result<()> {
        if self.last_hidden_valid != 1 {
            return Err(MindfallError::Validation(format!(
                "CHSP last_hidden_valid must be 1 (got {})",
                self.last_hidden_valid
            )));
        }
        if self.hidden == 0 || self.head_dim == 0 || self.n_kv_heads == 0 {
            return Err(MindfallError::Validation(
                "CHSP hidden, head_dim, and n_kv_heads must be >= 1".into(),
            ));
        }
        if self.n_mamba > CHSP_MAX_LAYERS || self.n_attn > CHSP_MAX_LAYERS {
            return Err(MindfallError::Validation(format!(
                "CHSP layer counts (n_mamba={}, n_attn={}) exceed limit {CHSP_MAX_LAYERS}",
                self.n_mamba, self.n_attn
            )));
        }
        if self.rope_dim != 0 && (!self.rope_dim.is_multiple_of(2) || self.rope_dim > self.head_dim)
        {
            return Err(MindfallError::Validation(format!(
                "CHSP non-zero rope_dim ({}) must be even and <= head_dim ({})",
                self.rope_dim, self.head_dim
            )));
        }
        if self.n_mamba > 0 {
            if self.ssm_conv_kernel == 0
                || self.ssm_inner_size == 0
                || self.ssm_n_groups == 0
                || self.ssm_state_size == 0
                || self.ssm_n_heads == 0
                || self.ssm_head_dim == 0
            {
                return Err(MindfallError::Validation(
                    "CHSP with n_mamba > 0 requires ssm_conv_kernel, ssm_inner_size, ssm_n_groups, ssm_state_size, ssm_n_heads, and ssm_head_dim >= 1"
                        .into(),
                ));
            }
            let expected_inner = (self.ssm_n_heads as u64)
                .checked_mul(self.ssm_head_dim as u64)
                .ok_or_else(|| {
                    MindfallError::Validation("CHSP ssm_n_heads * ssm_head_dim overflow".into())
                })?;
            if self.ssm_inner_size as u64 != expected_inner {
                return Err(MindfallError::Validation(format!(
                    "CHSP ssm_inner_size ({}) != ssm_n_heads * ssm_head_dim ({expected_inner})",
                    self.ssm_inner_size
                )));
            }
        }
        for &b in &self.position_contract {
            if !(0x20..=0x7E).contains(&b) {
                return Err(MindfallError::Validation(format!(
                    "CHSP position_contract contains non-printable/non-ASCII byte 0x{b:02x}"
                )));
            }
        }
        if !self.layer_pattern.is_empty() {
            let mut pat_mamba = 0u32;
            let mut pat_attn = 0u32;
            for &b in &self.layer_pattern {
                match b {
                    b'M' => pat_mamba = pat_mamba.saturating_add(1),
                    b'A' | b'*' => pat_attn = pat_attn.saturating_add(1),
                    b'E' | b'-' => {}
                    other => {
                        return Err(MindfallError::Validation(format!(
                            "CHSP layer_pattern contains unsupported byte 0x{other:02x}"
                        )));
                    }
                }
            }
            if pat_mamba != self.n_mamba || pat_attn != self.n_attn {
                return Err(MindfallError::Validation(format!(
                    "CHSP layer_pattern declares ({pat_mamba} Mamba, {pat_attn} Attn) != header ({}, {})",
                    self.n_mamba, self.n_attn
                )));
            }
        }
        self.kv_type.head_bytes(self.head_dim)?;
        self.conv_elements()?;
        self.ssm_elements()?;
        self.encoded_len()?;
        Ok(())
    }

    fn encode_into(&self, out: &mut Vec<u8>) -> Result<()> {
        self.validate()?;
        for v in [
            self.hidden,
            self.n_mamba,
            self.n_attn,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.rope_dim,
            self.ssm_conv_kernel,
            self.ssm_inner_size,
            self.ssm_n_groups,
            self.ssm_state_size,
            self.ssm_n_heads,
            self.ssm_head_dim,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.push(self.kv_type.as_u8());
        out.push(self.last_hidden_valid);
        out.extend_from_slice(&(self.position_contract.len() as u16).to_le_bytes());
        out.extend_from_slice(&(self.layer_pattern.len() as u16).to_le_bytes());
        out.extend_from_slice(&self.position_contract);
        out.extend_from_slice(&self.layer_pattern);
        Ok(())
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self> {
        let mut r = HybridReader::new(bytes);
        let mut u32s = [0u32; 13];
        for (idx, slot) in u32s.iter_mut().enumerate() {
            *slot = r.u32(&format!("CHSP geometry field {idx}"))?;
        }
        let kv_type = CascadeKvType::from_u8(r.u8("CHSP kv_type")?)?;
        let last_hidden_valid = r.u8("CHSP last_hidden_valid")?;
        let contract_len = r.u16("CHSP position_contract_len")? as usize;
        let pattern_len = r.u16("CHSP layer_pattern_len")? as usize;
        let position_contract = r.take(contract_len, "CHSP position contract")?.to_vec();
        let layer_pattern = r.take(pattern_len, "CHSP layer pattern")?.to_vec();
        r.expect_end("CHSP family header")?;
        let header = Self {
            hidden: u32s[0],
            n_mamba: u32s[1],
            n_attn: u32s[2],
            n_heads: u32s[3],
            n_kv_heads: u32s[4],
            head_dim: u32s[5],
            rope_dim: u32s[6],
            ssm_conv_kernel: u32s[7],
            ssm_inner_size: u32s[8],
            ssm_n_groups: u32s[9],
            ssm_state_size: u32s[10],
            ssm_n_heads: u32s[11],
            ssm_head_dim: u32s[12],
            kv_type,
            last_hidden_valid,
            position_contract,
            layer_pattern,
        };
        header.validate()?;
        Ok(header)
    }
}

/// One Mamba layer's conv and SSM state (both FP32).
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeMambaLayer {
    pub conv_state: Vec<f32>,
    pub ssm_state: Vec<f32>,
}

/// One attention layer's K then V bytes in the recorded `kv_type`.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeAttnLayer {
    pub k_bytes: Vec<u8>,
    pub v_bytes: Vec<u8>,
}

/// A complete, validated `CHSP` v1/v2 page (always materialized with FP32 recurrent state).
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeStatePage {
    pub envelope: HybridEnvelope,
    pub header: CascadeHeader,
    pub mamba_layers: Vec<CascadeMambaLayer>,
    pub attn_layers: Vec<CascadeAttnLayer>,
    pub last_hidden: Vec<f32>,
}

impl CascadeStatePage {
    /// Recurrent-state disk layout recorded in this page's envelope.
    pub fn recurrent_quant(&self) -> Result<HybridRecurrentQuant> {
        self.envelope.recurrent_quant()
    }

    /// Validate every cross-field invariant of this page.
    pub fn validate(&self) -> Result<()> {
        self.envelope.validate()?;
        if self.envelope.family()? != HybridFamily::Cascade {
            return Err(MindfallError::Validation(
                "CHSP page envelope magic is not CHSP".into(),
            ));
        }
        self.header.validate()?;
        if self.mamba_layers.len() != self.header.n_mamba as usize {
            return Err(MindfallError::Validation(format!(
                "CHSP mamba layer count {} != n_mamba {}",
                self.mamba_layers.len(),
                self.header.n_mamba
            )));
        }
        if self.attn_layers.len() != self.header.n_attn as usize {
            return Err(MindfallError::Validation(format!(
                "CHSP attention layer count {} != n_attn {}",
                self.attn_layers.len(),
                self.header.n_attn
            )));
        }
        let conv_el = self.header.conv_elements()?;
        let ssm_el = self.header.ssm_elements()?;
        for (idx, layer) in self.mamba_layers.iter().enumerate() {
            if layer.conv_state.len() != conv_el {
                return Err(MindfallError::Validation(format!(
                    "CHSP mamba layer {idx} conv length {} != {conv_el}",
                    layer.conv_state.len()
                )));
            }
            if layer.ssm_state.len() != ssm_el {
                return Err(MindfallError::Validation(format!(
                    "CHSP mamba layer {idx} ssm length {} != {ssm_el}",
                    layer.ssm_state.len()
                )));
            }
        }
        let tensor_bytes = self.header.attn_tensor_bytes(self.envelope.n_pos)?;
        for (idx, layer) in self.attn_layers.iter().enumerate() {
            if layer.k_bytes.len() != tensor_bytes || layer.v_bytes.len() != tensor_bytes {
                return Err(MindfallError::Validation(format!(
                    "CHSP attention layer {idx} K/V length ({}/{}) != {tensor_bytes}",
                    layer.k_bytes.len(),
                    layer.v_bytes.len()
                )));
            }
        }
        if self.last_hidden.len() != self.header.hidden as usize {
            return Err(MindfallError::Validation(format!(
                "CHSP last_hidden length {} != hidden {}",
                self.last_hidden.len(),
                self.header.hidden
            )));
        }
        Ok(())
    }

    /// Serialize this page as `CHSP` v1 (FP32 recurrent state); round-trips bit-identically
    /// through `decode`.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.encode_with_quant(HybridRecurrentQuant::Fp32)
    }

    /// Serialize this page as `CHSP` v1 (`Fp32`) or `CHSP` v2 (`Int8Group32` / `Bf16`),
    /// quantizing ONLY the Mamba-2 `ssm_state` matrices on disk.
    pub fn encode_with_quant(&self, quant: HybridRecurrentQuant) -> Result<Vec<u8>> {
        self.validate()?;
        let mut family_header = Vec::with_capacity(self.header.encoded_len()?);
        self.header.encode_into(&mut family_header)?;

        let header_bytes = HYBRID_ENVELOPE_BYTES
            .checked_add(family_header.len())
            .ok_or_else(|| MindfallError::Validation("CHSP header size overflow".into()))?;

        // Pre-validate BOTH aggregate wire size AND expanded FP32 ceiling BEFORE allocating
        // payload buffers so compressed attention KV or recurrent v2 state cannot exceed
        // MAX_HYBRID_PAGE_BYTES when materialized to FP32 on load (matching mongrelkv & llama.cpp).
        let conv_el = self.header.conv_elements()?;
        let ssm_el = self.header.ssm_elements()?;
        let conv_bytes = checked_byte_len(&[conv_el as u64, 4], "CHSP conv bytes")?;
        let ssm_bytes = quant.encoded_byte_len(ssm_el, "CHSP SSM state bytes")?;
        let mamba_layer_wire = conv_bytes
            .checked_add(ssm_bytes)
            .ok_or_else(|| MindfallError::Validation("CHSP mamba wire overflow".into()))?;
        let total_mamba_wire = checked_byte_len(
            &[self.header.n_mamba as u64, mamba_layer_wire as u64],
            "CHSP total mamba wire",
        )?;
        let total_attn_wire = checked_byte_len(
            &[
                self.header.n_attn as u64,
                2,
                self.header.attn_tensor_bytes(self.envelope.n_pos)? as u64,
            ],
            "CHSP total attn wire",
        )?;
        let expanded_last = checked_byte_len(&[self.header.hidden as u64, 4], "CHSP last_hidden")?;
        let payload_len = total_mamba_wire
            .checked_add(total_attn_wire)
            .and_then(|v| v.checked_add(expanded_last))
            .ok_or_else(|| MindfallError::Validation("CHSP payload size overflow".into()))?;
        let total = header_bytes
            .checked_add(payload_len)
            .ok_or_else(|| MindfallError::Validation("CHSP page size overflow".into()))?;
        if total > MAX_HYBRID_PAGE_BYTES {
            return Err(MindfallError::Validation(format!(
                "CHSP page {total} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
            )));
        }

        let expanded_mamba_layer = checked_byte_len(
            &[
                (conv_el as u64).checked_add(ssm_el as u64).ok_or_else(|| {
                    MindfallError::Validation("CHSP expanded mamba element count overflow".into())
                })?,
                4,
            ],
            "CHSP expanded FP32 mamba layer",
        )?;
        let expanded_mamba = checked_byte_len(
            &[self.header.n_mamba as u64, expanded_mamba_layer as u64],
            "CHSP expanded FP32 mamba bytes",
        )?;
        let expanded_attn = checked_byte_len(
            &[
                self.header.n_attn as u64,
                2,
                self.header.attn_f32_tensor_bytes(self.envelope.n_pos)? as u64,
            ],
            "CHSP materialized FP32 attn bytes",
        )?;
        let expanded_total = header_bytes
            .checked_add(expanded_mamba)
            .and_then(|v| v.checked_add(expanded_attn))
            .and_then(|v| v.checked_add(expanded_last))
            .ok_or_else(|| MindfallError::Validation("CHSP expanded FP32 size overflow".into()))?;
        if expanded_total > MAX_HYBRID_PAGE_BYTES {
            return Err(MindfallError::Validation(format!(
                "CHSP expanded FP32 size {expanded_total} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
            )));
        }

        let mut payload = Vec::with_capacity(payload_len);
        for layer in &self.mamba_layers {
            push_f32_slice(&mut payload, &layer.conv_state, "CHSP conv state")?;
            push_recurrent_state(&mut payload, &layer.ssm_state, quant, "CHSP SSM state")?;
        }
        for layer in &self.attn_layers {
            payload.extend_from_slice(&layer.k_bytes);
            payload.extend_from_slice(&layer.v_bytes);
        }
        push_f32_slice(&mut payload, &self.last_hidden, "CHSP last_hidden")?;
        let mut env = self.envelope;
        env.magic = crate::hybrid_state_page::CHSP_MAGIC;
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

    /// Validate the complete wire structure of a `CHSP` v1 or v2 page (envelope, family header,
    /// exact wire payload length, and materialized FP32 byte ceiling) in `O(1)` without
    /// allocating layer payload vectors.
    pub fn validate_wire_structure(bytes: &[u8]) -> Result<(HybridEnvelope, u64)> {
        let family = detect_hybrid_family(bytes)?;
        if family != HybridFamily::Cascade {
            return Err(MindfallError::Validation(format!(
                "expected a CHSP page, got {} magic",
                family.as_str()
            )));
        }
        let envelope = HybridEnvelope::decode(bytes)?;
        let recurrent_quant = envelope.recurrent_quant()?;
        let (header_bytes, payload_bytes) = split_header_payload(bytes, &envelope)?;
        let header = CascadeHeader::decode(header_bytes)?;

        let conv_el = header.conv_elements()?;
        let ssm_el = header.ssm_elements()?;
        let tensor_bytes = header.attn_tensor_bytes(envelope.n_pos)?;
        let conv_bytes = checked_byte_len(&[conv_el as u64, 4], "CHSP conv bytes")?;
        let ssm_bytes = recurrent_quant.encoded_byte_len(ssm_el, "CHSP SSM state bytes")?;
        let mamba_layer_bytes = conv_bytes
            .checked_add(ssm_bytes)
            .ok_or_else(|| MindfallError::Validation("CHSP mamba layer byte overflow".into()))?;
        let total_mamba_bytes = checked_byte_len(
            &[header.n_mamba as u64, mamba_layer_bytes as u64],
            "CHSP total mamba payload bytes",
        )?;
        let total_attn_bytes = checked_byte_len(
            &[header.n_attn as u64, 2, tensor_bytes as u64],
            "CHSP total attention payload bytes",
        )?;
        let last_hidden_bytes =
            checked_byte_len(&[header.hidden as u64, 4], "CHSP last_hidden bytes")?;
        let expected_payload_bytes = total_mamba_bytes
            .checked_add(total_attn_bytes)
            .and_then(|v| v.checked_add(last_hidden_bytes))
            .ok_or_else(|| MindfallError::Validation("CHSP total payload size overflow".into()))?;
        if expected_payload_bytes != payload_bytes.len() {
            return Err(MindfallError::Validation(format!(
                "CHSP payload length {} does not match header geometry ({expected_payload_bytes} bytes expected)",
                payload_bytes.len()
            )));
        }
        let expanded_mamba_layer = checked_byte_len(
            &[
                (conv_el as u64).checked_add(ssm_el as u64).ok_or_else(|| {
                    MindfallError::Validation("CHSP expanded mamba element count overflow".into())
                })?,
                4,
            ],
            "CHSP expanded FP32 mamba layer",
        )?;
        let expanded_attn_bytes = checked_byte_len(
            &[
                header.n_attn as u64,
                2,
                header.attn_f32_tensor_bytes(envelope.n_pos)? as u64,
            ],
            "CHSP materialized FP32 attention payload",
        )?;
        let expanded_total = (envelope.header_bytes as usize)
            .checked_add(checked_byte_len(
                &[header.n_mamba as u64, expanded_mamba_layer as u64],
                "CHSP expanded FP32 mamba payload",
            )?)
            .and_then(|v| v.checked_add(expanded_attn_bytes))
            .and_then(|v| v.checked_add(last_hidden_bytes))
            .ok_or_else(|| MindfallError::Validation("CHSP expanded FP32 size overflow".into()))?;
        if expanded_total > MAX_HYBRID_PAGE_BYTES {
            return Err(MindfallError::Validation(format!(
                "CHSP expanded FP32 size {expanded_total} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
            )));
        }
        // Allocation-free full payload scan matching `decode()` finiteness and quant invariants.
        let mut r = HybridReader::new(payload_bytes);
        for idx in 0..header.n_mamba {
            r.validate_f32_slice(conv_el, &format!("CHSP mamba layer {idx} conv"))?;
            r.validate_recurrent_state(
                ssm_el,
                recurrent_quant,
                &format!("CHSP mamba layer {idx} ssm"),
            )?;
        }
        for idx in 0..header.n_attn {
            let _ = r.take(tensor_bytes, &format!("CHSP attention layer {idx} K"))?;
            let _ = r.take(tensor_bytes, &format!("CHSP attention layer {idx} V"))?;
        }
        r.validate_f32_slice(header.hidden as usize, "CHSP last_hidden")?;
        r.expect_end("CHSP payload")?;
        Ok((envelope, expanded_total as u64))
    }

    /// Decode and validate a `CHSP` v1 or v2 page, restoring any v2 quantized `ssm_state` back
    /// to FP32 once on load. Any foreign magic fails closed.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let family = detect_hybrid_family(bytes)?;
        if family != HybridFamily::Cascade {
            return Err(MindfallError::Validation(format!(
                "expected a CHSP page, got {} magic",
                family.as_str()
            )));
        }
        let envelope = HybridEnvelope::decode(bytes)?;
        let recurrent_quant = envelope.recurrent_quant()?;
        let (header_bytes, payload_bytes) = split_header_payload(bytes, &envelope)?;
        let header = CascadeHeader::decode(header_bytes)?;

        let conv_el = header.conv_elements()?;
        let ssm_el = header.ssm_elements()?;
        let tensor_bytes = header.attn_tensor_bytes(envelope.n_pos)?;
        // P1-11 + decompression-bomb guard: validate exact wire payload size AND expanded FP32 v1
        // ceiling BEFORE allocating layer vectors so a crafted v2 page can never OOM on restore.
        let conv_bytes = checked_byte_len(&[conv_el as u64, 4], "CHSP conv bytes")?;
        let ssm_bytes = recurrent_quant.encoded_byte_len(ssm_el, "CHSP SSM state bytes")?;
        let mamba_layer_bytes = conv_bytes
            .checked_add(ssm_bytes)
            .ok_or_else(|| MindfallError::Validation("CHSP mamba layer byte overflow".into()))?;
        let total_mamba_bytes = checked_byte_len(
            &[header.n_mamba as u64, mamba_layer_bytes as u64],
            "CHSP total mamba payload bytes",
        )?;
        let total_attn_bytes = checked_byte_len(
            &[header.n_attn as u64, 2, tensor_bytes as u64],
            "CHSP total attention payload bytes",
        )?;
        let last_hidden_bytes =
            checked_byte_len(&[header.hidden as u64, 4], "CHSP last_hidden bytes")?;
        let expected_payload_bytes = total_mamba_bytes
            .checked_add(total_attn_bytes)
            .and_then(|v| v.checked_add(last_hidden_bytes))
            .ok_or_else(|| MindfallError::Validation("CHSP total payload size overflow".into()))?;
        if expected_payload_bytes != payload_bytes.len() {
            return Err(MindfallError::Validation(format!(
                "CHSP payload length {} does not match header geometry ({expected_payload_bytes} bytes expected)",
                payload_bytes.len()
            )));
        }
        let expanded_mamba_layer = checked_byte_len(
            &[
                (conv_el as u64).checked_add(ssm_el as u64).ok_or_else(|| {
                    MindfallError::Validation("CHSP expanded mamba element count overflow".into())
                })?,
                4,
            ],
            "CHSP expanded FP32 mamba layer",
        )?;
        let expanded_attn_bytes = checked_byte_len(
            &[
                header.n_attn as u64,
                2,
                header.attn_f32_tensor_bytes(envelope.n_pos)? as u64,
            ],
            "CHSP materialized FP32 attention payload",
        )?;
        let expanded_total = (envelope.header_bytes as usize)
            .checked_add(checked_byte_len(
                &[header.n_mamba as u64, expanded_mamba_layer as u64],
                "CHSP expanded FP32 mamba payload",
            )?)
            .and_then(|v| v.checked_add(expanded_attn_bytes))
            .and_then(|v| v.checked_add(last_hidden_bytes))
            .ok_or_else(|| MindfallError::Validation("CHSP expanded FP32 size overflow".into()))?;
        if expanded_total > MAX_HYBRID_PAGE_BYTES {
            return Err(MindfallError::Validation(format!(
                "CHSP expanded FP32 size {expanded_total} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
            )));
        }
        let mut r = HybridReader::new(payload_bytes);
        let mut mamba_layers = Vec::new();
        mamba_layers
            .try_reserve_exact(header.n_mamba as usize)
            .map_err(|e| {
                MindfallError::Validation(format!("CHSP mamba layer allocation failed: {e}"))
            })?;
        for idx in 0..header.n_mamba {
            let conv_state = r.f32_vec(conv_el, &format!("CHSP mamba layer {idx} conv"))?;
            let ssm_state = r.recurrent_state_vec(
                ssm_el,
                recurrent_quant,
                &format!("CHSP mamba layer {idx} ssm"),
            )?;
            mamba_layers.push(CascadeMambaLayer {
                conv_state,
                ssm_state,
            });
        }
        let mut attn_layers = Vec::new();
        attn_layers
            .try_reserve_exact(header.n_attn as usize)
            .map_err(|e| {
                MindfallError::Validation(format!("CHSP attention layer allocation failed: {e}"))
            })?;
        for idx in 0..header.n_attn {
            let k_bytes = r
                .take(tensor_bytes, &format!("CHSP attention layer {idx} K"))?
                .to_vec();
            let v_bytes = r
                .take(tensor_bytes, &format!("CHSP attention layer {idx} V"))?
                .to_vec();
            attn_layers.push(CascadeAttnLayer { k_bytes, v_bytes });
        }
        let last_hidden = r.f32_vec(header.hidden as usize, "CHSP last_hidden")?;
        r.expect_end("CHSP payload")?;

        let page = Self {
            envelope,
            header,
            mamba_layers,
            attn_layers,
            last_hidden,
        };
        page.validate()?;
        Ok(page)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hybrid_state_page::{HYBRID_FINGERPRINT_BYTES, MAX_HYBRID_PAGE_BYTES};

    fn fp(seed: u8) -> [u8; HYBRID_FINGERPRINT_BYTES] {
        [seed; HYBRID_FINGERPRINT_BYTES]
    }

    fn header(kv_type: CascadeKvType, head_dim: u32) -> CascadeHeader {
        CascadeHeader {
            hidden: 8,
            n_mamba: 2,
            n_attn: 1,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim,
            rope_dim: 32,
            ssm_conv_kernel: 3,
            ssm_inner_size: 4,
            ssm_n_groups: 1,
            ssm_state_size: 2,
            ssm_n_heads: 2,
            ssm_head_dim: 2,
            kv_type,
            last_hidden_valid: 1,
            position_contract: b"engine_post_rope".to_vec(),
            layer_pattern: b"MMA".to_vec(),
        }
    }

    fn page(kv_type: CascadeKvType, head_dim: u32, n_pos: u32) -> CascadeStatePage {
        let h = header(kv_type, head_dim);
        let conv_el = h.conv_elements().expect("conv elements");
        let ssm_el = h.ssm_elements().expect("ssm elements");
        let tensor = h.attn_tensor_bytes(n_pos).expect("tensor bytes");
        CascadeStatePage {
            envelope: HybridEnvelope::new(
                HybridFamily::Cascade,
                n_pos,
                64,
                fp(1),
                fp(2),
                fp(3),
                fp(4),
            ),
            mamba_layers: (0..h.n_mamba)
                .map(|i| CascadeMambaLayer {
                    conv_state: (0..conv_el).map(|v| v as f32 + i as f32).collect(),
                    ssm_state: (0..ssm_el).map(|v| -(v as f32)).collect(),
                })
                .collect(),
            attn_layers: (0..h.n_attn)
                .map(|_| CascadeAttnLayer {
                    k_bytes: vec![0x11; tensor],
                    v_bytes: vec![0x22; tensor],
                })
                .collect(),
            last_hidden: vec![0.5; h.hidden as usize],
            header: h,
        }
    }

    #[test]
    fn cascade_state_page_round_trips_bit_identical() {
        for (kv, hd) in [(CascadeKvType::F16, 64), (CascadeKvType::Q8_0, 64)] {
            let p = page(kv, hd, 4);
            let bytes = p.encode().expect("encode CHSP");
            let decoded = CascadeStatePage::decode(&bytes).expect("decode CHSP");
            let mut expected = p.clone();
            expected.envelope = decoded.envelope;
            assert_eq!(decoded, expected);
            assert_eq!(decoded.encode().expect("re-encode"), bytes);
            assert_eq!(decoded.header.kv_type, kv);
        }
    }

    #[test]
    fn cascade_state_page_derived_lengths_match_plan() {
        let h = header(CascadeKvType::F16, 64);
        assert_eq!(h.conv_dim().expect("conv_dim"), 4 + 2 * 2);
        assert_eq!(h.conv_elements().expect("conv"), 2 * 8);
        assert_eq!(h.ssm_elements().expect("ssm"), 2 * 2 * 2);
        assert_eq!(h.attn_tensor_bytes(4).expect("attn"), 4 * 2 * 128);
        assert_eq!(
            CascadeKvType::Q8_0.head_bytes(64).expect("q8"),
            (64 / 32) * 34
        );
    }

    #[test]
    fn cascade_state_page_rejects_f32_kv_type_and_bad_q8_head_dim() {
        let err = CascadeKvType::from_u8(CHSP_KV_TYPE_F32_REJECTED)
            .expect_err("kv_type 2 must be rejected");
        assert!(err.to_string().contains("F32"), "{err}");
        assert!(CascadeKvType::from_u8(7).is_err());

        let mut p = page(CascadeKvType::F16, 48, 4);
        p.header.kv_type = CascadeKvType::Q8_0;
        let err = p.validate().expect_err("Q8_0 head_dim 48 must fail");
        assert!(err.to_string().contains("multiple of 32"), "{err}");
    }

    #[test]
    fn cascade_state_page_rejects_missing_last_hidden_and_over_tmax() {
        let mut p = page(CascadeKvType::F16, 64, 4);
        p.header.last_hidden_valid = 0;
        assert!(p.encode().is_err(), "last_hidden_valid must be 1");

        let mut p = page(CascadeKvType::F16, 64, 4);
        p.envelope.tmax = 3;
        let err = p.encode().expect_err("n_pos > tmax must fail");
        assert!(err.to_string().contains("exceeds tmax"), "{err}");
    }

    #[test]
    fn cascade_state_page_rejects_non_finite_and_truncation() {
        let mut p = page(CascadeKvType::F16, 64, 4);
        p.last_hidden[0] = f32::INFINITY;
        assert!(p.encode().is_err(), "non-finite FP32 must fail closed");

        let p = page(CascadeKvType::F16, 64, 4);
        let bytes = p.encode().expect("encode");
        for cut in [0usize, 10, HYBRID_ENVELOPE_BYTES, bytes.len() - 1] {
            assert!(
                CascadeStatePage::decode(&bytes[..cut]).is_err(),
                "truncation at {cut} must fail closed"
            );
        }
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(CascadeStatePage::decode(&extra).is_err());
    }

    #[test]
    fn cascade_state_page_rejects_foreign_family_magic() {
        let p = page(CascadeKvType::F16, 64, 4);
        let mut bytes = p.encode().expect("encode");
        bytes[0..4].copy_from_slice(b"MHSP");
        let err = CascadeStatePage::decode(&bytes).expect_err("MHSP must not decode as CHSP");
        assert!(err.to_string().contains("CHSP"), "{err}");
        bytes[0..4].copy_from_slice(b"MKKV"); // Bolt MongrelKV 4-byte wire magic
        assert!(CascadeStatePage::decode(&bytes).is_err());
    }

    #[test]
    fn cascade_state_page_rejects_oversized_envelope() {
        let p = page(CascadeKvType::F16, 64, 4);
        let mut bytes = p.encode().expect("encode");
        bytes[8..12].copy_from_slice(&(MAX_HYBRID_PAGE_BYTES as u32).to_le_bytes());
        assert!(CascadeStatePage::decode(&bytes).is_err());
    }

    /// Serialize a raw `CascadeHeader` directly to wire bytes without running `validate()`,
    /// so decoder tests can exercise malformed wire headers directly.
    fn encode_raw_chsp_header_unchecked(hdr: &CascadeHeader) -> Vec<u8> {
        let mut out = Vec::new();
        for v in [
            hdr.hidden,
            hdr.n_mamba,
            hdr.n_attn,
            hdr.n_heads,
            hdr.n_kv_heads,
            hdr.head_dim,
            hdr.rope_dim,
            hdr.ssm_conv_kernel,
            hdr.ssm_inner_size,
            hdr.ssm_n_groups,
            hdr.ssm_state_size,
            hdr.ssm_n_heads,
            hdr.ssm_head_dim,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.push(hdr.kv_type.as_u8());
        out.push(hdr.last_hidden_valid);
        out.extend_from_slice(&(hdr.position_contract.len() as u16).to_le_bytes());
        out.extend_from_slice(&(hdr.layer_pattern.len() as u16).to_le_bytes());
        out.extend_from_slice(&hdr.position_contract);
        out.extend_from_slice(&hdr.layer_pattern);
        out
    }

    #[test]
    fn cascade_state_page_rejects_crafted_huge_layer_counts_before_alloc() {
        // 1. Layer counts > CHSP_MAX_LAYERS must fail closed in BOTH encoder validation and
        //    raw-wire header decode BEFORE any Vec allocation!
        let mut hdr = header(CascadeKvType::F16, 64);
        hdr.n_mamba = 100_000;
        hdr.n_attn = 100_000;
        hdr.layer_pattern.clear();
        assert!(
            hdr.validate().is_err(),
            "header validator must reject n_mamba / n_attn > CHSP_MAX_LAYERS"
        );
        let fam_hdr = encode_raw_chsp_header_unchecked(&hdr);
        let mut env = HybridEnvelope::new(HybridFamily::Cascade, 4, 16, fp(1), fp(2), fp(0), fp(3));
        env.header_bytes = (HYBRID_ENVELOPE_BYTES + fam_hdr.len()) as u32;
        env.payload_bytes = 64;
        let mut crafted = Vec::new();
        env.encode_into(&mut crafted).expect("encode env");
        crafted.extend_from_slice(&fam_hdr);
        crafted.extend_from_slice(&[0u8; 64]);
        let err = CascadeStatePage::decode(&crafted).expect_err(
            "crafted CHSP header declaring 100k layers in 64B payload must fail closed",
        );
        assert!(
            err.to_string().contains("exceed limit"),
            "expected CHSP_MAX_LAYERS rejection before alloc, got: {err}"
        );

        // 2. Valid header within CHSP_MAX_LAYERS declaring more layers than fit in 64B payload
        //    must still fail closed on exact payload-geometry check BEFORE any Vec allocation!
        let mut hdr_in_cap = header(CascadeKvType::F16, 64);
        hdr_in_cap.n_mamba = 1_000;
        hdr_in_cap.n_attn = 1_000;
        hdr_in_cap.layer_pattern.clear();
        let mut fam_hdr_in_cap = Vec::new();
        hdr_in_cap
            .encode_into(&mut fam_hdr_in_cap)
            .expect("header within CHSP_MAX_LAYERS encodes");
        let mut env2 =
            HybridEnvelope::new(HybridFamily::Cascade, 4, 16, fp(1), fp(2), fp(0), fp(3));
        env2.header_bytes = (HYBRID_ENVELOPE_BYTES + fam_hdr_in_cap.len()) as u32;
        env2.payload_bytes = 64;
        let mut crafted2 = Vec::new();
        env2.encode_into(&mut crafted2).expect("encode env2");
        crafted2.extend_from_slice(&fam_hdr_in_cap);
        crafted2.extend_from_slice(&[0u8; 64]);
        let err2 = CascadeStatePage::decode(&crafted2)
            .expect_err("1000-layer header with 64B payload must fail on payload length");
        assert!(err2.to_string().contains("payload length"), "{err2}");

        // 3. Pathological zero-SSM-dim header with n_mamba > 0 and ssm_conv_kernel = 1 must be
        //    rejected BEFORE any allocation even if wire payload has only last_hidden bytes!
        let mut zero_ssm = header(CascadeKvType::F16, 64);
        zero_ssm.n_mamba = 65_536;
        zero_ssm.n_attn = 0;
        zero_ssm.ssm_conv_kernel = 1;
        zero_ssm.ssm_inner_size = 0;
        zero_ssm.ssm_n_groups = 0;
        zero_ssm.ssm_state_size = 0;
        zero_ssm.ssm_n_heads = 0;
        zero_ssm.ssm_head_dim = 0;
        zero_ssm.layer_pattern.clear();
        assert!(zero_ssm.validate().is_err());
        let fam_zero = encode_raw_chsp_header_unchecked(&zero_ssm);
        let mut env3 =
            HybridEnvelope::new(HybridFamily::Cascade, 4, 16, fp(1), fp(2), fp(0), fp(3));
        env3.header_bytes = (HYBRID_ENVELOPE_BYTES + fam_zero.len()) as u32;
        env3.payload_bytes = zero_ssm.hidden * 4;
        let mut crafted3 = Vec::new();
        env3.encode_into(&mut crafted3).expect("encode env3");
        crafted3.extend_from_slice(&fam_zero);
        crafted3.resize(
            HYBRID_ENVELOPE_BYTES + fam_zero.len() + (zero_ssm.hidden as usize) * 4,
            0u8,
        );
        let err3 = CascadeStatePage::decode(&crafted3)
            .expect_err("zero-SSM-dim huge n_mamba header must fail closed before alloc");
        assert!(err3.to_string().contains("n_mamba > 0"), "{err3}");
    }

    #[test]
    fn cascade_state_page_v2_round_trips_accurately_and_keeps_non_ssm_exact() {
        let mut h = header(CascadeKvType::Q8_0, 128);
        h.n_mamba = 4;
        h.ssm_inner_size = 32;
        h.ssm_n_heads = 4;
        h.ssm_head_dim = 8;
        h.ssm_state_size = 32; // 1024 FP32 elems/layer (multiple of 32)
        h.layer_pattern = b"MMMMA".to_vec();
        let conv_el = h.conv_elements().expect("conv");
        let ssm_el = h.ssm_elements().expect("ssm");
        let tensor = h.attn_tensor_bytes(8).expect("attn");
        let p = CascadeStatePage {
            envelope: HybridEnvelope::new(HybridFamily::Cascade, 8, 64, fp(1), fp(2), fp(3), fp(4)),
            mamba_layers: (0..h.n_mamba)
                .map(|i| CascadeMambaLayer {
                    conv_state: (0..conv_el).map(|v| (v as f32) * 0.25 + i as f32).collect(),
                    ssm_state: (0..ssm_el)
                        .map(|v| (((v as f32) * 0.037).sin() * 1.5) + (i as f32) * 0.1)
                        .collect(),
                })
                .collect(),
            attn_layers: vec![CascadeAttnLayer {
                k_bytes: vec![0x33; tensor],
                v_bytes: vec![0x44; tensor],
            }],
            last_hidden: (0..h.hidden).map(|v| (v as f32) * -0.125).collect(),
            header: h,
        };
        let v1_bytes = p.encode().expect("encode v1");
        assert_eq!(
            CascadeStatePage::decode(&v1_bytes)
                .expect("v1")
                .encode()
                .unwrap(),
            v1_bytes
        );

        for quant in [
            HybridRecurrentQuant::Int8Group32,
            HybridRecurrentQuant::Bf16,
        ] {
            let v2_bytes = p.encode_with_quant(quant).expect("encode v2");
            assert!(
                v2_bytes.len() < v1_bytes.len(),
                "{quant:?} v2 ({}) must shrink vs v1 ({})",
                v2_bytes.len(),
                v1_bytes.len()
            );
            let dec = CascadeStatePage::decode(&v2_bytes).expect("decode v2");
            assert_eq!(dec.envelope.version, 2);
            assert_eq!(dec.recurrent_quant().unwrap(), quant);
            // Non-SSM tensors must be bit-identical!
            assert_eq!(dec.header, p.header);
            assert_eq!(dec.attn_layers, p.attn_layers);
            assert_eq!(dec.last_hidden, p.last_hidden);
            for (orig, got) in p.mamba_layers.iter().zip(dec.mamba_layers.iter()) {
                assert_eq!(got.conv_state, orig.conv_state);
                let dot: f64 = orig
                    .ssm_state
                    .iter()
                    .zip(got.ssm_state.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                let na: f64 = orig
                    .ssm_state
                    .iter()
                    .map(|&a| (a as f64).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let nb: f64 = got
                    .ssm_state
                    .iter()
                    .map(|&b| (b as f64).powi(2))
                    .sum::<f64>()
                    .sqrt();
                assert!(dot / (na * nb) > 0.9999);
            }
            // Restoring v2 -> v1 produces valid FP32 v1 wire bytes!
            let restored_v1 = dec.encode().expect("re-encode v1");
            assert_eq!(restored_v1.len(), v1_bytes.len());
            let dec_restored = CascadeStatePage::decode(&restored_v1).expect("decode restored v1");
            assert_eq!(dec_restored.envelope.version, 1);
            assert_eq!(dec_restored.mamba_layers, dec.mamba_layers);
        }

        // Exact production Cascade-3-30B compression ratio check (23 Mamba + 6 Attn Q8_0):
        // 37 tok -> 50.06 MB -> 14.64 MB (3.42x); 2048 tok -> 56.63 MB -> 21.20 MB (2.67x).
        let prod = CascadeHeader {
            hidden: 2688,
            n_mamba: 23,
            n_attn: 6,
            n_heads: 32,
            n_kv_heads: 2,
            head_dim: 128,
            rope_dim: 0,
            ssm_conv_kernel: 4,
            ssm_inner_size: 4096,
            ssm_n_groups: 8,
            ssm_state_size: 128,
            ssm_n_heads: 64,
            ssm_head_dim: 64,
            kv_type: CascadeKvType::Q8_0,
            last_hidden_valid: 1,
            position_contract: b"engine_nope".to_vec(),
            layer_pattern: [b"M".repeat(23), b"A".repeat(6)].concat(),
        };
        prod.validate()
            .expect("prod Cascade-3-30B header validates");
        let hdr_bytes = HYBRID_ENVELOPE_BYTES + prod.encoded_len().unwrap();
        let conv_b = prod.conv_elements().unwrap() * 4;
        let ssm_el = prod.ssm_elements().unwrap();
        let ssm_v1 = HybridRecurrentQuant::Fp32
            .encoded_byte_len(ssm_el, "v1")
            .unwrap();
        let ssm_v2 = HybridRecurrentQuant::Int8Group32
            .encoded_byte_len(ssm_el, "v2")
            .unwrap();
        let lh_b = prod.hidden as usize * 4;
        for (n_pos, min_ratio, max_ratio) in [(37u32, 3.40f64, 3.44f64), (2048, 2.65, 2.70)] {
            let attn_b = prod.n_attn as usize * 2 * prod.attn_tensor_bytes(n_pos).unwrap();
            let tot_v1 = hdr_bytes + prod.n_mamba as usize * (conv_b + ssm_v1) + attn_b + lh_b;
            let tot_v2 = hdr_bytes + prod.n_mamba as usize * (conv_b + ssm_v2) + attn_b + lh_b;
            let ratio = tot_v1 as f64 / tot_v2 as f64;
            assert!(
                (min_ratio..=max_ratio).contains(&ratio),
                "Cascade-3-30B CHSP v2 @ n_pos={n_pos}: v1={tot_v1} v2={tot_v2} ratio={ratio:.3}x"
            );
        }
    }

    #[test]
    fn cascade_state_page_v2_rejects_corrupt_scale_and_truncation() {
        let p = page(CascadeKvType::F16, 64, 4);
        let bytes = p
            .encode_with_quant(HybridRecurrentQuant::Int8Group32)
            .expect("encode v2");
        assert!(CascadeStatePage::decode(&bytes[..bytes.len() - 1]).is_err());

        // Corrupt first Mamba layer's SSM FP16 scale to NaN (0x7E00) -> must fail closed.
        let env = HybridEnvelope::decode(&bytes).unwrap();
        let conv_bytes = p.header.conv_elements().unwrap() * 4;
        let ssm_off = env.header_bytes as usize + conv_bytes;
        let mut bad = bytes.clone();
        bad[ssm_off..ssm_off + 2].copy_from_slice(&0x7E00u16.to_le_bytes());
        assert!(CascadeStatePage::decode(&bad).is_err());

        // Corrupt first quantized i8 byte to -128 (0x80) -> must fail closed.
        let mut bad_q = bytes.clone();
        bad_q[ssm_off + 2] = 0x80;
        assert!(CascadeStatePage::decode(&bad_q).is_err());
    }

    #[test]
    fn cascade_state_page_rejects_compressed_q8_kv_over_256mib_expanded() {
        // 1 attention layer with 2 KV heads, head_dim 512, n_pos = 34_000:
        //   expanded FP32 K+V = 2 * 34_000 * 2 * 512 * 4 = 278_528_000 B (> 256 MiB!)
        //   Q8_0 wire K+V     = 2 * 34_000 * 2 * (512/32 * 34) = 73_984_000 B (~70.6 MiB < 256 MiB)
        let n_pos = 34_000u32;
        let mut p = page(CascadeKvType::Q8_0, 512, n_pos);
        p.envelope.tmax = n_pos;
        assert_eq!(p.header.attn_tensor_bytes(n_pos).unwrap(), 36_992_000);
        assert_eq!(p.header.attn_f32_tensor_bytes(n_pos).unwrap(), 139_264_000);
        let enc_err = p
            .encode_with_quant(HybridRecurrentQuant::Int8Group32)
            .expect_err("CHSP Q8_0 page exceeding 256 MiB expanded FP32 must fail encode");
        assert!(
            enc_err.to_string().contains("FP32") && enc_err.to_string().contains("exceeds the"),
            "{enc_err}"
        );

        // Also craft a wire-valid compressed blob (< 80 MiB on disk) and verify decode fails closed.
        let mut fam = Vec::new();
        p.header.encode_into(&mut fam).unwrap();
        let hdr_bytes = HYBRID_ENVELOPE_BYTES + fam.len();
        let conv_bytes = p.header.conv_elements().unwrap() * 4;
        let ssm_bytes = HybridRecurrentQuant::Int8Group32
            .encoded_byte_len(p.header.ssm_elements().unwrap(), "ssm")
            .unwrap();
        let payload_len = p.header.n_mamba as usize * (conv_bytes + ssm_bytes)
            + p.header.n_attn as usize * 2 * p.header.attn_tensor_bytes(n_pos).unwrap()
            + p.header.hidden as usize * 4;
        assert!(hdr_bytes + payload_len < 80 * 1024 * 1024);

        let mut env = p.envelope;
        env.magic = crate::hybrid_state_page::CHSP_MAGIC;
        env.version = HybridRecurrentQuant::Int8Group32.wire_version();
        env.flags = HybridRecurrentQuant::Int8Group32.wire_flags();
        env.header_bytes = hdr_bytes as u32;
        env.payload_bytes = payload_len as u32;
        let mut raw = Vec::with_capacity(hdr_bytes + payload_len);
        env.encode_into(&mut raw).unwrap();
        raw.extend_from_slice(&fam);
        raw.resize(hdr_bytes + payload_len, 0u8);

        let dec_err = CascadeStatePage::decode(&raw)
            .expect_err("CHSP Q8_0 page exceeding 256 MiB expanded FP32 must fail decode");
        assert!(
            dec_err.to_string().contains("FP32") && dec_err.to_string().contains("exceeds the"),
            "{dec_err}"
        );
    }
}
