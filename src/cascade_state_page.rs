//! Cascade 3 `CHSP` v1 self-describing hybrid-state page codec.
//!
//! Header order and payload order follow the recorded wire format exactly. Every length is
//! checked before a copy; no untrusted byte can panic this module.

use crate::error::{MindfallError, Result};
use crate::hybrid_state_page::{
    checked_byte_len, detect_hybrid_family, push_f32_slice, split_header_payload, HybridEnvelope,
    HybridFamily, HybridReader, HYBRID_ENVELOPE_BYTES, MAX_HYBRID_PAGE_BYTES,
};

/// `kv_type` 0: FP16 attention KV.
pub const CHSP_KV_TYPE_F16: u8 = 0;
/// `kv_type` 1: Q8_0 attention KV (one FP16 scale plus 32 int8 values per block).
pub const CHSP_KV_TYPE_Q8_0: u8 = 1;
/// `kv_type` 2: FP32 attention KV, which this codec rejects.
pub const CHSP_KV_TYPE_F32_REJECTED: u8 = 2;
/// Fixed part of the CHSP family header (13 `u32` geometry fields plus 6 trailing bytes).
pub const CHSP_FIXED_HEADER_BYTES: usize = 58;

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

    /// Byte length of one attention K (or V) tensor.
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

    /// Validate geometry, `kv_type`, and `last_hidden_valid`.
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

    fn decode(bytes: &[u8]) -> Result<Self> {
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

/// A complete, validated `CHSP` v1 page.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeStatePage {
    pub envelope: HybridEnvelope,
    pub header: CascadeHeader,
    pub mamba_layers: Vec<CascadeMambaLayer>,
    pub attn_layers: Vec<CascadeAttnLayer>,
    pub last_hidden: Vec<f32>,
}

impl CascadeStatePage {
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

    /// Serialize this page; round-trips bit-identically through `decode`.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut family_header = Vec::new();
        self.header.encode_into(&mut family_header)?;
        let mut payload = Vec::new();
        for layer in &self.mamba_layers {
            push_f32_slice(&mut payload, &layer.conv_state, "CHSP conv state")?;
            push_f32_slice(&mut payload, &layer.ssm_state, "CHSP SSM state")?;
        }
        for layer in &self.attn_layers {
            payload.extend_from_slice(&layer.k_bytes);
            payload.extend_from_slice(&layer.v_bytes);
        }
        push_f32_slice(&mut payload, &self.last_hidden, "CHSP last_hidden")?;

        let header_bytes = HYBRID_ENVELOPE_BYTES
            .checked_add(family_header.len())
            .ok_or_else(|| MindfallError::Validation("CHSP header size overflow".into()))?;
        let total = header_bytes
            .checked_add(payload.len())
            .ok_or_else(|| MindfallError::Validation("CHSP page size overflow".into()))?;
        if total > MAX_HYBRID_PAGE_BYTES {
            return Err(MindfallError::Validation(format!(
                "CHSP page {total} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
            )));
        }
        let mut env = self.envelope;
        env.magic = crate::hybrid_state_page::CHSP_MAGIC;
        env.version = crate::hybrid_state_page::HYBRID_STATE_PAGE_VERSION;
        env.flags = 0;
        env.header_bytes = header_bytes as u32;
        env.payload_bytes = payload.len() as u32;

        let mut out = Vec::with_capacity(total);
        env.encode_into(&mut out)?;
        out.extend_from_slice(&family_header);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Decode and validate a `CHSP` v1 page; any foreign magic fails closed.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let family = detect_hybrid_family(bytes)?;
        if family != HybridFamily::Cascade {
            return Err(MindfallError::Validation(format!(
                "expected a CHSP page, got {} magic",
                family.as_str()
            )));
        }
        let envelope = HybridEnvelope::decode(bytes)?;
        let (header_bytes, payload_bytes) = split_header_payload(bytes, &envelope)?;
        let header = CascadeHeader::decode(header_bytes)?;

        let conv_el = header.conv_elements()?;
        let ssm_el = header.ssm_elements()?;
        let tensor_bytes = header.attn_tensor_bytes(envelope.n_pos)?;
        // P1-11: Validate exact aggregate payload size BEFORE allocating layer vectors so a
        // crafted header declaring huge `n_mamba`/`n_attn` can never trigger an OOM panic.
        let mamba_layer_bytes = checked_byte_len(
            &[
                (conv_el as u64).checked_add(ssm_el as u64).ok_or_else(|| {
                    MindfallError::Validation("CHSP mamba layer element count overflow".into())
                })?,
                4,
            ],
            "CHSP mamba layer bytes",
        )?;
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
        let mut r = HybridReader::new(payload_bytes);
        let mut mamba_layers = Vec::new();
        mamba_layers
            .try_reserve_exact(header.n_mamba as usize)
            .map_err(|e| {
                MindfallError::Validation(format!("CHSP mamba layer allocation failed: {e}"))
            })?;
        for idx in 0..header.n_mamba {
            let conv_state = r.f32_vec(conv_el, &format!("CHSP mamba layer {idx} conv"))?;
            let ssm_state = r.f32_vec(ssm_el, &format!("CHSP mamba layer {idx} ssm"))?;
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
            ssm_inner_size: 6,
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
        assert_eq!(h.conv_dim().expect("conv_dim"), 6 + 2 * 2);
        assert_eq!(h.conv_elements().expect("conv"), 2 * 10);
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

    #[test]
    fn cascade_state_page_rejects_crafted_huge_layer_counts_before_alloc() {
        // P1-11: Crafted CHSP header declaring 100k mamba/attn layers in a 64B payload
        // must fail cleanly on exact payload-geometry check BEFORE any Vec allocation!
        let mut hdr = header(CascadeKvType::F16, 64);
        hdr.n_mamba = 100_000;
        hdr.n_attn = 100_000;
        let mut fam_hdr = Vec::new();
        hdr.encode_into(&mut fam_hdr)
            .expect("encode crafted header");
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
        assert!(err.to_string().contains("payload length"), "{err}");
    }
}
