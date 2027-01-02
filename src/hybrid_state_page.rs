//! Shared Approach 2 hybrid-state page substrate: common envelope, magic dispatch,
//! bounds checks, and fingerprint verification for `CHSP` (Cascade 3) and `MHSP` (Qwen4).
//!
//! All integer fields are little-endian. Every length is checked against the remaining
//! bytes before a copy. No untrusted byte can panic this module.

use crate::error::{MindfallError, Result};

/// Cascade 3 hybrid-state page magic (`CHSP`).
pub const CHSP_MAGIC: [u8; 4] = *b"CHSP";
/// Qwen4 hybrid-state page magic (`MHSP`).
pub const MHSP_MAGIC: [u8; 4] = *b"MHSP";
/// Wire version 1 (unquantized FP32 recurrent state).
pub const HYBRID_STATE_PAGE_VERSION_V1: u16 = 1;
/// Wire version 2 (disk-only quantized recurrent state, restored to FP32 once on load).
pub const HYBRID_STATE_PAGE_VERSION_V2: u16 = 2;
/// Wire version 3 (self-describing `MHSP` v3 multimodal hybrid-state page, 272-byte header).
pub const HYBRID_STATE_PAGE_VERSION_V3: u16 = 3;
/// Canonical v1 wire version constant kept for backwards compatibility.
pub const HYBRID_STATE_PAGE_VERSION: u16 = HYBRID_STATE_PAGE_VERSION_V1;
/// Fixed header byte size of an `MHSP` v3 page (`152` envelope + `76` family header + `44` multimodal ext).
pub const HYBRID_MHSP_V3_HEADER_BYTES: usize = 272;
/// Hard ceiling on one hybrid-state page (256 MiB).
pub const MAX_HYBRID_PAGE_BYTES: usize = 256 * 1024 * 1024;

/// Model-geometry parameters bounding a hybrid-state page's materialized FP32 byte footprint
/// as `fixed_expanded_bytes + n_tokens * expanded_bytes_per_token`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HybridPageBudgetGeometry {
    /// Fixed materialized FP32 bytes at `n_pos = 0` (envelope, headers, recurrent states,
    /// indexer rings, tail buffers).
    pub fixed_expanded_bytes: u64,
    /// Marginal materialized FP32 bytes per prefix token (attention KV + pooled indexer + `tok_hist`).
    pub expanded_bytes_per_token: u64,
}

impl HybridPageBudgetGeometry {
    /// Validate that `expanded_bytes_per_token` is non-zero.
    pub fn validate(self) -> Result<()> {
        if self.expanded_bytes_per_token == 0 {
            return Err(MindfallError::Validation(
                "hybrid_page_budget_geometry.expanded_bytes_per_token must be > 0".into(),
            ));
        }
        Ok(())
    }

    /// Conservative maximum prefix token count whose materialized FP32 footprint fits within
    /// `max_page_bytes` (clamped at `MAX_HYBRID_PAGE_BYTES`).
    pub fn max_tokens_for_cap(self, max_page_bytes: usize) -> usize {
        let cap = (max_page_bytes as u64).min(MAX_HYBRID_PAGE_BYTES as u64);
        if self.expanded_bytes_per_token == 0 || cap <= self.fixed_expanded_bytes {
            return 0;
        }
        ((cap - self.fixed_expanded_bytes) / self.expanded_bytes_per_token).min(usize::MAX as u64)
            as usize
    }
}
/// Fixed common-envelope size in bytes.
pub const HYBRID_ENVELOPE_BYTES: usize = 152;
/// Raw SHA-256 fingerprint width.
pub const HYBRID_FINGERPRINT_BYTES: usize = 32;
/// Group size for `HybridRecurrentQuant::Int8Group32` blocks.
pub const HYBRID_RECURRENT_GROUP_SIZE: usize = 32;

/// `flags` bit 0 carries `enable_thinking`, which must always be 0 in v1 and v2.
const FLAG_ENABLE_THINKING: u16 = 0x0001;
/// `flags` bits 1..=3 carry the v2 recurrent-state quantization code (must be 0 in v1).
pub const HYBRID_FLAG_RECURRENT_QUANT_MASK: u16 = 0x000E;
/// v2 recurrent-state quantization code 1: symmetric per-group-32 INT8 with FP16 scale.
pub const HYBRID_FLAG_RECURRENT_QUANT_INT8_G32: u16 = 0x0002;
/// v2 recurrent-state quantization code 2: IEEE-754 BF16.
pub const HYBRID_FLAG_RECURRENT_QUANT_BF16: u16 = 0x0004;

/// Disk storage layout for fixed-size recurrent state matrices (`gdn.state` in `MHSP`,
/// `ssm_state` in `CHSP`).
///
/// Quantization applies ONLY on disk (`v2`); pages always decode back to FP32 once on load
/// so live recurrence never executes in low precision.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum HybridRecurrentQuant {
    /// Unquantized FP32 recurrent state (`v1`, `flags == 0`).
    #[default]
    Fp32,
    /// Symmetric per-group-32 INT8 with IEEE-754 FP16 scale (`v2`, `34 B / 32` elements for
    /// full groups, `2 + rem` bytes for any partial tail group).
    Int8Group32,
    /// IEEE-754 BF16 (`v2`, `2 B / element`, full FP32 exponent range).
    Bf16,
}

impl HybridRecurrentQuant {
    /// Wire envelope version required for this recurrent-state layout.
    pub const fn wire_version(self) -> u16 {
        match self {
            Self::Fp32 => HYBRID_STATE_PAGE_VERSION_V1,
            Self::Int8Group32 | Self::Bf16 => HYBRID_STATE_PAGE_VERSION_V2,
        }
    }

    /// Wire envelope `flags` value required for this recurrent-state layout.
    pub const fn wire_flags(self) -> u16 {
        match self {
            Self::Fp32 => 0,
            Self::Int8Group32 => HYBRID_FLAG_RECURRENT_QUANT_INT8_G32,
            Self::Bf16 => HYBRID_FLAG_RECURRENT_QUANT_BF16,
        }
    }

    /// Stable CLI / manifest / inspect label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Int8Group32 => "int8_g32",
            Self::Bf16 => "bf16",
        }
    }

    /// Parse a CLI `--hybrid-disk-quant` value; unknown names fail closed.
    pub fn from_cli_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fp32" | "v1" | "off" | "none" => Ok(Self::Fp32),
            "int8" | "int8_g32" | "q8_0" | "v2" => Ok(Self::Int8Group32),
            "bf16" => Ok(Self::Bf16),
            other => Err(MindfallError::Validation(format!(
                "unknown hybrid disk recurrent quantization '{other}' (expected fp32, int8_g32, or bf16)"
            ))),
        }
    }

    /// Exact serialized byte length of a recurrent tensor with `n_elements` FP32 entries.
    pub fn encoded_byte_len(self, n_elements: usize, what: &str) -> Result<usize> {
        let n = n_elements as u64;
        match self {
            Self::Fp32 => checked_byte_len(&[n, 4], what),
            Self::Bf16 => checked_byte_len(&[n, 2], what),
            Self::Int8Group32 => {
                let n_groups = n.div_ceil(HYBRID_RECURRENT_GROUP_SIZE as u64);
                let scale_bytes = n_groups.checked_mul(2).ok_or_else(|| {
                    MindfallError::Validation(format!("{what} byte size overflow"))
                })?;
                let total = scale_bytes.checked_add(n).ok_or_else(|| {
                    MindfallError::Validation(format!("{what} byte size overflow"))
                })?;
                if total > MAX_HYBRID_PAGE_BYTES as u64 {
                    return Err(MindfallError::Validation(format!(
                        "{what} byte size {total} exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
                    )));
                }
                usize::try_from(total)
                    .map_err(|_| MindfallError::Validation(format!("{what} size overflow")))
            }
        }
    }
}

/// Family that owns one hybrid-state page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HybridFamily {
    Cascade,
    Qwen4,
}

impl HybridFamily {
    /// Wire magic for this family.
    pub const fn magic(self) -> [u8; 4] {
        match self {
            Self::Cascade => CHSP_MAGIC,
            Self::Qwen4 => MHSP_MAGIC,
        }
    }

    /// Dispatch one 4-byte magic; unknown magic fails closed.
    pub fn from_magic(magic: &[u8; 4]) -> Option<Self> {
        match *magic {
            CHSP_MAGIC => Some(Self::Cascade),
            MHSP_MAGIC => Some(Self::Qwen4),
            _ => None,
        }
    }

    /// Route segment used by `/v1/hybridstate/{family}/...`.
    pub const fn route_segment(self) -> &'static str {
        match self {
            Self::Cascade => "cascade",
            Self::Qwen4 => "qwen4",
        }
    }

    /// Manifest `representation_kind` value for this family.
    pub const fn representation_kind(self) -> &'static str {
        match self {
            Self::Cascade => "cascade_hybrid_state",
            Self::Qwen4 => "qwen4_hybrid_state",
        }
    }

    /// Resolve a manifest `representation_kind`; unknown kinds fail closed.
    pub fn from_representation_kind(kind: &str) -> Option<Self> {
        match kind {
            "cascade_hybrid_state" => Some(Self::Cascade),
            "qwen4_hybrid_state" => Some(Self::Qwen4),
            _ => None,
        }
    }

    /// Stable lowercase family label.
    pub const fn as_str(self) -> &'static str {
        self.route_segment()
    }
}

/// Common 152-byte envelope shared by `CHSP` and `MHSP` v1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridEnvelope {
    pub magic: [u8; 4],
    pub version: u16,
    pub flags: u16,
    pub header_bytes: u32,
    pub payload_bytes: u32,
    pub n_pos: u32,
    pub tmax: u32,
    pub model_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
    pub tokenizer_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
    pub adapter_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
    pub prefix_token_sha256: [u8; HYBRID_FINGERPRINT_BYTES],
}

impl HybridEnvelope {
    /// Build a v1 envelope for `family` with every required field set explicitly.
    pub fn new(
        family: HybridFamily,
        n_pos: u32,
        tmax: u32,
        model_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        tokenizer_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        adapter_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        prefix_token_sha256: [u8; HYBRID_FINGERPRINT_BYTES],
    ) -> Self {
        Self::new_with_quant(
            family,
            n_pos,
            tmax,
            model_fingerprint,
            tokenizer_fingerprint,
            adapter_fingerprint,
            prefix_token_sha256,
            HybridRecurrentQuant::Fp32,
        )
    }

    /// Build a v1 or v2 envelope for `family` with the requested recurrent-state storage format.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_quant(
        family: HybridFamily,
        n_pos: u32,
        tmax: u32,
        model_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        tokenizer_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        adapter_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        prefix_token_sha256: [u8; HYBRID_FINGERPRINT_BYTES],
        recurrent_quant: HybridRecurrentQuant,
    ) -> Self {
        Self {
            magic: family.magic(),
            version: recurrent_quant.wire_version(),
            flags: recurrent_quant.wire_flags(),
            header_bytes: HYBRID_ENVELOPE_BYTES as u32,
            payload_bytes: 0,
            n_pos,
            tmax,
            model_fingerprint,
            tokenizer_fingerprint,
            adapter_fingerprint,
            prefix_token_sha256,
        }
    }

    /// Build an `MHSP` v3 envelope (`version = 3`, `header_bytes = 272`) with the requested
    /// recurrent-state storage format (`Fp32`, `Int8Group32`, or `Bf16`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_mhsp_v3_with_quant(
        n_pos: u32,
        tmax: u32,
        model_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        tokenizer_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        adapter_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        prefix_token_sha256: [u8; HYBRID_FINGERPRINT_BYTES],
        recurrent_quant: HybridRecurrentQuant,
    ) -> Self {
        Self {
            magic: MHSP_MAGIC,
            version: HYBRID_STATE_PAGE_VERSION_V3,
            flags: recurrent_quant.wire_flags(),
            header_bytes: HYBRID_MHSP_V3_HEADER_BYTES as u32,
            payload_bytes: 0,
            n_pos,
            tmax,
            model_fingerprint,
            tokenizer_fingerprint,
            adapter_fingerprint,
            prefix_token_sha256,
        }
    }

    /// Owning family of this envelope.
    pub fn family(&self) -> Result<HybridFamily> {
        HybridFamily::from_magic(&self.magic).ok_or_else(|| {
            MindfallError::Validation(format!(
                "unknown hybrid-state page magic {:02x?}",
                self.magic
            ))
        })
    }

    /// `enable_thinking` flag (bit 0); must always be false.
    pub const fn enable_thinking(&self) -> bool {
        self.flags & FLAG_ENABLE_THINKING != 0
    }

    /// Resolve the validated recurrent-state quantization layout from `(version, flags)`.
    pub fn recurrent_quant(&self) -> Result<HybridRecurrentQuant> {
        let family = self.family()?;
        match self.version {
            HYBRID_STATE_PAGE_VERSION_V1 => {
                if self.enable_thinking() {
                    return Err(MindfallError::Validation(
                        "hybrid-state page flags bit 0 (enable_thinking) must be 0".into(),
                    ));
                }
                if self.flags != 0 {
                    return Err(MindfallError::Validation(format!(
                        "hybrid-state page reserved flag bits must be zero (flags=0x{:04x})",
                        self.flags
                    )));
                }
                Ok(HybridRecurrentQuant::Fp32)
            }
            HYBRID_STATE_PAGE_VERSION_V2 => {
                if self.enable_thinking() {
                    return Err(MindfallError::Validation(
                        "hybrid-state page flags bit 0 (enable_thinking) must be 0".into(),
                    ));
                }
                if self.flags & !(FLAG_ENABLE_THINKING | HYBRID_FLAG_RECURRENT_QUANT_MASK) != 0 {
                    return Err(MindfallError::Validation(format!(
                        "hybrid-state v2 page reserved flag bits must be zero (flags=0x{:04x})",
                        self.flags
                    )));
                }
                match self.flags & HYBRID_FLAG_RECURRENT_QUANT_MASK {
                    HYBRID_FLAG_RECURRENT_QUANT_INT8_G32 => Ok(HybridRecurrentQuant::Int8Group32),
                    HYBRID_FLAG_RECURRENT_QUANT_BF16 => Ok(HybridRecurrentQuant::Bf16),
                    other => Err(MindfallError::Validation(format!(
                        "hybrid-state v2 page requires a valid recurrent quantization flag (got 0x{other:04x})"
                    ))),
                }
            }
            HYBRID_STATE_PAGE_VERSION_V3 => {
                if family != HybridFamily::Qwen4 {
                    return Err(MindfallError::Validation(
                        "hybrid-state page version 3 is only supported for MHSP (Qwen4)".into(),
                    ));
                }
                if self.enable_thinking() {
                    return Err(MindfallError::Validation(
                        "hybrid-state page flags bit 0 (enable_thinking) must be 0".into(),
                    ));
                }
                if self.flags & !(FLAG_ENABLE_THINKING | HYBRID_FLAG_RECURRENT_QUANT_MASK) != 0 {
                    return Err(MindfallError::Validation(format!(
                        "hybrid-state v3 page reserved flag bits must be zero (flags=0x{:04x})",
                        self.flags
                    )));
                }
                match self.flags & HYBRID_FLAG_RECURRENT_QUANT_MASK {
                    0 => Ok(HybridRecurrentQuant::Fp32),
                    HYBRID_FLAG_RECURRENT_QUANT_INT8_G32 => Ok(HybridRecurrentQuant::Int8Group32),
                    HYBRID_FLAG_RECURRENT_QUANT_BF16 => Ok(HybridRecurrentQuant::Bf16),
                    other => Err(MindfallError::Validation(format!(
                        "hybrid-state v3 page has invalid recurrent quantization flag (got 0x{other:04x})"
                    ))),
                }
            }
            other => Err(MindfallError::Validation(format!(
                "unsupported hybrid-state page version {other}"
            ))),
        }
    }

    /// Total serialized size declared by the envelope.
    pub fn declared_total_bytes(&self) -> Result<usize> {
        let total = (self.header_bytes as u64)
            .checked_add(self.payload_bytes as u64)
            .ok_or_else(|| MindfallError::Validation("hybrid page size overflow".into()))?;
        usize::try_from(total)
            .map_err(|_| MindfallError::Validation("hybrid page size overflow".into()))
    }

    /// Validate every envelope invariant that does not need the family header.
    pub fn validate(&self) -> Result<()> {
        let family = self.family()?;
        self.recurrent_quant()?;
        if (self.header_bytes as usize) < HYBRID_ENVELOPE_BYTES {
            return Err(MindfallError::Validation(format!(
                "hybrid-state header_bytes {} is smaller than the {} byte envelope",
                self.header_bytes, HYBRID_ENVELOPE_BYTES
            )));
        }
        if self.version == HYBRID_STATE_PAGE_VERSION_V3 {
            if family != HybridFamily::Qwen4 {
                return Err(MindfallError::Validation(
                    "hybrid-state page version 3 is only supported for MHSP (Qwen4)".into(),
                ));
            }
            if (self.header_bytes as usize) != HYBRID_MHSP_V3_HEADER_BYTES {
                return Err(MindfallError::Validation(format!(
                    "MHSP v3 header_bytes must be {HYBRID_MHSP_V3_HEADER_BYTES} (got {})",
                    self.header_bytes
                )));
            }
        }
        if self.n_pos == 0 {
            return Err(MindfallError::Validation(
                "hybrid-state page n_pos must be >= 1".into(),
            ));
        }
        if self.tmax == 0 {
            return Err(MindfallError::Validation(
                "hybrid-state page tmax must be >= 1".into(),
            ));
        }
        if self.n_pos > self.tmax {
            return Err(MindfallError::Validation(format!(
                "hybrid-state page n_pos {} exceeds tmax {}",
                self.n_pos, self.tmax
            )));
        }
        let total = self.declared_total_bytes()?;
        if total > MAX_HYBRID_PAGE_BYTES {
            return Err(MindfallError::Validation(format!(
                "hybrid-state page {total} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
            )));
        }
        Ok(())
    }

    /// Append the canonical little-endian envelope bytes.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<()> {
        self.validate()?;
        out.extend_from_slice(&self.magic);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&self.header_bytes.to_le_bytes());
        out.extend_from_slice(&self.payload_bytes.to_le_bytes());
        out.extend_from_slice(&self.n_pos.to_le_bytes());
        out.extend_from_slice(&self.tmax.to_le_bytes());
        out.extend_from_slice(&self.model_fingerprint);
        out.extend_from_slice(&self.tokenizer_fingerprint);
        out.extend_from_slice(&self.adapter_fingerprint);
        out.extend_from_slice(&self.prefix_token_sha256);
        Ok(())
    }

    /// Decode and fully validate the 152-byte envelope prefix of `bytes`.
    ///
    /// Requires `bytes.len() == header_bytes + payload_bytes` and `<= 256 MiB`.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        Self::decode_prefix(bytes, bytes.len())
    }

    /// Decode and validate the 152-byte envelope from `prefix` against the full on-disk/wire
    /// `total_len` without buffering the full payload in RAM (O(1) RAM).
    pub fn decode_prefix(prefix: &[u8], total_len: usize) -> Result<Self> {
        if prefix.len() < HYBRID_ENVELOPE_BYTES || total_len < HYBRID_ENVELOPE_BYTES {
            return Err(MindfallError::Validation(format!(
                "hybrid-state page truncated: {total_len} bytes < {HYBRID_ENVELOPE_BYTES} byte envelope"
            )));
        }
        if total_len > MAX_HYBRID_PAGE_BYTES {
            return Err(MindfallError::Validation(format!(
                "hybrid-state page {total_len} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
            )));
        }
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&prefix[0..4]);
        let fp = |offset: usize| -> Result<[u8; HYBRID_FINGERPRINT_BYTES]> {
            let mut out = [0u8; HYBRID_FINGERPRINT_BYTES];
            let slice = prefix
                .get(offset..offset + HYBRID_FINGERPRINT_BYTES)
                .ok_or_else(|| {
                    MindfallError::Validation("hybrid-state envelope fingerprint truncated".into())
                })?;
            out.copy_from_slice(slice);
            Ok(out)
        };
        let env = Self {
            magic,
            version: read_u16(prefix, 4)?,
            flags: read_u16(prefix, 6)?,
            header_bytes: read_u32(prefix, 8)?,
            payload_bytes: read_u32(prefix, 12)?,
            n_pos: read_u32(prefix, 16)?,
            tmax: read_u32(prefix, 20)?,
            model_fingerprint: fp(24)?,
            tokenizer_fingerprint: fp(56)?,
            adapter_fingerprint: fp(88)?,
            prefix_token_sha256: fp(120)?,
        };
        env.validate()?;
        let total = env.declared_total_bytes()?;
        if total != total_len {
            return Err(MindfallError::Validation(format!(
                "hybrid-state page size mismatch: declared {total} bytes, got {total_len}"
            )));
        }
        Ok(env)
    }

    /// Fail closed unless every supplied expected fingerprint matches the page.
    ///
    /// `None` means "not configured", which itself fails closed for model and tokenizer.
    pub fn verify_fingerprints(
        &self,
        expected_model: Option<&[u8; HYBRID_FINGERPRINT_BYTES]>,
        expected_tokenizer: Option<&[u8; HYBRID_FINGERPRINT_BYTES]>,
        expected_adapter: Option<&[u8; HYBRID_FINGERPRINT_BYTES]>,
    ) -> Result<()> {
        let Some(model) = expected_model else {
            return Err(MindfallError::Validation(
                "missing serving-contract model fingerprint for hybrid-state page".into(),
            ));
        };
        let Some(tok) = expected_tokenizer else {
            return Err(MindfallError::Validation(
                "missing serving-contract tokenizer fingerprint for hybrid-state page".into(),
            ));
        };
        if &self.model_fingerprint != model {
            return Err(MindfallError::Validation(
                "hybrid-state page model fingerprint does not match the serving contract".into(),
            ));
        }
        if &self.tokenizer_fingerprint != tok {
            return Err(MindfallError::Validation(
                "hybrid-state page tokenizer fingerprint does not match the serving contract"
                    .into(),
            ));
        }
        if let Some(adapter) = expected_adapter {
            if &self.adapter_fingerprint != adapter {
                return Err(MindfallError::Validation(
                    "hybrid-state page adapter fingerprint does not match the loaded adapter"
                        .into(),
                ));
            }
        }
        Ok(())
    }
}

/// Read one little-endian `u16` at `offset`, failing closed past the end.
fn read_u16(bytes: &[u8], offset: usize) -> Result<u16> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| MindfallError::Validation("hybrid-state page truncated".into()))?;
    let mut buf = [0u8; 2];
    buf.copy_from_slice(slice);
    Ok(u16::from_le_bytes(buf))
}

/// Read one little-endian `u32` at `offset`, failing closed past the end.
fn read_u32(bytes: &[u8], offset: usize) -> Result<u32> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| MindfallError::Validation("hybrid-state page truncated".into()))?;
    let mut buf = [0u8; 4];
    buf.copy_from_slice(slice);
    Ok(u32::from_le_bytes(buf))
}

/// Detect the owning family of `bytes` from its magic, failing closed on unknown magic.
pub fn detect_hybrid_family(bytes: &[u8]) -> Result<HybridFamily> {
    let Some(magic) = bytes.get(0..4) else {
        return Err(MindfallError::Validation(
            "hybrid-state page is shorter than 4 magic bytes".into(),
        ));
    };
    let mut buf = [0u8; 4];
    buf.copy_from_slice(magic);
    HybridFamily::from_magic(&buf).ok_or_else(|| {
        MindfallError::Validation(format!("unknown hybrid-state page magic {:02x?}", buf))
    })
}

/// Checked byte-size computation over `u64` factors; fails closed on overflow or on the
/// 256 MiB ceiling.
pub fn checked_byte_len(factors: &[u64], what: &str) -> Result<usize> {
    let mut total: u64 = 1;
    for f in factors {
        total = total
            .checked_mul(*f)
            .ok_or_else(|| MindfallError::Validation(format!("{what} byte size overflow")))?;
    }
    if total > MAX_HYBRID_PAGE_BYTES as u64 {
        return Err(MindfallError::Validation(format!(
            "{what} byte size {total} exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
        )));
    }
    usize::try_from(total).map_err(|_| MindfallError::Validation(format!("{what} size overflow")))
}

/// Bounds-checked cursor over untrusted hybrid-state bytes.
#[derive(Debug)]
pub struct HybridReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> HybridReader<'a> {
    /// Start a cursor at offset 0 of `bytes`.
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    /// Current absolute offset.
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// Bytes not yet consumed.
    pub fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    /// Consume exactly `n` bytes; fails closed when fewer remain.
    pub fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| MindfallError::Validation(format!("{what} length overflow")))?;
        let slice = self.bytes.get(self.pos..end).ok_or_else(|| {
            MindfallError::Validation(format!(
                "{what} truncated: need {n} bytes, {} remain",
                self.remaining()
            ))
        })?;
        self.pos = end;
        Ok(slice)
    }

    /// Read one `u8`.
    pub fn u8(&mut self, what: &str) -> Result<u8> {
        Ok(self.take(1, what)?[0])
    }

    /// Read one little-endian `u16`.
    pub fn u16(&mut self, what: &str) -> Result<u16> {
        let mut buf = [0u8; 2];
        buf.copy_from_slice(self.take(2, what)?);
        Ok(u16::from_le_bytes(buf))
    }

    /// Read one little-endian `u32`.
    pub fn u32(&mut self, what: &str) -> Result<u32> {
        let mut buf = [0u8; 4];
        buf.copy_from_slice(self.take(4, what)?);
        Ok(u32::from_le_bytes(buf))
    }

    /// Read one little-endian `i32`.
    pub fn i32(&mut self, what: &str) -> Result<i32> {
        let mut buf = [0u8; 4];
        buf.copy_from_slice(self.take(4, what)?);
        Ok(i32::from_le_bytes(buf))
    }

    /// Read one raw 32-byte SHA-256 fingerprint.
    pub fn fingerprint(&mut self, what: &str) -> Result<[u8; HYBRID_FINGERPRINT_BYTES]> {
        let mut out = [0u8; HYBRID_FINGERPRINT_BYTES];
        out.copy_from_slice(self.take(HYBRID_FINGERPRINT_BYTES, what)?);
        Ok(out)
    }

    /// Read `n` little-endian FP32 values, rejecting any non-finite value.
    /// Validate `n` little-endian `f32` values in-place (finite-only) without allocating a `Vec`.
    pub fn validate_f32_slice(&mut self, n: usize, what: &str) -> Result<()> {
        let bytes = self.take(
            n.checked_mul(4)
                .ok_or_else(|| MindfallError::Validation(format!("{what} length overflow")))?,
            what,
        )?;
        for chunk in bytes.as_chunks::<4>().0 {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return Err(MindfallError::Validation(format!(
                    "{what} contains a non-finite FP32 value"
                )));
            }
        }
        Ok(())
    }

    /// Validate `n` recurrent-state elements encoded under `quant` in-place without allocating.
    /// Enforces identical finiteness, scale, `-128`, and zero-scale invariants to
    /// [`Self::recurrent_state_vec`].
    pub fn validate_recurrent_state(
        &mut self,
        n: usize,
        quant: HybridRecurrentQuant,
        what: &str,
    ) -> Result<()> {
        match quant {
            HybridRecurrentQuant::Fp32 => self.validate_f32_slice(n, what),
            HybridRecurrentQuant::Bf16 => {
                let nbytes = quant.encoded_byte_len(n, what)?;
                let bytes = self.take(nbytes, what)?;
                for chunk in bytes.as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    let v = crate::memory_page::bf16_to_f32(bits);
                    if !v.is_finite() {
                        return Err(MindfallError::Validation(format!(
                            "{what} contains a non-finite BF16 value"
                        )));
                    }
                }
                Ok(())
            }
            HybridRecurrentQuant::Int8Group32 => {
                let nbytes = quant.encoded_byte_len(n, what)?;
                let bytes = self.take(nbytes, what)?;
                let mut cursor = 0usize;
                let mut remaining = n;
                while remaining > 0 {
                    let group_len = remaining.min(HYBRID_RECURRENT_GROUP_SIZE);
                    let s_bits = u16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]);
                    cursor += 2;
                    if (s_bits & 0x8000) != 0 {
                        return Err(MindfallError::Validation(format!(
                            "{what} Int8Group32 contains a negative FP16 scale (0x{s_bits:04x})"
                        )));
                    }
                    if (s_bits & 0x7C00) == 0x7C00 {
                        return Err(MindfallError::Validation(format!(
                            "{what} Int8Group32 contains a non-finite FP16 scale (0x{s_bits:04x})"
                        )));
                    }
                    let scale = crate::memory_page::f16_to_f32(s_bits);
                    if !scale.is_finite() {
                        return Err(MindfallError::Validation(format!(
                            "{what} Int8Group32 decoded a non-finite scale"
                        )));
                    }
                    for &raw_q in &bytes[cursor..cursor + group_len] {
                        let q = raw_q as i8;
                        if q == i8::MIN {
                            return Err(MindfallError::Validation(format!(
                                "{what} Int8Group32 contains non-canonical quantized value -128"
                            )));
                        }
                        if s_bits == 0 && q != 0 {
                            return Err(MindfallError::Validation(format!(
                                "{what} Int8Group32 has zero scale with non-zero quantized element {q}"
                            )));
                        }
                        let v = (q as f32) * scale;
                        if !v.is_finite() {
                            return Err(MindfallError::Validation(format!(
                                "{what} Int8Group32 decoded a non-finite FP32 value"
                            )));
                        }
                    }
                    cursor += group_len;
                    remaining -= group_len;
                }
                debug_assert_eq!(cursor, nbytes);
                Ok(())
            }
        }
    }

    pub fn f32_vec(&mut self, n: usize, what: &str) -> Result<Vec<f32>> {
        let bytes = self.take(
            n.checked_mul(4)
                .ok_or_else(|| MindfallError::Validation(format!("{what} length overflow")))?,
            what,
        )?;
        let mut out = Vec::with_capacity(n);
        for chunk in bytes.as_chunks::<4>().0 {
            let mut buf = [0u8; 4];
            buf.copy_from_slice(chunk);
            let v = f32::from_le_bytes(buf);
            if !v.is_finite() {
                return Err(MindfallError::Validation(format!(
                    "{what} contains a non-finite FP32 value"
                )));
            }
            out.push(v);
        }
        Ok(out)
    }

    /// Read `n` recurrent-state elements encoded under `quant`, restoring them once to finite FP32.
    pub fn recurrent_state_vec(
        &mut self,
        n: usize,
        quant: HybridRecurrentQuant,
        what: &str,
    ) -> Result<Vec<f32>> {
        match quant {
            HybridRecurrentQuant::Fp32 => self.f32_vec(n, what),
            HybridRecurrentQuant::Bf16 => {
                let nbytes = quant.encoded_byte_len(n, what)?;
                let bytes = self.take(nbytes, what)?;
                let mut out = Vec::new();
                out.try_reserve_exact(n).map_err(|e| {
                    MindfallError::Validation(format!("{what} BF16 allocation failed: {e}"))
                })?;
                for chunk in bytes.as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    let v = crate::memory_page::bf16_to_f32(bits);
                    if !v.is_finite() {
                        return Err(MindfallError::Validation(format!(
                            "{what} contains a non-finite BF16 value"
                        )));
                    }
                    out.push(v);
                }
                Ok(out)
            }
            HybridRecurrentQuant::Int8Group32 => {
                let nbytes = quant.encoded_byte_len(n, what)?;
                let bytes = self.take(nbytes, what)?;
                let mut out = Vec::new();
                out.try_reserve_exact(n).map_err(|e| {
                    MindfallError::Validation(format!("{what} Int8Group32 allocation failed: {e}"))
                })?;
                let mut cursor = 0usize;
                let mut remaining = n;
                while remaining > 0 {
                    let group_len = remaining.min(HYBRID_RECURRENT_GROUP_SIZE);
                    let s_bits = u16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]);
                    cursor += 2;
                    if (s_bits & 0x8000) != 0 {
                        return Err(MindfallError::Validation(format!(
                            "{what} Int8Group32 contains a negative FP16 scale (0x{s_bits:04x})"
                        )));
                    }
                    if (s_bits & 0x7C00) == 0x7C00 {
                        return Err(MindfallError::Validation(format!(
                            "{what} Int8Group32 contains a non-finite FP16 scale (0x{s_bits:04x})"
                        )));
                    }
                    let scale = crate::memory_page::f16_to_f32(s_bits);
                    if !scale.is_finite() {
                        return Err(MindfallError::Validation(format!(
                            "{what} Int8Group32 decoded a non-finite scale"
                        )));
                    }
                    for &raw_q in &bytes[cursor..cursor + group_len] {
                        let q = raw_q as i8;
                        if q == i8::MIN {
                            return Err(MindfallError::Validation(format!(
                                "{what} Int8Group32 contains non-canonical quantized value -128"
                            )));
                        }
                        if s_bits == 0 && q != 0 {
                            return Err(MindfallError::Validation(format!(
                                "{what} Int8Group32 has zero scale with non-zero quantized element {q}"
                            )));
                        }
                        let v = (q as f32) * scale;
                        if !v.is_finite() {
                            return Err(MindfallError::Validation(format!(
                                "{what} Int8Group32 decoded a non-finite FP32 value"
                            )));
                        }
                        out.push(v);
                    }
                    cursor += group_len;
                    remaining -= group_len;
                }
                debug_assert_eq!(cursor, bytes.len());
                Ok(out)
            }
        }
    }

    /// Fail closed unless every byte of the cursor has been consumed.
    pub fn expect_end(&self, what: &str) -> Result<()> {
        if self.remaining() != 0 {
            return Err(MindfallError::Validation(format!(
                "{what} has {} trailing unparsed bytes",
                self.remaining()
            )));
        }
        Ok(())
    }
}

/// Append `n` little-endian FP32 values, rejecting any non-finite value.
pub fn push_f32_slice(out: &mut Vec<u8>, values: &[f32], what: &str) -> Result<()> {
    for v in values {
        if !v.is_finite() {
            return Err(MindfallError::Validation(format!(
                "{what} contains a non-finite FP32 value"
            )));
        }
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

/// Append recurrent-state FP32 values encoded under `quant`, failing closed on any
/// non-finite input or FP16 scale overflow.
///
/// For `Int8Group32`, small non-zero blocks whose ideal `amax / 127` underflows FP16
/// clamp to the smallest positive FP16 subnormal (`0x0001 = 2^-24`) rather than falling
/// back to `scale = 1.0`, preserving weak associations down to `2^-25 (~2.98e-8)`.
pub fn push_recurrent_state(
    out: &mut Vec<u8>,
    values: &[f32],
    quant: HybridRecurrentQuant,
    what: &str,
) -> Result<()> {
    match quant {
        HybridRecurrentQuant::Fp32 => push_f32_slice(out, values, what),
        HybridRecurrentQuant::Bf16 => {
            for &v in values {
                if !v.is_finite() {
                    return Err(MindfallError::Validation(format!(
                        "{what} contains a non-finite FP32 value"
                    )));
                }
                let bits = crate::memory_page::f32_to_bf16(v);
                if !crate::memory_page::bf16_to_f32(bits).is_finite() {
                    return Err(MindfallError::Validation(format!(
                        "{what} BF16 value overflowed to non-finite (value={v})"
                    )));
                }
                out.extend_from_slice(&bits.to_le_bytes());
            }
            Ok(())
        }
        HybridRecurrentQuant::Int8Group32 => {
            let mut q_buf = [0u8; HYBRID_RECURRENT_GROUP_SIZE];
            for chunk in values.chunks(HYBRID_RECURRENT_GROUP_SIZE) {
                let mut amax = 0.0f32;
                for &x in chunk {
                    if !x.is_finite() {
                        return Err(MindfallError::Validation(format!(
                            "{what} contains a non-finite FP32 value"
                        )));
                    }
                    amax = amax.max(x.abs());
                }
                if amax == 0.0 {
                    out.extend_from_slice(&0u16.to_le_bytes());
                    out.extend(std::iter::repeat_n(0u8, chunk.len()));
                    continue;
                }
                let raw_scale = amax / 127.0;
                let mut s_bits = crate::memory_page::f32_to_f16(raw_scale);
                let mut s_eff = crate::memory_page::f16_to_f32(s_bits);
                if !s_eff.is_finite() {
                    return Err(MindfallError::Validation(format!(
                        "{what} Int8Group32 scale overflowed FP16 (amax={amax})"
                    )));
                }
                if s_eff == 0.0 {
                    // Never fall back to scale=1.0: clamp to smallest positive FP16 subnormal
                    // (2^-24) so weak associations in [2^-25, 127 * 2^-25] survive quantization.
                    s_bits = 0x0001;
                    s_eff = crate::memory_page::f16_to_f32(s_bits);
                }
                let mut any_nonzero = false;
                for (dst, &x) in q_buf.iter_mut().zip(chunk.iter()) {
                    let q = (x / s_eff).round_ties_even().clamp(-127.0, 127.0) as i8;
                    if q != 0 {
                        any_nonzero = true;
                    }
                    *dst = q as u8;
                }
                if !any_nonzero {
                    // Every value in this group is strictly below half an FP16 subnormal ULP
                    // (< 2^-25); emit a canonical zero block so scale==0 iff all q==0.
                    out.extend_from_slice(&0u16.to_le_bytes());
                    out.extend(std::iter::repeat_n(0u8, chunk.len()));
                } else {
                    out.extend_from_slice(&s_bits.to_le_bytes());
                    out.extend_from_slice(&q_buf[..chunk.len()]);
                }
            }
            Ok(())
        }
    }
}

/// Split a decoded envelope into `(family_header_bytes, payload_bytes)` with bounds checks.
pub fn split_header_payload<'a>(
    bytes: &'a [u8],
    env: &HybridEnvelope,
) -> Result<(&'a [u8], &'a [u8])> {
    let header_end = env.header_bytes as usize;
    let header = bytes
        .get(HYBRID_ENVELOPE_BYTES..header_end)
        .ok_or_else(|| {
            MindfallError::Validation("hybrid-state family header is out of bounds".into())
        })?;
    let payload = bytes
        .get(header_end..)
        .ok_or_else(|| MindfallError::Validation("hybrid-state payload is out of bounds".into()))?;
    Ok((header, payload))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp(seed: u8) -> [u8; HYBRID_FINGERPRINT_BYTES] {
        [seed; HYBRID_FINGERPRINT_BYTES]
    }

    fn envelope(family: HybridFamily) -> HybridEnvelope {
        let mut env = HybridEnvelope::new(family, 8, 64, fp(1), fp(2), fp(3), fp(4));
        env.header_bytes = (HYBRID_ENVELOPE_BYTES + 4) as u32;
        env.payload_bytes = 4;
        env
    }

    fn encode(env: &HybridEnvelope) -> Vec<u8> {
        let mut out = Vec::new();
        env.encode_into(&mut out).expect("encode envelope");
        // 4 family-header bytes plus 4 payload bytes, matching header_bytes/payload_bytes.
        out.extend_from_slice(&[0u8; 8]);
        out
    }

    #[test]
    fn hybrid_state_envelope_round_trips_bit_identical() {
        for family in [HybridFamily::Cascade, HybridFamily::Qwen4] {
            let env = envelope(family);
            let bytes = encode(&env);
            assert_eq!(bytes.len(), HYBRID_ENVELOPE_BYTES + 8);
            let decoded = HybridEnvelope::decode(&bytes).expect("decode envelope");
            assert_eq!(decoded, env);
            assert_eq!(decoded.family().expect("family"), family);
            assert!(!decoded.enable_thinking());
            assert_eq!(detect_hybrid_family(&bytes).expect("detect"), family);
        }
    }

    #[test]
    fn hybrid_state_envelope_rejects_truncated_and_oversized() {
        let env = envelope(HybridFamily::Cascade);
        let bytes = encode(&env);
        for cut in 0..bytes.len() {
            assert!(
                HybridEnvelope::decode(&bytes[..cut]).is_err(),
                "truncation at {cut} must fail closed"
            );
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        let err = HybridEnvelope::decode(&trailing).expect_err("size mismatch must fail");
        assert!(err.to_string().contains("size mismatch"), "{err}");

        let mut oversized = env;
        oversized.header_bytes = (MAX_HYBRID_PAGE_BYTES as u32) - 8;
        oversized.payload_bytes = 16;
        assert!(oversized.validate().is_err());
    }

    #[test]
    fn hybrid_state_envelope_rejects_bad_magic_version_flags_and_tmax() {
        let mut env = envelope(HybridFamily::Cascade);
        env.magic = *b"MKKV"; // Bolt MongrelKV 4-byte wire magic
        assert!(env.validate().is_err(), "unknown magic must fail closed");

        let mut env = envelope(HybridFamily::Qwen4);
        env.version = 2;
        assert!(env.validate().is_err());

        let mut bytes = encode(&envelope(HybridFamily::Qwen4));
        bytes[6..8].copy_from_slice(&1u16.to_le_bytes());
        let err = HybridEnvelope::decode(&bytes).expect_err("thinking bit must fail");
        assert!(err.to_string().contains("enable_thinking"), "{err}");

        let mut env = envelope(HybridFamily::Cascade);
        env.n_pos = 65;
        let err = env.validate().expect_err("n_pos > tmax must fail");
        assert!(err.to_string().contains("exceeds tmax"), "{err}");
    }

    #[test]
    fn hybrid_state_envelope_fingerprint_checks_fail_closed() {
        let env = envelope(HybridFamily::Cascade);
        env.verify_fingerprints(Some(&fp(1)), Some(&fp(2)), Some(&fp(3)))
            .expect("matching fingerprints verify");
        assert!(env.verify_fingerprints(None, Some(&fp(2)), None).is_err());
        assert!(env.verify_fingerprints(Some(&fp(1)), None, None).is_err());
        assert!(env
            .verify_fingerprints(Some(&fp(9)), Some(&fp(2)), None)
            .is_err());
        assert!(env
            .verify_fingerprints(Some(&fp(1)), Some(&fp(9)), None)
            .is_err());
        assert!(env
            .verify_fingerprints(Some(&fp(1)), Some(&fp(2)), Some(&fp(9)))
            .is_err());
    }

    #[test]
    fn hybrid_state_reader_is_bounds_checked_and_rejects_non_finite() {
        let mut r = HybridReader::new(&[1, 2]);
        assert!(r.take(3, "x").is_err());
        assert_eq!(r.u8("a").expect("u8"), 1);
        assert!(r.u16("b").is_err(), "one byte left cannot satisfy a u16");
        assert!(r.f32_vec(1, "c").is_err());

        let mut bytes = Vec::new();
        bytes.extend_from_slice(&f32::NAN.to_le_bytes());
        let mut r = HybridReader::new(&bytes);
        let err = r.f32_vec(1, "state").expect_err("NaN must fail closed");
        assert!(err.to_string().contains("non-finite"), "{err}");
    }

    #[test]
    fn hybrid_state_checked_byte_len_rejects_overflow() {
        assert_eq!(checked_byte_len(&[4, 8], "x").expect("len"), 32);
        assert!(checked_byte_len(&[u64::MAX, 4], "x").is_err());
        assert!(checked_byte_len(&[MAX_HYBRID_PAGE_BYTES as u64, 2], "x").is_err());
    }

    #[test]
    fn hybrid_state_v2_envelope_and_flags_fail_closed() {
        for family in [HybridFamily::Cascade, HybridFamily::Qwen4] {
            for quant in [
                HybridRecurrentQuant::Int8Group32,
                HybridRecurrentQuant::Bf16,
            ] {
                let mut env = HybridEnvelope::new_with_quant(
                    family,
                    16,
                    128,
                    fp(1),
                    fp(2),
                    fp(3),
                    fp(4),
                    quant,
                );
                env.header_bytes = (HYBRID_ENVELOPE_BYTES + 4) as u32;
                env.payload_bytes = 4;
                let bytes = encode(&env);
                let decoded = HybridEnvelope::decode(&bytes).expect("decode v2 envelope");
                assert_eq!(decoded, env);
                assert_eq!(decoded.version, HYBRID_STATE_PAGE_VERSION_V2);
                assert_eq!(decoded.recurrent_quant().expect("quant"), quant);
            }
        }

        // v2 with flags==0, thinking bit set, unknown quant code, reserved bit, v3 with wrong header_bytes,
        // or unsupported version 4 all fail closed.
        for (ver, flags) in [
            (2u16, 0x0000u16),
            (2, 0x0001),
            (2, 0x0003),
            (2, 0x0006),
            (2, 0x0012),
            (1, HYBRID_FLAG_RECURRENT_QUANT_INT8_G32),
            (3, HYBRID_FLAG_RECURRENT_QUANT_INT8_G32),
            (4, HYBRID_FLAG_RECURRENT_QUANT_INT8_G32),
        ] {
            let mut env = envelope(HybridFamily::Qwen4);
            env.version = ver;
            env.flags = flags;
            assert!(
                env.validate().is_err(),
                "version={ver} flags=0x{flags:04x} must fail closed"
            );
        }

        // Valid MHSP v3 envelope accepts FP32 (0x0000), Int8Group32 (0x0002), and Bf16 (0x0004)
        // with header_bytes == 272, and rejects CHSP v3, thinking bit, reserved bits, or bad quant codes.
        for quant in [
            HybridRecurrentQuant::Fp32,
            HybridRecurrentQuant::Int8Group32,
            HybridRecurrentQuant::Bf16,
        ] {
            let mut env =
                HybridEnvelope::new_mhsp_v3_with_quant(73, 4096, fp(1), fp(2), fp(3), fp(4), quant);
            env.payload_bytes = 4;
            let mut bytes = Vec::new();
            env.encode_into(&mut bytes).expect("encode v3 envelope");
            bytes.extend_from_slice(
                &[0u8; (HYBRID_MHSP_V3_HEADER_BYTES - HYBRID_ENVELOPE_BYTES) + 4],
            );
            let decoded = HybridEnvelope::decode(&bytes).expect("decode v3 envelope");
            assert_eq!(decoded, env);
            assert_eq!(decoded.version, HYBRID_STATE_PAGE_VERSION_V3);
            assert_eq!(decoded.header_bytes as usize, HYBRID_MHSP_V3_HEADER_BYTES);
            assert_eq!(decoded.recurrent_quant().expect("quant"), quant);
        }
        let mut chsp_v3 = HybridEnvelope::new_mhsp_v3_with_quant(
            73,
            4096,
            fp(1),
            fp(2),
            fp(3),
            fp(4),
            HybridRecurrentQuant::Fp32,
        );
        chsp_v3.magic = CHSP_MAGIC;
        assert!(chsp_v3.validate().is_err(), "CHSP v3 must fail closed");
        for bad_flags in [0x0001u16, 0x0003, 0x0006, 0x0008, 0x0010, 0x0012] {
            let mut bad_v3 = HybridEnvelope::new_mhsp_v3_with_quant(
                73,
                4096,
                fp(1),
                fp(2),
                fp(3),
                fp(4),
                HybridRecurrentQuant::Fp32,
            );
            bad_v3.flags = bad_flags;
            assert!(
                bad_v3.validate().is_err(),
                "MHSP v3 flags=0x{bad_flags:04x} must fail closed"
            );
        }

        assert_eq!(
            HybridRecurrentQuant::from_cli_str("fp32").unwrap(),
            HybridRecurrentQuant::Fp32
        );
        assert_eq!(
            HybridRecurrentQuant::from_cli_str("int8_g32").unwrap(),
            HybridRecurrentQuant::Int8Group32
        );
        assert_eq!(
            HybridRecurrentQuant::from_cli_str("bf16").unwrap(),
            HybridRecurrentQuant::Bf16
        );
        assert!(HybridRecurrentQuant::from_cli_str("int2").is_err());
    }

    #[test]
    fn hybrid_recurrent_quant_round_trip_subnormal_clamp_and_adversarial_decode() {
        // 1. Mixed-magnitude vector with non-multiple-of-32 tail (37 elements).
        let vals: Vec<f32> = (0..37)
            .map(|i| ((i as f32) - 18.0) * 0.137 + if i % 5 == 0 { 2.5 } else { -0.4 })
            .collect();
        for quant in [
            HybridRecurrentQuant::Int8Group32,
            HybridRecurrentQuant::Bf16,
        ] {
            let mut raw = Vec::new();
            push_recurrent_state(&mut raw, &vals, quant, "test").expect("encode");
            assert_eq!(
                raw.len(),
                quant.encoded_byte_len(vals.len(), "test").expect("len")
            );
            let mut r = HybridReader::new(&raw);
            let dec = r
                .recurrent_state_vec(vals.len(), quant, "test")
                .expect("decode");
            r.expect_end("test").expect("consumed all");
            let dot: f64 = vals
                .iter()
                .zip(dec.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum();
            let na: f64 = vals
                .iter()
                .map(|&a| (a as f64) * (a as f64))
                .sum::<f64>()
                .sqrt();
            let nb: f64 = dec
                .iter()
                .map(|&b| (b as f64) * (b as f64))
                .sum::<f64>()
                .sqrt();
            let cos = dot / (na * nb);
            assert!(cos > 0.9999, "{quant:?} cosine too low: {cos}");
        }

        // 2. Codex #721 subnormal scale underflow regression: values around 1e-6 where
        //    amax / 127 = 7.87e-9 underflows naive FP16 to 0 MUST clamp to 0x0001 (2^-24)
        //    instead of falling back to scale=1.0 and wiping the block to zero!
        let small: Vec<f32> = (0..32)
            .map(|i| if i % 2 == 0 { 1.0e-6 } else { -7.5e-7 })
            .collect();
        let mut raw_small = Vec::new();
        push_recurrent_state(
            &mut raw_small,
            &small,
            HybridRecurrentQuant::Int8Group32,
            "small",
        )
        .expect("encode small");
        assert_eq!(u16::from_le_bytes([raw_small[0], raw_small[1]]), 0x0001);
        let mut rs = HybridReader::new(&raw_small);
        let dec_small = rs
            .recurrent_state_vec(32, HybridRecurrentQuant::Int8Group32, "small")
            .expect("decode small");
        for (&orig, &got) in small.iter().zip(dec_small.iter()) {
            assert_ne!(got, 0.0, "weak association must not be wiped to zero");
            let rel = (orig - got).abs() / orig.abs();
            assert!(rel < 0.05, "orig={orig} got={got} rel={rel}");
        }

        // 3. Sub-ULP decayed channel (< 2^-25) canonicalizes cleanly to zero block (scale=0, q=0).
        let tiny = vec![1.0e-12f32; 32];
        let mut raw_tiny = Vec::new();
        push_recurrent_state(
            &mut raw_tiny,
            &tiny,
            HybridRecurrentQuant::Int8Group32,
            "tiny",
        )
        .expect("encode tiny");
        assert!(raw_tiny.iter().all(|&b| b == 0));
        let dec_tiny = HybridReader::new(&raw_tiny)
            .recurrent_state_vec(32, HybridRecurrentQuant::Int8Group32, "tiny")
            .expect("decode tiny");
        assert!(dec_tiny.iter().all(|&v| v == 0.0));

        // 4. FP16 scale overflow & non-finite inputs fail closed.
        let mut sink = Vec::new();
        assert!(push_recurrent_state(
            &mut sink,
            &[1.0e10f32; 32],
            HybridRecurrentQuant::Int8Group32,
            "overflow",
        )
        .is_err());
        assert!(push_recurrent_state(
            &mut sink,
            &[f32::NAN; 4],
            HybridRecurrentQuant::Int8Group32,
            "nan",
        )
        .is_err());
        assert!(push_recurrent_state(
            &mut sink,
            &[f32::INFINITY; 4],
            HybridRecurrentQuant::Bf16,
            "inf",
        )
        .is_err());
        // P1-1 regression: finite FP32 values >= 0x7F7F_8000 (e.g. ±f32::MAX) round to ±Inf in
        // BF16 and must fail closed on encode instead of emitting unreadable pages.
        for ov in [f32::MAX, f32::MIN, f32::from_bits(0x7F7F_8000)] {
            assert!(
                push_recurrent_state(&mut sink, &[ov], HybridRecurrentQuant::Bf16, "bf16_ov")
                    .is_err(),
                "BF16 encode must reject RNE overflow for {ov:e}"
            );
        }

        // 5. Adversarial Int8Group32 decode bytes all fail closed.
        for bad in [
            vec![0x00, 0x80, 0x00, 0x00], // -0.0 negative scale
            vec![0x01, 0x80, 0x01, 0x00], // negative subnormal scale
            vec![0x00, 0x7C, 0x01, 0x00], // +Inf scale
            vec![0x00, 0x7E, 0x01, 0x00], // NaN scale
            vec![0x00, 0x00, 0x01, 0x00], // zero scale with non-zero q
            vec![0x00, 0x3C, 0x80, 0x00], // non-canonical q == -128
        ] {
            let mut r = HybridReader::new(&bad);
            assert!(
                r.recurrent_state_vec(2, HybridRecurrentQuant::Int8Group32, "bad")
                    .is_err(),
                "corrupt Int8Group32 bytes {bad:02x?} must fail closed"
            );
        }
        // Non-finite BF16 (+Inf = 0x7F80) fails closed.
        assert!(HybridReader::new(&[0x80, 0x7F])
            .recurrent_state_vec(1, HybridRecurrentQuant::Bf16, "bad_bf16")
            .is_err());
    }
}
