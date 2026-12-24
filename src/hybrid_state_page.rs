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
/// Only wire version this module accepts.
pub const HYBRID_STATE_PAGE_VERSION: u16 = 1;
/// Hard ceiling on one hybrid-state page (256 MiB).
pub const MAX_HYBRID_PAGE_BYTES: usize = 256 * 1024 * 1024;
/// Fixed common-envelope size in bytes.
pub const HYBRID_ENVELOPE_BYTES: usize = 152;
/// Raw SHA-256 fingerprint width.
pub const HYBRID_FINGERPRINT_BYTES: usize = 32;

/// `flags` bit 0 carries `enable_thinking`, which must be 0.
const FLAG_ENABLE_THINKING: u16 = 0x0001;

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
    /// Build an envelope for `family` with every required field set explicitly.
    pub fn new(
        family: HybridFamily,
        n_pos: u32,
        tmax: u32,
        model_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        tokenizer_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        adapter_fingerprint: [u8; HYBRID_FINGERPRINT_BYTES],
        prefix_token_sha256: [u8; HYBRID_FINGERPRINT_BYTES],
    ) -> Self {
        Self {
            magic: family.magic(),
            version: HYBRID_STATE_PAGE_VERSION,
            flags: 0,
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
        self.family()?;
        if self.version != HYBRID_STATE_PAGE_VERSION {
            return Err(MindfallError::Validation(format!(
                "unsupported hybrid-state page version {}",
                self.version
            )));
        }
        if self.enable_thinking() {
            return Err(MindfallError::Validation(
                "hybrid-state page flags bit 0 (enable_thinking) must be 0".into(),
            ));
        }
        if self.flags & !FLAG_ENABLE_THINKING != 0 {
            return Err(MindfallError::Validation(format!(
                "hybrid-state page reserved flag bits must be zero (flags=0x{:04x})",
                self.flags
            )));
        }
        if (self.header_bytes as usize) < HYBRID_ENVELOPE_BYTES {
            return Err(MindfallError::Validation(format!(
                "hybrid-state header_bytes {} is smaller than the {} byte envelope",
                self.header_bytes, HYBRID_ENVELOPE_BYTES
            )));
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

    /// Decode and fully validate the envelope prefix of `bytes`.
    ///
    /// Requires `bytes.len() == header_bytes + payload_bytes` and `<= 256 MiB`.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < HYBRID_ENVELOPE_BYTES {
            return Err(MindfallError::Validation(format!(
                "hybrid-state page truncated: {} bytes < {HYBRID_ENVELOPE_BYTES} byte envelope",
                bytes.len()
            )));
        }
        if bytes.len() > MAX_HYBRID_PAGE_BYTES {
            return Err(MindfallError::Validation(format!(
                "hybrid-state page {} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling",
                bytes.len()
            )));
        }
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&bytes[0..4]);
        let fp = |offset: usize| -> Result<[u8; HYBRID_FINGERPRINT_BYTES]> {
            let mut out = [0u8; HYBRID_FINGERPRINT_BYTES];
            let slice = bytes
                .get(offset..offset + HYBRID_FINGERPRINT_BYTES)
                .ok_or_else(|| {
                    MindfallError::Validation("hybrid-state envelope fingerprint truncated".into())
                })?;
            out.copy_from_slice(slice);
            Ok(out)
        };
        let env = Self {
            magic,
            version: read_u16(bytes, 4)?,
            flags: read_u16(bytes, 6)?,
            header_bytes: read_u32(bytes, 8)?,
            payload_bytes: read_u32(bytes, 12)?,
            n_pos: read_u32(bytes, 16)?,
            tmax: read_u32(bytes, 20)?,
            model_fingerprint: fp(24)?,
            tokenizer_fingerprint: fp(56)?,
            adapter_fingerprint: fp(88)?,
            prefix_token_sha256: fp(120)?,
        };
        env.validate()?;
        let total = env.declared_total_bytes()?;
        if total != bytes.len() {
            return Err(MindfallError::Validation(format!(
                "hybrid-state page size mismatch: declared {total} bytes, got {}",
                bytes.len()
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
}
