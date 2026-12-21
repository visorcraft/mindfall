use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{MindfallError, Result};
use crate::ledger::{constant_time_eq, hmac_sha256_hex};

pub const CARTRIDGE_FORMAT_VERSION: u32 = 1;

/// Single immutable entry packaged inside a versioned hot-memory cartridge (P6.4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CartridgeEntry {
    pub memory_id: i64,
    pub revision_ts: i64,
    pub symbol_path: String,
    pub raw_bytes: Vec<u8>,
    pub latent_bytes: Option<Vec<u8>>,
}

/// Self-verifying header pinning scope, policy generation, and model/tokenizer/embedder
/// compatibility for a hot-memory cartridge (P6.4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CartridgeHeader {
    pub format_version: u32,
    pub cartridge_id: String,
    pub tenant_id: i64,
    pub repo_id: i64,
    pub policy_generation: u64,
    pub model_fingerprint: String,
    pub tokenizer_fingerprint: String,
    pub embedder_fingerprint: String,
    pub entry_count: usize,
    pub payload_sha256: String,
    /// Optional `HMAC-SHA256` authenticating all header fields (and transitively `payload_sha256`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cartridge_hmac_hex: Option<String>,
}

impl CartridgeHeader {
    fn canonical_signing_bytes(&self) -> Result<Vec<u8>> {
        let mut unsigned = self.clone();
        unsigned.cartridge_hmac_hex = None;
        Ok(serde_json::to_vec(&unsigned)?)
    }

    pub fn sign_hmac(&mut self, key: &[u8]) -> Result<()> {
        if key.is_empty() {
            return Err(MindfallError::Validation(
                "cartridge HMAC key must not be empty".into(),
            ));
        }
        let msg = self.canonical_signing_bytes()?;
        self.cartridge_hmac_hex = Some(hmac_sha256_hex(key, &msg));
        Ok(())
    }

    pub fn verify_hmac(&self, key: &[u8]) -> Result<()> {
        if key.is_empty() {
            return Err(MindfallError::Validation(
                "cartridge HMAC key must not be empty".into(),
            ));
        }
        let Some(ref tag) = self.cartridge_hmac_hex else {
            return Err(MindfallError::Authorization(format!(
                "cartridge '{}' missing required cartridge_hmac_hex signature",
                self.cartridge_id
            )));
        };
        let msg = self.canonical_signing_bytes()?;
        let expected = hmac_sha256_hex(key, &msg);
        if !constant_time_eq(tag.as_bytes(), expected.as_bytes()) {
            return Err(MindfallError::Authorization(format!(
                "cartridge '{}' HMAC-SHA256 authentication failed",
                self.cartridge_id
            )));
        }
        Ok(())
    }
}

/// Complete portable hot-memory cartridge bundle (P6.4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotMemoryCartridge {
    pub header: CartridgeHeader,
    pub entries: Vec<CartridgeEntry>,
}

fn compute_entries_sha256(entries: &[CartridgeEntry]) -> String {
    let mut hasher = Sha256::new();
    for e in entries {
        hasher.update(e.memory_id.to_be_bytes());
        hasher.update(e.revision_ts.to_be_bytes());
        hasher.update((e.symbol_path.len() as u64).to_be_bytes());
        hasher.update(e.symbol_path.as_bytes());
        hasher.update((e.raw_bytes.len() as u64).to_be_bytes());
        hasher.update(&e.raw_bytes);
        match &e.latent_bytes {
            Some(lat) => {
                hasher.update([0x01]);
                hasher.update((lat.len() as u64).to_be_bytes());
                hasher.update(lat);
            }
            None => hasher.update([0x00]),
        }
    }
    let mut out = String::with_capacity(64);
    for b in hasher.finalize() {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Canonically sort entries, hash their contents, and serialize a versioned hot-memory
/// cartridge bundle (P6.4).
#[allow(clippy::too_many_arguments)]
pub fn pack_hot_cartridge(
    cartridge_id: impl Into<String>,
    tenant_id: i64,
    repo_id: i64,
    policy_generation: u64,
    model_fp: impl Into<String>,
    tokenizer_fp: impl Into<String>,
    embedder_fp: impl Into<String>,
    entries: Vec<CartridgeEntry>,
) -> Result<Vec<u8>> {
    pack_hot_cartridge_signed(
        cartridge_id,
        tenant_id,
        repo_id,
        policy_generation,
        model_fp,
        tokenizer_fp,
        embedder_fp,
        entries,
        None,
    )
}

/// Canonically sort entries, hash their contents, optionally sign the header with
/// `HMAC-SHA256`, and serialize a versioned hot-memory cartridge bundle.
#[allow(clippy::too_many_arguments)]
pub fn pack_hot_cartridge_signed(
    cartridge_id: impl Into<String>,
    tenant_id: i64,
    repo_id: i64,
    policy_generation: u64,
    model_fp: impl Into<String>,
    tokenizer_fp: impl Into<String>,
    embedder_fp: impl Into<String>,
    mut entries: Vec<CartridgeEntry>,
    hmac_key: Option<&[u8]>,
) -> Result<Vec<u8>> {
    entries.sort_by_key(|e| (e.memory_id, e.revision_ts));
    let payload_sha256 = compute_entries_sha256(&entries);
    let mut header = CartridgeHeader {
        format_version: CARTRIDGE_FORMAT_VERSION,
        cartridge_id: cartridge_id.into(),
        tenant_id,
        repo_id,
        policy_generation,
        model_fingerprint: model_fp.into(),
        tokenizer_fingerprint: tokenizer_fp.into(),
        embedder_fingerprint: embedder_fp.into(),
        entry_count: entries.len(),
        payload_sha256,
        cartridge_hmac_hex: None,
    };
    if let Some(key) = hmac_key {
        header.sign_hmac(key)?;
    }
    let bundle = HotMemoryCartridge { header, entries };
    Ok(serde_json::to_vec(&bundle)?)
}

/// Deserialize and verify a hot-memory cartridge fail-closed across format version,
/// scope, policy generation, model/tokenizer/embedder fingerprints, entry count,
/// and payload SHA-256 integrity (P6.4).
pub fn unpack_and_verify_cartridge(
    bytes: &[u8],
    expected_tenant: i64,
    expected_repo: i64,
    min_policy_gen: u64,
    expected_model_fp: &str,
    expected_tokenizer_fp: &str,
    expected_embedder_fp: &str,
) -> Result<HotMemoryCartridge> {
    unpack_and_verify_cartridge_with_key(
        bytes,
        expected_tenant,
        expected_repo,
        min_policy_gen,
        expected_model_fp,
        expected_tokenizer_fp,
        expected_embedder_fp,
        None,
    )
}

/// Same as `unpack_and_verify_cartridge`, additionally requiring and verifying a
/// valid `HMAC-SHA256` signature when `hmac_key` is `Some`.
#[allow(clippy::too_many_arguments)]
pub fn unpack_and_verify_cartridge_with_key(
    bytes: &[u8],
    expected_tenant: i64,
    expected_repo: i64,
    min_policy_gen: u64,
    expected_model_fp: &str,
    expected_tokenizer_fp: &str,
    expected_embedder_fp: &str,
    hmac_key: Option<&[u8]>,
) -> Result<HotMemoryCartridge> {
    let bundle: HotMemoryCartridge = serde_json::from_slice(bytes)?;
    let h = &bundle.header;
    if let Some(key) = hmac_key {
        h.verify_hmac(key)?;
    }
    if h.format_version != CARTRIDGE_FORMAT_VERSION {
        return Err(MindfallError::Validation(format!(
            "unsupported cartridge format_version {}",
            h.format_version
        )));
    }
    if h.tenant_id != expected_tenant || h.repo_id != expected_repo {
        return Err(MindfallError::Authorization(format!(
            "cartridge '{}' scope mismatch (got tenant={} repo={}, expected tenant={expected_tenant} repo={expected_repo})",
            h.cartridge_id, h.tenant_id, h.repo_id
        )));
    }
    if h.policy_generation < min_policy_gen {
        return Err(MindfallError::Authorization(format!(
            "cartridge '{}' policy_generation {} revoked (min={min_policy_gen})",
            h.cartridge_id, h.policy_generation
        )));
    }
    if h.model_fingerprint != expected_model_fp
        || h.tokenizer_fingerprint != expected_tokenizer_fp
        || h.embedder_fingerprint != expected_embedder_fp
    {
        return Err(MindfallError::Validation(format!(
            "cartridge '{}' fingerprint mismatch (model/tokenizer/embedder)",
            h.cartridge_id
        )));
    }
    if h.entry_count != bundle.entries.len() {
        return Err(MindfallError::Validation(format!(
            "cartridge '{}' entry_count {} != actual {}",
            h.cartridge_id,
            h.entry_count,
            bundle.entries.len()
        )));
    }
    let computed = compute_entries_sha256(&bundle.entries);
    if computed != h.payload_sha256 {
        return Err(MindfallError::Validation(format!(
            "cartridge '{}' SHA-256 tamper detected",
            h.cartridge_id
        )));
    }
    Ok(bundle)
}
