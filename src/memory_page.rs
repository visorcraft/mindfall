use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{MindfallError, Result};
use crate::kv_economics::{BoltKvGeometry, MongrelKvScope};

/// Canonical magic header for binary `MongrelKV` page payloads (`MKKV` v1).
pub const MKKV_MAGIC: &[u8; 4] = b"MKKV";
/// Canonical wire version for `MKKV` binary payloads.
pub const MKKV_VERSION: u16 = 1;
/// Upper bound on decoded/encoded `MKKV` blob size (256 MiB).
pub const MAX_MKKV_BLOB_BYTES: usize = 256 * 1024 * 1024;
/// Fixed `MKKV` v1 file header size in bytes.
pub const MKKV_HEADER_BYTES: usize = 20;
/// Fixed `MKKV` v1 per-layer descriptor size in bytes.
pub const MKKV_LAYER_DESC_BYTES: usize = 22;

/// Quantization layout stored inside an `MKKV` v1 binary page payload.
///
/// For `Int4Group32`, signed two's-complement 4-bit integers in `[-8, 7]` are
/// packed as `(q & 0x0F)` two per byte (low nibble = even element index,
/// high nibble = odd element index), with IEEE-754 FP16 per-group scales
/// (`group_size = 32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvQuantKind {
    Bf16 = 0,
    Int8Group32 = 1,
    Int4Group32 = 2,
}

impl KvQuantKind {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Bf16),
            1 => Some(Self::Int8Group32),
            2 => Some(Self::Int4Group32),
            _ => None,
        }
    }

    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn group_size(self) -> u16 {
        match self {
            Self::Bf16 => 0,
            Self::Int8Group32 | Self::Int4Group32 => 32,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Int8Group32 => "int8_g32",
            Self::Int4Group32 => "int4_g32",
        }
    }
}

pub fn scope_to_wire_id(scope: MongrelKvScope) -> u8 {
    match scope {
        MongrelKvScope::Full0To23 => 0,
        MongrelKvScope::Top17To23 => 1,
        MongrelKvScope::Donor22To23 => 2,
        MongrelKvScope::Donor23Only => 3,
        MongrelKvScope::Fa5To23GlobalOnly => 4,
        MongrelKvScope::FaPlus22 => 5,
        MongrelKvScope::FaPlusTop17 => 6,
        MongrelKvScope::Top11To23 => 7,
    }
}

pub fn scope_from_wire_id(id: u8) -> Result<MongrelKvScope> {
    match id {
        0 => Ok(MongrelKvScope::Full0To23),
        1 => Ok(MongrelKvScope::Top17To23),
        2 => Ok(MongrelKvScope::Donor22To23),
        3 => Ok(MongrelKvScope::Donor23Only),
        4 => Ok(MongrelKvScope::Fa5To23GlobalOnly),
        5 => Ok(MongrelKvScope::FaPlus22),
        6 => Ok(MongrelKvScope::FaPlusTop17),
        7 => Ok(MongrelKvScope::Top11To23),
        other => Err(MindfallError::Validation(format!(
            "unknown MKKV scope_id {other}"
        ))),
    }
}

/// One owning decoder layer's packed K/V tensors inside an `MKKV` v1 blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MongrelKvLayerBlob {
    pub layer_id: u16,
    pub head_dim: u16,
    pub is_global: bool,
    pub k_data: Vec<u8>,
    pub v_data: Vec<u8>,
    pub k_scales_f16: Vec<u8>,
    pub v_scales_f16: Vec<u8>,
}

/// Canonical `MKKV` v1 binary page payload matching Bolt E4B KV geometry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MongrelKvPageBlob {
    pub scope: MongrelKvScope,
    pub quant: KvQuantKind,
    pub group_size: u16,
    pub n_tokens: u32,
    pub n_kv_heads: u16,
    pub layers: Vec<MongrelKvLayerBlob>,
}

fn expected_layer_lengths(
    quant: KvQuantKind,
    n_tokens: u32,
    n_kv_heads: u16,
    head_dim: u16,
) -> Result<(usize, usize)> {
    if n_tokens == 0 {
        return Err(MindfallError::Validation(
            "MKKV n_tokens must be >= 1".into(),
        ));
    }
    let n_el = (n_tokens as usize)
        .checked_mul(n_kv_heads as usize)
        .and_then(|v| v.checked_mul(head_dim as usize))
        .ok_or_else(|| MindfallError::Validation("MKKV element count overflow".into()))?;
    match quant {
        KvQuantKind::Bf16 => {
            let data_len = n_el
                .checked_mul(2)
                .ok_or_else(|| MindfallError::Validation("MKKV BF16 byte size overflow".into()))?;
            Ok((data_len, 0))
        }
        KvQuantKind::Int8Group32 => {
            if !head_dim.is_multiple_of(32) {
                return Err(MindfallError::Validation(format!(
                    "MKKV int8_g32 head_dim ({head_dim}) must be a multiple of 32"
                )));
            }
            let scales_len = (n_el / 32).checked_mul(2).ok_or_else(|| {
                MindfallError::Validation("MKKV int8_g32 scales size overflow".into())
            })?;
            Ok((n_el, scales_len))
        }
        KvQuantKind::Int4Group32 => {
            if !head_dim.is_multiple_of(32) {
                return Err(MindfallError::Validation(format!(
                    "MKKV int4_g32 head_dim ({head_dim}) must be a multiple of 32"
                )));
            }
            if !n_el.is_multiple_of(2) {
                return Err(MindfallError::Validation(
                    "MKKV int4_g32 element count must be even".into(),
                ));
            }
            let scales_len = (n_el / 32).checked_mul(2).ok_or_else(|| {
                MindfallError::Validation("MKKV int4_g32 scales size overflow".into())
            })?;
            Ok((n_el / 2, scales_len))
        }
    }
}

fn validate_mkkv_page(blob: &MongrelKvPageBlob) -> Result<()> {
    let geom = BoltKvGeometry::nemotron_bolt_e4b();
    if blob.n_tokens == 0 {
        return Err(MindfallError::Validation(
            "MKKV n_tokens must be >= 1".into(),
        ));
    }
    if blob.n_kv_heads as usize != geom.local_nkv || blob.n_kv_heads as usize != geom.global_nkv {
        return Err(MindfallError::Validation(format!(
            "MKKV n_kv_heads ({}) does not match Bolt E4B ({})",
            blob.n_kv_heads, geom.local_nkv
        )));
    }
    let expected_gs = blob.quant.group_size();
    if blob.group_size != expected_gs {
        return Err(MindfallError::Validation(format!(
            "MKKV group_size ({}) does not match {} (expected {expected_gs})",
            blob.group_size,
            blob.quant.as_str()
        )));
    }
    let expected_layers = blob.scope.layer_ids();
    if blob.layers.len() != expected_layers.len() {
        return Err(MindfallError::Validation(format!(
            "MKKV layer count ({}) does not match scope {} ({})",
            blob.layers.len(),
            blob.scope.as_str(),
            expected_layers.len()
        )));
    }
    for (idx, layer) in blob.layers.iter().enumerate() {
        let exp_id = expected_layers[idx];
        if layer.layer_id != exp_id {
            return Err(MindfallError::Validation(format!(
                "MKKV layer[{idx}] id ({}) does not match expected {exp_id} for scope {}",
                layer.layer_id,
                blob.scope.as_str()
            )));
        }
        let exp_global = MongrelKvScope::is_global_layer(exp_id);
        if layer.is_global != exp_global {
            return Err(MindfallError::Validation(format!(
                "MKKV layer {exp_id} is_global={} does not match expected {exp_global}",
                layer.is_global
            )));
        }
        let exp_head_dim = if exp_global {
            geom.global_head_dim
        } else {
            geom.local_head_dim
        } as u16;
        if layer.head_dim != exp_head_dim {
            return Err(MindfallError::Validation(format!(
                "MKKV layer {exp_id} head_dim ({}) does not match expected {exp_head_dim}",
                layer.head_dim
            )));
        }
        let (exp_data_len, exp_scales_len) =
            expected_layer_lengths(blob.quant, blob.n_tokens, blob.n_kv_heads, layer.head_dim)?;
        if layer.k_data.len() != exp_data_len || layer.v_data.len() != exp_data_len {
            return Err(MindfallError::Validation(format!(
                "MKKV layer {exp_id} k/v byte length ({}/{}) != expected {exp_data_len}",
                layer.k_data.len(),
                layer.v_data.len()
            )));
        }
        if layer.k_scales_f16.len() != exp_scales_len || layer.v_scales_f16.len() != exp_scales_len
        {
            return Err(MindfallError::Validation(format!(
                "MKKV layer {exp_id} k/v scale byte length ({}/{}) != expected {exp_scales_len}",
                layer.k_scales_f16.len(),
                layer.v_scales_f16.len()
            )));
        }
    }
    Ok(())
}

/// Encode a `MongrelKvPageBlob` into canonical little-endian `MKKV` v1 bytes.
pub fn encode_mongrel_kv_blob(blob: &MongrelKvPageBlob) -> Result<Vec<u8>> {
    validate_mkkv_page(blob)?;
    let mut total = MKKV_HEADER_BYTES;
    for l in &blob.layers {
        total = total
            .checked_add(MKKV_LAYER_DESC_BYTES)
            .and_then(|v| v.checked_add(l.k_data.len()))
            .and_then(|v| v.checked_add(l.v_data.len()))
            .and_then(|v| v.checked_add(l.k_scales_f16.len()))
            .and_then(|v| v.checked_add(l.v_scales_f16.len()))
            .ok_or_else(|| MindfallError::Validation("MKKV encoded size overflow".into()))?;
    }
    if total > MAX_MKKV_BLOB_BYTES {
        return Err(MindfallError::Validation(format!(
            "MKKV blob size {total} exceeds limit {MAX_MKKV_BLOB_BYTES}"
        )));
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(MKKV_MAGIC);
    out.extend_from_slice(&MKKV_VERSION.to_le_bytes());
    out.push(scope_to_wire_id(blob.scope));
    out.push(blob.quant.as_u8());
    out.extend_from_slice(&blob.group_size.to_le_bytes());
    out.extend_from_slice(&blob.n_kv_heads.to_le_bytes());
    out.extend_from_slice(&blob.n_tokens.to_le_bytes());
    out.extend_from_slice(&(blob.layers.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // flags

    for l in &blob.layers {
        let k_len = u32::try_from(l.k_data.len())
            .map_err(|_| MindfallError::Validation("MKKV k_data length exceeds u32".into()))?;
        let v_len = u32::try_from(l.v_data.len())
            .map_err(|_| MindfallError::Validation("MKKV v_data length exceeds u32".into()))?;
        let ks_len = u32::try_from(l.k_scales_f16.len())
            .map_err(|_| MindfallError::Validation("MKKV k_scales length exceeds u32".into()))?;
        let vs_len = u32::try_from(l.v_scales_f16.len())
            .map_err(|_| MindfallError::Validation("MKKV v_scales length exceeds u32".into()))?;
        out.extend_from_slice(&l.layer_id.to_le_bytes());
        out.extend_from_slice(&l.head_dim.to_le_bytes());
        out.push(u8::from(l.is_global));
        out.push(0u8); // reserved
        out.extend_from_slice(&k_len.to_le_bytes());
        out.extend_from_slice(&v_len.to_le_bytes());
        out.extend_from_slice(&ks_len.to_le_bytes());
        out.extend_from_slice(&vs_len.to_le_bytes());
        out.extend_from_slice(&l.k_data);
        out.extend_from_slice(&l.v_data);
        out.extend_from_slice(&l.k_scales_f16);
        out.extend_from_slice(&l.v_scales_f16);
    }
    Ok(out)
}

/// Decode and strictly validate a canonical little-endian `MKKV` v1 binary payload.
pub fn decode_mongrel_kv_blob(bytes: &[u8]) -> Result<MongrelKvPageBlob> {
    if bytes.len() > MAX_MKKV_BLOB_BYTES {
        return Err(MindfallError::Validation(format!(
            "MKKV blob length {} exceeds limit {MAX_MKKV_BLOB_BYTES}",
            bytes.len()
        )));
    }
    if bytes.len() < MKKV_HEADER_BYTES {
        return Err(MindfallError::Validation(format!(
            "MKKV blob truncated: {} bytes < {MKKV_HEADER_BYTES}-byte header",
            bytes.len()
        )));
    }
    if &bytes[0..4] != MKKV_MAGIC {
        return Err(MindfallError::Validation(
            "MKKV magic mismatch (expected 'MKKV')".into(),
        ));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != MKKV_VERSION {
        return Err(MindfallError::Validation(format!(
            "unsupported MKKV version {version} (expected {MKKV_VERSION})"
        )));
    }
    let scope = scope_from_wire_id(bytes[6])?;
    let quant = KvQuantKind::from_u8(bytes[7])
        .ok_or_else(|| MindfallError::Validation(format!("unknown MKKV quant_id {}", bytes[7])))?;
    let group_size = u16::from_le_bytes([bytes[8], bytes[9]]);
    let n_kv_heads = u16::from_le_bytes([bytes[10], bytes[11]]);
    let n_tokens = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let n_layers = u16::from_le_bytes([bytes[16], bytes[17]]) as usize;
    let flags = u16::from_le_bytes([bytes[18], bytes[19]]);
    if flags != 0 {
        return Err(MindfallError::Validation(format!(
            "unsupported non-zero MKKV flags 0x{flags:04x}"
        )));
    }

    let expected_layers = scope.layer_ids();
    if n_layers != expected_layers.len() {
        return Err(MindfallError::Validation(format!(
            "MKKV header n_layers ({n_layers}) != expected {} for scope {}",
            expected_layers.len(),
            scope.as_str()
        )));
    }

    let mut pos = MKKV_HEADER_BYTES;
    let mut layers = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        let desc_end = pos
            .checked_add(MKKV_LAYER_DESC_BYTES)
            .ok_or_else(|| MindfallError::Validation("MKKV offset overflow".into()))?;
        if desc_end > bytes.len() {
            return Err(MindfallError::Validation(
                "MKKV truncated layer descriptor".into(),
            ));
        }
        let d = &bytes[pos..desc_end];
        let layer_id = u16::from_le_bytes([d[0], d[1]]);
        let head_dim = u16::from_le_bytes([d[2], d[3]]);
        let is_global_byte = d[4];
        if is_global_byte > 1 {
            return Err(MindfallError::Validation(format!(
                "MKKV invalid is_global byte {is_global_byte}"
            )));
        }
        if d[5] != 0 {
            return Err(MindfallError::Validation(format!(
                "MKKV non-zero reserved descriptor byte 0x{:02x}",
                d[5]
            )));
        }
        let k_len = u32::from_le_bytes([d[6], d[7], d[8], d[9]]) as usize;
        let v_len = u32::from_le_bytes([d[10], d[11], d[12], d[13]]) as usize;
        let ks_len = u32::from_le_bytes([d[14], d[15], d[16], d[17]]) as usize;
        let vs_len = u32::from_le_bytes([d[18], d[19], d[20], d[21]]) as usize;
        pos = desc_end;

        let take_slice = |cursor: &mut usize, len: usize, label: &str| -> Result<Vec<u8>> {
            let end = cursor
                .checked_add(len)
                .ok_or_else(|| MindfallError::Validation("MKKV slice offset overflow".into()))?;
            if end > bytes.len() {
                return Err(MindfallError::Validation(format!(
                    "MKKV truncated {label}: need {len} bytes at offset {}",
                    *cursor
                )));
            }
            let out = bytes[*cursor..end].to_vec();
            *cursor = end;
            Ok(out)
        };
        let k_data = take_slice(&mut pos, k_len, "k_data")?;
        let v_data = take_slice(&mut pos, v_len, "v_data")?;
        let k_scales_f16 = take_slice(&mut pos, ks_len, "k_scales_f16")?;
        let v_scales_f16 = take_slice(&mut pos, vs_len, "v_scales_f16")?;

        layers.push(MongrelKvLayerBlob {
            layer_id,
            head_dim,
            is_global: is_global_byte == 1,
            k_data,
            v_data,
            k_scales_f16,
            v_scales_f16,
        });
    }

    if pos != bytes.len() {
        return Err(MindfallError::Validation(format!(
            "MKKV trailing bytes after payload: {} unexpected byte(s)",
            bytes.len() - pos
        )));
    }

    let blob = MongrelKvPageBlob {
        scope,
        quant,
        group_size,
        n_tokens,
        n_kv_heads,
        layers,
    };
    validate_mkkv_page(&blob)?;
    Ok(blob)
}

/// Per-page summary returned by `MemoryPageStore::inspect_all_pages`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageInspectionEntry {
    pub page_ref: String,
    pub ok: bool,
    pub error: Option<String>,
    pub raw_bytes: u64,
    pub latent_bytes: u64,
    pub mkkv_scope: Option<String>,
    pub mkkv_quant: Option<String>,
    pub mkkv_tokens: Option<u32>,
    pub layer_count: Option<usize>,
}

/// Directory-wide integrity report produced by `MemoryPageStore::inspect_all_pages`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageStoreInspectionReport {
    pub root: String,
    pub total_manifests: usize,
    pub valid_pages: usize,
    pub invalid_pages: usize,
    pub orphan_files: Vec<String>,
    pub total_raw_bytes: u64,
    pub total_latent_bytes: u64,
    pub pages: Vec<PageInspectionEntry>,
}

/// Execution transport view over one versioned logical memory page (P4.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PageTransport {
    Text,
    Literal,
    Latent,
}

/// Versioned logical memory-page manifest uniting Text, Literal, and Latent transports (P4.3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryPageManifest {
    pub memory_id: i64,
    pub revision_id: i64,
    pub parent_id: Option<i64>,
    pub lineage_id: i64,
    pub principal_scope: (i64, i64),
    pub policy_generation: u64,
    pub transaction_generation: u64,
    pub valid_from_ts: i64,
    pub valid_to_ts: i64,
    pub content_hash: String,
    pub source_byte_ranges: Vec<(usize, usize)>,
    pub tokenizer_fingerprint: String,
    pub token_ids: Vec<u32>,
    pub byte_token_map: Vec<(usize, usize)>,
    pub embedder_fingerprint: String,
    pub representation_kind: String,
    pub model_fingerprint: String,
    pub adapter_fingerprint: Option<String>,
    pub layer_set: Vec<u16>,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub quantization: String,
    pub position_contract: String,
    pub payload_reference: String,
    pub checksum: String,
}

impl MemoryPageManifest {
    /// Fail closed unless `layer_set` matches the exact sorted layer IDs for `scope`.
    pub fn validate_mongrel_kv_scope(&self, scope: MongrelKvScope) -> Result<()> {
        let expected = scope.layer_ids();
        if self.layer_set.as_slice() != expected {
            return Err(MindfallError::Validation(format!(
                "page {} layer_set {:?} does not match MongrelKvScope::{} ({:?})",
                self.payload_reference,
                self.layer_set,
                scope.as_str(),
                expected
            )));
        }
        Ok(())
    }
}

/// Immutable payload bundle associated with a `MemoryPageManifest` (P4.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagePayload {
    pub raw_bytes: Vec<u8>,
    pub latent_blob: Option<Vec<u8>>,
}

struct PageStoreLockGuard(PathBuf);

impl Drop for PageStoreLockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Directory-backed immutable staging store for versioned memory pages (P4.3).
///
/// Always stages into `*.tmp` and atomically renames into place; never mutates
/// existing published pages in place.
#[derive(Debug, Clone)]
pub struct MemoryPageStore {
    root: PathBuf,
}

pub fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn validate_safe_ref(page_ref: &str) -> Result<()> {
    if page_ref.is_empty()
        || page_ref.contains('/')
        || page_ref.contains('\\')
        || page_ref.contains("..")
    {
        return Err(MindfallError::Validation(format!(
            "invalid payload_reference '{page_ref}'"
        )));
    }
    Ok(())
}

impl MemoryPageStore {
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let root_buf = root.as_ref().to_path_buf();
        fs::create_dir_all(&root_buf)
            .map_err(|e| MindfallError::Runtime(format!("create page store dir: {e}")))?;
        Ok(Self { root: root_buf })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn write_atomic(target: &Path, bytes: &[u8]) -> Result<()> {
        let tmp = target.with_extension(format!(
            "{}.tmp",
            target
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("blob")
        ));
        fs::write(&tmp, bytes)
            .map_err(|e| MindfallError::Runtime(format!("write {}: {e}", tmp.display())))?;
        fs::rename(&tmp, target).map_err(|e| {
            MindfallError::Runtime(format!(
                "rename {} -> {}: {e}",
                tmp.display(),
                target.display()
            ))
        })?;
        Ok(())
    }

    /// Acquire the exclusive cross-process page-store lock (`_mindfall_pages.lock`)
    /// with a bounded retry so concurrent publish and maintenance serialize cleanly (Codex R10B P1-02).
    fn acquire_page_store_lock(&self) -> Result<PageStoreLockGuard> {
        let lock_path = self.root.join("_mindfall_pages.lock");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
        loop {
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(_file) => return Ok(PageStoreLockGuard(lock_path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if std::time::Instant::now() >= deadline {
                        return Err(MindfallError::Runtime(format!(
                            "page store lock busy ({}): {e}",
                            lock_path.display()
                        )));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(e) => {
                    return Err(MindfallError::Runtime(format!(
                        "page store lock unavailable ({}): {e}",
                        lock_path.display()
                    )));
                }
            }
        }
    }

    /// Stage immutable payloads and atomically publish the manifest under the shared store lock (P4.3, R10B P1-02).
    pub fn stage_and_publish(
        &self,
        manifest: &MemoryPageManifest,
        payload: &PagePayload,
    ) -> Result<()> {
        validate_safe_ref(&manifest.payload_reference)?;
        let _lock = self.acquire_page_store_lock()?;
        let raw_hash = sha256_bytes_hex(&payload.raw_bytes);
        if raw_hash != manifest.content_hash {
            return Err(MindfallError::Validation(format!(
                "page {} raw content_hash mismatch: computed {raw_hash}, manifest {}",
                manifest.payload_reference, manifest.content_hash
            )));
        }
        let mut combined_hasher = Sha256::new();
        combined_hasher.update(&payload.raw_bytes);
        if let Some(ref latent) = payload.latent_blob {
            combined_hasher.update([0x01]);
            combined_hasher.update(latent);
        } else {
            combined_hasher.update([0x00]);
        }
        let checksum_digest = combined_hasher.finalize();
        let mut computed_checksum = String::with_capacity(64);
        for b in checksum_digest {
            computed_checksum.push_str(&format!("{b:02x}"));
        }
        if computed_checksum != manifest.checksum {
            return Err(MindfallError::Validation(format!(
                "page {} checksum mismatch: computed {computed_checksum}, manifest {}",
                manifest.payload_reference, manifest.checksum
            )));
        }

        let raw_path = self
            .root
            .join(format!("{}.raw", manifest.payload_reference));
        Self::write_atomic(&raw_path, &payload.raw_bytes)?;
        if let Some(ref latent) = payload.latent_blob {
            let lat_path = self
                .root
                .join(format!("{}.lat", manifest.payload_reference));
            Self::write_atomic(&lat_path, latent)?;
        }
        let json = serde_json::to_vec_pretty(manifest)?;
        let man_path = self
            .root
            .join(format!("{}.manifest.json", manifest.payload_reference));
        Self::write_atomic(&man_path, &json)?;
        Ok(())
    }

    /// Load a published page and fail closed on checksum or tokenizer/model mismatch (P4.3).
    pub fn load_verified(
        &self,
        page_ref: &str,
        expected_tokenizer_fp: &str,
        expected_model_fp: &str,
        transport: PageTransport,
    ) -> Result<(MemoryPageManifest, Vec<u8>)> {
        validate_safe_ref(page_ref)?;
        let man_path = self.root.join(format!("{page_ref}.manifest.json"));
        let man_bytes = fs::read(&man_path)
            .map_err(|e| MindfallError::Runtime(format!("read {}: {e}", man_path.display())))?;
        let manifest: MemoryPageManifest = serde_json::from_slice(&man_bytes)?;
        if manifest.tokenizer_fingerprint != expected_tokenizer_fp {
            return Err(MindfallError::Validation(format!(
                "page {page_ref} tokenizer mismatch: got '{}', expected '{expected_tokenizer_fp}'",
                manifest.tokenizer_fingerprint
            )));
        }
        if transport == PageTransport::Latent && manifest.model_fingerprint != expected_model_fp {
            return Err(MindfallError::Validation(format!(
                "page {page_ref} model fingerprint mismatch: got '{}', expected '{expected_model_fp}'",
                manifest.model_fingerprint
            )));
        }

        let raw_path = self.root.join(format!("{page_ref}.raw"));
        let raw_bytes = fs::read(&raw_path)
            .map_err(|e| MindfallError::Runtime(format!("read {}: {e}", raw_path.display())))?;
        if sha256_bytes_hex(&raw_bytes) != manifest.content_hash {
            return Err(MindfallError::Validation(format!(
                "page {page_ref} corrupted raw payload (SHA-256 mismatch)"
            )));
        }

        let lat_path = self.root.join(format!("{page_ref}.lat"));
        let latent_opt =
            if lat_path.exists() {
                Some(fs::read(&lat_path).map_err(|e| {
                    MindfallError::Runtime(format!("read {}: {e}", lat_path.display()))
                })?)
            } else {
                None
            };

        let mut combined_hasher = Sha256::new();
        combined_hasher.update(&raw_bytes);
        if let Some(ref latent) = latent_opt {
            combined_hasher.update([0x01]);
            combined_hasher.update(latent);
        } else {
            combined_hasher.update([0x00]);
        }
        let mut computed_checksum = String::with_capacity(64);
        for b in combined_hasher.finalize() {
            computed_checksum.push_str(&format!("{b:02x}"));
        }
        if computed_checksum != manifest.checksum {
            return Err(MindfallError::Validation(format!(
                "page {page_ref} corrupted combined payload (checksum mismatch)"
            )));
        }

        match transport {
            PageTransport::Text | PageTransport::Literal => Ok((manifest, raw_bytes)),
            PageTransport::Latent => {
                let lat = latent_opt.ok_or_else(|| {
                    MindfallError::Validation(format!(
                        "page {page_ref} has no latent transport blob"
                    ))
                })?;
                Ok((manifest, lat))
            }
        }
    }

    /// Sweep orphaned `*.tmp` files and unreferenced page blobs while retaining every
    /// blob referenced by `active_refs` (P4.3).
    pub fn recover_orphaned_blobs(&self, active_refs: &HashSet<String>) -> Result<usize> {
        self.recover_orphaned_blobs_inner(active_refs, true)
    }

    fn recover_orphaned_blobs_inner(
        &self,
        active_refs: &HashSet<String>,
        remove_unreferenced_manifests: bool,
    ) -> Result<usize> {
        let mut removed = 0usize;
        for entry_res in fs::read_dir(&self.root)
            .map_err(|e| MindfallError::Runtime(format!("read_dir {}: {e}", self.root.display())))?
        {
            let entry =
                entry_res.map_err(|e| MindfallError::Runtime(format!("read_dir entry: {e}")))?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let name = match path.file_name().and_then(|n| n.to_str()) {
                Some(n) => n,
                None => continue,
            };
            if name.ends_with(".tmp") {
                fs::remove_file(&path).map_err(|e| {
                    MindfallError::Runtime(format!("remove {}: {e}", path.display()))
                })?;
                removed += 1;
                continue;
            }
            let page_ref = if remove_unreferenced_manifests {
                name.strip_suffix(".manifest.json")
                    .or_else(|| name.strip_suffix(".raw"))
                    .or_else(|| name.strip_suffix(".lat"))
            } else {
                name.strip_suffix(".raw")
                    .or_else(|| name.strip_suffix(".lat"))
            };
            if let Some(r) = page_ref {
                if !active_refs.contains(r) {
                    fs::remove_file(&path).map_err(|e| {
                        MindfallError::Runtime(format!("remove {}: {e}", path.display()))
                    })?;
                    removed += 1;
                }
            }
        }
        Ok(removed)
    }

    /// Collect the set of `page_ref` names that have a `.manifest.json` file on disk.
    pub fn list_manifest_refs(&self) -> Result<HashSet<String>> {
        let mut refs = HashSet::new();
        for entry_res in fs::read_dir(&self.root)
            .map_err(|e| MindfallError::Runtime(format!("read_dir {}: {e}", self.root.display())))?
        {
            let entry =
                entry_res.map_err(|e| MindfallError::Runtime(format!("read_dir entry: {e}")))?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if let Some(r) = name.strip_suffix(".manifest.json") {
                    refs.insert(r.to_string());
                }
            }
        }
        Ok(refs)
    }

    /// Acquire the shared exclusive lockfile (`_mindfall_pages.lock`) and sweep
    /// orphan `.tmp` / unreferenced `.raw`/`.lat` files without ever deleting manifests (R10B P1-02).
    pub fn sweep_orphan_files_locked(&self) -> Result<(usize, usize)> {
        let _guard = self.acquire_page_store_lock()?;
        let active = self.list_manifest_refs()?;
        let removed = self.recover_orphaned_blobs_inner(&active, false)?;
        Ok((removed, active.len()))
    }

    /// Verify every published page manifest, payload checksum, scope, and `MKKV` v1 blob.
    pub fn inspect_all_pages(&self) -> Result<PageStoreInspectionReport> {
        let mut manifest_names: Vec<String> = Vec::new();
        let mut all_files: Vec<String> = Vec::new();
        for entry_res in fs::read_dir(&self.root)
            .map_err(|e| MindfallError::Runtime(format!("read_dir {}: {e}", self.root.display())))?
        {
            let entry =
                entry_res.map_err(|e| MindfallError::Runtime(format!("read_dir entry: {e}")))?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if let Some(r) = name.strip_suffix(".manifest.json") {
                    manifest_names.push(r.to_string());
                }
                all_files.push(name.to_string());
            }
        }
        manifest_names.sort();
        all_files.sort();
        let manifest_set: HashSet<String> = manifest_names.iter().cloned().collect();

        let mut orphan_files = Vec::new();
        for name in &all_files {
            if name.ends_with(".tmp") {
                orphan_files.push(name.clone());
                continue;
            }
            if let Some(r) = name
                .strip_suffix(".raw")
                .or_else(|| name.strip_suffix(".lat"))
            {
                if !manifest_set.contains(r) {
                    orphan_files.push(name.clone());
                }
            }
        }

        let mut report = PageStoreInspectionReport {
            root: self.root.display().to_string(),
            total_manifests: manifest_names.len(),
            orphan_files,
            ..Default::default()
        };

        for page_ref in manifest_names {
            let entry = self.inspect_single_page(&page_ref);
            report.total_raw_bytes = report.total_raw_bytes.saturating_add(entry.raw_bytes);
            report.total_latent_bytes =
                report.total_latent_bytes.saturating_add(entry.latent_bytes);
            if entry.ok {
                report.valid_pages += 1;
            } else {
                report.invalid_pages += 1;
            }
            report.pages.push(entry);
        }

        Ok(report)
    }

    fn inspect_single_page(&self, page_ref: &str) -> PageInspectionEntry {
        let mut entry = PageInspectionEntry {
            page_ref: page_ref.to_string(),
            ok: false,
            error: None,
            raw_bytes: 0,
            latent_bytes: 0,
            mkkv_scope: None,
            mkkv_quant: None,
            mkkv_tokens: None,
            layer_count: None,
        };
        let fail = |mut e: PageInspectionEntry, msg: String| -> PageInspectionEntry {
            e.ok = false;
            e.error = Some(msg);
            e
        };
        if let Err(err) = validate_safe_ref(page_ref) {
            return fail(entry, err.to_string());
        }
        let man_path = self.root.join(format!("{page_ref}.manifest.json"));
        let man_bytes = match fs::read(&man_path) {
            Ok(b) => b,
            Err(err) => return fail(entry, format!("read manifest: {err}")),
        };
        let manifest: MemoryPageManifest = match serde_json::from_slice(&man_bytes) {
            Ok(m) => m,
            Err(err) => return fail(entry, format!("parse manifest: {err}")),
        };
        if manifest.payload_reference != page_ref {
            return fail(
                entry,
                format!(
                    "manifest payload_reference '{}' != filename ref '{page_ref}'",
                    manifest.payload_reference
                ),
            );
        }
        let raw_path = self.root.join(format!("{page_ref}.raw"));
        let raw_bytes = match fs::read(&raw_path) {
            Ok(b) => b,
            Err(err) => return fail(entry, format!("read raw payload: {err}")),
        };
        entry.raw_bytes = raw_bytes.len() as u64;
        if sha256_bytes_hex(&raw_bytes) != manifest.content_hash {
            return fail(entry, "raw payload SHA-256 mismatch".into());
        }

        let lat_path = self.root.join(format!("{page_ref}.lat"));
        let latent_opt = if lat_path.exists() {
            match fs::read(&lat_path) {
                Ok(b) => {
                    entry.latent_bytes = b.len() as u64;
                    Some(b)
                }
                Err(err) => return fail(entry, format!("read latent payload: {err}")),
            }
        } else {
            None
        };

        let mut combined_hasher = Sha256::new();
        combined_hasher.update(&raw_bytes);
        if let Some(ref latent) = latent_opt {
            combined_hasher.update([0x01]);
            combined_hasher.update(latent);
        } else {
            combined_hasher.update([0x00]);
        }
        let mut computed_checksum = String::with_capacity(64);
        for b in combined_hasher.finalize() {
            computed_checksum.push_str(&format!("{b:02x}"));
        }
        if computed_checksum != manifest.checksum {
            return fail(entry, "combined payload checksum mismatch".into());
        }

        if manifest.representation_kind == "mongrel_kv" && latent_opt.is_none() {
            return fail(entry, "mongrel_kv manifest missing .lat payload".into());
        }

        if let Some(ref latent) = latent_opt {
            match decode_mongrel_kv_blob(latent) {
                Ok(blob) => {
                    if let Err(err) = manifest.validate_mongrel_kv_scope(blob.scope) {
                        return fail(entry, err.to_string());
                    }
                    // Codex R10B P2-02: cross-check manifest representation metadata against decoded MKKV header.
                    let exp_quant = match blob.quant {
                        KvQuantKind::Bf16 => "none",
                        KvQuantKind::Int8Group32 => "int8_g32",
                        KvQuantKind::Int4Group32 => "int4_g32",
                    };
                    if manifest.quantization != exp_quant {
                        return fail(
                            entry,
                            format!(
                                "manifest quantization '{}' != MKKV header '{exp_quant}'",
                                manifest.quantization
                            ),
                        );
                    }
                    let exp_dtype = match blob.quant {
                        KvQuantKind::Bf16 => "bf16",
                        KvQuantKind::Int8Group32 => "int8",
                        KvQuantKind::Int4Group32 => "int4",
                    };
                    if manifest.dtype != exp_dtype {
                        return fail(
                            entry,
                            format!(
                                "manifest dtype '{}' != MKKV header '{exp_dtype}'",
                                manifest.dtype
                            ),
                        );
                    }
                    let exp_shape = vec![
                        blob.layers.len(),
                        blob.n_tokens as usize,
                        blob.n_kv_heads as usize,
                    ];
                    if manifest.shape != exp_shape {
                        return fail(
                            entry,
                            format!(
                                "manifest shape {:?} != MKKV header {:?}",
                                manifest.shape, exp_shape
                            ),
                        );
                    }
                    entry.mkkv_scope = Some(blob.scope.as_str().to_string());
                    entry.mkkv_quant = Some(blob.quant.as_str().to_string());
                    entry.mkkv_tokens = Some(blob.n_tokens);
                    entry.layer_count = Some(blob.layers.len());
                }
                Err(err) => return fail(entry, format!("invalid MKKV blob: {err}")),
            }
        }
        entry.ok = true;
        entry
    }
}
