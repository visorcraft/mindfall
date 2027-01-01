//! Zero-dependency GGUF v2/v3 `mindfall.*` load-time contract reader and verifier.
//!
//! Matches `train/pack_mindfall_gguf.py` bit-for-bit on canonical pre-stamp
//! tensor-payload SHA-256 (`sha256(u64_le(n_tensors) || tensor_table || "\0MIND_PAYLOAD\0" || data)`),
//! validates all stamped metadata as untrusted input, and fails closed on untrained
//! or tampered GGUFs so raw KV injection is never auto-enabled without verified training.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{MindfallError, Result};
use crate::model_family::ModelFamily;

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_HEADER_READ_CAP: usize = 64 * 1024 * 1024;
pub const GGUF_MAX_KEY_BYTES: usize = 256;
pub const GGUF_MAX_VALUE_BYTES: usize = 64 * 1024;
pub const GGUF_MAX_LAYER_INDEX: u32 = 128;
const STREAM_CHUNK_BYTES: usize = 4 * 1024 * 1024;
const MAX_SIDECAR_CACHE_BYTES: u64 = 16 * 1024 * 1024;
static SIDECAR_CACHE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StampedMindfallGgufContract {
    pub gguf_version: u32,
    pub n_tensors: u64,
    pub alignment: u64,
    pub enabled: bool,
    pub mode: String,
    pub kv_preset: String,
    pub kv_layers: Vec<u32>,
    pub canonical_tensor_sha256: String,
    pub embedder_file: Option<String>,
    pub embedder_sha256: Option<String>,
    pub family_contract_json: Option<String>,
    /// GGUF `general.architecture`, when present.
    pub architecture: Option<String>,
    /// GGUF `general.name`, when present.
    pub general_name: Option<String>,
    /// Family resolved from GGUF architecture/name metadata, when present.
    pub resolved_family: Option<String>,
}

/// Fast sidecar cache identity `(size, mtime_ns, inode)` to avoid re-hashing
/// 116–218 MiB companion embedder GGUFs on every process open.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SidecarFileIdentity {
    pub size_bytes: u64,
    pub mtime_ns: i128,
    pub inode: u64,
}

impl SidecarFileIdentity {
    fn from_metadata(meta: &fs::Metadata) -> Self {
        let mtime_ns = meta
            .modified()
            .ok()
            .map(|t| match t.duration_since(UNIX_EPOCH) {
                Ok(d) => d.as_nanos() as i128,
                Err(e) => -(e.duration().as_nanos() as i128),
            })
            .unwrap_or(0);
        #[cfg(unix)]
        let inode = {
            use std::os::unix::fs::MetadataExt;
            meta.ino()
        };
        #[cfg(not(unix))]
        let inode = 0u64;
        Self {
            size_bytes: meta.len(),
            mtime_ns,
            inode,
        }
    }

    pub fn from_path(path: &Path) -> Result<Self> {
        let meta = fs::symlink_metadata(path).map_err(|e| {
            MindfallError::Validation(format!("failed to stat sidecar {}: {e}", path.display()))
        })?;
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err(MindfallError::Validation(format!(
                "sidecar path must be a regular non-symlink file: {}",
                path.display()
            )));
        }
        Ok(Self::from_metadata(&meta))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct SidecarDigestCacheEntry {
    identity: SidecarFileIdentity,
    sha256: String,
}

/// Process/disk cache mapping canonical sidecar path + `(size_bytes, mtime_ns, inode)`
/// to its verified streaming SHA-256 hex digest so unchanged 116–438 MiB sidecars are not
/// re-hashed on every open.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SidecarDigestCache {
    entries: BTreeMap<String, SidecarDigestCacheEntry>,
}

impl SidecarDigestCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn load_from_file(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let meta = fs::symlink_metadata(path).map_err(|e| {
            MindfallError::Validation(format!(
                "failed to stat sidecar digest cache {}: {e}",
                path.display()
            ))
        })?;
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err(MindfallError::Validation(format!(
                "sidecar digest cache must be a regular non-symlink file: {}",
                path.display()
            )));
        }
        if meta.len() > MAX_SIDECAR_CACHE_BYTES {
            return Err(MindfallError::Validation(format!(
                "sidecar digest cache {} exceeds {} byte cap ({} bytes)",
                path.display(),
                MAX_SIDECAR_CACHE_BYTES,
                meta.len()
            )));
        }
        let raw = fs::read_to_string(path).map_err(|e| {
            MindfallError::Validation(format!(
                "failed to read sidecar digest cache {}: {e}",
                path.display()
            ))
        })?;
        let parsed: Self = serde_json::from_str(&raw).map_err(|e| {
            MindfallError::Validation(format!(
                "failed to parse sidecar digest cache {}: {e}",
                path.display()
            ))
        })?;
        for entry in parsed.entries.values() {
            validate_sha256_hex(&entry.sha256, "sidecar_digest_cache.sha256")?;
        }
        Ok(parsed)
    }

    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                MindfallError::Validation(format!(
                    "failed to create digest cache dir {}: {e}",
                    parent.display()
                ))
            })?;
        }
        let encoded = serde_json::to_vec_pretty(self).map_err(|e| {
            MindfallError::Validation(format!("serialize sidecar digest cache: {e}"))
        })?;
        let seq = SIDECAR_CACHE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(
            ".{}.tmp.{}.{}",
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("sidecar_cache"),
            std::process::id(),
            seq
        );
        let tmp_path = path.with_file_name(tmp_name);
        {
            let mut fh = File::create(&tmp_path).map_err(|e| {
                MindfallError::Validation(format!(
                    "failed to create temp digest cache {}: {e}",
                    tmp_path.display()
                ))
            })?;
            if let Err(e) = fh.write_all(&encoded).and_then(|_| fh.sync_all()) {
                let _ = fs::remove_file(&tmp_path);
                return Err(MindfallError::Validation(format!(
                    "failed to write/sync temp digest cache {}: {e}",
                    tmp_path.display()
                )));
            }
        }
        fs::rename(&tmp_path, path).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            MindfallError::Validation(format!(
                "failed to persist sidecar digest cache {}: {e}",
                path.display()
            ))
        })?;
        Ok(())
    }

    fn cache_key(path: &Path) -> String {
        let resolved: PathBuf = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        resolved.to_string_lossy().into_owned()
    }

    fn stream_sha256_file(fh: &mut File, path: &Path) -> Result<String> {
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
        loop {
            let n = fh.read(&mut buf).map_err(|e| {
                MindfallError::Validation(format!("failed to read sidecar {}: {e}", path.display()))
            })?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        let digest = hasher.finalize();
        let mut out = String::with_capacity(64);
        for b in digest {
            out.push_str(&format!("{b:02x}"));
        }
        Ok(out)
    }

    /// Strict sidecar digest lookup/compute (rejects symlinks and non-regular files).
    pub fn hash_or_cached(&mut self, path: &Path) -> Result<(SidecarFileIdentity, String)> {
        let expected_id = SidecarFileIdentity::from_path(path)?;
        let key = Self::cache_key(path);
        if let Some(hit) = self.entries.get(&key) {
            if hit.identity == expected_id {
                return Ok((hit.identity, hit.sha256.clone()));
            }
        }
        let mut fh = File::open(path).map_err(|e| {
            MindfallError::Validation(format!("failed to open sidecar {}: {e}", path.display()))
        })?;
        let opened_meta = fh.metadata().map_err(|e| {
            MindfallError::Validation(format!(
                "failed to stat open sidecar {}: {e}",
                path.display()
            ))
        })?;
        let opened_id = SidecarFileIdentity::from_metadata(&opened_meta);
        if !opened_meta.file_type().is_file() || opened_id != expected_id {
            return Err(MindfallError::Validation(format!(
                "sidecar changed or became non-regular during open: {}",
                path.display()
            )));
        }
        let sha256 = Self::stream_sha256_file(&mut fh, path)?;
        self.entries.insert(
            key,
            SidecarDigestCacheEntry {
                identity: opened_id,
                sha256: sha256.clone(),
            },
        );
        Ok((opened_id, sha256))
    }

    /// Sidecar digest lookup/compute that follows symlinks (for HF Hub snapshot caches).
    pub fn hash_or_cached_following_symlinks(
        &mut self,
        path: &Path,
    ) -> Result<(SidecarFileIdentity, String)> {
        let meta = fs::metadata(path).map_err(|e| {
            MindfallError::Validation(format!("failed to stat sidecar {}: {e}", path.display()))
        })?;
        if !meta.file_type().is_file() {
            return Err(MindfallError::Validation(format!(
                "sidecar path is not a regular file: {}",
                path.display()
            )));
        }
        let expected_id = SidecarFileIdentity::from_metadata(&meta);
        let key = Self::cache_key(path);
        if let Some(hit) = self.entries.get(&key) {
            if hit.identity == expected_id {
                return Ok((hit.identity, hit.sha256.clone()));
            }
        }
        let mut fh = File::open(path).map_err(|e| {
            MindfallError::Validation(format!("failed to open sidecar {}: {e}", path.display()))
        })?;
        let opened_meta = fh.metadata().map_err(|e| {
            MindfallError::Validation(format!(
                "failed to stat open sidecar {}: {e}",
                path.display()
            ))
        })?;
        let opened_id = SidecarFileIdentity::from_metadata(&opened_meta);
        if !opened_meta.file_type().is_file() {
            return Err(MindfallError::Validation(format!(
                "sidecar path is not a regular file: {}",
                path.display()
            )));
        }
        let sha256 = Self::stream_sha256_file(&mut fh, path)?;
        self.entries.insert(
            key,
            SidecarDigestCacheEntry {
                identity: opened_id,
                sha256: sha256.clone(),
            },
        );
        Ok((opened_id, sha256))
    }
}

#[derive(Debug, Clone)]
enum GgufVal {
    Bool(bool),
    Uint(u64),
    Str(String),
    U32Array(Vec<u32>),
    Other,
}

fn fixed_elem_size(vtype: u32) -> Option<usize> {
    match vtype {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => Some(1),
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => Some(2),
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => Some(4),
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => Some(8),
        _ => None,
    }
}

fn read_u32(buf: &[u8], pos: &mut usize) -> Result<u32> {
    let end = pos
        .checked_add(4)
        .ok_or_else(|| MindfallError::Validation("GGUF offset overflow".into()))?;
    if end > buf.len() {
        return Err(MindfallError::Validation("truncated GGUF uint32".into()));
    }
    let val = u32::from_le_bytes(buf[*pos..end].try_into().unwrap());
    *pos = end;
    Ok(val)
}

fn read_u64(buf: &[u8], pos: &mut usize) -> Result<u64> {
    let end = pos
        .checked_add(8)
        .ok_or_else(|| MindfallError::Validation("GGUF offset overflow".into()))?;
    if end > buf.len() {
        return Err(MindfallError::Validation("truncated GGUF uint64".into()));
    }
    let val = u64::from_le_bytes(buf[*pos..end].try_into().unwrap());
    *pos = end;
    Ok(val)
}

fn read_str_bytes<'a>(buf: &'a [u8], pos: &mut usize, max_len: Option<usize>) -> Result<&'a [u8]> {
    let len_u64 = read_u64(buf, pos)?;
    let len = usize::try_from(len_u64)
        .map_err(|_| MindfallError::Validation("GGUF string length overflow".into()))?;
    if let Some(cap) = max_len {
        if len > cap {
            return Err(MindfallError::Validation(format!(
                "GGUF string length {len} exceeds cap {cap}"
            )));
        }
    }
    let end = pos
        .checked_add(len)
        .ok_or_else(|| MindfallError::Validation("GGUF string offset overflow".into()))?;
    if end > buf.len() {
        return Err(MindfallError::Validation("truncated GGUF string".into()));
    }
    let slice = &buf[*pos..end];
    *pos = end;
    Ok(slice)
}

fn read_value(buf: &[u8], pos: &mut usize, vtype: u32, keep_full: bool) -> Result<GgufVal> {
    match vtype {
        GGUF_TYPE_BOOL => {
            if *pos >= buf.len() {
                return Err(MindfallError::Validation("truncated GGUF bool".into()));
            }
            let b = buf[*pos] != 0;
            *pos += 1;
            Ok(GgufVal::Bool(b))
        }
        GGUF_TYPE_UINT8 => {
            if *pos >= buf.len() {
                return Err(MindfallError::Validation("truncated GGUF uint8".into()));
            }
            let v = u64::from(buf[*pos]);
            *pos += 1;
            Ok(GgufVal::Uint(v))
        }
        GGUF_TYPE_UINT16 => {
            let end = pos
                .checked_add(2)
                .ok_or_else(|| MindfallError::Validation("GGUF offset overflow".into()))?;
            if end > buf.len() {
                return Err(MindfallError::Validation("truncated GGUF uint16".into()));
            }
            let v = u64::from(u16::from_le_bytes(buf[*pos..end].try_into().unwrap()));
            *pos = end;
            Ok(GgufVal::Uint(v))
        }
        GGUF_TYPE_UINT32 => Ok(GgufVal::Uint(u64::from(read_u32(buf, pos)?))),
        GGUF_TYPE_UINT64 => Ok(GgufVal::Uint(read_u64(buf, pos)?)),
        GGUF_TYPE_STRING => {
            let cap = if keep_full {
                Some(GGUF_MAX_VALUE_BYTES)
            } else {
                None
            };
            let s = read_str_bytes(buf, pos, cap)?;
            if keep_full {
                let decoded = std::str::from_utf8(s).map_err(|_| {
                    MindfallError::Validation("invalid UTF-8 in mindfall.* value".into())
                })?;
                Ok(GgufVal::Str(decoded.to_string()))
            } else {
                Ok(GgufVal::Other)
            }
        }
        GGUF_TYPE_ARRAY => {
            let elem_type = read_u32(buf, pos)?;
            let count_u64 = read_u64(buf, pos)?;
            let count = usize::try_from(count_u64)
                .map_err(|_| MindfallError::Validation("GGUF array count overflow".into()))?;
            if let Some(esz) = fixed_elem_size(elem_type) {
                let total = count
                    .checked_mul(esz)
                    .ok_or_else(|| MindfallError::Validation("GGUF array size overflow".into()))?;
                let end = pos.checked_add(total).ok_or_else(|| {
                    MindfallError::Validation("GGUF array offset overflow".into())
                })?;
                if end > buf.len() {
                    return Err(MindfallError::Validation("truncated GGUF array".into()));
                }
                if keep_full && elem_type == GGUF_TYPE_UINT32 {
                    if count > 256 {
                        return Err(MindfallError::Validation(format!(
                            "mindfall.* uint32 array too large: {count}"
                        )));
                    }
                    let mut out = Vec::with_capacity(count);
                    for i in 0..count {
                        let off = *pos + i * 4;
                        out.push(u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()));
                    }
                    *pos = end;
                    Ok(GgufVal::U32Array(out))
                } else {
                    *pos = end;
                    Ok(GgufVal::Other)
                }
            } else if elem_type == GGUF_TYPE_STRING {
                for _ in 0..count {
                    let _ = read_str_bytes(buf, pos, None)?;
                }
                Ok(GgufVal::Other)
            } else {
                Err(MindfallError::Validation(format!(
                    "unsupported GGUF array element type {elem_type}"
                )))
            }
        }
        _ => {
            let sz = fixed_elem_size(vtype).ok_or_else(|| {
                MindfallError::Validation(format!("unsupported GGUF value type {vtype}"))
            })?;
            let end = pos
                .checked_add(sz)
                .ok_or_else(|| MindfallError::Validation("GGUF scalar offset overflow".into()))?;
            if end > buf.len() {
                return Err(MindfallError::Validation("truncated GGUF scalar".into()));
            }
            *pos = end;
            Ok(GgufVal::Other)
        }
    }
}

fn align_up(offset: u64, alignment: u64) -> Result<u64> {
    if alignment == 0 {
        return Err(MindfallError::Validation("zero GGUF alignment".into()));
    }
    let rem = offset % alignment;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(alignment - rem)
            .ok_or_else(|| MindfallError::Validation("GGUF alignment overflow".into()))
    }
}

fn validate_sha256_hex(val: &str, label: &str) -> Result<String> {
    let s = val.trim().to_ascii_lowercase();
    if s.len() != 64 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(MindfallError::Validation(format!(
            "invalid {label} SHA-256 hex digest"
        )));
    }
    Ok(s)
}

fn validate_bare_embedder_filename(name: &str) -> Result<String> {
    let cleaned = name.trim();
    if cleaned.is_empty()
        || cleaned.contains('/')
        || cleaned.contains('\\')
        || cleaned.contains("..")
        || cleaned.contains('\0')
        || Path::new(cleaned).is_absolute()
        || !cleaned.ends_with(".gguf")
    {
        return Err(MindfallError::Validation(format!(
            "mindfall.embedder.file must be a bare .gguf filename: {name:?}"
        )));
    }
    Ok(cleaned.to_string())
}

struct ParsedGgufShardHeader {
    version: u32,
    n_tensors: u64,
    alignment: u64,
    tensor_table_raw: Vec<u8>,
    data_offset: u64,
    split_no: Option<u64>,
    split_count: Option<u64>,
    mf_kv: BTreeMap<String, GgufVal>,
    architecture: Option<String>,
    general_name: Option<String>,
    file: File,
}

fn parse_gguf_shard_header(path: &Path, collect_mf_kv: bool) -> Result<ParsedGgufShardHeader> {
    let meta = fs::symlink_metadata(path).map_err(|e| {
        MindfallError::Validation(format!("failed to stat GGUF {}: {e}", path.display()))
    })?;
    if !meta.file_type().is_file() {
        return Err(MindfallError::Validation(format!(
            "GGUF path is not a regular file: {}",
            path.display()
        )));
    }
    let file_size = meta.len();
    let head_len =
        usize::try_from(file_size.min(GGUF_HEADER_READ_CAP as u64)).unwrap_or(GGUF_HEADER_READ_CAP);

    let mut fh = File::open(path).map_err(|e| {
        MindfallError::Validation(format!("failed to open GGUF {}: {e}", path.display()))
    })?;
    let mut head = vec![0u8; head_len];
    fh.read_exact(&mut head).map_err(|e| {
        MindfallError::Validation(format!(
            "failed to read GGUF header {}: {e}",
            path.display()
        ))
    })?;

    if head.len() < 24 || &head[0..4] != GGUF_MAGIC {
        return Err(MindfallError::Validation("invalid GGUF magic".into()));
    }
    let mut pos = 4usize;
    let version = read_u32(&head, &mut pos)?;
    if version < 2 {
        return Err(MindfallError::Validation(format!(
            "unsupported GGUF version {version} (expected >= 2)"
        )));
    }
    let n_tensors = read_u64(&head, &mut pos)?;
    let n_kv = read_u64(&head, &mut pos)?;

    let mut alignment = 32u64;
    let mut split_no: Option<u64> = None;
    let mut split_count: Option<u64> = None;
    let mut mf_kv: BTreeMap<String, GgufVal> = BTreeMap::new();
    let mut architecture: Option<String> = None;
    let mut general_name: Option<String> = None;
    for _ in 0..n_kv {
        let key_bytes = read_str_bytes(&head, &mut pos, Some(GGUF_MAX_KEY_BYTES))?;
        let key = String::from_utf8_lossy(key_bytes).into_owned();
        let vtype = read_u32(&head, &mut pos)?;
        let is_mf = collect_mf_kv && key.starts_with("mindfall.");
        let is_align = key == "general.alignment";
        let is_split = key == "split.no" || key == "split.count";
        let is_family_meta = key == "general.architecture" || key == "general.name";
        let val = read_value(
            &head,
            &mut pos,
            vtype,
            is_mf || is_align || is_split || is_family_meta,
        )?;
        if is_align {
            if let GgufVal::Uint(a) = val {
                if a > 0 {
                    alignment = a;
                }
            }
        } else if key == "split.no" {
            match val {
                GgufVal::Uint(v) => split_no = Some(v),
                _ => {
                    return Err(MindfallError::Validation(format!(
                        "invalid non-unsigned split.no metadata in {}",
                        path.display()
                    )));
                }
            }
        } else if key == "split.count" {
            match val {
                GgufVal::Uint(v) => split_count = Some(v),
                _ => {
                    return Err(MindfallError::Validation(format!(
                        "invalid non-unsigned split.count metadata in {}",
                        path.display()
                    )));
                }
            }
        } else if key == "general.architecture" {
            match val {
                GgufVal::Str(s) if !s.trim().is_empty() => {
                    if architecture.is_some() {
                        return Err(MindfallError::Validation(
                            "duplicate general.architecture metadata in GGUF header".into(),
                        ));
                    }
                    architecture = Some(s);
                }
                _ => {
                    return Err(MindfallError::Validation(
                        "general.architecture must be a non-empty string".into(),
                    ));
                }
            }
        } else if key == "general.name" {
            match val {
                GgufVal::Str(s) if !s.trim().is_empty() => {
                    if general_name.is_some() {
                        return Err(MindfallError::Validation(
                            "duplicate general.name metadata in GGUF header".into(),
                        ));
                    }
                    general_name = Some(s);
                }
                GgufVal::Str(_) => {}
                _ => {
                    return Err(MindfallError::Validation(
                        "general.name must be a string".into(),
                    ));
                }
            }
        } else if is_mf && mf_kv.insert(key.clone(), val).is_some() {
            return Err(MindfallError::Validation(format!(
                "duplicate mindfall.* metadata key in GGUF header: {key}"
            )));
        }
    }

    let tensor_table_start = pos;
    for _ in 0..n_tensors {
        let _ = read_str_bytes(&head, &mut pos, None)?;
        let n_dims = read_u32(&head, &mut pos)?;
        let dims_bytes = usize::try_from(n_dims)
            .ok()
            .and_then(|d| d.checked_mul(8))
            .and_then(|d| d.checked_add(12))
            .ok_or_else(|| MindfallError::Validation("GGUF tensor descriptor overflow".into()))?;
        let end = pos
            .checked_add(dims_bytes)
            .ok_or_else(|| MindfallError::Validation("GGUF tensor table overflow".into()))?;
        if end > head.len() {
            return Err(MindfallError::Validation(
                "truncated GGUF tensor table".into(),
            ));
        }
        pos = end;
    }
    let tensor_table_raw = head[tensor_table_start..pos].to_vec();
    let data_offset = align_up(pos as u64, alignment)?;
    if data_offset > file_size {
        return Err(MindfallError::Validation(format!(
            "GGUF data_offset {data_offset} exceeds file size {file_size}"
        )));
    }

    Ok(ParsedGgufShardHeader {
        version,
        n_tensors,
        alignment,
        tensor_table_raw,
        data_offset,
        split_no,
        split_count,
        mf_kv,
        architecture,
        general_name,
        file: fh,
    })
}

fn discover_gguf_split_shards(
    path: &Path,
    split_no: Option<u64>,
    split_count: Option<u64>,
) -> Result<Vec<PathBuf>> {
    let Some(count) = split_count else {
        return Ok(vec![path.to_path_buf()]);
    };
    if count == 0 || count > 99_999 {
        return Err(MindfallError::Validation(format!(
            "invalid split.count={count} in {}",
            path.display()
        )));
    }
    if count == 1 {
        return Ok(vec![path.to_path_buf()]);
    }
    let cur_no = split_no.unwrap_or(0);
    if cur_no >= count {
        return Err(MindfallError::Validation(format!(
            "invalid split.no={cur_no} for split.count={count} in {}",
            path.display()
        )));
    }
    let fname = path.file_name().and_then(|n| n.to_str()).ok_or_else(|| {
        MindfallError::Validation("split GGUF path has non-UTF-8 filename".into())
    })?;
    // Canonical GGUF split suffix: `*-XXXXX-of-YYYYY.gguf` (19 bytes at end).
    let Some(stem_no_ext) = fname.strip_suffix(".gguf") else {
        return Err(MindfallError::Validation(format!(
            "split GGUF {fname:?} does not end with .gguf"
        )));
    };
    let Some((prefix_and_no, total_s)) = stem_no_ext.rsplit_once("-of-") else {
        return Err(MindfallError::Validation(format!(
            "split GGUF {fname:?} (split.count={count}) does not follow '*-XXXXX-of-YYYYY.gguf' naming"
        )));
    };
    let Some((prefix, cur_s)) = prefix_and_no.rsplit_once('-') else {
        return Err(MindfallError::Validation(format!(
            "split GGUF {fname:?} (split.count={count}) does not follow '*-XXXXX-of-YYYYY.gguf' naming"
        )));
    };
    if cur_s.len() != 5
        || total_s.len() != 5
        || !cur_s.bytes().all(|b| b.is_ascii_digit())
        || !total_s.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(MindfallError::Validation(format!(
            "split GGUF {fname:?} (split.count={count}) does not follow 5-digit '*-XXXXX-of-YYYYY.gguf' naming"
        )));
    }
    let parsed_total: u64 = total_s
        .parse()
        .map_err(|_| MindfallError::Validation(format!("invalid split suffix in {fname:?}")))?;
    if parsed_total != count {
        return Err(MindfallError::Validation(format!(
            "split GGUF filename suffix {total_s} != split.count {count} in {fname:?}"
        )));
    }
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let mut shards = Vec::with_capacity(count as usize);
    for idx in 0..count {
        let cand = parent.join(format!("{prefix}-{:05}-of-{:05}.gguf", idx + 1, count));
        let ok = fs::symlink_metadata(&cand)
            .map(|m| m.file_type().is_file())
            .unwrap_or(false);
        if !ok {
            return Err(MindfallError::Validation(format!(
                "missing split GGUF shard {}/{count}: expected {}",
                idx + 1,
                cand.display()
            )));
        }
        shards.push(cand);
    }
    Ok(shards)
}

fn hash_single_gguf_shard(
    hasher: &mut Sha256,
    n_tensors: u64,
    tensor_table_raw: &[u8],
    data_offset: u64,
    fh: &mut File,
) -> Result<()> {
    hasher.update(n_tensors.to_le_bytes());
    hasher.update(tensor_table_raw);
    hasher.update(b"\x00MIND_PAYLOAD\x00");
    fh.seek(SeekFrom::Start(data_offset)).map_err(|e| {
        MindfallError::Validation(format!("failed to seek GGUF tensor payload: {e}"))
    })?;
    let mut chunk = vec![0u8; STREAM_CHUNK_BYTES];
    loop {
        let n = fh.read(&mut chunk).map_err(|e| {
            MindfallError::Validation(format!("failed to stream GGUF tensor payload: {e}"))
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&chunk[..n]);
    }
    Ok(())
}

/// Fail-closed verification of a Mindfall-stamped GGUF v2/v3 file.
///
/// Rejects unstamped/untrained GGUFs, out-of-range metadata, Bolt-only presets on hybrid modes,
/// path-traversal embedder filenames, malformed `family_contract_json`, missing/tampered split
/// shards (`split.count > 1`), and any tensor-payload tampering.
pub fn verify_mindfall_gguf_contract(path: &Path) -> Result<StampedMindfallGgufContract> {
    let mut parsed = parse_gguf_shard_header(path, true)?;
    let mf_kv = std::mem::take(&mut parsed.mf_kv);

    let enabled = match mf_kv.get("mindfall.enabled") {
        Some(GgufVal::Bool(true)) => true,
        Some(GgufVal::Bool(false)) => {
            return Err(MindfallError::Validation(
                "mindfall.enabled is false; refusing auto-activation".into(),
            ));
        }
        _ => {
            return Err(MindfallError::Validation(
                "unstamped GGUF (missing mindfall.enabled); failing closed".into(),
            ));
        }
    };
    let mode = match mf_kv.get("mindfall.mode") {
        Some(GgufVal::Str(s))
            if matches!(
                s.as_str(),
                "mongrel_kv_v2" | "cascade_chsp_v1" | "qwen4_mhsp_v1"
            ) =>
        {
            s.clone()
        }
        _ => {
            return Err(MindfallError::Validation(
                "missing or unsupported mindfall.mode".into(),
            ));
        }
    };
    let kv_preset = match mf_kv.get("mindfall.kv_preset") {
        Some(GgufVal::Str(s)) if !s.trim().is_empty() => s.trim().to_string(),
        _ => {
            return Err(MindfallError::Validation(
                "missing or empty mindfall.kv_preset".into(),
            ));
        }
    };
    // P1-1 parity with `pack_mindfall_gguf.py`: reject Bolt-only presets on hybrid CHSP/MHSP modes.
    if mode != "mongrel_kv_v2" && matches!(kv_preset.as_str(), "l23q8_restq4" | "all_q4" | "all_q8")
    {
        return Err(MindfallError::Validation(format!(
            "invalid Bolt-only mindfall.kv_preset '{kv_preset}' stamped on hybrid mode '{mode}'"
        )));
    }
    let kv_layers = match mf_kv.get("mindfall.kv_layers") {
        Some(GgufVal::U32Array(v)) => {
            let mut seen = HashSet::new();
            for &li in v {
                if li > GGUF_MAX_LAYER_INDEX {
                    return Err(MindfallError::Validation(format!(
                        "mindfall.kv_layers index {li} exceeds max {GGUF_MAX_LAYER_INDEX}"
                    )));
                }
                if !seen.insert(li) {
                    return Err(MindfallError::Validation(format!(
                        "duplicate layer index {li} in mindfall.kv_layers"
                    )));
                }
            }
            v.clone()
        }
        None if mode != "mongrel_kv_v2" => Vec::new(),
        _ => {
            return Err(MindfallError::Validation(
                "missing or invalid mindfall.kv_layers".into(),
            ));
        }
    };
    if mode == "mongrel_kv_v2" && kv_layers.is_empty() {
        return Err(MindfallError::Validation(
            "mongrel_kv_v2 requires non-empty mindfall.kv_layers".into(),
        ));
    }

    let recorded_sha = match mf_kv.get("mindfall.canonical_tensor_sha256") {
        Some(GgufVal::Str(s)) => validate_sha256_hex(s, "mindfall.canonical_tensor_sha256")?,
        _ => {
            return Err(MindfallError::Validation(
                "missing mindfall.canonical_tensor_sha256".into(),
            ));
        }
    };

    let (embedder_file, embedder_sha256) = match (
        mf_kv.get("mindfall.embedder.file"),
        mf_kv.get("mindfall.embedder.sha256"),
    ) {
        (None, None) => (None, None),
        (Some(GgufVal::Str(ef)), Some(GgufVal::Str(es))) => (
            Some(validate_bare_embedder_filename(ef)?),
            Some(validate_sha256_hex(es, "mindfall.embedder.sha256")?),
        ),
        _ => {
            return Err(MindfallError::Validation(
                "mindfall.embedder.file and mindfall.embedder.sha256 must be paired strings".into(),
            ));
        }
    };

    let architecture = parsed.architecture.clone();
    let general_name = parsed.general_name.clone();
    let resolved_family = match (architecture.as_deref(), general_name.as_deref()) {
        (Some(arch), name) => Some(
            ModelFamily::from_gguf_metadata(Some(arch), name)?
                .as_str()
                .to_string(),
        ),
        (None, Some(name)) => ModelFamily::from_model_name(name)
            .ok()
            .map(|family| family.as_str().to_string()),
        (None, None) => None,
    };

    let family_contract_json = match mf_kv.get("mindfall.family_contract_json") {
        None => None,
        Some(GgufVal::Str(raw)) => {
            let parsed: serde_json::Value = serde_json::from_str(raw).map_err(|e| {
                MindfallError::Validation(format!("invalid mindfall.family_contract_json: {e}"))
            })?;
            if !parsed.is_object() {
                return Err(MindfallError::Validation(
                    "mindfall.family_contract_json must decode to a JSON object".into(),
                ));
            }
            Some(raw.clone())
        }
        _ => {
            return Err(MindfallError::Validation(
                "mindfall.family_contract_json must be a string".into(),
            ));
        }
    };

    // Compute canonical metadata-invariant tensor-payload SHA-256 matching pack_mindfall_gguf.py
    // bit-for-bit across both single-file and multi-shard (`split.count > 1`) GGUF archives.
    let shards = discover_gguf_split_shards(path, parsed.split_no, parsed.split_count)?;
    let mut hasher = Sha256::new();
    if shards.len() == 1 {
        hash_single_gguf_shard(
            &mut hasher,
            parsed.n_tensors,
            &parsed.tensor_table_raw,
            parsed.data_offset,
            &mut parsed.file,
        )?;
    } else {
        hasher.update(b"MIND_SPLIT_GGUF\x00");
        hasher.update((shards.len() as u32).to_le_bytes());
        for (expected_no, shard_path) in shards.iter().enumerate() {
            if shard_path == path {
                if parsed.split_count != Some(shards.len() as u64)
                    || parsed.split_no != Some(expected_no as u64)
                {
                    return Err(MindfallError::Validation(format!(
                        "split GGUF shard {} has split.no={:?}/split.count={:?} (expected {expected_no}/{})",
                        shard_path.display(),
                        parsed.split_no,
                        parsed.split_count,
                        shards.len()
                    )));
                }
                hasher.update((expected_no as u32).to_le_bytes());
                hash_single_gguf_shard(
                    &mut hasher,
                    parsed.n_tensors,
                    &parsed.tensor_table_raw,
                    parsed.data_offset,
                    &mut parsed.file,
                )?;
            } else {
                let mut s_parsed = parse_gguf_shard_header(shard_path, false)?;
                if s_parsed.split_count != Some(shards.len() as u64)
                    || s_parsed.split_no != Some(expected_no as u64)
                {
                    return Err(MindfallError::Validation(format!(
                        "split GGUF shard {} has split.no={:?}/split.count={:?} (expected {expected_no}/{})",
                        shard_path.display(),
                        s_parsed.split_no,
                        s_parsed.split_count,
                        shards.len()
                    )));
                }
                hasher.update((expected_no as u32).to_le_bytes());
                hash_single_gguf_shard(
                    &mut hasher,
                    s_parsed.n_tensors,
                    &s_parsed.tensor_table_raw,
                    s_parsed.data_offset,
                    &mut s_parsed.file,
                )?;
            }
        }
    }
    let digest = hasher.finalize();
    let mut actual_sha = String::with_capacity(64);
    for b in digest {
        actual_sha.push_str(&format!("{b:02x}"));
    }
    if actual_sha != recorded_sha {
        return Err(MindfallError::Validation(format!(
            "canonical tensor SHA-256 mismatch: recorded={recorded_sha}, actual={actual_sha}"
        )));
    }

    Ok(StampedMindfallGgufContract {
        gguf_version: parsed.version,
        n_tensors: parsed.n_tensors,
        alignment: parsed.alignment,
        enabled,
        mode,
        kv_preset,
        kv_layers,
        canonical_tensor_sha256: actual_sha,
        embedder_file,
        embedder_sha256,
        family_contract_json,
        architecture,
        general_name,
        resolved_family,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_synthetic_gguf(stamped: bool, mode: &str, bad_embedder: bool) -> Vec<u8> {
        build_synthetic_gguf_with_meta(stamped, mode, bad_embedder, "gemma4", None)
    }

    fn build_synthetic_gguf_with_meta(
        stamped: bool,
        mode: &str,
        bad_embedder: bool,
        architecture: &str,
        general_name: Option<&str>,
    ) -> Vec<u8> {
        let payload = vec![0x5Au8; 64];
        let mut tensor_tbl = Vec::new();
        push_str(&mut tensor_tbl, "blk.0.weight");
        tensor_tbl.extend_from_slice(&1u32.to_le_bytes());
        tensor_tbl.extend_from_slice(&16u64.to_le_bytes());
        tensor_tbl.extend_from_slice(&0u32.to_le_bytes()); // F32
        tensor_tbl.extend_from_slice(&0u64.to_le_bytes()); // offset 0

        let mut hasher = Sha256::new();
        hasher.update(1u64.to_le_bytes());
        hasher.update(&tensor_tbl);
        hasher.update(b"\x00MIND_PAYLOAD\x00");
        hasher.update(&payload);
        let sha: String = hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();

        let mut kv_entries: Vec<Vec<u8>> = Vec::new();
        // general.architecture
        let mut e0 = Vec::new();
        push_str(&mut e0, "general.architecture");
        e0.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
        push_str(&mut e0, architecture);
        kv_entries.push(e0);

        if let Some(name) = general_name {
            let mut e_name = Vec::new();
            push_str(&mut e_name, "general.name");
            e_name.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
            push_str(&mut e_name, name);
            kv_entries.push(e_name);
        }

        if stamped {
            let mut e1 = Vec::new();
            push_str(&mut e1, "mindfall.enabled");
            e1.extend_from_slice(&GGUF_TYPE_BOOL.to_le_bytes());
            e1.push(1);
            kv_entries.push(e1);

            let mut e2 = Vec::new();
            push_str(&mut e2, "mindfall.mode");
            e2.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
            push_str(&mut e2, mode);
            kv_entries.push(e2);

            let mut e3 = Vec::new();
            push_str(&mut e3, "mindfall.kv_preset");
            e3.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
            push_str(&mut e3, "l23q8_restq4");
            kv_entries.push(e3);

            let mut e4 = Vec::new();
            push_str(&mut e4, "mindfall.canonical_tensor_sha256");
            e4.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
            push_str(&mut e4, &sha);
            kv_entries.push(e4);

            let mut e5 = Vec::new();
            push_str(&mut e5, "mindfall.kv_layers");
            e5.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
            e5.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
            e5.extend_from_slice(&4u64.to_le_bytes());
            for li in [5u32, 11, 17, 23] {
                e5.extend_from_slice(&li.to_le_bytes());
            }
            kv_entries.push(e5);

            let mut e6 = Vec::new();
            push_str(&mut e6, "mindfall.embedder.file");
            e6.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
            push_str(
                &mut e6,
                if bad_embedder {
                    "../evil.gguf"
                } else {
                    "mindfall-p2c-768d-Q8_0.gguf"
                },
            );
            kv_entries.push(e6);

            let mut e7 = Vec::new();
            push_str(&mut e7, "mindfall.embedder.sha256");
            e7.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
            push_str(&mut e7, &"a".repeat(64));
            kv_entries.push(e7);
        }

        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&(kv_entries.len() as u64).to_le_bytes());
        for e in kv_entries {
            out.extend_from_slice(&e);
        }
        out.extend_from_slice(&tensor_tbl);
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn verifies_valid_stamped_gguf_and_fails_closed_on_unstamped_or_tampered() {
        let tmp = TempDir::new().unwrap();
        let valid_p = tmp.path().join("valid.gguf");
        fs::write(&valid_p, build_synthetic_gguf(true, "mongrel_kv_v2", false)).unwrap();

        let contract = verify_mindfall_gguf_contract(&valid_p).unwrap();
        assert!(contract.enabled);
        assert_eq!(contract.mode, "mongrel_kv_v2");
        assert_eq!(contract.architecture.as_deref(), Some("gemma4"));
        assert_eq!(contract.resolved_family.as_deref(), Some("bolt"));
        assert_eq!(contract.kv_layers, vec![5, 11, 17, 23]);
        assert_eq!(
            contract.embedder_file.as_deref(),
            Some("mindfall-p2c-768d-Q8_0.gguf")
        );

        let sidecar_id = SidecarFileIdentity::from_path(&valid_p).unwrap();
        assert!(sidecar_id.size_bytes > 0);

        // Unstamped GGUF fails closed
        let unstamped_p = tmp.path().join("unstamped.gguf");
        fs::write(
            &unstamped_p,
            build_synthetic_gguf(false, "mongrel_kv_v2", false),
        )
        .unwrap();
        assert!(verify_mindfall_gguf_contract(&unstamped_p).is_err());

        // Path-traversal embedder fails closed
        let bad_emb_p = tmp.path().join("bad_emb.gguf");
        fs::write(
            &bad_emb_p,
            build_synthetic_gguf(true, "mongrel_kv_v2", true),
        )
        .unwrap();
        assert!(verify_mindfall_gguf_contract(&bad_emb_p).is_err());

        // Tampered tensor byte fails closed
        let mut tampered = build_synthetic_gguf(true, "mongrel_kv_v2", false);
        *tampered.last_mut().unwrap() ^= 0xFF;
        let tampered_p = tmp.path().join("tampered.gguf");
        let mut f = File::create(&tampered_p).unwrap();
        f.write_all(&tampered).unwrap();
        assert!(verify_mindfall_gguf_contract(&tampered_p).is_err());

        // Duplicate mindfall.* metadata key fails closed (prevents key-shadowing)
        let dup_p = tmp.path().join("dup_key.gguf");
        {
            let payload = vec![0x5Au8; 64];
            let mut tensor_tbl = Vec::new();
            push_str(&mut tensor_tbl, "blk.0.weight");
            tensor_tbl.extend_from_slice(&1u32.to_le_bytes());
            tensor_tbl.extend_from_slice(&16u64.to_le_bytes());
            tensor_tbl.extend_from_slice(&0u32.to_le_bytes());
            tensor_tbl.extend_from_slice(&0u64.to_le_bytes());
            let mut e_bool = Vec::new();
            push_str(&mut e_bool, "mindfall.enabled");
            e_bool.extend_from_slice(&GGUF_TYPE_BOOL.to_le_bytes());
            e_bool.push(1);
            let mut raw = Vec::new();
            raw.extend_from_slice(GGUF_MAGIC);
            raw.extend_from_slice(&3u32.to_le_bytes());
            raw.extend_from_slice(&1u64.to_le_bytes());
            raw.extend_from_slice(&2u64.to_le_bytes());
            raw.extend_from_slice(&e_bool);
            raw.extend_from_slice(&e_bool);
            raw.extend_from_slice(&tensor_tbl);
            while raw.len() % 32 != 0 {
                raw.push(0);
            }
            raw.extend_from_slice(&payload);
            fs::write(&dup_p, raw).unwrap();
        }
        let dup_err = verify_mindfall_gguf_contract(&dup_p)
            .unwrap_err()
            .to_string();
        assert!(
            dup_err.contains("duplicate mindfall.* metadata key"),
            "unexpected dup error: {dup_err}"
        );

        // SidecarDigestCache hits on unchanged file, persists atomically, and invalidates on change
        let mut cache = SidecarDigestCache::new();
        let (id1, sha1) = cache.hash_or_cached(&valid_p).unwrap();
        assert_eq!(id1, sidecar_id);
        let (id2, sha2) = cache.hash_or_cached(&valid_p).unwrap();
        assert_eq!((id1, &sha1), (id2, &sha2));

        let cache_file = tmp.path().join("digest_cache.json");
        cache.save_atomic(&cache_file).unwrap();
        let mut reloaded = SidecarDigestCache::load_from_file(&cache_file).unwrap();
        let (_, sha3) = reloaded.hash_or_cached(&valid_p).unwrap();
        assert_eq!(sha1, sha3);

        // Appending bytes changes size_bytes -> cache invalidates and recomputes digest
        {
            let mut app = fs::OpenOptions::new().append(true).open(&valid_p).unwrap();
            app.write_all(b"extra").unwrap();
        }
        let (id4, sha4) = reloaded.hash_or_cached(&valid_p).unwrap();
        assert_ne!(id4.size_bytes, id1.size_bytes);
        assert_ne!(sha4, sha1);

        // P1-1: Hybrid modes reject Bolt-only presets (l23q8_restq4) fail-closed.
        let bad_hyb_p = tmp.path().join("bad_hybrid_preset.gguf");
        fs::write(
            &bad_hyb_p,
            build_synthetic_gguf(true, "qwen4_mhsp_v1", false),
        )
        .unwrap();
        let bad_hyb_err = verify_mindfall_gguf_contract(&bad_hyb_p)
            .unwrap_err()
            .to_string();
        assert!(
            bad_hyb_err.contains("Bolt-only mindfall.kv_preset"),
            "unexpected error: {bad_hyb_err}"
        );

        // P1-1: Multi-shard (`split.count = 2`) GGUF hashes ALL shards bit-identically to
        // `pack_mindfall_gguf.py` (`MIND_SPLIT_GGUF\0`), catches shard-1 tampering & absence.
        let mk_shard = |split_no: u16,
                        split_count: u16,
                        payload: &[u8],
                        stamped: Option<(&str, &str, &str)>|
         -> Vec<u8> {
            let mut tensor_tbl = Vec::new();
            push_str(&mut tensor_tbl, "blk.0.weight");
            tensor_tbl.extend_from_slice(&1u32.to_le_bytes());
            tensor_tbl.extend_from_slice(&(payload.len() as u64).to_le_bytes());
            tensor_tbl.extend_from_slice(&0u32.to_le_bytes());
            tensor_tbl.extend_from_slice(&0u64.to_le_bytes());

            let mut kvs: Vec<Vec<u8>> = Vec::new();
            let mut e_no = Vec::new();
            push_str(&mut e_no, "split.no");
            e_no.extend_from_slice(&GGUF_TYPE_UINT16.to_le_bytes());
            e_no.extend_from_slice(&split_no.to_le_bytes());
            kvs.push(e_no);

            let mut e_cnt = Vec::new();
            push_str(&mut e_cnt, "split.count");
            e_cnt.extend_from_slice(&GGUF_TYPE_UINT16.to_le_bytes());
            e_cnt.extend_from_slice(&split_count.to_le_bytes());
            kvs.push(e_cnt);

            if let Some((mode, preset, sha)) = stamped {
                let mut e1 = Vec::new();
                push_str(&mut e1, "mindfall.enabled");
                e1.extend_from_slice(&GGUF_TYPE_BOOL.to_le_bytes());
                e1.push(1);
                kvs.push(e1);

                let mut e2 = Vec::new();
                push_str(&mut e2, "mindfall.mode");
                e2.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
                push_str(&mut e2, mode);
                kvs.push(e2);

                let mut e3 = Vec::new();
                push_str(&mut e3, "mindfall.kv_preset");
                e3.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
                push_str(&mut e3, preset);
                kvs.push(e3);

                let mut e4 = Vec::new();
                push_str(&mut e4, "mindfall.canonical_tensor_sha256");
                e4.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
                push_str(&mut e4, sha);
                kvs.push(e4);
            }

            let mut out = Vec::new();
            out.extend_from_slice(GGUF_MAGIC);
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&1u64.to_le_bytes());
            out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
            for e in kvs {
                out.extend_from_slice(&e);
            }
            out.extend_from_slice(&tensor_tbl);
            while out.len() % 32 != 0 {
                out.push(0);
            }
            out.extend_from_slice(payload);
            out
        };

        let p0 = vec![0xAAu8; 64];
        let p1 = vec![0xBBu8; 64];
        let mut tt0 = Vec::new();
        push_str(&mut tt0, "blk.0.weight");
        tt0.extend_from_slice(&1u32.to_le_bytes());
        tt0.extend_from_slice(&(p0.len() as u64).to_le_bytes());
        tt0.extend_from_slice(&0u32.to_le_bytes());
        tt0.extend_from_slice(&0u64.to_le_bytes());
        let mut h = Sha256::new();
        h.update(b"MIND_SPLIT_GGUF\x00");
        h.update(2u32.to_le_bytes());
        h.update(0u32.to_le_bytes());
        h.update(1u64.to_le_bytes());
        h.update(&tt0);
        h.update(b"\x00MIND_PAYLOAD\x00");
        h.update(&p0);
        h.update(1u32.to_le_bytes());
        h.update(1u64.to_le_bytes());
        h.update(&tt0);
        h.update(b"\x00MIND_PAYLOAD\x00");
        h.update(&p1);
        let split_sha: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();

        let s0_path = tmp.path().join("qwen4-00001-of-00002.gguf");
        let s1_path = tmp.path().join("qwen4-00002-of-00002.gguf");
        fs::write(
            &s0_path,
            mk_shard(
                0,
                2,
                &p0,
                Some(("qwen4_mhsp_v1", "mhsp_v1_fp32_q8", &split_sha)),
            ),
        )
        .unwrap();
        fs::write(&s1_path, mk_shard(1, 2, &p1, None)).unwrap();

        let verified_split = verify_mindfall_gguf_contract(&s0_path).unwrap();
        assert_eq!(verified_split.mode, "qwen4_mhsp_v1");
        assert_eq!(verified_split.kv_preset, "mhsp_v1_fp32_q8");
        assert_eq!(verified_split.canonical_tensor_sha256, split_sha);

        // Tampering shard 1 fails closed.
        let p1_bad = vec![0xCCu8; 64];
        fs::write(&s1_path, mk_shard(1, 2, &p1_bad, None)).unwrap();
        assert!(verify_mindfall_gguf_contract(&s0_path).is_err());

        // Missing shard 1 fails closed.
        fs::remove_file(&s1_path).unwrap();
        let miss_err = verify_mindfall_gguf_contract(&s0_path)
            .unwrap_err()
            .to_string();
        assert!(miss_err.contains("missing split GGUF shard"), "{miss_err}");
    }

    #[test]
    fn gguf_metadata_recognizes_muse_glimmer_and_fails_closed_on_unknown_arch() {
        let tmp = TempDir::new().unwrap();
        let muse_p = tmp.path().join("muse.gguf");
        fs::write(
            &muse_p,
            build_synthetic_gguf_with_meta(
                true,
                "mongrel_kv_v2",
                false,
                "muse-glimmer",
                Some("Muse-Glimmer-1.5-30B"),
            ),
        )
        .unwrap();
        let muse = verify_mindfall_gguf_contract(&muse_p).unwrap();
        assert_eq!(muse.architecture.as_deref(), Some("muse-glimmer"));
        assert_eq!(muse.general_name.as_deref(), Some("Muse-Glimmer-1.5-30B"));
        assert_eq!(muse.resolved_family.as_deref(), Some("muse"));

        let unknown_p = tmp.path().join("unknown.gguf");
        fs::write(
            &unknown_p,
            build_synthetic_gguf_with_meta(true, "mongrel_kv_v2", false, "unknown_arch", None),
        )
        .unwrap();
        let err = verify_mindfall_gguf_contract(&unknown_p).unwrap_err();
        assert!(err.to_string().contains("unknown architecture"));
    }
}
