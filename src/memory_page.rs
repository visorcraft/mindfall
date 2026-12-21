use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{MindfallError, Result};
use crate::kv_economics::MongrelKvScope;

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

    /// Stage immutable payloads and atomically publish the manifest (P4.3).
    pub fn stage_and_publish(
        &self,
        manifest: &MemoryPageManifest,
        payload: &PagePayload,
    ) -> Result<()> {
        validate_safe_ref(&manifest.payload_reference)?;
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
            let page_ref = name
                .strip_suffix(".manifest.json")
                .or_else(|| name.strip_suffix(".raw"))
                .or_else(|| name.strip_suffix(".lat"));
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
}
