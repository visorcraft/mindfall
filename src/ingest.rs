use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use mongreldb_core::query::{Condition, Query};
use mongreldb_core::{EmbeddingProvider, EmbeddingRequest, ExecutionControl, Value};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use xxhash_rust::xxh3::xxh3_64;

use crate::error::{MindfallError, Result};
use crate::retrieval::{insert_edge_batch, EdgeInput};
use crate::schema::{edge_col, mem_col, MEMORIES_TABLE, MEMORY_EDGES_TABLE, VALID_OPEN_END};
use crate::sovereign::redact_secrets;
use crate::store::{MemoryInput, MemoryRecord, MindfallStore};
use crate::tokenizer::encode_boosted_sparse_terms;

/// Compute lowercase hex SHA-256 content digest for content-addressed ingest (P2.1).
pub fn content_sha256_hex(text: &str) -> String {
    let digest = Sha256::digest(text.as_bytes());
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Declaration-aware chunk preserving symbol identity, parent scope, and line span (P2.1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuralChunk {
    pub symbol_path: String,
    pub symbol_name: Option<String>,
    pub parent_symbol: Option<String>,
    pub start_line: usize,
    pub end_line: usize,
    pub content: String,
    pub content_sha256: String,
}

/// Summary returned by `sync_repo_structural_with_edges` (P2.1/P2.2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuralSyncReport {
    pub repo_root: String,
    pub files_scanned: usize,
    pub incomplete_scan: bool,
    pub chunks_inserted: usize,
    pub chunks_unchanged: usize,
    pub chunks_superseded: usize,
    pub chunks_renamed: usize,
    pub chunks_deleted: usize,
    pub embeddings_computed: usize,
    pub edges_inserted: usize,
    /// Memory IDs whose active status changed (superseded or retired) during sync.
    #[serde(default)]
    pub mutated_memory_ids: Vec<i64>,
}

/// Sentinel sparse term ID marking v2 full-width `term_id()` + exact-symbol-boosted
/// encodings so `sync_repo` can upgrade legacy 24-bit sparse indexes once without re-embedding.
const SPARSE_V2_SENTINEL: u32 = u32::MAX;

fn encode_sparse_terms(text: &str) -> Vec<(u32, f32)> {
    let mut terms = encode_boosted_sparse_terms(text, 2.5);
    if !terms.iter().any(|(tid, _)| *tid == SPARSE_V2_SENTINEL) {
        terms.push((SPARSE_V2_SENTINEL, 1.0));
    }
    terms
}

const MAX_FILE_BYTES: usize = 2 * 1024 * 1024;
const DEFAULT_CHUNK_CHARS: usize = 1200;
const DEFAULT_OVERLAP_CHARS: usize = 160;
const EMBED_BATCH_SIZE: usize = 256;
pub const COMMIT_BATCH_SIZE: usize = 64;
pub const STRUCTURAL_COMMIT_BATCH_SIZE: usize = 256;

/// Progress snapshot emitted after each bounded embed+commit batch during `sync_repo_with_progress`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IngestProgress {
    pub phase: &'static str,
    pub completed: usize,
    pub total: usize,
    pub batch_size: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestReport {
    pub repo_root: String,
    pub files_scanned: usize,
    pub chunks_inserted: usize,
    pub chunks_superseded: usize,
    pub chunks_unchanged: usize,
    pub chunks_deleted: usize,
    /// Memory IDs whose active status changed (superseded or retired) during sync.
    #[serde(default)]
    pub mutated_memory_ids: Vec<i64>,
}

#[derive(Debug, Clone)]
struct FileChunk {
    symbol_path: String,
    content: String,
    content_hash: u64,
}

fn is_probably_text(bytes: &[u8]) -> bool {
    if bytes.is_empty() || bytes.len() > MAX_FILE_BYTES {
        return false;
    }
    let sample = &bytes[..bytes.len().min(4096)];
    if sample.contains(&0) {
        return false;
    }
    std::str::from_utf8(bytes).is_ok()
}

/// Fail-closed path denylist for secret/credential files, repository metadata, and build artifacts.
/// Applied before read/chunk in BOTH repository ingest and background watching.
pub fn is_denied_secret_rel_path(rel: &Path) -> bool {
    let mut components: Vec<String> = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(os) => components.push(os.to_string_lossy().to_ascii_lowercase()),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return true,
        }
    }
    if components.is_empty() {
        return true;
    }

    for (idx, part) in components.iter().enumerate() {
        let is_last = idx + 1 == components.len();
        if !is_last
            && matches!(
                part.as_str(),
                ".git"
                    | ".mindfall"
                    | ".ssh"
                    | ".gnupg"
                    | ".aws"
                    | ".kube"
                    | "target"
                    | "node_modules"
                    | "__pycache__"
                    | ".venv"
                    | "build"
                    | "build-san"
                    | "dist"
            )
        {
            return true;
        }
        if is_last {
            if part == ".env" || part.starts_with(".env.") {
                return true;
            }
            if matches!(
                part.as_str(),
                "id_rsa"
                    | "id_ed25519"
                    | "id_ecdsa"
                    | "id_dsa"
                    | ".npmrc"
                    | ".netrc"
                    | ".pypirc"
                    | ".dockercfg"
                    | ".htpasswd"
                    | ".git-credentials"
                    | "kubeconfig"
                    | "credentials"
            ) && (part != "credentials"
                || components
                    .iter()
                    .any(|c| c == ".aws" || c == ".gcloud" || c == ".config"))
            {
                return true;
            }
            if part.starts_with("id_rsa.")
                || part.starts_with("id_ed25519.")
                || part.starts_with("id_ecdsa.")
                || part.starts_with("kubeconfig.")
            {
                return true;
            }
            if matches!(
                Path::new(part).extension().and_then(|e| e.to_str()),
                Some("pem" | "key" | "p12" | "pfx" | "jks" | "keystore" | "kdbx")
            ) {
                return true;
            }
        }
    }
    false
}

/// Verify that `rel` is a non-denied regular file strictly contained inside `repo_root`
/// with zero symlink traversal on any path component (`symlink_metadata` fail-closed).
pub fn is_safe_repo_regular_file(repo_root: &Path, rel: &Path) -> bool {
    if is_denied_secret_rel_path(rel) {
        return false;
    }
    let mut cur = repo_root.to_path_buf();
    let mut saw_any = false;
    for comp in rel.components() {
        match comp {
            Component::CurDir => continue,
            Component::Normal(part) => {
                saw_any = true;
                cur.push(part);
                let Ok(meta) = fs::symlink_metadata(&cur) else {
                    return false;
                };
                if meta.file_type().is_symlink() {
                    return false;
                }
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    if !saw_any {
        return false;
    }
    fs::symlink_metadata(&cur)
        .map(|m| m.file_type().is_file() && !m.file_type().is_symlink())
        .unwrap_or(false)
}

pub(crate) fn run_sanitized_git_ls_files(
    repo_root: &Path,
) -> std::io::Result<std::process::Output> {
    Command::new("git")
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .arg("--no-optional-locks")
        .arg("-C")
        .arg(repo_root)
        .args(["ls-files", "-z"])
        .output()
}

fn list_repo_files(repo_root: &Path) -> Result<(Vec<PathBuf>, bool)> {
    // Prefer `git --no-optional-locks ls-files` for git repos. Treat a successful empty
    // `git ls-files` as an empty tracked set rather than silently falling back to untracked files.
    let git_out = run_sanitized_git_ls_files(repo_root);
    if let Ok(out) = git_out {
        if out.status.success() {
            let mut paths = Vec::new();
            let mut incomplete = false;
            for slice in out.stdout.split(|b| *b == 0) {
                if slice.is_empty() {
                    continue;
                }
                match std::str::from_utf8(slice) {
                    Ok(rel_str) => {
                        let rel = PathBuf::from(rel_str);
                        if is_safe_repo_regular_file(repo_root, &rel) {
                            paths.push(rel);
                        }
                    }
                    Err(_) => incomplete = true,
                }
            }
            paths.sort();
            return Ok((paths, incomplete));
        }
    }

    let mut out = Vec::new();
    let mut incomplete = false;
    walk_dir_recursive(repo_root, repo_root, &mut out, &mut incomplete);
    out.sort();
    Ok((out, incomplete))
}

fn walk_dir_recursive(root: &Path, dir: &Path, out: &mut Vec<PathBuf>, incomplete: &mut bool) {
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => {
            *incomplete = true;
            return;
        }
    };
    for entry in entries {
        let entry = match entry {
            Ok(e) => e,
            Err(_) => {
                *incomplete = true;
                continue;
            }
        };
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.')
            || matches!(
                name_str.as_ref(),
                "target" | "node_modules" | "__pycache__" | "build" | "build-san" | "dist"
            )
        {
            continue;
        }
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(_) => {
                *incomplete = true;
                continue;
            }
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            walk_dir_recursive(root, &path, out, incomplete);
        } else if meta.is_file() {
            if let Ok(rel) = path.strip_prefix(root) {
                if !is_denied_secret_rel_path(rel) {
                    out.push(rel.to_path_buf());
                }
            }
        }
    }
}

fn chunk_text_file(rel_path: &str, text: &str) -> Vec<FileChunk> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut start_line = 0usize;
    let mut chunk_idx = 0usize;

    while start_line < lines.len() {
        let mut end_line = start_line;
        let mut char_count = 0usize;
        while end_line < lines.len() {
            let line_len = lines[end_line].len() + 1;
            if end_line > start_line && char_count + line_len > DEFAULT_CHUNK_CHARS {
                break;
            }
            char_count += line_len;
            end_line += 1;
        }
        let body = lines[start_line..end_line].join("\n");
        let content = format!(
            "file: {rel_path} (lines {}-{})\n{body}",
            start_line + 1,
            end_line
        );
        let content_hash = xxh3_64(content.as_bytes());
        let symbol_path = format!("{rel_path}#chunk{chunk_idx}");
        chunks.push(FileChunk {
            symbol_path,
            content,
            content_hash,
        });
        chunk_idx += 1;
        if end_line >= lines.len() {
            break;
        }
        // Step back slightly for line overlap
        let mut overlap = 0usize;
        let mut next_start = end_line;
        while next_start > start_line + 1 && overlap < DEFAULT_OVERLAP_CHARS {
            next_start -= 1;
            overlap += lines[next_start].len() + 1;
        }
        start_line = next_start;
    }
    chunks
}

struct ActiveRepoRecord {
    rec: MemoryRecord,
    dense_vec: Option<Vec<f32>>,
    has_v2_sparse: bool,
}

fn load_active_repo_records(
    store: &MindfallStore,
    tenant_id: i64,
    repo_id: i64,
) -> Result<HashMap<String, ActiveRepoRecord>> {
    let query = Query {
        conditions: vec![
            Condition::BitmapEq {
                column_id: mem_col::TENANT_ID,
                value: tenant_id.to_be_bytes().to_vec(),
            },
            Condition::BitmapEq {
                column_id: mem_col::REPO_ID,
                value: repo_id.to_be_bytes().to_vec(),
            },
            Condition::BitmapEq {
                column_id: mem_col::STATE,
                value: b"active".to_vec(),
            },
        ],
        limit: None,
        offset: 0,
    };
    let rows = store
        .db()
        .query_for_current_principal(MEMORIES_TABLE, &query, None)?;
    let mut map = HashMap::new();
    for row in &rows {
        if let Some(rec) = MemoryRecord::from_row(row) {
            if rec.memory_kind == "code" {
                store.cache_row_id_mapping(rec.id, row.row_id);
                let dense_vec = match row.columns.get(&mem_col::DENSE_VEC) {
                    Some(Value::Embedding(v)) => Some(v.clone()),
                    _ => None,
                };
                let has_v2_sparse = match row.columns.get(&mem_col::SPARSE_TERMS) {
                    Some(Value::Bytes(b)) => bincode::deserialize::<Vec<(u32, f32)>>(b)
                        .map(|sv| sv.iter().any(|(tid, _)| *tid == SPARSE_V2_SENTINEL))
                        .unwrap_or(false),
                    _ => false,
                };
                map.insert(
                    rec.symbol_path.clone(),
                    ActiveRepoRecord {
                        rec,
                        dense_vec,
                        has_v2_sparse,
                    },
                );
            }
        }
    }
    Ok(map)
}

fn embed_chunk_texts(embedder: &dyn EmbeddingProvider, texts: &[String]) -> Result<Vec<Vec<f32>>> {
    let mut all_vecs = Vec::with_capacity(texts.len());
    let control = ExecutionControl::new(None);
    for batch in texts.chunks(EMBED_BATCH_SIZE) {
        let refs: Vec<&str> = batch.iter().map(|s| s.as_str()).collect();
        let req = EmbeddingRequest {
            texts: &refs,
            control: &control,
            trace_id: "mindfall-ingest",
        };
        let resp = embedder
            .embed(req)
            .map_err(|e| MindfallError::Runtime(format!("embedder error: {e}")))?;
        all_vecs.extend(resp.vectors);
    }
    Ok(all_vecs)
}

/// Bulk ingest a repository into `MindfallStore` (initial load).
pub fn ingest_repo(
    store: &MindfallStore,
    embedder: &dyn EmbeddingProvider,
    repo_root: impl AsRef<Path>,
    tenant_id: i64,
    repo_id: i64,
    now_ns: i64,
) -> Result<IngestReport> {
    sync_repo(store, embedder, repo_root, tenant_id, repo_id, now_ns)
}

/// Incrementally synchronize a repository into `MindfallStore`:
/// - Unchanged chunks (matching `symbol_path` + content hash) are skipped (zero re-embedding).
/// - Modified chunks atomically supersede their previous active version (bi-temporal).
/// - Deleted chunks are atomically retired (superseded with tombstone note, zero stale active hits).
/// - New chunks are embedded and inserted.
pub fn sync_repo(
    store: &MindfallStore,
    embedder: &dyn EmbeddingProvider,
    repo_root: impl AsRef<Path>,
    tenant_id: i64,
    repo_id: i64,
    now_ns: i64,
) -> Result<IngestReport> {
    sync_repo_with_progress(
        store,
        embedder,
        repo_root,
        tenant_id,
        repo_id,
        now_ns,
        |_| {},
    )
}

/// Incrementally synchronize a repository, embedding and committing inserts and
/// supersessions in bounded `COMMIT_BATCH_SIZE` batches with progress callbacks.
///
/// Sparse-index upgrades and deletions execute after all insert/supersede batches
/// succeed. If interrupted mid-run, already-committed inserts and supersessions
/// remain persisted and are skipped via content-hash matching on retry.
/// Callers must serialize concurrent in-process syncs for the same `(tenant, repo)`
/// (cross-process serialization is enforced by MongrelDB's `_meta/.lock`).
pub fn sync_repo_with_progress<F>(
    store: &MindfallStore,
    embedder: &dyn EmbeddingProvider,
    repo_root: impl AsRef<Path>,
    tenant_id: i64,
    repo_id: i64,
    now_ns: i64,
    mut on_progress: F,
) -> Result<IngestReport>
where
    F: FnMut(IngestProgress),
{
    let repo_root = repo_root.as_ref();
    if !repo_root.is_dir() {
        return Err(MindfallError::Runtime(format!(
            "repo path is not a directory: {}",
            repo_root.display()
        )));
    }

    let (rel_files, mut incomplete_scan) = list_repo_files(repo_root)?;
    let mut current_chunks: BTreeMap<String, FileChunk> = BTreeMap::new();
    let mut files_scanned = 0usize;

    for rel in &rel_files {
        if !is_safe_repo_regular_file(repo_root, rel) {
            continue;
        }
        let full = repo_root.join(rel);
        let bytes = match fs::read(&full) {
            Ok(b) => b,
            Err(_) => {
                // Distinguish unreadable files from confirmed deletions
                incomplete_scan = true;
                continue;
            }
        };
        if !is_probably_text(&bytes) {
            continue;
        }
        files_scanned += 1;
        let raw_text = String::from_utf8_lossy(&bytes);
        let redacted = redact_secrets(&raw_text);
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        for chunk in chunk_text_file(&rel_str, &redacted.redacted_text) {
            current_chunks.insert(chunk.symbol_path.clone(), chunk);
        }
    }

    let existing = load_active_repo_records(store, tenant_id, repo_id)?;
    let mut to_insert: Vec<FileChunk> = Vec::new();
    let mut to_supersede: Vec<(MemoryRecord, FileChunk)> = Vec::new();
    let mut to_upgrade_sparse: Vec<(MemoryRecord, Option<Vec<f32>>, FileChunk)> = Vec::new();
    let mut chunks_unchanged = 0usize;

    for (sym, chunk) in &current_chunks {
        match existing.get(sym) {
            Some(ActiveRepoRecord {
                rec: old,
                dense_vec: old_dense,
                has_v2_sparse,
            }) => {
                let old_hash = xxh3_64(old.content.as_bytes());
                if old_hash == chunk.content_hash {
                    if *has_v2_sparse {
                        chunks_unchanged += 1;
                    } else {
                        to_upgrade_sparse.push((old.clone(), old_dense.clone(), chunk.clone()));
                    }
                } else {
                    to_supersede.push((old.clone(), chunk.clone()));
                }
            }
            None => to_insert.push(chunk.clone()),
        }
    }

    let mut to_delete: Vec<MemoryRecord> = Vec::new();
    if !incomplete_scan {
        for (sym, entry) in &existing {
            if !current_chunks.contains_key(sym) && entry.rec.memory_kind == "code" {
                to_delete.push(entry.rec.clone());
            }
        }
    }

    // Embed and persist in bounded streaming batches so progress is visible and
    // interrupted ingests preserve already-committed rows (resumable on retry).
    let total_embed = to_insert.len() + to_supersede.len();
    let mut completed_embed = 0usize;
    let mut chunks_inserted = 0usize;

    for slice in to_insert.chunks(COMMIT_BATCH_SIZE) {
        let texts: Vec<String> = slice.iter().map(|c| c.content.clone()).collect();
        let embeddings = embed_chunk_texts(embedder, &texts)?;
        if embeddings.len() != slice.len() {
            return Err(MindfallError::Runtime(format!(
                "embedding provider returned {} vectors for {} chunks",
                embeddings.len(),
                slice.len()
            )));
        }
        let mut batch_inputs = Vec::with_capacity(slice.len());
        for (chunk, dense) in slice.iter().zip(embeddings) {
            let id = store.next_memory_id();
            let sparse = encode_sparse_terms(&chunk.content);
            batch_inputs.push(MemoryInput {
                id,
                tenant_id,
                repo_id,
                state: "active".to_string(),
                memory_kind: "code".to_string(),
                origin_lineage_id: id,
                symbol_path: chunk.symbol_path.clone(),
                content: chunk.content.clone(),
                dense_vec: Some(dense),
                sparse_terms: sparse,
                valid_from_ts: now_ns,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: now_ns,
                superseded_by: None,
                trust_ring: Default::default(),
            });
        }
        store.insert_memory_batch(&batch_inputs)?;
        chunks_inserted += slice.len();
        completed_embed += slice.len();
        on_progress(IngestProgress {
            phase: "insert",
            completed: completed_embed,
            total: total_embed,
            batch_size: slice.len(),
        });
    }

    let mut chunks_superseded = 0usize;
    let mut mutated_memory_ids: Vec<i64> = Vec::new();
    for slice in to_supersede.chunks(COMMIT_BATCH_SIZE) {
        let texts: Vec<String> = slice.iter().map(|(_, c)| c.content.clone()).collect();
        let embeddings = embed_chunk_texts(embedder, &texts)?;
        if embeddings.len() != slice.len() {
            return Err(MindfallError::Runtime(format!(
                "embedding provider returned {} vectors for {} modified chunks",
                embeddings.len(),
                slice.len()
            )));
        }
        let mut batch_supersedes: Vec<(i64, MemoryInput)> = Vec::with_capacity(slice.len());
        for ((old, chunk), dense) in slice.iter().zip(embeddings) {
            let new_id = store.try_next_memory_id()?;
            let sparse = encode_sparse_terms(&chunk.content);
            let replacement = MemoryInput {
                id: new_id,
                tenant_id,
                repo_id,
                state: "active".to_string(),
                memory_kind: "code".to_string(),
                origin_lineage_id: old.origin_lineage_id,
                symbol_path: chunk.symbol_path.clone(),
                content: chunk.content.clone(),
                dense_vec: Some(dense),
                sparse_terms: sparse,
                valid_from_ts: now_ns,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: now_ns,
                superseded_by: None,
                trust_ring: Default::default(),
            };
            batch_supersedes.push((old.id, replacement));
        }
        store.supersede_memory_batch(&batch_supersedes, now_ns)?;
        for (old_id, _) in &batch_supersedes {
            mutated_memory_ids.push(*old_id);
        }
        chunks_superseded += batch_supersedes.len();
        completed_embed += slice.len();
        on_progress(IngestProgress {
            phase: "supersede",
            completed: completed_embed,
            total: total_embed,
            batch_size: slice.len(),
        });
    }

    for slice in to_upgrade_sparse.chunks(COMMIT_BATCH_SIZE) {
        let mut batch_upgrades: Vec<(i64, MemoryInput)> = Vec::with_capacity(slice.len());
        for (old, old_dense, chunk) in slice {
            let new_id = store.try_next_memory_id()?;
            let sparse = encode_sparse_terms(&chunk.content);
            let replacement = MemoryInput {
                id: new_id,
                tenant_id,
                repo_id,
                state: "active".to_string(),
                memory_kind: "code".to_string(),
                origin_lineage_id: old.origin_lineage_id,
                symbol_path: chunk.symbol_path.clone(),
                content: chunk.content.clone(),
                dense_vec: old_dense.clone(),
                sparse_terms: sparse,
                valid_from_ts: now_ns,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: now_ns,
                superseded_by: None,
                trust_ring: Default::default(),
            };
            batch_upgrades.push((old.id, replacement));
        }
        store.supersede_memory_batch(&batch_upgrades, now_ns)?;
        for (old_id, _) in &batch_upgrades {
            mutated_memory_ids.push(*old_id);
        }
        chunks_superseded += batch_upgrades.len();
    }

    let mut chunks_deleted = 0usize;
    let mut seen_del_ids: HashSet<i64> = HashSet::with_capacity(to_delete.len());
    let del_ids: Vec<i64> = to_delete
        .iter()
        .map(|old| old.id)
        .filter(|id| seen_del_ids.insert(*id))
        .collect();
    for slice in del_ids.chunks(COMMIT_BATCH_SIZE) {
        store.retire_memory_batch(slice, now_ns)?;
        mutated_memory_ids.extend_from_slice(slice);
        chunks_deleted += slice.len();
    }
    mutated_memory_ids.sort_unstable();
    mutated_memory_ids.dedup();

    Ok(IngestReport {
        repo_root: repo_root.display().to_string(),
        files_scanned,
        chunks_inserted,
        chunks_superseded,
        chunks_unchanged,
        chunks_deleted,
        mutated_memory_ids,
    })
}

fn extract_ident_after(line: &str, keyword: &str) -> Option<String> {
    let rest = line.strip_prefix(keyword)?;
    let ident: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    if ident.is_empty() {
        None
    } else {
        Some(ident)
    }
}

fn extract_ident_before_paren(line: &str) -> Option<String> {
    let open = line.find('(')?;
    let prefix = line[..open].trim_end();
    if prefix.is_empty() {
        return None;
    }
    // Extract trailing identifier (optionally qualified with `Class::method`)
    let token = prefix
        .split_whitespace()
        .last()?
        .trim_start_matches(['*', '&']);
    let base = token.rsplit("::").next().unwrap_or(token);
    if base.is_empty() {
        return None;
    }
    let valid = base
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '~')
        && base
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_' || c == '~');
    if !valid {
        return None;
    }
    // Exclude control-flow statements and obvious macro/call-only lines
    const NON_DECL_KEYWORDS: &[&str] = &[
        "if",
        "for",
        "while",
        "switch",
        "catch",
        "return",
        "sizeof",
        "alignof",
        "decltype",
        "else",
        "do",
        "case",
        "throw",
        "new",
        "delete",
        "assert",
        "synchronized",
        "using",
        "lock",
        "foreach",
        "fixed",
        "checked",
        "unchecked",
    ];
    if NON_DECL_KEYWORDS.contains(&base) {
        return None;
    }
    Some(base.to_string())
}

fn detect_declaration_name(rel_path: &str, raw_line: &str) -> Option<String> {
    let line = raw_line.trim();
    if line.is_empty()
        || line.starts_with("//")
        || line.starts_with("/*")
        || line.starts_with('*')
        || line.starts_with('#')
    {
        return None;
    }
    if rel_path.ends_with(".rs") {
        let stripped = line
            .strip_prefix("pub(crate) ")
            .or_else(|| line.strip_prefix("pub(super) "))
            .or_else(|| line.strip_prefix("pub "))
            .unwrap_or(line);
        let stripped = stripped
            .strip_prefix("async ")
            .or_else(|| stripped.strip_prefix("unsafe "))
            .or_else(|| stripped.strip_prefix("const "))
            .unwrap_or(stripped);
        for kw in ["fn ", "struct ", "enum ", "trait ", "mod "] {
            if let Some(id) = extract_ident_after(stripped, kw) {
                return Some(id);
            }
        }
        if let Some(rest) = stripped.strip_prefix("impl ") {
            let after_gen = if let Some(lt) = rest.strip_prefix('<') {
                lt.split_once('>').map(|(_, r)| r.trim()).unwrap_or(rest)
            } else {
                rest
            };
            let target = after_gen
                .split_once(" for ")
                .map(|(_, r)| r.trim())
                .unwrap_or(after_gen);
            let name: String = target
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                return Some(format!("impl_{name}"));
            }
        }
    } else if rel_path.ends_with(".py") {
        let stripped = line.strip_prefix("async ").unwrap_or(line);
        for kw in ["def ", "class "] {
            if let Some(id) = extract_ident_after(stripped, kw) {
                return Some(id);
            }
        }
    } else if rel_path.ends_with(".ts")
        || rel_path.ends_with(".tsx")
        || rel_path.ends_with(".js")
        || rel_path.ends_with(".jsx")
    {
        let stripped = line
            .strip_prefix("export default ")
            .or_else(|| line.strip_prefix("export "))
            .unwrap_or(line);
        let stripped = stripped.strip_prefix("async ").unwrap_or(stripped);
        for kw in ["function ", "class ", "interface ", "type "] {
            if let Some(id) = extract_ident_after(stripped, kw) {
                return Some(id);
            }
        }
    } else if rel_path.ends_with(".go") {
        if let Some(rest) = line.strip_prefix("func ") {
            let after_recv = if rest.starts_with('(') {
                rest.split_once(')').map(|(_, r)| r.trim()).unwrap_or(rest)
            } else {
                rest
            };
            let name: String = after_recv
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                return Some(name);
            }
        }
        if let Some(id) = extract_ident_after(line, "type ") {
            return Some(id);
        }
    } else if rel_path.ends_with(".java") || rel_path.ends_with(".cs") {
        for kw in ["class ", "interface ", "enum ", "record ", "struct "] {
            if let Some(pos) = line.find(kw) {
                let prefix = &line[..pos];
                if prefix.is_empty()
                    || prefix.split_whitespace().all(|tok| {
                        matches!(
                            tok,
                            "public"
                                | "private"
                                | "protected"
                                | "internal"
                                | "static"
                                | "final"
                                | "abstract"
                                | "sealed"
                                | "partial"
                                | "readonly"
                                | "ref"
                        )
                    })
                {
                    if let Some(id) = extract_ident_after(&line[pos..], kw) {
                        return Some(id);
                    }
                }
            }
        }
        // Method declarations ending in `{` or `)` (not statements ending in `;`)
        if !line.ends_with(';')
            && !line.contains('=')
            && (line.ends_with('{') || line.ends_with(')'))
        {
            let before_paren = line.split('(').next().unwrap_or("").trim();
            if before_paren.split_whitespace().count() >= 2 {
                if let Some(id) = extract_ident_before_paren(line) {
                    return Some(id);
                }
            }
        }
    } else if rel_path.ends_with(".cpp")
        || rel_path.ends_with(".cc")
        || rel_path.ends_with(".cxx")
        || rel_path.ends_with(".c")
        || rel_path.ends_with(".h")
        || rel_path.ends_with(".hpp")
        || rel_path.ends_with(".hh")
    {
        for kw in ["class ", "struct ", "enum class ", "enum ", "namespace "] {
            if let Some(id) = extract_ident_after(line, kw) {
                if !line.ends_with(';') {
                    return Some(id);
                }
            }
        }
        if !line.ends_with(';') && !line.contains('=') && line.contains('(') {
            let before_paren = line.split('(').next().unwrap_or("").trim();
            if before_paren.contains("::") || before_paren.split_whitespace().count() >= 2 {
                if let Some(id) = extract_ident_before_paren(line) {
                    return Some(id);
                }
            }
        }
    }
    None
}

/// Extract lightweight import targets for populating `imports` edges (P2.2).
pub fn extract_file_imports(rel_path: &str, source: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw_line in source.lines() {
        let line = raw_line.trim();
        if rel_path.ends_with(".rs") {
            if let Some(rest) = line.strip_prefix("use ") {
                if let Some((path_part, _)) = rest.split_once(';') {
                    let target = path_part.trim();
                    if !target.is_empty() && !out.contains(&target.to_string()) {
                        out.push(target.to_string());
                    }
                }
            }
        } else if rel_path.ends_with(".py") {
            if let Some(rest) = line.strip_prefix("import ") {
                let target = rest.split([' ', ',']).next().unwrap_or("").trim();
                if !target.is_empty() && !out.contains(&target.to_string()) {
                    out.push(target.to_string());
                }
            } else if let Some(rest) = line.strip_prefix("from ") {
                let target = rest.split_whitespace().next().unwrap_or("").trim();
                if !target.is_empty() && !out.contains(&target.to_string()) {
                    out.push(target.to_string());
                }
            }
        } else if (rel_path.ends_with(".ts")
            || rel_path.ends_with(".tsx")
            || rel_path.ends_with(".js")
            || rel_path.ends_with(".jsx"))
            && line.starts_with("import ")
        {
            if let Some((_, after_from)) = line.split_once(" from ") {
                let target = after_from
                    .trim()
                    .trim_end_matches(';')
                    .trim_matches(['"', '\'']);
                if !target.is_empty() && !out.contains(&target.to_string()) {
                    out.push(target.to_string());
                }
            }
        }
    }
    out
}

/// Split source text along declaration boundaries while keeping declarations `<= max_lines`
/// intact and splitting oversized declarations into bounded line windows (P2.1).
pub fn chunk_source_declaration_aware(
    rel_path: &str,
    source: &str,
    max_lines: usize,
) -> Vec<StructuralChunk> {
    let cap = max_lines.max(4);
    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    // Identify start line indices of top-level declarations and 1-level indented methods
    // (e.g. Python class methods, Rust impl methods, Java/C#/C++ class methods) so multi-method
    // classes split cleanly on method boundaries instead of cutting methods mid-body.
    let mut starts: Vec<(usize, Option<String>)> = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        let indent_cols: usize = line
            .bytes()
            .take_while(|b| *b == b' ' || *b == b'\t')
            .map(|b| if b == b'\t' { 4 } else { 1 })
            .sum();
        if indent_cols <= 4 {
            if let Some(name) = detect_declaration_name(rel_path, line) {
                starts.push((idx, Some(name)));
            }
        }
    }

    let mut sections: Vec<(usize, usize, Option<String>)> = Vec::new();
    if starts.is_empty() {
        sections.push((0, lines.len(), None));
    } else {
        if starts[0].0 > 0 {
            sections.push((0, starts[0].0, None));
        }
        for (k, (st, name)) in starts.iter().enumerate() {
            let end = starts.get(k + 1).map(|(ns, _)| *ns).unwrap_or(lines.len());
            if end > *st {
                sections.push((*st, end, name.clone()));
            }
        }
    }

    let mut out = Vec::new();
    let mut decl_occurrences: HashMap<String, usize> = HashMap::new();
    for (st, end, decl_name) in sections {
        let disambiguated_decl = decl_name.as_ref().map(|n| {
            let count = decl_occurrences.entry(n.clone()).or_insert(0);
            *count += 1;
            if *count == 1 {
                n.clone()
            } else {
                format!("{n}@{count}")
            }
        });
        let mut cursor = st;
        let mut part = 0usize;
        while cursor < end {
            let win_end = (cursor + cap).min(end);
            let body = lines[cursor..win_end].join("\n");
            let header = format!("file: {rel_path} (lines {}-{})", cursor + 1, win_end);
            let content = format!("{header}\n{body}");
            let sha = content_sha256_hex(&content);
            let symbol_path = match (&disambiguated_decl, end - st > cap) {
                (Some(n), false) => format!("{rel_path}::{n}"),
                (Some(n), true) => format!("{rel_path}::{n}#part{part}"),
                (None, _) => format!("{rel_path}#chunk{part}"),
            };
            let parent_symbol = if decl_name.is_some() {
                Some(rel_path.to_string())
            } else {
                None
            };
            out.push(StructuralChunk {
                symbol_path,
                symbol_name: decl_name.clone(),
                parent_symbol,
                start_line: cursor + 1,
                end_line: win_end,
                content,
                content_sha256: sha,
            });
            cursor = win_end;
            part += 1;
        }
    }
    out
}

/// Content-addressed, declaration-aware incremental repository sync populating
/// typed structural edges (`parent_of`, `defines`, `imports`, `supersedes`) (P2.1/P2.2).
///
/// Unchanged content is never re-embedded, renames preserve `origin_lineage_id`,
/// and partial/unreadable scans never trigger deletions.
pub fn sync_repo_structural_with_edges(
    store: &MindfallStore,
    embedder: &dyn EmbeddingProvider,
    repo_root: impl AsRef<Path>,
    tenant_id: i64,
    repo_id: i64,
    now_ns: i64,
) -> Result<StructuralSyncReport> {
    let repo_root = repo_root.as_ref();
    let (rel_paths, mut incomplete_scan) = list_repo_files(repo_root)?;
    store.enable_edges_table()?;

    // Load active scoped records.
    let existing_rows = store.db().query_for_current_principal(
        MEMORIES_TABLE,
        &Query {
            conditions: vec![
                Condition::BitmapEq {
                    column_id: mem_col::TENANT_ID,
                    value: tenant_id.to_be_bytes().to_vec(),
                },
                Condition::BitmapEq {
                    column_id: mem_col::REPO_ID,
                    value: repo_id.to_be_bytes().to_vec(),
                },
                Condition::BitmapEq {
                    column_id: mem_col::STATE,
                    value: b"active".to_vec(),
                },
            ],
            limit: None,
            offset: 0,
        },
        None,
    )?;

    let mut active_by_sym: BTreeMap<String, Vec<MemoryRecord>> = BTreeMap::new();
    let mut active_by_body_sha: HashMap<String, Vec<MemoryRecord>> = HashMap::new();
    for row in &existing_rows {
        if let Some(rec) = MemoryRecord::from_row(row) {
            if rec.memory_kind == "code" || rec.memory_kind == "file" {
                store.cache_row_id_mapping(rec.id, row.row_id);
                if rec.memory_kind == "code" {
                    let body = rec
                        .content
                        .split_once('\n')
                        .map(|(_, b)| b)
                        .unwrap_or(&rec.content);
                    active_by_body_sha
                        .entry(content_sha256_hex(body))
                        .or_default()
                        .push(rec.clone());
                }
                active_by_sym
                    .entry(rec.symbol_path.clone())
                    .or_default()
                    .push(rec);
            }
        }
    }
    for recs in active_by_sym.values_mut() {
        recs.sort_unstable_by_key(|r| r.id);
    }
    for recs in active_by_body_sha.values_mut() {
        recs.sort_unstable_by_key(|r| r.id);
    }

    let mut files_scanned = 0usize;
    let mut desired_chunks: Vec<(String, StructuralChunk)> = Vec::new();
    let mut file_imports: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut file_node_ids: HashMap<String, i64> = HashMap::new();
    let mut sym_to_id: HashMap<String, i64> = HashMap::new();

    for rel in &rel_paths {
        if !is_safe_repo_regular_file(repo_root, rel) {
            continue;
        }
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        let full = repo_root.join(rel);
        let bytes = match fs::read(&full) {
            Ok(b) => b,
            Err(_) => {
                incomplete_scan = true;
                continue;
            }
        };
        if !is_probably_text(&bytes) {
            continue;
        }
        let raw_text = match std::str::from_utf8(&bytes) {
            Ok(s) => s,
            Err(_) => {
                incomplete_scan = true;
                continue;
            }
        };
        let redacted = redact_secrets(raw_text);
        let text = redacted.redacted_text.as_str();
        files_scanned += 1;
        let imports = extract_file_imports(&rel_str, text);
        if !imports.is_empty() {
            file_imports.insert(rel_str.clone(), imports);
        }
        for chunk in chunk_source_declaration_aware(&rel_str, text, 60) {
            desired_chunks.push((rel_str.clone(), chunk));
        }
    }

    let mut desired_syms: HashSet<String> = HashSet::with_capacity(desired_chunks.len());
    let mut desired_file_paths: HashSet<String> = HashSet::new();
    for (rel_str, ch) in &desired_chunks {
        desired_syms.insert(ch.symbol_path.clone());
        desired_file_paths.insert(rel_str.clone());
    }

    let mut chunks_unchanged = 0usize;
    let mut chunks_inserted = 0usize;
    let mut chunks_superseded = 0usize;
    let mut chunks_renamed = 0usize;
    let mut embeddings_computed = 0usize;
    let mut mutated_memory_ids: Vec<i64> = Vec::new();
    let mut edges: Vec<EdgeInput> = Vec::new();
    let mut push_edge = |src: i64, dst: i64, kind: &str| {
        edges.push(EdgeInput {
            edge_id: 0,
            tenant_id,
            repo_id,
            src_memory_id: src,
            dst_memory_id: dst,
            edge_kind: kind.to_string(),
            weight: 1.0,
            valid_from_ts: now_ns,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: now_ns,
        });
    };

    let control = ExecutionControl::new(None);
    let mut embed_texts_batch: Vec<(String, StructuralChunk, Option<MemoryRecord>, bool)> =
        Vec::new();
    let mut consumed_active_ids: HashSet<i64> = HashSet::new();

    // Ensure one active file-level node per scanned file for structural edges.
    let mut missing_file_nodes: Vec<(String, String)> = Vec::new();
    let mut queued_file_paths: HashSet<String> = HashSet::new();
    for rel in &rel_paths {
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        if !desired_file_paths.contains(&rel_str) {
            continue;
        }
        if let Some(existing_file) = active_by_sym.get(&rel_str).and_then(|recs| {
            recs.iter()
                .find(|r| r.memory_kind == "file" && !consumed_active_ids.contains(&r.id))
        }) {
            consumed_active_ids.insert(existing_file.id);
            file_node_ids.insert(rel_str, existing_file.id);
        } else if queued_file_paths.insert(rel_str.clone()) {
            let content = format!("file: {rel_str}");
            missing_file_nodes.push((rel_str, content));
        }
    }

    for commit_slice in missing_file_nodes.chunks(STRUCTURAL_COMMIT_BATCH_SIZE) {
        let mut batch_inputs: Vec<MemoryInput> = Vec::with_capacity(commit_slice.len());
        let mut batch_file_ids: Vec<(String, i64)> = Vec::with_capacity(commit_slice.len());
        for embed_slice in commit_slice.chunks(EMBED_BATCH_SIZE) {
            let texts: Vec<&str> = embed_slice.iter().map(|(_, c)| c.as_str()).collect();
            let vecs = embedder
                .embed(EmbeddingRequest {
                    texts: &texts,
                    control: &control,
                    trace_id: "mindfall-structural-file",
                })?
                .vectors;
            if vecs.len() != embed_slice.len() {
                return Err(MindfallError::Runtime(format!(
                    "embedding provider returned {} vectors for {} file nodes",
                    vecs.len(),
                    embed_slice.len()
                )));
            }
            embeddings_computed += vecs.len();
            for ((rel_str, content), dense) in embed_slice.iter().zip(vecs) {
                let fid = store.try_next_memory_id()?;
                batch_inputs.push(MemoryInput {
                    id: fid,
                    tenant_id,
                    repo_id,
                    state: "active".into(),
                    memory_kind: "file".into(),
                    origin_lineage_id: fid,
                    symbol_path: rel_str.clone(),
                    content: content.clone(),
                    dense_vec: Some(dense),
                    sparse_terms: encode_sparse_terms(content),
                    valid_from_ts: now_ns,
                    valid_to_ts: VALID_OPEN_END,
                    ingested_at: now_ns,
                    superseded_by: None,
                    trust_ring: Default::default(),
                });
                batch_file_ids.push((rel_str.clone(), fid));
            }
        }
        store.insert_memory_batch(&batch_inputs)?;
        for (rel_str, fid) in batch_file_ids {
            file_node_ids.insert(rel_str, fid);
        }
    }

    let mut chunk_owner_rels: Vec<(String, String)> = Vec::with_capacity(desired_chunks.len());
    let mut unresolved_after_exact: Vec<(String, StructuralChunk)> = Vec::new();

    // Pass 1: exact same-symbol + content-hash unchanged matches first so duplicate legacy rows
    // never cause an unchanged chunk to supersede another row when an identical row already exists.
    for (rel_str, ch) in desired_chunks {
        chunk_owner_rels.push((rel_str.clone(), ch.symbol_path.clone()));
        if let Some(existing) = active_by_sym.get(&ch.symbol_path).and_then(|recs| {
            recs.iter().find(|r| {
                r.memory_kind == "code"
                    && !consumed_active_ids.contains(&r.id)
                    && content_sha256_hex(&r.content) == ch.content_sha256
            })
        }) {
            consumed_active_ids.insert(existing.id);
            chunks_unchanged += 1;
            sym_to_id.insert(ch.symbol_path.clone(), existing.id);
            continue;
        }
        unresolved_after_exact.push((rel_str, ch));
    }

    // Pass 2a: same-symbol modifications consume at most one unconsumed active record per chunk
    // so no `memory_id` can ever be superseded twice (even on legacy DBs with duplicate symbols).
    let mut unresolved_after_same_sym: Vec<(String, StructuralChunk)> = Vec::new();
    for (rel_str, ch) in unresolved_after_exact {
        if let Some(existing) = active_by_sym.get(&ch.symbol_path).and_then(|recs| {
            recs.iter()
                .find(|r| r.memory_kind == "code" && !consumed_active_ids.contains(&r.id))
        }) {
            consumed_active_ids.insert(existing.id);
            embed_texts_batch.push((rel_str, ch, Some(existing.clone()), false));
            continue;
        }
        unresolved_after_same_sym.push((rel_str, ch));
    }

    // Pass 2b: rename continuity via unique 1:1 matching body SHA-256 on an unconsumed code
    // record (disabled during incomplete scans to avoid misclassifying unreadable files as renames).
    for (rel_str, ch) in unresolved_after_same_sym {
        let body = ch
            .content
            .split_once('\n')
            .map(|(_, b)| b)
            .unwrap_or(&ch.content);
        let body_sha = content_sha256_hex(body);
        if !incomplete_scan {
            if let Some(cands) = active_by_body_sha.get(&body_sha) {
                let mut unconsumed = cands
                    .iter()
                    .filter(|c| !consumed_active_ids.contains(&c.id));
                if let Some(first) = unconsumed.next() {
                    if unconsumed.next().is_none() {
                        consumed_active_ids.insert(first.id);
                        embed_texts_batch.push((rel_str, ch, Some(first.clone()), true));
                        continue;
                    }
                }
            }
        }
        embed_texts_batch.push((rel_str, ch, None, false));
    }

    // Batch embed strictly changed/new/renamed chunks (zero re-embedding for unchanged!),
    // committing both new chunks and atomic bi-temporal supersessions in bounded
    // `STRUCTURAL_COMMIT_BATCH_SIZE` batches via `insert_memory_batch` and
    // `supersede_memory_batch`.
    let mut pending_new_inserts: Vec<MemoryInput> = Vec::new();
    let mut pending_supersedes: Vec<(i64, MemoryInput)> = Vec::new();
    let mut pending_supersede_meta: Vec<(i64, i64, bool)> = Vec::new();
    for batch in embed_texts_batch.chunks(EMBED_BATCH_SIZE) {
        let texts: Vec<&str> = batch
            .iter()
            .map(|(_, ch, _, _)| ch.content.as_str())
            .collect();
        let vecs = embedder
            .embed(EmbeddingRequest {
                texts: &texts,
                control: &control,
                trace_id: "mindfall-structural-sync",
            })?
            .vectors;
        if vecs.len() != batch.len() {
            return Err(MindfallError::Runtime(format!(
                "embedding provider returned {} vectors for {} chunks",
                vecs.len(),
                batch.len()
            )));
        }
        embeddings_computed += vecs.len();
        for ((_rel_str, ch, prev_opt, is_rename), dense) in batch.iter().zip(vecs) {
            let new_id = store.try_next_memory_id()?;
            let lineage = prev_opt
                .as_ref()
                .map(|p| p.origin_lineage_id)
                .unwrap_or(new_id);
            let input = MemoryInput {
                id: new_id,
                tenant_id,
                repo_id,
                state: "active".into(),
                memory_kind: "code".into(),
                origin_lineage_id: lineage,
                symbol_path: ch.symbol_path.clone(),
                content: ch.content.clone(),
                dense_vec: Some(dense),
                sparse_terms: encode_sparse_terms(&ch.content),
                valid_from_ts: now_ns,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: now_ns,
                superseded_by: None,
                trust_ring: Default::default(),
            };
            if let Some(prev) = prev_opt {
                pending_supersedes.push((prev.id, input));
                pending_supersede_meta.push((prev.id, new_id, *is_rename));
                if pending_supersedes.len() >= STRUCTURAL_COMMIT_BATCH_SIZE {
                    store.supersede_memory_batch(&pending_supersedes, now_ns)?;
                    for (old_id, nid, was_rename) in pending_supersede_meta.drain(..) {
                        mutated_memory_ids.push(old_id);
                        push_edge(nid, old_id, "supersedes");
                        if was_rename {
                            chunks_renamed += 1;
                        } else {
                            chunks_superseded += 1;
                        }
                    }
                    pending_supersedes.clear();
                }
            } else {
                pending_new_inserts.push(input);
                if pending_new_inserts.len() >= STRUCTURAL_COMMIT_BATCH_SIZE {
                    store.insert_memory_batch(&pending_new_inserts)?;
                    chunks_inserted += pending_new_inserts.len();
                    pending_new_inserts.clear();
                }
            }
            sym_to_id.insert(ch.symbol_path.clone(), new_id);
        }
    }
    if !pending_supersedes.is_empty() {
        store.supersede_memory_batch(&pending_supersedes, now_ns)?;
        for (old_id, nid, was_rename) in pending_supersede_meta.drain(..) {
            mutated_memory_ids.push(old_id);
            push_edge(nid, old_id, "supersedes");
            if was_rename {
                chunks_renamed += 1;
            } else {
                chunks_superseded += 1;
            }
        }
        pending_supersedes.clear();
    }
    if !pending_new_inserts.is_empty() {
        store.insert_memory_batch(&pending_new_inserts)?;
        chunks_inserted += pending_new_inserts.len();
        pending_new_inserts.clear();
    }

    // Build complete desired structural topology from ALL resolved chunks (unchanged + new + renamed)
    // so clean re-syncs preserve existing `defines` / `parent_of` edges instead of closing them.
    for (rel_str, sym_path) in &chunk_owner_rels {
        if let (Some(&fid), Some(&cid)) = (file_node_ids.get(rel_str), sym_to_id.get(sym_path)) {
            push_edge(fid, cid, "defines");
            push_edge(cid, fid, "parent_of");
        }
    }

    // Precompute stem -> [(rel_path, file_node_id)] in strictly O(F) by iterating the
    // already-sorted `rel_paths` sequence (avoiding per-bucket `.sort()` calls), preserving
    // duplicate-stem matching, deterministic edge ordering, and self-edge exclusion.
    debug_assert!(
        rel_paths.windows(2).all(|w| w[0] <= w[1]),
        "list_repo_files must return rel_paths in sorted deterministic order"
    );
    let mut file_ids_by_stem: HashMap<String, Vec<(&str, i64)>> = HashMap::new();
    let mut seen_stem_paths: HashSet<&str> = HashSet::with_capacity(file_node_ids.len());
    for rel in &rel_paths {
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        let Some((dst_rel, &dst_id)) = file_node_ids.get_key_value(rel_str.as_str()) else {
            continue;
        };
        if !seen_stem_paths.insert(dst_rel.as_str()) {
            continue;
        }
        let stem = Path::new(dst_rel)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if !stem.is_empty() {
            file_ids_by_stem
                .entry(stem.to_string())
                .or_default()
                .push((dst_rel.as_str(), dst_id));
        }
    }

    // Populate `imports` edges between scanned files when target matches a path stem.
    for (src_rel, imps) in &file_imports {
        let Some(&src_id) = file_node_ids.get(src_rel) else {
            continue;
        };
        for imp in imps {
            let needle = imp
                .rsplit("::")
                .next()
                .unwrap_or(imp)
                .trim_start_matches("./");
            if needle.is_empty() {
                continue;
            }
            if let Some(matches) = file_ids_by_stem.get(needle) {
                for &(dst_rel, dst_id) in matches {
                    if dst_rel == src_rel.as_str() {
                        continue;
                    }
                    push_edge(src_id, dst_id, "imports");
                }
            }
        }
    }

    let mut chunks_deleted = 0usize;
    let mut retired_ids: std::collections::HashSet<i64> = std::collections::HashSet::new();
    if !incomplete_scan {
        let mut to_retire_ids: Vec<i64> = Vec::new();
        for recs in active_by_sym.values() {
            for old in recs {
                if !consumed_active_ids.contains(&old.id) && retired_ids.insert(old.id) {
                    to_retire_ids.push(old.id);
                }
            }
        }
        for retire_slice in to_retire_ids.chunks(STRUCTURAL_COMMIT_BATCH_SIZE) {
            store.retire_memory_batch(retire_slice, now_ns)?;
            mutated_memory_ids.extend_from_slice(retire_slice);
            chunks_deleted += retire_slice.len();
        }
    }

    // Reconcile open edges for (tenant_id, repo_id): deduplicate desired edges,
    // skip edges that already exist and remain open, and close obsolete edges
    // when the repository scan completed cleanly.
    let mut desired_edge_keys: std::collections::HashSet<(i64, i64, String)> =
        std::collections::HashSet::with_capacity(edges.len());
    edges.retain(|e| {
        !retired_ids.contains(&e.src_memory_id)
            && !retired_ids.contains(&e.dst_memory_id)
            && desired_edge_keys.insert((e.src_memory_id, e.dst_memory_id, e.edge_kind.clone()))
    });

    let existing_edge_rows = store.db().query_for_current_principal(
        MEMORY_EDGES_TABLE,
        &Query {
            conditions: vec![
                Condition::BitmapEq {
                    column_id: edge_col::TENANT_ID,
                    value: tenant_id.to_be_bytes().to_vec(),
                },
                Condition::BitmapEq {
                    column_id: edge_col::REPO_ID,
                    value: repo_id.to_be_bytes().to_vec(),
                },
                Condition::Range {
                    column_id: edge_col::VALID_TO_TS,
                    lo: VALID_OPEN_END,
                    hi: VALID_OPEN_END,
                },
            ],
            limit: None,
            offset: 0,
        },
        None,
    )?;

    let mut existing_open_keys: std::collections::HashSet<(i64, i64, String)> =
        std::collections::HashSet::with_capacity(existing_edge_rows.len());
    let mut obsolete_edge_cells: Vec<Vec<(u16, Value)>> = Vec::new();
    for row in &existing_edge_rows {
        let Some(Value::Int64(eid)) = row.columns.get(&edge_col::EDGE_ID) else {
            continue;
        };
        let Some(Value::Int64(src)) = row.columns.get(&edge_col::SRC_MEMORY_ID) else {
            continue;
        };
        let Some(Value::Int64(dst)) = row.columns.get(&edge_col::DST_MEMORY_ID) else {
            continue;
        };
        let Some(Value::Bytes(kind_b)) = row.columns.get(&edge_col::EDGE_KIND) else {
            continue;
        };
        let kind = String::from_utf8_lossy(kind_b).into_owned();
        // Only reconcile sync-owned structural relationships; preserve historical
        // `supersedes` links and any independently authored edge kinds.
        if !matches!(kind.as_str(), "defines" | "parent_of" | "imports") {
            continue;
        }
        let vf = match row.columns.get(&edge_col::VALID_FROM_TS) {
            Some(Value::Int64(v)) => *v,
            _ => now_ns,
        };
        let weight = match row.columns.get(&edge_col::WEIGHT) {
            Some(Value::Float64(v)) => *v,
            _ => 1.0,
        };
        let ing = match row.columns.get(&edge_col::INGESTED_AT) {
            Some(Value::Int64(v)) => *v,
            _ => vf,
        };
        let key = (*src, *dst, kind.clone());
        let is_duplicate = !existing_open_keys.insert(key.clone());
        let is_obsolete = !incomplete_scan && !desired_edge_keys.contains(&key);
        if is_duplicate || is_obsolete {
            let closed_to = now_ns.saturating_sub(1).max(vf);
            obsolete_edge_cells.push(vec![
                (edge_col::EDGE_ID, Value::Int64(*eid)),
                (edge_col::TENANT_ID, Value::Int64(tenant_id)),
                (edge_col::REPO_ID, Value::Int64(repo_id)),
                (edge_col::SRC_MEMORY_ID, Value::Int64(*src)),
                (edge_col::DST_MEMORY_ID, Value::Int64(*dst)),
                (edge_col::EDGE_KIND, Value::Bytes(kind.into_bytes())),
                (edge_col::WEIGHT, Value::Float64(weight)),
                (edge_col::VALID_FROM_TS, Value::Int64(vf)),
                (edge_col::VALID_TO_TS, Value::Int64(closed_to)),
                (edge_col::INGESTED_AT, Value::Int64(ing)),
            ]);
        }
    }
    if !obsolete_edge_cells.is_empty() {
        let mut txn = store.db().begin();
        txn.put_batch(MEMORY_EDGES_TABLE, obsolete_edge_cells)?;
        txn.commit()?;
    }

    edges.retain(|e| {
        !existing_open_keys.contains(&(e.src_memory_id, e.dst_memory_id, e.edge_kind.clone()))
    });

    let edges_inserted = edges.len();
    if !edges.is_empty() {
        for edge in &mut edges {
            edge.edge_id = store.try_next_memory_id()?;
        }
        insert_edge_batch(store, &edges)?;
    }

    mutated_memory_ids.sort_unstable();
    mutated_memory_ids.dedup();

    Ok(StructuralSyncReport {
        repo_root: repo_root.display().to_string(),
        files_scanned,
        incomplete_scan,
        chunks_inserted,
        chunks_unchanged,
        chunks_superseded,
        chunks_renamed,
        chunks_deleted,
        embeddings_computed,
        edges_inserted,
        mutated_memory_ids,
    })
}

#[cfg(test)]
mod security_tests {
    use super::*;
    use crate::runtime::HashEmbeddingProvider;
    use tempfile::TempDir;

    #[test]
    fn secret_path_denylist_blocks_credentials_and_traversal() {
        for denied in [
            ".env",
            ".env.local",
            "config/.env.production",
            "id_rsa",
            "keys/id_ed25519",
            "certs/server.pem",
            "certs/private.key",
            "certs/bundle.p12",
            ".npmrc",
            ".netrc",
            ".aws/credentials",
            ".ssh/config",
            "kubeconfig",
            ".git/config",
            ".mindfall/store.db",
            "../outside.rs",
            "/etc/passwd",
        ] {
            assert!(
                is_denied_secret_rel_path(Path::new(denied)),
                "expected denied: {denied}"
            );
        }
        for allowed in [
            "src/lib.rs",
            "README.md",
            "docs/credentials.md",
            "config/app.toml",
            "src/env_parser.rs",
        ] {
            assert!(
                !is_denied_secret_rel_path(Path::new(allowed)),
                "expected allowed: {allowed}"
            );
        }
    }

    #[test]
    fn ingest_blocks_symlinks_denied_files_and_redacts_inline_secrets() {
        let tmp = TempDir::new().unwrap();
        let repo = tmp.path().join("repo");
        let outside = tmp.path().join("outside.txt");
        fs::create_dir_all(&repo).unwrap();
        fs::write(&outside, "OUTSIDE_SECRET_TOKEN_9999").unwrap();

        fs::write(repo.join(".env"), "DATABASE_URL=postgres://u:pass@host/db").unwrap();
        fs::write(repo.join("tls.pem"), "-----BEGIN PRIVATE KEY-----\nSECRET").unwrap();
        fs::write(
            repo.join("app.rs"),
            "pub fn init() {\n    let api_key = \"sk-proj-1234567890abcdefghijklmnop\";\n    let port = 9473;\n}\n",
        )
        .unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, repo.join("escape_link.rs")).unwrap();

        let (files, _) = list_repo_files(&repo).unwrap();
        let names: Vec<String> = files
            .iter()
            .map(|p| p.to_string_lossy().to_string())
            .collect();
        assert_eq!(names, vec!["app.rs".to_string()]);

        let db_dir = tmp.path().join("db");
        let store = MindfallStore::create(&db_dir, 64).unwrap();
        let emb = HashEmbeddingProvider::new(64);
        let rep = sync_repo(&store, &emb, &repo, 1, 1, 1000).unwrap();
        assert_eq!(rep.files_scanned, 1);

        let active = load_active_repo_records(&store, 1, 1).unwrap();
        assert!(!active.is_empty());
        for rec in active.values() {
            assert!(!rec.rec.content.contains("sk-proj-1234567890"));
            assert!(!rec.rec.content.contains("OUTSIDE_SECRET_TOKEN_9999"));
            assert!(rec.rec.content.contains("9473"));
        }
    }

    #[test]
    fn duplicate_declarations_in_same_file_disambiguate_and_resync_cleanly() {
        let tmp = TempDir::new().unwrap();
        let repo = tmp.path().join("repo");
        fs::create_dir_all(&repo).unwrap();

        // Build a Python file with 2 classes BOTH defining `def __init__` and 2 overloaded
        // `def compute` methods where the second one exceeds 60 lines (multi-part `@2#partN`).
        let mut long_body = String::new();
        for i in 0..65 {
            long_body.push_str(&format!("        total += {i}\n"));
        }
        let make_src = |second_init_val: i32| {
            format!(
                "\
class Alpha:
    def __init__(self):
        self.value = 1

    def compute(self):
        return self.value + 10

class Beta:
    def __init__(self):
        self.value = {second_init_val}

    def compute(self):
        total = self.value
{long_body}        return total
"
            )
        };

        let file_path = repo.join("models.py");
        let initial_src = make_src(2);
        fs::write(&file_path, &initial_src).unwrap();

        // Verify declaration disambiguation keeps first occurrence clean and suffixes
        // subsequent occurrences with `@2` BEFORE `#partN`.
        let chunks = chunk_source_declaration_aware("models.py", &initial_src, 60);
        let syms: Vec<&str> = chunks.iter().map(|c| c.symbol_path.as_str()).collect();
        assert!(syms.contains(&"models.py::__init__"), "{syms:?}");
        assert!(syms.contains(&"models.py::__init__@2"), "{syms:?}");
        assert!(syms.contains(&"models.py::compute"), "{syms:?}");
        assert!(syms.contains(&"models.py::compute@2#part0"), "{syms:?}");
        assert!(syms.contains(&"models.py::compute@2#part1"), "{syms:?}");
        let unique_syms: HashSet<&str> = syms.iter().copied().collect();
        assert_eq!(
            unique_syms.len(),
            syms.len(),
            "all chunk symbols must be unique"
        );

        let db_dir = tmp.path().join("db");
        let store = MindfallStore::create(&db_dir, 32).unwrap();
        let emb = HashEmbeddingProvider::new(32);

        // 1. Initial structural sync succeeds cleanly.
        let r1 = sync_repo_structural_with_edges(&store, &emb, &repo, 1, 1, 1_000).unwrap();
        assert_eq!(r1.files_scanned, 1);
        assert_eq!(r1.chunks_inserted, chunks.len());
        assert_eq!(r1.chunks_superseded, 0);

        // 2. Unchanged re-sync produces strictly 0 embeddings and 0 writes.
        let r2 = sync_repo_structural_with_edges(&store, &emb, &repo, 1, 1, 2_000).unwrap();
        assert_eq!(r2.embeddings_computed, 0);
        assert_eq!(r2.chunks_inserted, 0);
        assert_eq!(r2.chunks_superseded, 0);
        assert_eq!(r2.chunks_renamed, 0);
        assert_eq!(r2.chunks_deleted, 0);
        assert_eq!(r2.chunks_unchanged, chunks.len());

        // 3. Edit Beta's `__init__` and re-sync: must supersede ONLY `models.py::__init__@2`
        //    with zero `cannot supersede non-active memory` error.
        fs::write(&file_path, make_src(42)).unwrap();
        let r3 = sync_repo_structural_with_edges(&store, &emb, &repo, 1, 1, 3_000).unwrap();
        assert_eq!(r3.chunks_superseded, 1);
        assert_eq!(r3.chunks_inserted, 0);
        assert_eq!(r3.chunks_deleted, 0);
        assert_eq!(r3.chunks_unchanged, chunks.len() - 1);
    }

    #[test]
    fn legacy_db_with_duplicate_active_symbols_resyncs_and_retires_duplicates_cleanly() {
        let tmp = TempDir::new().unwrap();
        let repo = tmp.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        let src = "\
class First:
    def __init__(self):
        self.x = 1

class Second:
    def __init__(self):
        self.y = 2
";
        fs::write(repo.join("dup.py"), src).unwrap();

        let db_dir = tmp.path().join("db");
        let store = MindfallStore::create(&db_dir, 32).unwrap();
        let emb = HashEmbeddingProvider::new(32);

        // Seed a legacy DB containing TWO active code rows sharing the exact same `symbol_path`
        // (`dup.py::__init__`), plus an obsolete third duplicate with stale content.
        let seed_rows = [
            "file: dup.py (lines 2-3)\n    def __init__(self):\n        self.x = 1",
            "file: dup.py (lines 6-7)\n    def __init__(self):\n        self.y = 2",
            "file: dup.py (lines 90-91)\n    def __init__(self):\n        self.stale = 999",
        ];
        for body in seed_rows {
            let id = store.next_memory_id();
            store
                .insert_memory(&MemoryInput {
                    id,
                    tenant_id: 1,
                    repo_id: 1,
                    state: "active".into(),
                    memory_kind: "code".into(),
                    origin_lineage_id: id,
                    symbol_path: "dup.py::__init__".into(),
                    content: body.into(),
                    dense_vec: Some(vec![0.1; 32]),
                    sparse_terms: encode_sparse_terms(body),
                    valid_from_ts: 500,
                    valid_to_ts: VALID_OPEN_END,
                    ingested_at: 500,
                    superseded_by: None,
                    trust_ring: Default::default(),
                })
                .unwrap();
        }

        // Incremental structural sync must NOT double-supersede any row, must keep/migrate
        // current declarations cleanly, and must retire the obsolete duplicate row.
        let rep = sync_repo_structural_with_edges(&store, &emb, &repo, 1, 1, 2_000).unwrap();
        assert_eq!(rep.files_scanned, 1);
        assert!(
            rep.chunks_deleted >= 1,
            "obsolete legacy duplicate must be retired: {rep:?}"
        );

        // Verify active code rows now have unique disambiguated symbol paths and no stale duplicate.
        let active_rows = store
            .db()
            .query_for_current_principal(
                MEMORIES_TABLE,
                &Query {
                    conditions: vec![
                        Condition::BitmapEq {
                            column_id: mem_col::TENANT_ID,
                            value: 1i64.to_be_bytes().to_vec(),
                        },
                        Condition::BitmapEq {
                            column_id: mem_col::REPO_ID,
                            value: 1i64.to_be_bytes().to_vec(),
                        },
                        Condition::BitmapEq {
                            column_id: mem_col::STATE,
                            value: b"active".to_vec(),
                        },
                    ],
                    limit: None,
                    offset: 0,
                },
                None,
            )
            .unwrap();
        let active_code: Vec<MemoryRecord> = active_rows
            .iter()
            .filter_map(MemoryRecord::from_row)
            .filter(|r| r.memory_kind == "code")
            .collect();
        let active_syms: Vec<&str> = active_code.iter().map(|r| r.symbol_path.as_str()).collect();
        let unique: HashSet<&str> = active_syms.iter().copied().collect();
        assert_eq!(
            unique.len(),
            active_syms.len(),
            "post-sync active code symbols must be unique: {active_syms:?}"
        );
        assert!(active_syms.contains(&"dup.py::__init__"), "{active_syms:?}");
        assert!(
            active_syms.contains(&"dup.py::__init__@2"),
            "{active_syms:?}"
        );
        assert!(
            active_code
                .iter()
                .all(|r| !r.content.contains("self.stale")),
            "stale legacy duplicate must be retired"
        );

        // Follow-up unchanged sync must be a clean zero-write no-op.
        let rep2 = sync_repo_structural_with_edges(&store, &emb, &repo, 1, 1, 3_000).unwrap();
        assert_eq!(rep2.embeddings_computed, 0);
        assert_eq!(rep2.chunks_inserted, 0);
        assert_eq!(rep2.chunks_superseded, 0);
        assert_eq!(rep2.chunks_deleted, 0);
    }
}
