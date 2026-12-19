use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use mongreldb_core::query::{Condition, Query};
use mongreldb_core::{EmbeddingProvider, EmbeddingRequest, ExecutionControl, Value};
use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_64;

use crate::error::{MindfallError, Result};
use crate::schema::{mem_col, MEMORIES_TABLE, VALID_OPEN_END};
use crate::store::{MemoryInput, MemoryRecord, MindfallStore};
use crate::tokenizer::encode_boosted_sparse_terms;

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

const MAX_FILE_BYTES: usize = 512 * 1024;
const DEFAULT_CHUNK_CHARS: usize = 1200;
const DEFAULT_OVERLAP_CHARS: usize = 160;
const EMBED_BATCH_SIZE: usize = 16;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestReport {
    pub repo_root: String,
    pub files_scanned: usize,
    pub chunks_inserted: usize,
    pub chunks_superseded: usize,
    pub chunks_unchanged: usize,
    pub chunks_deleted: usize,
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

fn list_repo_files(repo_root: &Path) -> Result<(Vec<PathBuf>, bool)> {
    // Prefer `git ls-files` for git repos. Treat a successful empty `git ls-files`
    // as an empty tracked set rather than silently falling back to untracked files.
    let git_out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["ls-files", "-z"])
        .output();
    if let Ok(out) = git_out {
        if out.status.success() {
            let mut paths = Vec::new();
            let mut incomplete = false;
            for slice in out.stdout.split(|b| *b == 0) {
                if slice.is_empty() {
                    continue;
                }
                match std::str::from_utf8(slice) {
                    Ok(rel) => {
                        let full = repo_root.join(rel);
                        if full.is_file() {
                            paths.push(PathBuf::from(rel));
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
                "target" | "node_modules" | "__pycache__" | "build" | "dist"
            )
        {
            continue;
        }
        let meta = match entry.metadata() {
            Ok(m) => m,
            Err(_) => {
                *incomplete = true;
                continue;
            }
        };
        if meta.is_dir() {
            walk_dir_recursive(root, &path, out, incomplete);
        } else if meta.is_file() {
            if let Ok(rel) = path.strip_prefix(root) {
                out.push(rel.to_path_buf());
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
        let text = String::from_utf8_lossy(&bytes);
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        for chunk in chunk_text_file(&rel_str, &text) {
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

    // Batch-embed all new + modified chunks in one pass
    let mut texts_to_embed = Vec::with_capacity(to_insert.len() + to_supersede.len());
    for c in &to_insert {
        texts_to_embed.push(c.content.clone());
    }
    for (_, c) in &to_supersede {
        texts_to_embed.push(c.content.clone());
    }
    let embeddings = embed_chunk_texts(embedder, &texts_to_embed)?;

    let mut emb_idx = 0usize;
    let mut batch_inputs = Vec::with_capacity(to_insert.len());
    for chunk in &to_insert {
        let id = store.next_memory_id();
        let dense = embeddings[emb_idx].clone();
        emb_idx += 1;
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
        });
    }
    if !batch_inputs.is_empty() {
        store.insert_memory_batch(&batch_inputs)?;
    }

    let mut chunks_superseded = 0usize;
    for (old, chunk) in &to_supersede {
        let new_id = store.next_memory_id();
        let dense = embeddings[emb_idx].clone();
        emb_idx += 1;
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
        };
        store.supersede_memory(old.id, &replacement, now_ns)?;
        chunks_superseded += 1;
    }

    for (old, old_dense, chunk) in &to_upgrade_sparse {
        let new_id = store.next_memory_id();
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
        };
        store.supersede_memory(old.id, &replacement, now_ns)?;
        chunks_superseded += 1;
    }

    let mut chunks_deleted = 0usize;
    for old in &to_delete {
        store.retire_memory(old.id, now_ns)?;
        chunks_deleted += 1;
    }

    Ok(IngestReport {
        repo_root: repo_root.display().to_string(),
        files_scanned,
        chunks_inserted: to_insert.len(),
        chunks_superseded,
        chunks_unchanged,
        chunks_deleted,
    })
}
