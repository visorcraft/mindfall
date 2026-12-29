use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use mongreldb_core::EmbeddingProvider;

use crate::error::{MindfallError, Result};
use crate::ingest::{
    is_denied_secret_rel_path, is_safe_repo_regular_file, run_sanitized_git_ls_files,
    sync_repo_structural_with_edges, sync_repo_with_progress, IngestProgress,
};
use crate::memory_page::{reconcile_store_kv_cache_invalidations, MemoryPageStore};
use crate::store::MindfallStore;

const MAX_WATCH_FILE_BYTES: u64 = 512 * 1024;
const SLEEP_SLICE: Duration = Duration::from_millis(50);

/// Configuration for the debounced background repository watcher.
#[derive(Debug, Clone)]
pub struct RepoWatchConfig {
    pub repo_root: PathBuf,
    pub tenant_id: i64,
    pub repo_id: i64,
    pub structural: bool,
    /// Optional `MemoryPageStore` directory for automatic KV-cache invalidation
    /// when edits supersede or retire memory IDs.
    pub pages_dir: Option<PathBuf>,
    pub poll_interval: Duration,
    pub debounce: Duration,
}

impl RepoWatchConfig {
    pub fn new(repo_root: PathBuf, tenant_id: i64, repo_id: i64) -> Self {
        Self {
            repo_root,
            tenant_id,
            repo_id,
            structural: true,
            pages_dir: None,
            poll_interval: Duration::from_millis(500),
            debounce: Duration::from_millis(400),
        }
    }
}

/// Live counters updated by the background repository watcher.
#[derive(Debug, Clone, Default)]
pub struct RepoWatchStats {
    pub sync_cycles: Arc<AtomicUsize>,
    pub total_chunks_changed: Arc<AtomicUsize>,
    pub total_kv_invalidated: Arc<AtomicUsize>,
    pub last_error: Arc<Mutex<Option<String>>>,
}

/// RAII handle for a running background repository watcher.
/// Stops the watcher thread cleanly on `stop()` or `Drop` within ~50 ms.
pub struct RepoWatcherGuard {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    stats: RepoWatchStats,
}

impl RepoWatcherGuard {
    pub fn stats(&self) -> &RepoWatchStats {
        &self.stats
    }

    pub fn stop(mut self) {
        self.shutdown_inner();
    }

    fn shutdown_inner(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for RepoWatcherGuard {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

fn current_now_ns() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos().min(i64::MAX as u128) as i64)
        .unwrap_or(1_000)
}

fn file_sig(path: &Path) -> Option<(u64, i128)> {
    let meta = fs::symlink_metadata(path).ok()?;
    if !meta.file_type().is_file() || meta.len() > MAX_WATCH_FILE_BYTES {
        return None;
    }
    let mtime_ns = meta
        .modified()
        .ok()
        .map(|t| match t.duration_since(UNIX_EPOCH) {
            Ok(d) => d.as_nanos() as i128,
            Err(e) => -(e.duration().as_nanos() as i128),
        })
        .unwrap_or(0);
    Some((meta.len(), mtime_ns))
}

fn should_skip_dir(name: &str) -> bool {
    matches!(
        name,
        ".git"
            | "target"
            | "node_modules"
            | ".mindfall"
            | "build"
            | "build-san"
            | ".venv"
            | "__pycache__"
    )
}

fn walk_non_git(root: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, (u64, i128)>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            if let Some(name) = entry.file_name().to_str() {
                if !should_skip_dir(name) {
                    walk_non_git(root, &path, out);
                }
            }
        } else if ft.is_file() {
            if let Ok(rel) = path.strip_prefix(root) {
                if !is_denied_secret_rel_path(rel) {
                    if let Some(sig) = file_sig(&path) {
                        out.insert(rel.to_path_buf(), sig);
                    }
                }
            }
        }
    }
}

/// Capture a lightweight `(size, mtime_ns)` fingerprint map of repository files.
/// Uses `git --no-optional-locks ls-files -z` (plus `.git/HEAD` and `.git/index`) inside git
/// repositories, falling back to a filtered directory walk outside git repositories.
pub fn snapshot_repo_fingerprint(repo_root: &Path) -> BTreeMap<PathBuf, (u64, i128)> {
    let mut out = BTreeMap::new();
    let git_out = run_sanitized_git_ls_files(repo_root);
    if let Ok(output) = git_out {
        if output.status.success() {
            for slice in output.stdout.split(|b| *b == 0) {
                if slice.is_empty() {
                    continue;
                }
                if let Ok(rel_str) = std::str::from_utf8(slice) {
                    let rel = PathBuf::from(rel_str);
                    if is_safe_repo_regular_file(repo_root, &rel) {
                        if let Some(sig) = file_sig(&repo_root.join(&rel)) {
                            out.insert(rel, sig);
                        }
                    }
                }
            }
            for meta_rel in [".git/HEAD", ".git/index"] {
                let rel = PathBuf::from(meta_rel);
                if let Some(sig) = file_sig(&repo_root.join(&rel)) {
                    out.insert(rel, sig);
                }
            }
            return out;
        }
    }
    walk_non_git(repo_root, repo_root, &mut out);
    out
}

fn sleep_interruptible(dur: Duration, stop: &AtomicBool) -> bool {
    let deadline = Instant::now() + dur;
    while !stop.load(Ordering::SeqCst) {
        let now = Instant::now();
        if now >= deadline {
            return true;
        }
        let rem = deadline - now;
        thread::sleep(rem.min(SLEEP_SLICE));
    }
    false
}

/// Spawn a debounced background repository watcher thread tied to the returned RAII guard.
/// Logs concise single-line summaries to `stderr` only (never `stdout`, keeping `--mcp` clean).
pub fn spawn_repo_watcher(
    store: Arc<MindfallStore>,
    embedder: Arc<dyn EmbeddingProvider>,
    cfg: RepoWatchConfig,
) -> Result<RepoWatcherGuard> {
    if !cfg.repo_root.is_dir() {
        return Err(MindfallError::Validation(format!(
            "watch repo path is not a directory: {}",
            cfg.repo_root.display()
        )));
    }
    let poll_interval = cfg.poll_interval.max(Duration::from_millis(20));
    let mut baseline = snapshot_repo_fingerprint(&cfg.repo_root);
    let stop = Arc::new(AtomicBool::new(false));
    let stats = RepoWatchStats::default();

    let stop_bg = Arc::clone(&stop);
    let stats_bg = stats.clone();
    let handle = thread::Builder::new()
        .name("mindfall-repo-watch".into())
        .spawn(move || {
            let mut pending_since: Option<Instant> = None;
            let mut pending_snap: Option<BTreeMap<PathBuf, (u64, i128)>> = None;

            while sleep_interruptible(poll_interval, &stop_bg) {
                let current = snapshot_repo_fingerprint(&cfg.repo_root);
                if current != baseline {
                    match &pending_snap {
                        Some(prev) if prev == &current => {
                            let ready = pending_since
                                .map(|t| t.elapsed() >= cfg.debounce)
                                .unwrap_or(true);
                            if !ready {
                                continue;
                            }
                        }
                        _ => {
                            pending_snap = Some(current);
                            pending_since = Some(Instant::now());
                            if !cfg.debounce.is_zero() {
                                continue;
                            }
                        }
                    }
                } else {
                    pending_snap = None;
                    pending_since = None;
                    continue;
                }

                // Changes have settled past debounce window; execute incremental sync.
                let now_ns = current_now_ns();
                let sync_outcome: Result<(usize, Vec<i64>)> = if cfg.structural {
                    sync_repo_structural_with_edges(
                        &store,
                        embedder.as_ref(),
                        &cfg.repo_root,
                        cfg.tenant_id,
                        cfg.repo_id,
                        now_ns,
                    )
                    .map(|rep| {
                        let changed = rep.chunks_inserted
                            + rep.chunks_superseded
                            + rep.chunks_renamed
                            + rep.chunks_deleted;
                        (changed, rep.mutated_memory_ids)
                    })
                } else {
                    sync_repo_with_progress(
                        &store,
                        embedder.as_ref(),
                        &cfg.repo_root,
                        cfg.tenant_id,
                        cfg.repo_id,
                        now_ns,
                        |_p: IngestProgress| {},
                    )
                    .map(|rep| {
                        let changed =
                            rep.chunks_inserted + rep.chunks_superseded + rep.chunks_deleted;
                        (changed, rep.mutated_memory_ids)
                    })
                };

                // Record the settled pre-sync snapshot as the new baseline BEFORE publishing
                // `sync_cycles`, so any edit/create/delete arriving while `sync_repo_*` was
                // in flight is guaranteed to trigger a follow-up cycle rather than being swallowed.
                if let Some(settled) = pending_snap.take() {
                    baseline = settled;
                }
                pending_since = None;

                match sync_outcome {
                    Ok((changed, mutated_ids)) => {
                        let mut kv_evicted = 0usize;
                        if !mutated_ids.is_empty() {
                            if let Some(ref pages_dir) = cfg.pages_dir {
                                if pages_dir.is_dir() {
                                    match MemoryPageStore::open(pages_dir).and_then(|ps| {
                                        reconcile_store_kv_cache_invalidations(
                                            &store,
                                            &ps,
                                            cfg.tenant_id,
                                        )
                                    }) {
                                        Ok((_acked, evicted)) => {
                                            kv_evicted = evicted;
                                        }
                                        Err(e) => {
                                            let msg = format!("kv invalidation error: {e}");
                                            eprintln!("[mindfall-watch] {msg}");
                                            if let Ok(mut slot) = stats_bg.last_error.lock() {
                                                *slot = Some(msg);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        stats_bg
                            .total_chunks_changed
                            .fetch_add(changed, Ordering::SeqCst);
                        stats_bg
                            .total_kv_invalidated
                            .fetch_add(kv_evicted, Ordering::SeqCst);
                        stats_bg.sync_cycles.fetch_add(1, Ordering::SeqCst);
                        if changed > 0 || kv_evicted > 0 {
                            eprintln!(
                                "[mindfall-watch] synced {} (chunks_changed={}, kv_invalidated={})",
                                cfg.repo_root.display(),
                                changed,
                                kv_evicted
                            );
                        }
                    }
                    Err(e) => {
                        let msg = format!("sync error: {e}");
                        eprintln!("[mindfall-watch] {msg}");
                        if let Ok(mut slot) = stats_bg.last_error.lock() {
                            *slot = Some(msg);
                        }
                    }
                }
            }
        })
        .map_err(|e| MindfallError::Validation(format!("failed to spawn repo watcher: {e}")))?;

    Ok(RepoWatcherGuard {
        stop,
        handle: Some(handle),
        stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::HashEmbeddingProvider;
    use crate::store::MindfallSearch;
    use tempfile::tempdir;

    fn wait_until<F: Fn() -> bool>(timeout: Duration, cond: F) -> bool {
        let start = Instant::now();
        while start.elapsed() < timeout {
            if cond() {
                return true;
            }
            thread::sleep(Duration::from_millis(25));
        }
        cond()
    }

    #[test]
    fn watcher_detects_file_edit_and_supersedes_in_store() {
        let dir = tempdir().unwrap();
        let repo = dir.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        let src_file = repo.join("alpha.rs");
        fs::write(&src_file, "pub fn alpha_fn() -> i32 { 1 }\n").unwrap();

        let embedder: Arc<dyn EmbeddingProvider> = Arc::new(HashEmbeddingProvider::new(64));
        let store = Arc::new(MindfallStore::create(dir.path().join("db"), 64).unwrap());

        sync_repo_structural_with_edges(&store, embedder.as_ref(), &repo, 1, 1, 100).unwrap();

        let mut cfg = RepoWatchConfig::new(repo.clone(), 1, 1);
        cfg.poll_interval = Duration::from_millis(40);
        cfg.debounce = Duration::from_millis(60);
        let guard = spawn_repo_watcher(Arc::clone(&store), Arc::clone(&embedder), cfg).unwrap();

        thread::sleep(Duration::from_millis(80));
        fs::write(&src_file, "pub fn alpha_fn() -> i32 { 42 }\n").unwrap();

        let synced = wait_until(Duration::from_secs(3), || {
            guard.stats().sync_cycles.load(Ordering::SeqCst) >= 1
        });
        assert!(synced, "watcher did not detect edit within timeout");
        assert!(guard.stats().total_chunks_changed.load(Ordering::SeqCst) >= 1);

        let control = mongreldb_core::ExecutionControl::new(None);
        let q_vec = embedder
            .embed(mongreldb_core::EmbeddingRequest {
                texts: &["alpha_fn 42"],
                control: &control,
                trace_id: "watch-test",
            })
            .unwrap()
            .vectors
            .into_iter()
            .next()
            .unwrap();
        let hits = store
            .search_with_records(&MindfallSearch {
                tenant_id: 1,
                repo_id: Some(1),
                as_of_ts: None,
                symbol_prefix: None,
                use_fm_for_symbol_prefix: false,
                content_contains: Some("alpha_fn".into()),
                dense_query: Some(q_vec),
                sparse_query: None,
                bm25_query: None,
                minhash_members: None,
                rerank_exact_vector: false,
                rerank_metric: mongreldb_core::query::VectorMetric::Cosine,
                rerank_weight: 0.0,
                fusion_constant: 60,
                candidate_k: 20,
                limit: 10,
            })
            .unwrap();
        assert!(
            hits.iter().any(|(rec, _, _)| rec.content.contains("42")),
            "expected updated content in active hits: {hits:?}"
        );
        assert!(
            hits.iter()
                .all(|(rec, _, _)| !rec.content.contains("{ 1 }")),
            "expected old version superseded: {hits:?}"
        );
        guard.stop();
    }

    #[test]
    fn watcher_handles_new_and_deleted_files() {
        let dir = tempdir().unwrap();
        let repo = dir.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        let initial = repo.join("one.rs");
        fs::write(&initial, "pub fn one() -> i32 { 1 }\n").unwrap();

        let embedder: Arc<dyn EmbeddingProvider> = Arc::new(HashEmbeddingProvider::new(64));
        let store = Arc::new(MindfallStore::create(dir.path().join("db"), 64).unwrap());
        sync_repo_structural_with_edges(&store, embedder.as_ref(), &repo, 1, 1, 100).unwrap();

        let mut cfg = RepoWatchConfig::new(repo.clone(), 1, 1);
        cfg.poll_interval = Duration::from_millis(40);
        cfg.debounce = Duration::from_millis(60);
        let guard = spawn_repo_watcher(Arc::clone(&store), Arc::clone(&embedder), cfg).unwrap();

        let second = repo.join("two.rs");
        fs::write(&second, "pub fn brand_new_symbol() -> i32 { 77 }\n").unwrap();
        assert!(wait_until(Duration::from_secs(3), || {
            guard.stats().sync_cycles.load(Ordering::SeqCst) >= 1
        }));

        fs::remove_file(&second).unwrap();
        assert!(wait_until(Duration::from_secs(3), || {
            guard.stats().sync_cycles.load(Ordering::SeqCst) >= 2
        }));
        assert!(guard.stats().total_chunks_changed.load(Ordering::SeqCst) >= 2);
        guard.stop();
    }

    #[test]
    fn watcher_stops_promptly_on_drop() {
        let dir = tempdir().unwrap();
        let repo = dir.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        let embedder: Arc<dyn EmbeddingProvider> = Arc::new(HashEmbeddingProvider::new(64));
        let store = Arc::new(MindfallStore::create(dir.path().join("db"), 64).unwrap());

        let mut cfg = RepoWatchConfig::new(repo, 1, 1);
        cfg.poll_interval = Duration::from_millis(500);
        cfg.debounce = Duration::from_millis(400);
        let guard = spawn_repo_watcher(store, embedder, cfg).unwrap();

        let start = Instant::now();
        drop(guard);
        assert!(
            start.elapsed() < Duration::from_millis(500),
            "watcher Drop took too long: {:?}",
            start.elapsed()
        );
    }
}
