//! Multi-client Unix domain socket MCP daemon and thin stdio-to-socket bridge (Phase 2).
//!
//! Enables multiple coding agents and tasks (Claude Code, Cursor, Hermes, etc.) to share
//! a single live Mindfall database process holding MongrelDB's exclusive `_meta/.lock`
//! without competing for database locks or LLM generation slots.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::thread::JoinHandle;

use crate::error::{MindfallError, Result};
use crate::mcp::McpServerConfig;
use crate::service::ServiceResources;

/// Default maximum simultaneous client connections on `--mcp-socket`.
pub const DEFAULT_MAX_MCP_CLIENTS: usize = 16;

/// Default maximum simultaneous `tools/call` executions across all MCP socket clients.
pub const DEFAULT_MAX_MCP_INFLIGHT: usize = 4;

/// Configuration for the multi-client Unix domain socket MCP daemon.
#[derive(Debug, Clone)]
pub struct McpSocketConfig {
    pub socket_path: PathBuf,
    pub max_clients: usize,
    pub max_inflight_tools: usize,
}

impl McpSocketConfig {
    pub fn new(socket_path: impl Into<PathBuf>) -> Self {
        Self {
            socket_path: socket_path.into(),
            max_clients: DEFAULT_MAX_MCP_CLIENTS,
            max_inflight_tools: DEFAULT_MAX_MCP_INFLIGHT,
        }
    }
}

/// Running handle for a background Unix-socket MCP daemon, supporting deterministic shutdown.
pub struct McpSocketServerHandle {
    socket_path: PathBuf,
    shutdown: Arc<AtomicBool>,
    join_handle: Option<JoinHandle<Result<()>>>,
}

impl McpSocketServerHandle {
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    pub fn shutdown_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shutdown)
    }

    /// Signal the accept loop to stop, wake it, close tracked client streams, wait for
    /// active client threads, and remove the socket file if still owned by this instance.
    pub fn shutdown_and_join(mut self) -> Result<()> {
        self.shutdown
            .store(true, std::sync::atomic::Ordering::Release);
        #[cfg(unix)]
        {
            // Best-effort instant wake; the accept loop also polls non-blockingly every 15 ms,
            // so shutdown never deadlocks even if the socket pathname was unlinked or replaced.
            let _ = std::os::unix::net::UnixStream::connect(&self.socket_path);
        }
        if let Some(handle) = self.join_handle.take() {
            match handle.join() {
                Ok(res) => res,
                Err(_) => Err(MindfallError::Runtime(
                    "mcp unix socket accept thread panicked".into(),
                )),
            }
        } else {
            Ok(())
        }
    }
}

impl Drop for McpSocketServerHandle {
    fn drop(&mut self) {
        self.shutdown
            .store(true, std::sync::atomic::Ordering::Release);
        #[cfg(unix)]
        {
            let _ = std::os::unix::net::UnixStream::connect(&self.socket_path);
        }
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(unix)]
mod unix_impl {
    use std::collections::HashMap;
    use std::fs::{self, File};
    use std::io::{self, BufRead, BufReader, BufWriter, ErrorKind, Write};
    use std::net::Shutdown;
    use std::os::unix::fs::{
        DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt,
    };
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    use serde_json::Value;

    use super::{McpSocketConfig, McpSocketServerHandle};
    use crate::error::{MindfallError, Result};
    use crate::mcp::{
        jsonrpc_error, read_bounded_line, serve_mcp_stdio_with_turn_ids, write_json_line,
        McpServerConfig, McpServerContext, MAX_MCP_LINE_BYTES,
    };
    use crate::service::{ConcurrencySemaphore, ServiceResources};

    static BIND_SALT: AtomicU64 = AtomicU64::new(0);
    const CLIENT_WRITE_TIMEOUT: Duration = Duration::from_secs(60);
    const ACCEPT_POLL_INTERVAL: Duration = Duration::from_millis(15);
    /// Generous anti-OOM ceiling for daemon->client responses so legitimate large
    /// `mindfall_get` replies (>1 MiB) never lose JSON-RPC correlation.
    const MAX_BRIDGE_RESPONSE_LINE_BYTES: usize = 64 * 1024 * 1024;

    struct ActiveClientGuard {
        active: Arc<AtomicUsize>,
        client_id: u64,
        open_streams: Arc<Mutex<HashMap<u64, UnixStream>>>,
    }

    impl Drop for ActiveClientGuard {
        fn drop(&mut self) {
            if let Ok(mut map) = self.open_streams.lock() {
                if let Some(stream) = map.remove(&self.client_id) {
                    let _ = stream.shutdown(Shutdown::Write);
                }
            }
            self.active.fetch_sub(1, Ordering::AcqRel);
        }
    }

    struct SocketFileCleanupGuard {
        path: PathBuf,
        bound_dev_ino: Option<(u64, u64)>,
        lock_path: PathBuf,
        // Held for daemon lifetime so concurrent starters fail closed via File::try_lock().
        _lock_file: File,
    }

    impl Drop for SocketFileCleanupGuard {
        fn drop(&mut self) {
            if let Ok(meta) = fs::symlink_metadata(&self.path) {
                if meta.file_type().is_socket() {
                    let same_inode = self
                        .bound_dev_ino
                        .is_none_or(|(dev, ino)| (meta.dev(), meta.ino()) == (dev, ino));
                    if same_inode {
                        let _ = fs::remove_file(&self.path);
                    }
                }
            }
            // Remove lock file while still holding the exclusive OS lock, then drop `_lock_file`.
            let _ = fs::remove_file(&self.lock_path);
        }
    }

    fn current_unix_uid(probe_dir: &Path) -> Option<u32> {
        if let Ok(meta) = fs::metadata("/proc/self") {
            return Some(meta.uid());
        }
        // Portable Unix fallback (e.g. macOS/BSD): create a private 0600 probe file and read its UID.
        let salt = BIND_SALT.fetch_add(1, Ordering::Relaxed) + 1;
        let probe_path =
            probe_dir.join(format!(".mindfall_uid_probe.{}.{salt}", std::process::id()));
        let created = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&probe_path)
            .ok()?;
        let uid = created.metadata().ok().map(|m| m.uid());
        drop(created);
        let _ = fs::remove_file(&probe_path);
        uid
    }

    fn socket_lock_path(socket_path: &Path) -> PathBuf {
        let name = socket_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("mindfall_mcp");
        socket_path.with_file_name(format!(".{name}.lock"))
    }

    fn acquire_socket_publication_lock(socket_path: &Path) -> Result<(PathBuf, File)> {
        let lock_path = socket_lock_path(socket_path);
        if let Ok(meta) = fs::symlink_metadata(&lock_path) {
            if meta.file_type().is_symlink() {
                return Err(MindfallError::Authorization(format!(
                    "refusing to open MCP socket lock over symlink '{}'",
                    lock_path.display()
                )));
            }
        }
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .open(&lock_path)
            .map_err(|e| {
                MindfallError::Runtime(format!(
                    "failed to open MCP socket publication lock '{}': {e}",
                    lock_path.display()
                ))
            })?;
        match file.try_lock() {
            Ok(()) => Ok((lock_path, file)),
            Err(std::fs::TryLockError::WouldBlock) => Err(MindfallError::Runtime(format!(
                "another Mindfall MCP daemon is already listening on '{}'",
                socket_path.display()
            ))),
            Err(std::fs::TryLockError::Error(e)) => Err(MindfallError::Runtime(format!(
                "failed to lock MCP socket publication lock '{}': {e}",
                lock_path.display()
            ))),
        }
    }

    fn bind_hardened_unix_listener(
        socket_path: &Path,
    ) -> Result<(UnixListener, SocketFileCleanupGuard)> {
        if socket_path.as_os_str().is_empty() {
            return Err(MindfallError::Validation(
                "mcp socket path cannot be empty".into(),
            ));
        }
        let parent = socket_path.parent().unwrap_or_else(|| Path::new("."));
        if !parent.as_os_str().is_empty() && !parent.exists() {
            let mut builder = fs::DirBuilder::new();
            builder.recursive(true).mode(0o700);
            builder.create(parent).map_err(|e| {
                MindfallError::Runtime(format!(
                    "failed to create mcp socket parent directory '{}': {e}",
                    parent.display()
                ))
            })?;
        }

        // Acquire cross-process exclusive publication lock BEFORE inspecting/unlinking/binding
        // so concurrent starters cannot race on stale removal or rename publication.
        let (lock_path, lock_file) = acquire_socket_publication_lock(socket_path)?;
        let our_uid = current_unix_uid(if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        });

        match fs::symlink_metadata(socket_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(MindfallError::Authorization(format!(
                        "refusing to bind MCP socket over symlink '{}'",
                        socket_path.display()
                    )));
                }
                if !meta.file_type().is_socket() {
                    return Err(MindfallError::Validation(format!(
                        "refusing to overwrite non-socket file at '{}'",
                        socket_path.display()
                    )));
                }
                let Some(uid) = our_uid else {
                    return Err(MindfallError::Authorization(format!(
                        "refusing to remove existing MCP socket '{}' without verifiable owner UID",
                        socket_path.display()
                    )));
                };
                if meta.uid() != uid {
                    return Err(MindfallError::Authorization(format!(
                        "refusing to remove foreign-owned socket '{}' (owner uid {} != current uid {})",
                        socket_path.display(),
                        meta.uid(),
                        uid
                    )));
                }
                match UnixStream::connect(socket_path) {
                    Ok(_) => {
                        return Err(MindfallError::Runtime(format!(
                            "another Mindfall MCP daemon is already listening on '{}'",
                            socket_path.display()
                        )));
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            ErrorKind::ConnectionRefused | ErrorKind::NotFound
                        ) =>
                    {
                        fs::remove_file(socket_path).map_err(|re| {
                            MindfallError::Runtime(format!(
                                "failed to remove stale MCP socket '{}': {re}",
                                socket_path.display()
                            ))
                        })?;
                    }
                    Err(e) => {
                        return Err(MindfallError::Runtime(format!(
                            "refusing to replace existing MCP socket '{}': probe error: {e}",
                            socket_path.display()
                        )));
                    }
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => {
                return Err(MindfallError::Runtime(format!(
                    "failed to inspect MCP socket path '{}': {e}",
                    socket_path.display()
                )));
            }
        }

        // Bind to a private sibling path and chmod 0600 before publishing via rename when
        // path length stays comfortably below sun_path limits (~104-108 bytes).
        let salt = BIND_SALT.fetch_add(1, Ordering::Relaxed) + 1;
        let tmp_candidate = socket_path.with_file_name(format!(
            ".{}.bind.{}.{}",
            socket_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("mcp"),
            std::process::id(),
            salt
        ));
        let listener = if tmp_candidate.as_os_str().len() <= 96 {
            let l = UnixListener::bind(&tmp_candidate).map_err(|e| {
                MindfallError::Runtime(format!(
                    "failed to bind temporary MCP socket '{}': {e}",
                    tmp_candidate.display()
                ))
            })?;
            if let Err(e) = fs::set_permissions(&tmp_candidate, fs::Permissions::from_mode(0o600)) {
                let _ = fs::remove_file(&tmp_candidate);
                return Err(MindfallError::Runtime(format!(
                    "failed to restrict MCP socket permissions to 0600: {e}"
                )));
            }
            if let Err(e) = fs::rename(&tmp_candidate, socket_path) {
                let _ = fs::remove_file(&tmp_candidate);
                return Err(MindfallError::Runtime(format!(
                    "failed to publish MCP socket '{}': {e}",
                    socket_path.display()
                )));
            }
            l
        } else {
            let l = UnixListener::bind(socket_path).map_err(|e| {
                MindfallError::Runtime(format!(
                    "failed to bind MCP socket '{}': {e}",
                    socket_path.display()
                ))
            })?;
            if let Err(e) = fs::set_permissions(socket_path, fs::Permissions::from_mode(0o600)) {
                let _ = fs::remove_file(socket_path);
                return Err(MindfallError::Runtime(format!(
                    "failed to restrict MCP socket permissions to 0600: {e}"
                )));
            }
            l
        };

        listener.set_nonblocking(true).map_err(|e| {
            MindfallError::Runtime(format!(
                "failed to configure non-blocking MCP socket accept: {e}"
            ))
        })?;

        let bound_dev_ino = fs::symlink_metadata(socket_path)
            .ok()
            .map(|m| (m.dev(), m.ino()));
        Ok((
            listener,
            SocketFileCleanupGuard {
                path: socket_path.to_path_buf(),
                bound_dev_ino,
                lock_path,
                _lock_file: lock_file,
            },
        ))
    }

    fn run_accept_loop(
        listener: UnixListener,
        _cleanup_guard: SocketFileCleanupGuard,
        resources: ServiceResources,
        mcp_cfg: McpServerConfig,
        sock_cfg: McpSocketConfig,
        shutdown: Arc<AtomicBool>,
    ) -> Result<()> {
        let max_clients = sock_cfg.max_clients.clamp(1, 128);
        let max_inflight = sock_cfg.max_inflight_tools.clamp(1, 64);
        let active_clients = Arc::new(AtomicUsize::new(0));
        let inflight_sem = Arc::new(ConcurrencySemaphore::new(max_inflight));
        let worker_handles: Mutex<Vec<JoinHandle<()>>> = Mutex::new(Vec::new());
        let open_client_streams: Arc<Mutex<HashMap<u64, UnixStream>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let mut next_client_id: u64 = 0;

        loop {
            if shutdown.load(Ordering::Acquire) {
                break;
            }
            let stream = match listener.accept() {
                Ok((s, _)) => s,
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    thread::sleep(ACCEPT_POLL_INTERVAL);
                    continue;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => {
                    if shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    eprintln!("[mindfall_runtime] mcp socket accept error: {e}");
                    thread::sleep(ACCEPT_POLL_INTERVAL);
                    continue;
                }
            };
            if shutdown.load(Ordering::Acquire) {
                drop(stream);
                break;
            }
            // Accepted sockets inherit nonblocking on some platforms; force blocking I/O for workers.
            if stream.set_nonblocking(false).is_err() {
                drop(stream);
                continue;
            }

            // Reap finished client worker handles opportunistically.
            if let Ok(mut handles) = worker_handles.lock() {
                let mut idx = 0;
                while idx < handles.len() {
                    if handles[idx].is_finished() {
                        let done = handles.swap_remove(idx);
                        let _ = done.join();
                    } else {
                        idx += 1;
                    }
                }
            }

            let prev = active_clients.fetch_add(1, Ordering::AcqRel);
            if prev >= max_clients {
                active_clients.fetch_sub(1, Ordering::AcqRel);
                let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                let mut writer = BufWriter::new(stream);
                let _ = write_json_line(
                    &mut writer,
                    &jsonrpc_error(
                        Value::Null,
                        -32000,
                        format!("MCP client connection limit reached (max={max_clients})"),
                    ),
                );
                continue;
            }

            // Fail closed if we cannot track a shutdown handle or read handle for this client;
            // never spawn an untracked worker that could hang daemon shutdown.
            let Ok(shutdown_clone) = stream.try_clone() else {
                active_clients.fetch_sub(1, Ordering::AcqRel);
                drop(stream);
                continue;
            };
            let Ok(read_stream) = stream.try_clone() else {
                active_clients.fetch_sub(1, Ordering::AcqRel);
                drop(shutdown_clone);
                drop(stream);
                continue;
            };

            next_client_id = next_client_id.wrapping_add(1);
            let client_id = next_client_id;
            if let Ok(mut map) = open_client_streams.lock() {
                map.insert(client_id, shutdown_clone);
            }
            let conn_guard = ActiveClientGuard {
                active: Arc::clone(&active_clients),
                client_id,
                open_streams: Arc::clone(&open_client_streams),
            };
            let res_clone = resources.clone();
            let cfg_clone = mcp_cfg.clone();
            let sem_clone = Arc::clone(&inflight_sem);
            let spawn_res = thread::Builder::new()
                .name("mindfall-mcp-client".into())
                .spawn(move || {
                    let _conn_guard = conn_guard;
                    let _ = stream.set_write_timeout(Some(CLIENT_WRITE_TIMEOUT));
                    let reader = BufReader::new(read_stream);
                    let writer = BufWriter::new(stream);
                    let ctx = McpServerContext {
                        store: res_clone.store.as_ref(),
                        embedder: Arc::clone(&res_clone.embedder),
                        embed_cache_stats: res_clone.embed_cache_stats.clone(),
                        turn_ledger: res_clone.turn_ledger.clone(),
                        config: cfg_clone,
                    };
                    let _ = serve_mcp_stdio_with_turn_ids(
                        reader,
                        writer,
                        &ctx,
                        res_clone.turn_ids.as_ref(),
                        Some(sem_clone.as_ref()),
                    );
                });
            match spawn_res {
                Ok(h) => {
                    if let Ok(mut handles) = worker_handles.lock() {
                        handles.push(h);
                    }
                }
                Err(e) => {
                    eprintln!("[mindfall_runtime] failed to spawn MCP client thread: {e}");
                }
            }
        }

        if let Ok(mut map) = open_client_streams.lock() {
            for (_, s) in map.drain() {
                let _ = s.shutdown(Shutdown::Both);
            }
        }
        if let Ok(mut handles) = worker_handles.lock() {
            for h in handles.drain(..) {
                let _ = h.join();
            }
        }
        Ok(())
    }

    pub fn spawn_server(
        resources: ServiceResources,
        mcp_cfg: McpServerConfig,
        sock_cfg: McpSocketConfig,
    ) -> Result<McpSocketServerHandle> {
        let (listener, cleanup_guard) = bind_hardened_unix_listener(&sock_cfg.socket_path)?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_clone = Arc::clone(&shutdown);
        let socket_path = sock_cfg.socket_path.clone();
        let join_handle = thread::Builder::new()
            .name("mindfall-mcp-accept".into())
            .spawn(move || {
                run_accept_loop(
                    listener,
                    cleanup_guard,
                    resources,
                    mcp_cfg,
                    sock_cfg,
                    shutdown_clone,
                )
            })
            .map_err(|e| {
                MindfallError::Runtime(format!("failed to spawn MCP accept thread: {e}"))
            })?;
        Ok(McpSocketServerHandle {
            socket_path,
            shutdown,
            join_handle: Some(join_handle),
        })
    }

    pub fn serve_blocking(
        resources: ServiceResources,
        mcp_cfg: McpServerConfig,
        sock_cfg: McpSocketConfig,
        shutdown: Arc<AtomicBool>,
    ) -> Result<()> {
        let (listener, cleanup_guard) = bind_hardened_unix_listener(&sock_cfg.socket_path)?;
        eprintln!(
            "[mindfall_runtime] multi-client MCP daemon listening on unix://{} (max_clients={}, max_inflight={}, writes={})",
            sock_cfg.socket_path.display(),
            sock_cfg.max_clients.clamp(1, 128),
            sock_cfg.max_inflight_tools.clamp(1, 64),
            mcp_cfg.allow_writes,
        );
        run_accept_loop(
            listener,
            cleanup_guard,
            resources,
            mcp_cfg,
            sock_cfg,
            shutdown,
        )
    }

    /// Bridge a stdio MCP client (`stdin`/`stdout`) directly to a running Mindfall
    /// `--mcp-socket` daemon without opening the database or loading embeddings.
    ///
    /// Runs `stdin -> socket` on a background thread and `socket -> stdout` on the calling
    /// thread so BOTH normal client EOF and daemon-first disconnect terminate promptly
    /// without hanging on an open `stdin` pipe.
    pub fn connect_bridge<R, W>(socket_path: &Path, mut stdin: R, mut stdout: W) -> Result<()>
    where
        R: BufRead + Send + 'static,
        W: Write,
    {
        let sock_read = UnixStream::connect(socket_path).map_err(|e| {
            MindfallError::Runtime(format!(
                "failed to connect to Mindfall MCP socket '{}': {e}",
                socket_path.display()
            ))
        })?;
        let mut sock_write = sock_read.try_clone().map_err(|e| {
            MindfallError::Runtime(format!("failed to clone MCP socket handle: {e}"))
        })?;

        let stdin_finished = Arc::new(AtomicBool::new(false));
        let stdin_finished_c = Arc::clone(&stdin_finished);
        let stdin_thread = thread::Builder::new()
            .name("mindfall-mcp-bridge-in".into())
            .spawn(move || -> Result<()> {
                let mut forward_err: Option<MindfallError> = None;
                loop {
                    match read_bounded_line(&mut stdin, MAX_MCP_LINE_BYTES) {
                        Ok((line, truncated)) => {
                            if line.is_empty() && !truncated {
                                break;
                            }
                            if truncated {
                                let sentinel = vec![b'x'; MAX_MCP_LINE_BYTES + 1];
                                if let Err(e) = sock_write
                                    .write_all(&sentinel)
                                    .and_then(|_| sock_write.write_all(b"\n"))
                                    .and_then(|_| sock_write.flush())
                                {
                                    forward_err = Some(MindfallError::Runtime(format!(
                                        "mcp bridge socket write error: {e}"
                                    )));
                                    break;
                                }
                                continue;
                            }
                            if let Err(e) = sock_write.write_all(&line).and_then(|_| {
                                if !line.ends_with(b"\n") {
                                    sock_write.write_all(b"\n")?;
                                }
                                sock_write.flush()
                            }) {
                                forward_err = Some(MindfallError::Runtime(format!(
                                    "mcp bridge socket write error: {e}"
                                )));
                                break;
                            }
                        }
                        Err(e) => {
                            forward_err = Some(e);
                            break;
                        }
                    }
                }
                let _ = sock_write.shutdown(Shutdown::Write);
                stdin_finished_c.store(true, Ordering::Release);
                if let Some(err) = forward_err {
                    Err(err)
                } else {
                    Ok(())
                }
            })
            .map_err(|e| {
                MindfallError::Runtime(format!("failed to spawn MCP bridge stdin thread: {e}"))
            })?;

        // Calling thread owns `stdout` and relays every daemon response line (up to 64 MiB).
        let mut reader = BufReader::new(sock_read);
        let mut out_err: Option<MindfallError> = None;
        loop {
            match read_bounded_line(&mut reader, MAX_BRIDGE_RESPONSE_LINE_BYTES) {
                Ok((line, truncated)) => {
                    if line.is_empty() && !truncated {
                        break;
                    }
                    if truncated {
                        out_err = Some(MindfallError::Runtime(
                            "daemon response exceeded 64 MiB MCP bridge frame ceiling".into(),
                        ));
                        break;
                    }
                    if let Err(e) = stdout.write_all(&line).and_then(|_| {
                        if !line.ends_with(b"\n") {
                            stdout.write_all(b"\n")?;
                        }
                        stdout.flush()
                    }) {
                        out_err = Some(MindfallError::Runtime(format!(
                            "mcp bridge stdout write error: {e}"
                        )));
                        break;
                    }
                }
                Err(e) => {
                    out_err = Some(e);
                    break;
                }
            }
        }

        // Shutdown the socket in both directions so any pending stdin write exits immediately.
        let _ = reader.get_ref().shutdown(Shutdown::Both);

        // If stdin already reached EOF (normal client-driven shutdown), join cleanly so
        // no worker thread outlives the call; if the daemon disconnected while the host kept
        // stdin open, return promptly instead of blocking forever on host stdin.
        if stdin_finished.load(Ordering::Acquire) {
            let stdin_res = match stdin_thread.join() {
                Ok(r) => r,
                Err(_) => Err(MindfallError::Runtime(
                    "mcp bridge stdin thread panicked".into(),
                )),
            };
            if let Some(err) = out_err {
                return Err(err);
            }
            return stdin_res;
        }
        if let Some(err) = out_err {
            return Err(err);
        }
        Ok(())
    }

    pub fn run_stdio_bridge(socket_path: &Path) -> Result<()> {
        let stdin = BufReader::new(io::stdin());
        let stdout = io::stdout();
        connect_bridge(socket_path, stdin, stdout)
    }
}

/// Spawn a multi-client Unix domain socket MCP server on a background thread.
///
/// Binds and hardens the socket synchronously before returning so startup errors surface
/// immediately and callers can connect right away.
pub fn spawn_mcp_unix_socket_server(
    resources: ServiceResources,
    mcp_cfg: McpServerConfig,
    sock_cfg: McpSocketConfig,
) -> Result<McpSocketServerHandle> {
    #[cfg(unix)]
    {
        unix_impl::spawn_server(resources, mcp_cfg, sock_cfg)
    }
    #[cfg(not(unix))]
    {
        let _ = (resources, mcp_cfg, sock_cfg);
        Err(MindfallError::Runtime(
            "--mcp-socket is supported only on Unix platforms".into(),
        ))
    }
}

/// Run the multi-client Unix domain socket MCP daemon until `shutdown` is triggered.
pub fn serve_mcp_unix_socket(
    resources: ServiceResources,
    mcp_cfg: McpServerConfig,
    sock_cfg: McpSocketConfig,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    #[cfg(unix)]
    {
        unix_impl::serve_blocking(resources, mcp_cfg, sock_cfg, shutdown)
    }
    #[cfg(not(unix))]
    {
        let _ = (resources, mcp_cfg, sock_cfg, shutdown);
        Err(MindfallError::Runtime(
            "--mcp-socket is supported only on Unix platforms".into(),
        ))
    }
}

/// Relay JSON-RPC frames bidirectionally between `stdin`/`stdout` and a running
/// `--mcp-socket` daemon.
pub fn connect_mcp_unix_bridge<R, W>(socket_path: &Path, stdin: R, stdout: W) -> Result<()>
where
    R: BufRead + Send + 'static,
    W: Write,
{
    #[cfg(unix)]
    {
        unix_impl::connect_bridge(socket_path, stdin, stdout)
    }
    #[cfg(not(unix))]
    {
        let _ = (socket_path, stdin, stdout);
        Err(MindfallError::Runtime(
            "--mcp-connect is supported only on Unix platforms".into(),
        ))
    }
}

/// Relay process `stdin`/`stdout` to a running `--mcp-socket` daemon.
pub fn run_mcp_connect_stdio(socket_path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        unix_impl::run_stdio_bridge(socket_path)
    }
    #[cfg(not(unix))]
    {
        let _ = socket_path;
        Err(MindfallError::Runtime(
            "--mcp-connect is supported only on Unix platforms".into(),
        ))
    }
}
