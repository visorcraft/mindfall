//! Shared single-process service primitives for multi-client MCP and concurrent HTTP serving.
//!
//! Provides:
//! - [`TurnIdAllocator`]: service-wide unique ledger turn identity generator safe across
//!   concurrent MCP clients, pooled runtimes, fixed clocks, and daemon restarts.
//! - [`ServiceResources`]: shared `Arc`-backed database, embedder, reranker, ledger,
//!   KV page session/store, and turn ID allocator initialized once at startup.
//! - [`ConcurrencySemaphore`]: bounded std-only concurrency limiter for inflight MCP tools.
//! - [`ScopedSessionKey`] + [`ConversationGate`]: per-conversation serialization acquired
//!   *before* taking a generation slot so same-conversation waiters never consume LLM capacity.
//! - [`RuntimePool`]: bounded pool of exclusively owned [`MindfallRuntime`] workers with
//!   queue bounds, timeouts, and RAII lease return.

use std::collections::HashSet;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use mongreldb_core::EmbeddingProvider;

use crate::async_page_compile::AsyncPageCompileScheduler;
use crate::embedder::EmbedCacheStats;
use crate::error::{MindfallError, Result};
use crate::ledger::TurnLedger;
use crate::memory_page::{MemoryPageStore, MongrelKvPageSession};
use crate::reranker::Reranker;
use crate::runtime::{LlamaBackend, MindfallRuntime};
use crate::session::SessionKey;
use crate::store::MindfallStore;

static INSTANCE_SALT_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Service-wide unique turn and transaction ID allocator (`Send + Sync`).
///
/// Combines process ID, startup wall-clock nanoseconds, and a process-local monotonic
/// salt into `instance_id` so identities cannot collide across concurrent MCP connections,
/// pooled HTTP runtimes, fixed-clock tests, or daemon restarts with PID reuse.
pub struct TurnIdAllocator {
    instance_id: String,
    next: AtomicU64,
}

impl TurnIdAllocator {
    pub fn new() -> Self {
        let pid = std::process::id();
        let start_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let salt = INSTANCE_SALT_COUNTER.fetch_add(1, Ordering::Relaxed) + 1;
        Self {
            instance_id: format!("{pid:x}-{start_ns:x}-{salt:x}"),
            next: AtomicU64::new(0),
        }
    }

    pub fn instance_id(&self) -> &str {
        &self.instance_id
    }

    /// Allocate the next strictly positive monotonic sequence number with checked overflow.
    pub fn next_seq(&self) -> Result<u64> {
        let mut cur = self.next.load(Ordering::Acquire);
        loop {
            let next = cur
                .checked_add(1)
                .ok_or_else(|| MindfallError::Runtime("turn sequence counter exhausted".into()))?;
            match self
                .next
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return Ok(next),
                Err(actual) => cur = actual,
            }
        }
    }

    /// Allocate a globally unique turn identifier `<prefix>-<instance_id>-<seq>`.
    pub fn next_turn_id(&self, prefix: &str) -> Result<String> {
        let seq = self.next_seq()?;
        Ok(format!("{prefix}-{}-{seq}", self.instance_id))
    }
}

impl Default for TurnIdAllocator {
    fn default() -> Self {
        Self::new()
    }
}

/// Shared service resources initialized once at startup and cloned across MCP handlers
/// and pooled HTTP inference runtimes.
#[derive(Clone)]
pub struct ServiceResources {
    pub store: Arc<MindfallStore>,
    pub embedder: Arc<dyn EmbeddingProvider>,
    pub embed_cache_stats: Option<Arc<dyn Fn() -> EmbedCacheStats + Send + Sync>>,
    pub reranker: Option<Arc<dyn Reranker>>,
    pub turn_ledger: Option<Arc<Mutex<TurnLedger>>>,
    pub kv_page_session: Option<Arc<Mutex<MongrelKvPageSession>>>,
    pub kv_page_store: Option<Arc<MemoryPageStore>>,
    pub async_page_compiler: Option<Arc<AsyncPageCompileScheduler>>,
    pub turn_ids: Arc<TurnIdAllocator>,
}

impl ServiceResources {
    pub fn new(store: Arc<MindfallStore>, embedder: Arc<dyn EmbeddingProvider>) -> Self {
        Self {
            store,
            embedder,
            embed_cache_stats: None,
            reranker: None,
            turn_ledger: None,
            kv_page_session: None,
            kv_page_store: None,
            async_page_compiler: None,
            turn_ids: Arc::new(TurnIdAllocator::new()),
        }
    }

    pub fn with_embed_cache_stats(
        mut self,
        stats_fn: Option<Arc<dyn Fn() -> EmbedCacheStats + Send + Sync>>,
    ) -> Self {
        self.embed_cache_stats = stats_fn;
        self
    }

    pub fn with_reranker(mut self, reranker: Option<Arc<dyn Reranker>>) -> Self {
        self.reranker = reranker;
        self
    }

    pub fn with_turn_ledger(mut self, ledger: Option<Arc<Mutex<TurnLedger>>>) -> Self {
        self.turn_ledger = ledger;
        self
    }

    pub fn with_kv_page_session(
        mut self,
        session: Option<Arc<Mutex<MongrelKvPageSession>>>,
    ) -> Self {
        self.kv_page_session = session;
        self
    }

    pub fn with_kv_page_store(mut self, page_store: Option<Arc<MemoryPageStore>>) -> Self {
        self.kv_page_store = page_store;
        self
    }

    pub fn with_async_page_compiler(
        mut self,
        scheduler: Option<Arc<AsyncPageCompileScheduler>>,
    ) -> Self {
        self.async_page_compiler = scheduler;
        self
    }

    pub fn with_turn_ids(mut self, turn_ids: Arc<TurnIdAllocator>) -> Self {
        self.turn_ids = turn_ids;
        self
    }
}

/// Open, recover, and reconcile the durable `TurnLedger` against `store`'s outbox once
/// during service startup.
pub fn open_or_recover_turn_ledger(
    db_path: &Path,
    store: &MindfallStore,
    anchor_key: Option<crate::capability::CapabilityKey>,
) -> Result<Arc<Mutex<TurnLedger>>> {
    let pending_inputs: Vec<_> = store
        .pending_outbox_receipts()?
        .into_iter()
        .map(|r| r.into_ledger_input())
        .collect();
    let mut ledger = TurnLedger::open_and_recover(db_path, anchor_key, &pending_inputs)?;
    store.reconcile_turn_ledger_outbox(&mut ledger)?;
    Ok(Arc::new(Mutex::new(ledger)))
}

/// Pure-`std` bounded concurrency semaphore with RAII permits.
pub struct ConcurrencySemaphore {
    state: Mutex<usize>,
    available: Condvar,
    max_permits: usize,
}

pub struct SemaphorePermit<'a> {
    sem: &'a ConcurrencySemaphore,
}

impl Drop for SemaphorePermit<'_> {
    fn drop(&mut self) {
        if let Ok(mut avail) = self.sem.state.lock() {
            *avail = avail.saturating_add(1).min(self.sem.max_permits);
            self.sem.available.notify_one();
        }
    }
}

impl ConcurrencySemaphore {
    pub fn new(max_permits: usize) -> Self {
        let cap = max_permits.max(1);
        Self {
            state: Mutex::new(cap),
            available: Condvar::new(),
            max_permits: cap,
        }
    }

    pub fn max_permits(&self) -> usize {
        self.max_permits
    }

    pub fn acquire(&self) -> Result<SemaphorePermit<'_>> {
        let mut avail = self
            .state
            .lock()
            .map_err(|_| MindfallError::Runtime("concurrency semaphore poisoned".into()))?;
        while *avail == 0 {
            avail = self
                .available
                .wait(avail)
                .map_err(|_| MindfallError::Runtime("concurrency semaphore poisoned".into()))?;
        }
        *avail -= 1;
        Ok(SemaphorePermit { sem: self })
    }

    pub fn try_acquire_timeout(&self, timeout: Duration) -> Result<Option<SemaphorePermit<'_>>> {
        let deadline = Instant::now() + timeout;
        let mut avail = self
            .state
            .lock()
            .map_err(|_| MindfallError::Runtime("concurrency semaphore poisoned".into()))?;
        while *avail == 0 {
            let now = Instant::now();
            if now >= deadline {
                return Ok(None);
            }
            let (guard, wait_res) = self
                .available
                .wait_timeout(avail, deadline.saturating_duration_since(now))
                .map_err(|_| MindfallError::Runtime("concurrency semaphore poisoned".into()))?;
            avail = guard;
            if *avail == 0 && wait_res.timed_out() {
                return Ok(None);
            }
        }
        *avail -= 1;
        Ok(Some(SemaphorePermit { sem: self }))
    }
}

/// Session isolation key incorporating principal, tenant, authorized repo scope, and
/// caller-supplied conversation ID.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ScopedSessionKey {
    pub principal: String,
    pub tenant_id: i64,
    pub repo_scope: String,
    pub conversation_id: String,
}

impl ScopedSessionKey {
    /// Convert into a `SessionKey` whose principal namespace binds `(principal, tenant_id, repo_scope)`.
    pub fn to_session_key(&self) -> SessionKey {
        SessionKey {
            principal: format!(
                "{}|t={}|r={}",
                self.principal, self.tenant_id, self.repo_scope
            ),
            conversation_id: self.conversation_id.clone(),
        }
    }

    /// Format a scoped conversation identifier for upstream backends.
    pub fn scoped_backend_conversation_id(&self) -> String {
        format!(
            "p{}:t{}:r{}:{}",
            self.principal, self.tenant_id, self.repo_scope, self.conversation_id
        )
    }
}

/// Per-conversation mutual exclusion gate.
///
/// Requests with distinct [`ScopedSessionKey`]s run concurrently, while requests sharing
/// the exact same key serialize cleanly without holding any [`RuntimePool`] slot while waiting.
pub struct ConversationGate {
    active: Mutex<HashSet<ScopedSessionKey>>,
    released: Condvar,
    waiting: AtomicUsize,
}

pub struct ConversationGuard<'a> {
    gate: &'a ConversationGate,
    key: ScopedSessionKey,
}

impl Drop for ConversationGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut active) = self.gate.active.lock() {
            active.remove(&self.key);
            self.gate.released.notify_all();
        }
    }
}

impl ConversationGate {
    pub fn new() -> Self {
        Self {
            active: Mutex::new(HashSet::new()),
            released: Condvar::new(),
            waiting: AtomicUsize::new(0),
        }
    }

    pub fn waiting_count(&self) -> usize {
        self.waiting.load(Ordering::Acquire)
    }

    /// Acquire exclusive execution rights for `key`, waiting up to `timeout`.
    /// Returns `Ok(None)` if `timeout` elapses while another turn for `key` is still active.
    pub fn acquire_timeout(
        &self,
        key: ScopedSessionKey,
        timeout: Duration,
    ) -> Result<Option<ConversationGuard<'_>>> {
        let deadline = Instant::now() + timeout;
        let mut active = self
            .active
            .lock()
            .map_err(|_| MindfallError::Runtime("conversation gate poisoned".into()))?;
        if !active.contains(&key) {
            active.insert(key.clone());
            return Ok(Some(ConversationGuard { gate: self, key }));
        }
        self.waiting.fetch_add(1, Ordering::AcqRel);
        let _wait_guard = WaitingGuard(&self.waiting);
        while active.contains(&key) {
            let now = Instant::now();
            if now >= deadline {
                return Ok(None);
            }
            let (guard, wait_res) = self
                .released
                .wait_timeout(active, deadline.saturating_duration_since(now))
                .map_err(|_| MindfallError::Runtime("conversation gate poisoned".into()))?;
            active = guard;
            if active.contains(&key) && wait_res.timed_out() {
                return Ok(None);
            }
        }
        active.insert(key.clone());
        Ok(Some(ConversationGuard { gate: self, key }))
    }

    pub fn is_active(&self, key: &ScopedSessionKey) -> bool {
        self.active.lock().map(|a| a.contains(key)).unwrap_or(false)
    }
}

impl Default for ConversationGate {
    fn default() -> Self {
        Self::new()
    }
}

/// Reason a [`RuntimePool::acquire_timeout`] call did not yield a runtime lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolAcquireError {
    QueueFull,
    Timeout,
    Exhausted,
    Poisoned,
}

impl std::fmt::Display for PoolAcquireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PoolAcquireError::QueueFull => write!(f, "generation queue is full"),
            PoolAcquireError::Timeout => write!(f, "timed out waiting for a generation slot"),
            PoolAcquireError::Exhausted => {
                write!(f, "all pooled runtimes failed and could not be recovered")
            }
            PoolAcquireError::Poisoned => write!(f, "runtime pool lock poisoned"),
        }
    }
}

struct PooledSlot<B: LlamaBackend> {
    slot_id: usize,
    runtime: MindfallRuntime<B>,
}

type RuntimeFactory<B> = Box<dyn Fn() -> Result<MindfallRuntime<B>> + Send + Sync>;

/// Bounded pool of exclusively owned [`MindfallRuntime`] instances.
pub struct RuntimePool<B: LlamaBackend> {
    idle: Mutex<Vec<PooledSlot<B>>>,
    available: Condvar,
    capacity: usize,
    live_slots: AtomicUsize,
    max_queued: usize,
    waiting: AtomicUsize,
    factory: Option<RuntimeFactory<B>>,
}

/// Exclusive RAII lease on one pooled [`MindfallRuntime`].
pub struct RuntimeLease<'a, B: LlamaBackend> {
    pool: &'a RuntimePool<B>,
    slot: Option<PooledSlot<B>>,
    replace_on_drop: bool,
}

impl<B: LlamaBackend> RuntimeLease<'_, B> {
    pub fn slot_id(&self) -> usize {
        self.slot.as_ref().map(|s| s.slot_id).unwrap_or(0)
    }

    /// Mark this runtime as unhealthy so it is reset or replaced when returned to the pool.
    pub fn mark_unhealthy(&mut self) {
        self.replace_on_drop = true;
    }
}

impl<B: LlamaBackend> Deref for RuntimeLease<'_, B> {
    type Target = MindfallRuntime<B>;

    fn deref(&self) -> &Self::Target {
        &self.slot.as_ref().expect("runtime lease active").runtime
    }
}

impl<B: LlamaBackend> DerefMut for RuntimeLease<'_, B> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.slot.as_mut().expect("runtime lease active").runtime
    }
}

impl<B: LlamaBackend> Drop for RuntimeLease<'_, B> {
    fn drop(&mut self) {
        let Some(mut slot) = self.slot.take() else {
            return;
        };
        let mut keep_slot = true;
        if self.replace_on_drop {
            let recovered = if let Some(ref factory) = self.pool.factory {
                match factory() {
                    Ok(fresh) => {
                        slot.runtime = fresh;
                        true
                    }
                    Err(_) => slot.runtime.reset_backend().is_ok(),
                }
            } else {
                slot.runtime.reset_backend().is_ok()
            };
            if !recovered {
                keep_slot = false;
            }
        }
        if let Ok(mut idle) = self.pool.idle.lock() {
            if keep_slot {
                idle.push(slot);
                self.pool.available.notify_one();
            } else {
                // Drop the permanently broken slot instead of poisoning future turns;
                // wake waiters so they can either rebuild lazily or observe Exhausted.
                drop(slot);
                self.pool.live_slots.fetch_sub(1, Ordering::AcqRel);
                self.pool.available.notify_all();
            }
        }
    }
}

struct WaitingGuard<'a>(&'a AtomicUsize);

impl Drop for WaitingGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl<B: LlamaBackend> RuntimePool<B> {
    /// Construct a bounded pool from pre-built independent runtimes.
    pub fn new(runtimes: Vec<MindfallRuntime<B>>, max_queued: usize) -> Result<Self> {
        if runtimes.is_empty() {
            return Err(MindfallError::Validation(
                "RuntimePool requires at least one MindfallRuntime".into(),
            ));
        }
        let capacity = runtimes.len();
        let slots: Vec<PooledSlot<B>> = runtimes
            .into_iter()
            .enumerate()
            .map(|(slot_id, runtime)| PooledSlot { slot_id, runtime })
            .collect();
        Ok(Self {
            idle: Mutex::new(slots),
            available: Condvar::new(),
            capacity,
            live_slots: AtomicUsize::new(capacity),
            max_queued,
            waiting: AtomicUsize::new(0),
            factory: None,
        })
    }

    /// Attach a factory used to replace an unhealthy runtime slot on drop.
    pub fn with_replacement_factory<F>(mut self, factory: F) -> Self
    where
        F: Fn() -> Result<MindfallRuntime<B>> + Send + Sync + 'static,
    {
        self.factory = Some(Box::new(factory));
        self
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn live_slots(&self) -> usize {
        self.live_slots.load(Ordering::Acquire)
    }

    pub fn max_queued(&self) -> usize {
        self.max_queued
    }

    pub fn waiting_count(&self) -> usize {
        self.waiting.load(Ordering::Acquire)
    }

    fn try_recover_lost_slot(&self) -> Option<PooledSlot<B>> {
        let factory = self.factory.as_ref()?;
        let mut cur = self.live_slots.load(Ordering::Acquire);
        loop {
            if cur >= self.capacity {
                return None;
            }
            match self.live_slots.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
        match factory() {
            Ok(runtime) => Some(PooledSlot {
                slot_id: cur,
                runtime,
            }),
            Err(_) => {
                self.live_slots.fetch_sub(1, Ordering::AcqRel);
                None
            }
        }
    }

    /// Acquire exclusive ownership of one pooled runtime, waiting up to `timeout`.
    pub fn acquire_timeout(
        &self,
        timeout: Duration,
    ) -> std::result::Result<RuntimeLease<'_, B>, PoolAcquireError> {
        let mut idle = self.idle.lock().map_err(|_| PoolAcquireError::Poisoned)?;
        if let Some(slot) = idle.pop() {
            return Ok(RuntimeLease {
                pool: self,
                slot: Some(slot),
                replace_on_drop: false,
            });
        }
        drop(idle);

        if let Some(slot) = self.try_recover_lost_slot() {
            return Ok(RuntimeLease {
                pool: self,
                slot: Some(slot),
                replace_on_drop: false,
            });
        }

        let mut idle = self.idle.lock().map_err(|_| PoolAcquireError::Poisoned)?;
        if let Some(slot) = idle.pop() {
            return Ok(RuntimeLease {
                pool: self,
                slot: Some(slot),
                replace_on_drop: false,
            });
        }
        if self.live_slots.load(Ordering::Acquire) == 0 {
            return Err(PoolAcquireError::Exhausted);
        }

        // Fast-path admission bound when all slots are busy.
        let prev_waiting = self.waiting.fetch_add(1, Ordering::AcqRel);
        let _wait_guard = WaitingGuard(&self.waiting);
        if prev_waiting >= self.max_queued {
            return Err(PoolAcquireError::QueueFull);
        }

        let deadline = Instant::now() + timeout;
        loop {
            if let Some(slot) = idle.pop() {
                return Ok(RuntimeLease {
                    pool: self,
                    slot: Some(slot),
                    replace_on_drop: false,
                });
            }
            if self.live_slots.load(Ordering::Acquire) == 0 {
                return Err(PoolAcquireError::Exhausted);
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(PoolAcquireError::Timeout);
            }
            let (guard, wait_res) = self
                .available
                .wait_timeout(idle, deadline.saturating_duration_since(now))
                .map_err(|_| PoolAcquireError::Poisoned)?;
            idle = guard;
            if idle.is_empty() && wait_res.timed_out() {
                return Err(PoolAcquireError::Timeout);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::CandleBertEmbeddingProvider;
    use crate::reranker::CandleCrossEncoderReranker;
    use crate::runtime::ScriptedLlamaBackend;

    #[test]
    fn shared_resources_are_send_and_sync() {
        fn assert_shared<T: Send + Sync>() {}

        assert_shared::<MindfallStore>();
        assert_shared::<CandleBertEmbeddingProvider>();
        assert_shared::<CandleCrossEncoderReranker>();
        assert_shared::<TurnIdAllocator>();
        assert_shared::<ServiceResources>();
        assert_shared::<ConcurrencySemaphore>();
        assert_shared::<ConversationGate>();
        assert_shared::<Mutex<TurnLedger>>();
        assert_shared::<Mutex<MongrelKvPageSession>>();
        assert_shared::<AsyncPageCompileScheduler>();
        assert_shared::<RuntimePool<ScriptedLlamaBackend>>();
    }

    #[test]
    fn turn_id_allocator_is_unique_across_instances_and_threads() {
        let a1 = Arc::new(TurnIdAllocator::new());
        let a2 = Arc::new(TurnIdAllocator::new());
        assert_ne!(a1.instance_id(), a2.instance_id());

        let mut handles = Vec::new();
        for _ in 0..8 {
            let alloc = Arc::clone(&a1);
            handles.push(std::thread::spawn(move || {
                (0..64)
                    .map(|_| alloc.next_turn_id("mcp").expect("next_turn_id"))
                    .collect::<Vec<_>>()
            }));
        }
        let mut seen = HashSet::new();
        for h in handles {
            for id in h.join().expect("thread join") {
                assert!(seen.insert(id), "duplicate turn_id allocated");
            }
        }
        assert_eq!(seen.len(), 512);
    }

    #[test]
    fn scoped_session_key_isolates_tenant_and_repo_scope() {
        let k1 = ScopedSessionKey {
            principal: "alice".into(),
            tenant_id: 1,
            repo_scope: "1".into(),
            conversation_id: "conv-1".into(),
        };
        let k2 = ScopedSessionKey {
            principal: "alice".into(),
            tenant_id: 2,
            repo_scope: "1".into(),
            conversation_id: "conv-1".into(),
        };
        let k3 = ScopedSessionKey {
            principal: "alice".into(),
            tenant_id: 1,
            repo_scope: "1,2".into(),
            conversation_id: "conv-1".into(),
        };
        assert_ne!(k1.to_session_key(), k2.to_session_key());
        assert_ne!(k1.to_session_key(), k3.to_session_key());
        assert_ne!(
            k1.scoped_backend_conversation_id(),
            k2.scoped_backend_conversation_id()
        );
    }
}
