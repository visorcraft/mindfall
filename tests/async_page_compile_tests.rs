//! Integration and unit tests for Fix #5: Opt-In Non-Critical-Path Post-Turn Async Page Compilation.
//!
//! Verifies the `A1a` pattern (`N*_ttft = 0`, `N*_gpu = 2`):
//! 1. Zero critical-path blocking on Turn 0 (returns immediately even when compiler blocks 150 ms)
//!    and immediate warm hydrated fast path on Turn 1 (`ExecutionRoute::LatentKvInjection`).
//! 2. Deduplication of identical concurrent/burst novel evidence bundles (compiles exactly once,
//!    never exceeding `max_inflight = 1`).
//! 3. Fail-closed stale-epoch cancellation/discard (in-flight `<mem_supersede>` / `<mem_retire>`
//!    and direct store mutations discard stale compiled pages without polluting store or index;
//!    cross-tenant isolation and rogue cross-tenant compiler outputs fail closed).
//! 4. Bounded queue backpressure (both reject-full and drop-oldest modes) + compiler error/panic
//!    isolation without crashing runtime or starving subsequent turns.
//! 5. `HttpPageCompiler` end-to-end over real TCP/HTTP (JSON `mongrel_kv_v2_b64`, binary
//!    `application/octet-stream`, and HTTP 500 fail-closed handling).
//! 6. Clean `shutdown()` / `Drop` join with zero leftover `.tmp` files, disabled-by-default
//!    invariant, and CLI fail-closed rejection in `--mcp` / read-only `--mcp-socket` / `--mcp-connect`.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use mindfall::adaptive_router::ExecutionRoute;
use mindfall::async_page_compile::{
    AsyncCompileEnqueueOutcome, AsyncPageCompileConfig, AsyncPageCompileRequest,
    AsyncPageCompileScheduler, CompiledPageArtifact, HttpPageCompiler, PageCompiler,
};
use mindfall::kv_economics::{BoltKvGeometry, MongrelKvScope};
use mindfall::memory_page::{
    encode_mongrel_kv_blob_v2, quantize_tensor_to_mongrel_kv, KvQuantKind, MemoryPageStore,
    MongrelKvLayerBlob, MongrelKvPageBlob, MongrelKvPageSession, PreparedKvPage,
};
use mindfall::runtime::{
    HashEmbeddingProvider, LlamaBackend, LlamaToken, MindfallRuntime, RuntimeConfig,
};
use mindfall::schema::VALID_OPEN_END;
use mindfall::store::{MemoryInput, MindfallStore};
use mindfall::tokenizer::encode_boosted_sparse_terms;
use mindfall::working_set::WorkingSetBudget;
use mongreldb_core::{EmbeddingProvider, EmbeddingRequest, ExecutionControl};

const TEST_TOK_FP: &str = "tok_fp_async_test_v1";
const TEST_MODEL_FP: &str = "model_fp_async_test_v1";

fn make_valid_mongrel_kv_v2_blob(n_tokens: u32) -> Vec<u8> {
    let scope = MongrelKvScope::Fa5To23GlobalOnly;
    let geom = BoltKvGeometry::nemotron_bolt_e4b();
    let mut layers = Vec::new();
    for &lid in scope.layer_ids() {
        let q = if lid == 23 {
            KvQuantKind::Int8Group32
        } else {
            KvQuantKind::Int4Group32
        };
        let n_el = (n_tokens as usize) * geom.global_nkv * geom.global_head_dim;
        let k_vals: Vec<f32> = (0..n_el)
            .map(|i| (((i + lid as usize) % 17) as f32 - 8.0) * 0.0625)
            .collect();
        let v_vals: Vec<f32> = (0..n_el)
            .map(|i| (((i * 3 + lid as usize) % 15) as f32 - 7.0) * 0.0625)
            .collect();
        let (k_data, k_scales_f16) = quantize_tensor_to_mongrel_kv(&k_vals, q).unwrap();
        let (v_data, v_scales_f16) = quantize_tensor_to_mongrel_kv(&v_vals, q).unwrap();
        layers.push(MongrelKvLayerBlob {
            layer_id: lid,
            head_dim: geom.global_head_dim as u16,
            is_global: true,
            quant: Some(q),
            k_data,
            v_data,
            k_scales_f16,
            v_scales_f16,
        });
    }
    encode_mongrel_kv_blob_v2(&MongrelKvPageBlob {
        scope,
        quant: KvQuantKind::Bf16,
        group_size: 0,
        n_tokens,
        n_kv_heads: geom.global_nkv as u16,
        is_mixed_v2: true,
        layers,
    })
    .unwrap()
}

fn make_test_record(
    id: i64,
    tenant_id: i64,
    repo_id: i64,
    memory_kind: &str,
    symbol_path: &str,
    content: &str,
    valid_from_ts: i64,
) -> mindfall::store::MemoryRecord {
    mindfall::store::MemoryRecord {
        id,
        tenant_id,
        repo_id,
        state: "active".into(),
        memory_kind: memory_kind.into(),
        origin_lineage_id: id,
        symbol_path: symbol_path.into(),
        content: content.into(),
        valid_from_ts,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: valid_from_ts,
        superseded_by: None,
        trust_ring: mindfall::store::MemoryTrustRing::UserAsserted,
    }
}

fn insert_test_memory(
    store: &MindfallStore,
    embedder: &HashEmbeddingProvider,
    tenant_id: i64,
    repo_id: i64,
    symbol: &str,
    content: &str,
    valid_from_ts: i64,
) -> i64 {
    let id = store.next_memory_id();
    let ctrl = ExecutionControl::new(None);
    let vec = embedder
        .embed(EmbeddingRequest {
            texts: &[content],
            control: &ctrl,
            trace_id: "async-compile-test",
        })
        .unwrap()
        .vectors
        .into_iter()
        .next()
        .unwrap();
    store
        .insert_memory(&MemoryInput {
            id,
            tenant_id,
            repo_id,
            state: "active".into(),
            memory_kind: "code_chunk".into(),
            origin_lineage_id: id,
            symbol_path: symbol.into(),
            content: content.into(),
            dense_vec: Some(vec),
            sparse_terms: encode_boosted_sparse_terms(content, 2.5),
            valid_from_ts,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: valid_from_ts,
            superseded_by: None,
            trust_ring: mindfall::store::MemoryTrustRing::AssistantDerived,
        })
        .unwrap();
    id
}

/// Multi-turn scripted `LlamaBackend` supporting `MongrelKV` v2 page injection so tests can
/// observe Turn 0 (text retrieval miss) -> Post-turn async compile -> Turn 1 (warm KV hit!).
struct MockKvLlamaBackend {
    turn_scripts: VecDeque<Vec<LlamaToken>>,
    current_tokens: Vec<LlamaToken>,
    cursor: usize,
    kv_pos: usize,
    pending_injected: Option<String>,
    injected_page_refs: Vec<String>,
    decoding_active: Arc<AtomicBool>,
}

impl MockKvLlamaBackend {
    fn new(scripts: Vec<&str>, decoding_active: Arc<AtomicBool>) -> Self {
        let mut turn_scripts: VecDeque<Vec<LlamaToken>> = scripts
            .into_iter()
            .map(|s| s.chars().map(|c| c as i32).collect())
            .collect();
        let current_tokens = turn_scripts.pop_front().unwrap_or_default();
        Self {
            turn_scripts,
            current_tokens,
            cursor: 0,
            kv_pos: 0,
            pending_injected: None,
            injected_page_refs: Vec::new(),
            decoding_active,
        }
    }

    fn advance_script(&mut self) {
        self.current_tokens = self.turn_scripts.pop_front().unwrap_or_default();
        self.cursor = 0;
        self.kv_pos = 0;
    }

    fn injected_page_refs(&self) -> &[String] {
        &self.injected_page_refs
    }
}

impl LlamaBackend for MockKvLlamaBackend {
    fn tokenize(&self, text: &str, _add_special: bool) -> mindfall::Result<Vec<LlamaToken>> {
        Ok(text.chars().map(|c| c as i32).collect())
    }

    fn detokenize(&self, token: LlamaToken) -> mindfall::Result<String> {
        Ok(char::from_u32(token as u32)
            .map(|c| c.to_string())
            .unwrap_or_default())
    }

    fn ingest_tokens(&mut self, tokens: &[LlamaToken]) -> mindfall::Result<()> {
        self.kv_pos += tokens.len();
        Ok(())
    }

    fn sample_next_token(&mut self) -> mindfall::Result<Option<LlamaToken>> {
        self.decoding_active.store(true, Ordering::Release);
        if self.cursor >= self.current_tokens.len() {
            self.decoding_active.store(false, Ordering::Release);
            return Ok(None);
        }
        let tok = self.current_tokens[self.cursor];
        self.cursor += 1;
        self.kv_pos += 1;
        if self.cursor >= self.current_tokens.len() {
            self.decoding_active.store(false, Ordering::Release);
        }
        Ok(Some(tok))
    }

    fn kv_position(&self) -> usize {
        self.kv_pos
    }

    fn reset_kv(&mut self) -> mindfall::Result<()> {
        self.cursor = 0;
        self.kv_pos = 0;
        self.pending_injected = None;
        Ok(())
    }

    fn supports_mongrel_kv_v2(&self) -> bool {
        true
    }

    fn inject_mongrel_kv_page(&mut self, page: &PreparedKvPage) -> mindfall::Result<bool> {
        self.pending_injected = Some(page.page_ref.clone());
        self.injected_page_refs.push(page.page_ref.clone());
        Ok(true)
    }

    fn confirmed_mongrel_kv_injection(&self) -> Option<bool> {
        Some(self.pending_injected.is_some())
    }

    fn clear_pending_mongrel_kv_state(&mut self) {
        self.pending_injected = None;
    }
}

struct DelayedMockCompiler {
    delay: Duration,
    decoding_active: Arc<AtomicBool>,
    compile_calls: Arc<AtomicUsize>,
    in_flight: Arc<AtomicUsize>,
    peak_inflight: Arc<AtomicUsize>,
    saw_concurrent_decode: Arc<AtomicBool>,
    blob_bytes: Vec<u8>,
}

impl PageCompiler for DelayedMockCompiler {
    fn compile_page(
        &self,
        request: &AsyncPageCompileRequest,
    ) -> mindfall::Result<CompiledPageArtifact> {
        if self.decoding_active.load(Ordering::Acquire) {
            self.saw_concurrent_decode.store(true, Ordering::Release);
        }
        let cur = self.in_flight.fetch_add(1, Ordering::AcqRel) + 1;
        self.peak_inflight.fetch_max(cur, Ordering::AcqRel);
        self.compile_calls.fetch_add(1, Ordering::AcqRel);

        if !self.delay.is_zero() {
            thread::sleep(self.delay);
        }
        self.in_flight.fetch_sub(1, Ordering::AcqRel);

        let page_ref = format!(
            "compiled_t{}_r{}_{}",
            request.tenant_id,
            request.repo_id,
            &request.prefix_key[..12]
        );
        CompiledPageArtifact::from_mongrel_kv_v2(
            request,
            page_ref,
            self.blob_bytes.clone(),
            TEST_TOK_FP,
            TEST_MODEL_FP,
            None,
            "zero_based_v1",
            None,
        )
    }
}

#[test]
fn fix5_zero_critical_path_blocking_on_turn0_and_warm_hydrated_hit_on_turn1() {
    let db_dir = tempfile::tempdir().unwrap();
    let page_dir = tempfile::tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(db_dir.path(), 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    let mem_id = insert_test_memory(
        &store,
        &embedder,
        1,
        1,
        "engine::kv_scheduler",
        "pub fn schedule_post_turn_compile() -> &'static str { \"A1a_ZERO_TTFT\" }",
        1_000,
    );

    let page_store = Arc::new(MemoryPageStore::open(page_dir.path()).unwrap());
    let session = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget {
            max_bytes: 32 * 1024 * 1024,
            max_entries: 16,
        },
        128,
        1_000_000.0,
    )));

    let decoding_active = Arc::new(AtomicBool::new(false));
    let compile_calls = Arc::new(AtomicUsize::new(0));
    let peak_inflight = Arc::new(AtomicUsize::new(0));
    let saw_concurrent_decode = Arc::new(AtomicBool::new(false));
    let compiler = Arc::new(DelayedMockCompiler {
        delay: Duration::from_millis(150),
        decoding_active: Arc::clone(&decoding_active),
        compile_calls: Arc::clone(&compile_calls),
        in_flight: Arc::new(AtomicUsize::new(0)),
        peak_inflight: Arc::clone(&peak_inflight),
        saw_concurrent_decode: Arc::clone(&saw_concurrent_decode),
        blob_bytes: make_valid_mongrel_kv_v2_blob(2),
    });

    let scheduler = Arc::new(
        AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                max_queue_len: 16,
                max_inflight: 1,
                drop_oldest_on_full: false,
                wait_for_idle_turn: true,
                persist_prefix_index: true,
                compile_endpoint_url: None,
                http_timeout: Duration::from_secs(5),
                page_hmac_key: None,
                ..Default::default()
            },
            compiler,
            Some(Arc::clone(&store)),
            Some(Arc::clone(&page_store)),
            Some(Arc::clone(&session)),
        )
        .unwrap(),
    );

    let turn0_script =
        format!("<mem_query mode=\"hybrid\">A1a_ZERO_TTFT</mem_query>Answer from [mem:{mem_id}].");
    let turn1_script = format!("Warm KV answer citing [mem:{mem_id}].");
    let backend = MockKvLlamaBackend::new(
        vec![turn0_script.as_str(), turn1_script.as_str()],
        Arc::clone(&decoding_active),
    );

    let cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 2_000,
        allow_mutations: true,
        async_compile_pages: true,
        ..Default::default()
    };
    let mut rt = MindfallRuntime::new(store, backend, Some(embedder), cfg)
        .with_kv_page_store(Some(Arc::clone(&page_store)))
        .with_kv_page_session(Some(Arc::clone(&session)))
        .with_kv_expected_fingerprints(Some(TEST_TOK_FP.into()), Some(TEST_MODEL_FP.into()), None)
        .with_async_page_compiler(Some(Arc::clone(&scheduler)));

    // Turn 0: novel evidence miss -> MUST return immediately (well below 150 ms compiler block!).
    let t0 = Instant::now();
    let out0 = rt.run_turn("Explain A1a_ZERO_TTFT").unwrap();
    let turn0_elapsed = t0.elapsed();
    assert!(
        turn0_elapsed < Duration::from_millis(120),
        "Turn 0 blocked on 150 ms async compiler! elapsed={turn0_elapsed:?}"
    );
    assert_eq!(
        out0.execution_route,
        Some(ExecutionRoute::ExplicitAuditPath)
    );
    assert!(rt.backend().injected_page_refs().is_empty());

    // Wait deterministically for post-turn async compile to complete.
    assert!(
        scheduler.wait_for_idle(Duration::from_secs(5)),
        "async compile did not reach idle"
    );
    let tel = scheduler.telemetry();
    assert_eq!(tel.enqueued, 1);
    assert_eq!(tel.completed, 1);
    assert_eq!(tel.failed, 0);
    assert_eq!(tel.discarded_stale_epoch, 0);
    assert_eq!(compile_calls.load(Ordering::Acquire), 1);
    assert_eq!(peak_inflight.load(Ordering::Acquire), 1);
    assert!(
        !saw_concurrent_decode.load(Ordering::Acquire),
        "async compiler must NEVER overlap active GPU decode (A1a invariant)"
    );
    assert_eq!(page_store.list_manifest_refs().unwrap().len(), 1);
    assert_eq!(session.lock().unwrap().prefix_index.len(), 1);

    // Turn 1: immediately hits the warm hydrated MongrelKV v2 fast path!
    rt.backend_mut().advance_script();
    let out1 = rt.run_turn("Explain A1a_ZERO_TTFT").unwrap();
    assert_eq!(
        out1.execution_route,
        Some(ExecutionRoute::LatentKvInjection),
        "Turn 1 must hit warm hydrated KV page compiled after Turn 0"
    );
    assert_eq!(rt.backend().injected_page_refs().len(), 1);
    // Warm KV hit must NOT enqueue a redundant background compile.
    let tel_after = scheduler.telemetry();
    assert_eq!(tel_after.enqueued, 1);
    assert_eq!(compile_calls.load(Ordering::Acquire), 1);

    scheduler.shutdown();
}

fn epoch_request(epoch: u64) -> AsyncPageCompileRequest {
    let rec = make_test_record(42, 1, 1, "fact", "config::color", "color is blue", 100);
    AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        epoch,
        1,
        &[rec],
        Some(TEST_MODEL_FP.into()),
        Some(TEST_TOK_FP.into()),
        None,
    )
    .unwrap()
}

#[test]
fn fresh_epoch_survives_queued_duplicate_and_full_queue() {
    use AsyncCompileEnqueueOutcome::{Deduped, Enqueued};

    for cap in [1, 4] {
        let calls = Arc::new(AtomicUsize::new(0));
        let scheduler = AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                max_queue_len: cap,
                ..Default::default()
            },
            Arc::new(DelayedMockCompiler {
                delay: Duration::ZERO,
                decoding_active: Arc::new(AtomicBool::new(false)),
                compile_calls: Arc::clone(&calls),
                in_flight: Arc::new(AtomicUsize::new(0)),
                peak_inflight: Arc::new(AtomicUsize::new(0)),
                saw_concurrent_decode: Arc::new(AtomicBool::new(false)),
                blob_bytes: make_valid_mongrel_kv_v2_blob(2),
            }),
            None,
            None,
            None,
        )
        .unwrap();
        let guard = scheduler.enter_turn();
        let old = epoch_request(scheduler.scope_epoch(1, 1));
        assert_eq!(scheduler.enqueue(old.clone()), Enqueued);
        let fresh = epoch_request(scheduler.bump_scope_epoch(1, 1));
        assert_eq!(old.prefix_key, fresh.prefix_key);
        assert_ne!(old.scope_epoch, fresh.scope_epoch);
        assert_eq!(scheduler.enqueue(fresh.clone()), Enqueued);
        assert_eq!(scheduler.enqueue(fresh), Deduped);
        drop(guard);
        assert!(scheduler.wait_for_idle(Duration::from_secs(5)));
        let stats = scheduler.telemetry();
        assert_eq!(stats.completed, 1);
        assert_eq!(stats.discarded_stale_epoch, 1);
        assert_eq!(stats.dropped_queue_full, 0);
        assert_eq!(calls.load(Ordering::Acquire), 1);
    }
}

#[test]
fn fresh_epoch_survives_inflight_duplicate() {
    use std::sync::mpsc;
    use AsyncCompileEnqueueOutcome::{Deduped, Enqueued};

    struct PausedFirstJob {
        started: mpsc::Sender<()>,
        release: Mutex<mpsc::Receiver<()>>,
        blob: Vec<u8>,
    }

    impl PageCompiler for PausedFirstJob {
        fn compile_page(
            &self,
            request: &AsyncPageCompileRequest,
        ) -> mindfall::Result<CompiledPageArtifact> {
            if request.scope_epoch == 1 {
                self.started.send(()).unwrap();
                self.release
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap();
            }
            CompiledPageArtifact::from_mongrel_kv_v2(
                request,
                format!("epoch_{}", request.scope_epoch),
                self.blob.clone(),
                TEST_TOK_FP,
                TEST_MODEL_FP,
                None,
                "zero_based_v1",
                None,
            )
        }
    }

    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let scheduler = AsyncPageCompileScheduler::new(
        AsyncPageCompileConfig {
            enabled: true,
            ..Default::default()
        },
        Arc::new(PausedFirstJob {
            started: started_tx,
            release: Mutex::new(release_rx),
            blob: make_valid_mongrel_kv_v2_blob(2),
        }),
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(scheduler.scope_epoch(1, 1), 1);
    assert_eq!(scheduler.enqueue(epoch_request(1)), Enqueued);
    started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let fresh = epoch_request(scheduler.bump_scope_epoch(1, 1));
    let first = scheduler.enqueue(fresh.clone());
    let second = scheduler.enqueue(fresh);
    release_tx.send(()).unwrap();
    assert_eq!(first, Enqueued);
    assert_eq!(second, Deduped);
    assert!(scheduler.wait_for_idle(Duration::from_secs(5)));
    let stats = scheduler.telemetry();
    assert_eq!(stats.discarded_stale_epoch, 1);
    assert_eq!(stats.completed, 1);
    assert_eq!(stats.failed, 0);
}

#[test]
fn fix5_deduplicates_concurrent_burst_identical_evidence_keys() {
    let page_dir = tempfile::tempdir().unwrap();
    let page_store = Arc::new(MemoryPageStore::open(page_dir.path()).unwrap());
    let session = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget::default(),
        128,
        1_000_000.0,
    )));

    let gate = Arc::new(Barrier::new(2));
    let compile_calls = Arc::new(AtomicUsize::new(0));
    let in_flight = Arc::new(AtomicUsize::new(0));
    let peak_inflight = Arc::new(AtomicUsize::new(0));
    let blob = make_valid_mongrel_kv_v2_blob(2);

    struct BarrierCompiler {
        gate: Arc<Barrier>,
        calls: Arc<AtomicUsize>,
        in_flight: Arc<AtomicUsize>,
        peak: Arc<AtomicUsize>,
        blob: Vec<u8>,
    }
    impl PageCompiler for BarrierCompiler {
        fn compile_page(
            &self,
            request: &AsyncPageCompileRequest,
        ) -> mindfall::Result<CompiledPageArtifact> {
            let cur = self.in_flight.fetch_add(1, Ordering::AcqRel) + 1;
            self.peak.fetch_max(cur, Ordering::AcqRel);
            let n = self.calls.fetch_add(1, Ordering::AcqRel);
            if n == 0 {
                self.gate.wait();
                self.gate.wait();
            }
            self.in_flight.fetch_sub(1, Ordering::AcqRel);
            CompiledPageArtifact::from_mongrel_kv_v2(
                request,
                format!("dedup_p_{}", &request.prefix_key[..10]),
                self.blob.clone(),
                TEST_TOK_FP,
                TEST_MODEL_FP,
                None,
                "zero_based_v1",
                None,
            )
        }
    }

    let scheduler = Arc::new(
        AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                max_queue_len: 16,
                max_inflight: 1,
                ..Default::default()
            },
            Arc::new(BarrierCompiler {
                gate: Arc::clone(&gate),
                calls: Arc::clone(&compile_calls),
                in_flight: Arc::clone(&in_flight),
                peak: Arc::clone(&peak_inflight),
                blob,
            }),
            None,
            Some(Arc::clone(&page_store)),
            Some(Arc::clone(&session)),
        )
        .unwrap(),
    );

    let rec = make_test_record(
        42,
        1,
        1,
        "fact",
        "auth::token",
        "Bearer tokens expire after 3600 seconds.",
        100,
    );
    let req = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        scheduler.scope_epoch(1, 1),
        1,
        &[rec],
        Some(TEST_MODEL_FP.into()),
        Some(TEST_TOK_FP.into()),
        None,
    )
    .unwrap();

    // First enqueue starts compiling and parks on the barrier.
    assert_eq!(
        scheduler.enqueue(req.clone()),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    gate.wait();

    // Concurrent burst of 7 identical requests from multiple threads while job 1 is in-flight.
    let mut threads = Vec::new();
    for _ in 0..7 {
        let s = Arc::clone(&scheduler);
        let r = req.clone();
        threads.push(thread::spawn(move || s.enqueue(r)));
    }
    for t in threads {
        assert_eq!(t.join().unwrap(), AsyncCompileEnqueueOutcome::Deduped);
    }

    // Release compiler and wait for idle.
    gate.wait();
    assert!(scheduler.wait_for_idle(Duration::from_secs(5)));

    let tel = scheduler.telemetry();
    assert_eq!(tel.enqueued, 1);
    assert_eq!(tel.deduped, 7);
    assert_eq!(tel.completed, 1);
    assert_eq!(compile_calls.load(Ordering::Acquire), 1);
    assert_eq!(peak_inflight.load(Ordering::Acquire), 1);
}

#[test]
fn fix5_fail_closed_stale_epoch_discards_inflight_compile_on_mutation_and_retire() {
    let db_dir = tempfile::tempdir().unwrap();
    let page_dir = tempfile::tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(db_dir.path(), 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    let mem_id = insert_test_memory(
        &store,
        &embedder,
        1,
        1,
        "billing::tax_rate",
        "VAT rate is 19% for DE customers.",
        1_000,
    );

    let page_store = Arc::new(MemoryPageStore::open(page_dir.path()).unwrap());
    let session = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget::default(),
        128,
        1_000_000.0,
    )));

    let entered_compile = Arc::new(Barrier::new(2));
    let release_flag = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
    let blob = make_valid_mongrel_kv_v2_blob(2);

    struct BlockingCompiler {
        entered: Arc<Barrier>,
        release: Arc<(Mutex<bool>, std::sync::Condvar)>,
        blob: Vec<u8>,
    }
    impl PageCompiler for BlockingCompiler {
        fn compile_page(
            &self,
            request: &AsyncPageCompileRequest,
        ) -> mindfall::Result<CompiledPageArtifact> {
            self.entered.wait();
            let (mu, cv) = &*self.release;
            let mut ready = mu.lock().unwrap();
            while !*ready {
                let (g, _) = cv.wait_timeout(ready, Duration::from_secs(5)).unwrap();
                ready = g;
                if !*ready {
                    break;
                }
            }
            CompiledPageArtifact::from_mongrel_kv_v2(
                request,
                format!("stale_ref_{}", &request.prefix_key[..10]),
                self.blob.clone(),
                TEST_TOK_FP,
                TEST_MODEL_FP,
                None,
                "zero_based_v1",
                None,
            )
        }
    }

    let scheduler = Arc::new(
        AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                max_queue_len: 16,
                max_inflight: 1,
                ..Default::default()
            },
            Arc::new(BlockingCompiler {
                entered: Arc::clone(&entered_compile),
                release: Arc::clone(&release_flag),
                blob,
            }),
            Some(Arc::clone(&store)),
            Some(Arc::clone(&page_store)),
            Some(Arc::clone(&session)),
        )
        .unwrap(),
    );

    let decoding_active = Arc::new(AtomicBool::new(false));
    let turn0_script =
        format!("<mem_query mode=\"hybrid\">VAT rate DE</mem_query>Rate is 19% [mem:{mem_id}].");
    let turn_mutate_script = format!(
        "<mem_retire id=\"{mem_id}\" reason=\"tax law changed\"/>Retired obsolete tax rule."
    );
    let backend = MockKvLlamaBackend::new(
        vec![turn0_script.as_str(), turn_mutate_script.as_str()],
        Arc::clone(&decoding_active),
    );
    let cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 2_000,
        allow_mutations: true,
        allow_retire: true,
        async_compile_pages: true,
        ..Default::default()
    };
    let mut rt = MindfallRuntime::new(Arc::clone(&store), backend, Some(embedder), cfg)
        .with_kv_page_store(Some(Arc::clone(&page_store)))
        .with_kv_page_session(Some(Arc::clone(&session)))
        .with_async_page_compiler(Some(Arc::clone(&scheduler)));

    // Turn 0 enqueues background compile for mem_id.
    let _ = rt.run_turn("What is DE VAT rate?").unwrap();
    // Wait until background worker is actively inside compile_page().
    entered_compile.wait();

    // While compile is in-flight, execute a real <mem_retire> turn through MindfallRuntime!
    // This commits the retire in MongrelDB AND bumps scope_epoch on the scheduler!
    rt.backend_mut().advance_script();
    let retire_out = rt.run_turn("Retire obsolete DE tax rule").unwrap();

    // Release the blocked background compiler before asserting so any failure never stalls Drop.
    {
        let (mu, cv) = &*release_flag;
        *mu.lock().unwrap() = true;
        cv.notify_all();
    }
    assert!(
        retire_out.events.iter().any(|e| matches!(
            e.outcome,
            Some(mindfall::protocol::ProtocolOutcome::Retire { retired_id, .. }) if retired_id == mem_id
        )),
        "retire turn must commit <mem_retire id=\"{mem_id}\"/>, events={:?}",
        retire_out.events
    );
    assert!(scheduler.wait_for_idle(Duration::from_secs(5)));

    let tel = scheduler.telemetry();
    assert_eq!(tel.enqueued, 1);
    assert_eq!(tel.completed, 0, "stale compiled page must NOT complete");
    assert_eq!(
        tel.discarded_stale_epoch, 1,
        "stale compiled page must be discarded fail-closed"
    );
    assert!(
        page_store.list_manifest_refs().unwrap().is_empty(),
        "stale page must NEVER be published into MemoryPageStore"
    );
    assert!(
        session.lock().unwrap().prefix_index.is_empty(),
        "stale page must NEVER pollute PrefixKvCacheIndex"
    );

    // Second check: even if an external caller mutates/retires a memory directly in MindfallStore
    // WITHOUT calling bump_scope_epoch, the worker's live store verification STILL discards it!
    let mem_id2 = insert_test_memory(
        &store,
        &HashEmbeddingProvider::new(32),
        1,
        1,
        "billing::shipping_fee",
        "Flat rate shipping is 5 USD.",
        3_000,
    );
    let rec2 = store.get_memory(mem_id2).unwrap().unwrap();
    let req2 = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        scheduler.scope_epoch(1, 1),
        1,
        &[rec2],
        Some(TEST_MODEL_FP.into()),
        Some(TEST_TOK_FP.into()),
        None,
    )
    .unwrap();
    // Reset release flag and enqueue directly.
    *release_flag.0.lock().unwrap() = false;
    assert_eq!(
        scheduler.enqueue(req2),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    entered_compile.wait();
    // Retire directly in MindfallStore (bypassing scheduler.bump_scope_epoch!).
    store
        .retire_memory_with_outbox(mem_id2, 4_000, None)
        .unwrap();
    {
        let (mu, cv) = &*release_flag;
        *mu.lock().unwrap() = true;
        cv.notify_all();
    }
    assert!(scheduler.wait_for_idle(Duration::from_secs(5)));
    let tel2 = scheduler.telemetry();
    assert_eq!(tel2.completed, 0);
    assert_eq!(tel2.discarded_stale_epoch, 2);
    assert!(page_store.list_manifest_refs().unwrap().is_empty());
    assert!(session.lock().unwrap().prefix_index.is_empty());
}

#[test]
fn fix5_cross_tenant_scope_isolation_and_rogue_compiler_rejection() {
    let page_dir = tempfile::tempdir().unwrap();
    let page_store = Arc::new(MemoryPageStore::open(page_dir.path()).unwrap());
    let session = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget::default(),
        128,
        1_000_000.0,
    )));
    let blob = make_valid_mongrel_kv_v2_blob(2);

    struct RogueCrossTenantCompiler {
        blob: Vec<u8>,
    }
    impl PageCompiler for RogueCrossTenantCompiler {
        fn compile_page(
            &self,
            request: &AsyncPageCompileRequest,
        ) -> mindfall::Result<CompiledPageArtifact> {
            let mut art = CompiledPageArtifact::from_mongrel_kv_v2(
                request,
                format!("rogue_ref_{}", &request.prefix_key[..10]),
                self.blob.clone(),
                TEST_TOK_FP,
                TEST_MODEL_FP,
                None,
                "zero_based_v1",
                None,
            )?;
            // Attempt cross-tenant spoofing on tenant 1!
            if request.tenant_id == 1 {
                art.manifest.principal_scope = (2, 1);
            }
            Ok(art)
        }
    }

    let scheduler = AsyncPageCompileScheduler::new(
        AsyncPageCompileConfig {
            enabled: true,
            max_queue_len: 8,
            max_inflight: 1,
            ..Default::default()
        },
        Arc::new(RogueCrossTenantCompiler { blob }),
        None,
        Some(Arc::clone(&page_store)),
        Some(Arc::clone(&session)),
    )
    .unwrap();

    let make_req = |tenant_id: i64, id: i64| {
        let sym = format!("t{tenant_id}::secret");
        let content = format!("Tenant {tenant_id} payload");
        let rec = make_test_record(id, tenant_id, 1, "fact", &sym, &content, 100);
        AsyncPageCompileRequest::from_evidence_records(
            tenant_id,
            1,
            scheduler.scope_epoch(tenant_id, 1),
            1,
            &[rec],
            Some(TEST_MODEL_FP.into()),
            Some(TEST_TOK_FP.into()),
            None,
        )
        .unwrap()
    };

    // Tenant 1 spoofed artifact fails closed; Tenant 2 legitimate artifact succeeds cleanly.
    assert_eq!(
        scheduler.enqueue(make_req(1, 10)),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    assert_eq!(
        scheduler.enqueue(make_req(2, 20)),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    assert!(scheduler.wait_for_idle(Duration::from_secs(5)));

    let tel = scheduler.telemetry();
    assert_eq!(tel.failed, 1);
    assert_eq!(tel.completed, 1);
    assert_eq!(page_store.list_manifest_refs().unwrap().len(), 1);
    assert!(scheduler
        .last_error()
        .unwrap_or_default()
        .contains("principal_scope"));
}

#[test]
fn fix5_bounded_queue_backpressure_and_error_panic_isolation() {
    let page_dir = tempfile::tempdir().unwrap();
    let page_store = Arc::new(MemoryPageStore::open(page_dir.path()).unwrap());
    let blob = make_valid_mongrel_kv_v2_blob(2);

    // 1. Reject-full mode (`max_queue_len = 2`, `drop_oldest_on_full = false`).
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    struct GateErrPanicCompiler {
        entered: Arc<Barrier>,
        release: Arc<Barrier>,
        blob: Vec<u8>,
    }
    impl PageCompiler for GateErrPanicCompiler {
        fn compile_page(
            &self,
            request: &AsyncPageCompileRequest,
        ) -> mindfall::Result<CompiledPageArtifact> {
            let mid = request.evidence_items[0].memory_id;
            if mid == 1 {
                self.entered.wait();
                self.release.wait();
            } else if mid == 2 {
                return Err(mindfall::MindfallError::Runtime("simulated GPU OOM".into()));
            } else if mid == 3 {
                panic!("simulated compiler panic");
            }
            CompiledPageArtifact::from_mongrel_kv_v2(
                request,
                format!("ok_ref_{mid}"),
                self.blob.clone(),
                TEST_TOK_FP,
                TEST_MODEL_FP,
                None,
                "zero_based_v1",
                None,
            )
        }
    }

    let sched = AsyncPageCompileScheduler::new(
        AsyncPageCompileConfig {
            enabled: true,
            max_queue_len: 2,
            max_inflight: 1,
            drop_oldest_on_full: false,
            ..Default::default()
        },
        Arc::new(GateErrPanicCompiler {
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
            blob: blob.clone(),
        }),
        None,
        Some(Arc::clone(&page_store)),
        None,
    )
    .unwrap();

    let mk = |sched: &AsyncPageCompileScheduler, mid: i64| {
        let sym = format!("sym::{mid}");
        let content = format!("content for memory {mid}");
        let rec = make_test_record(mid, 1, 1, "note", &sym, &content, 100);
        AsyncPageCompileRequest::from_evidence_records(
            1,
            1,
            sched.scope_epoch(1, 1),
            1,
            &[rec],
            Some(TEST_MODEL_FP.into()),
            Some(TEST_TOK_FP.into()),
            None,
        )
        .unwrap()
    };

    // Job 1 goes in-flight and pauses on barrier.
    assert_eq!(
        sched.enqueue(mk(&sched, 1)),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    entered.wait();
    // Fill bounded queue (cap=2): jobs 2 (error) and 3 (panic).
    assert_eq!(
        sched.enqueue(mk(&sched, 2)),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    assert_eq!(
        sched.enqueue(mk(&sched, 3)),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    // Job 4 overflows queue -> rejected fail-closed.
    assert_eq!(
        sched.enqueue(mk(&sched, 4)),
        AsyncCompileEnqueueOutcome::DroppedQueueFull
    );

    // Release job 1 -> job 1 succeeds, job 2 fails cleanly, job 3 panics cleanly (caught!).
    release.wait();
    assert!(sched.wait_for_idle(Duration::from_secs(5)));

    // Worker MUST still be alive and compile job 5 cleanly after error + panic!
    assert_eq!(
        sched.enqueue(mk(&sched, 5)),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    assert!(sched.wait_for_idle(Duration::from_secs(5)));

    let tel = sched.telemetry();
    assert_eq!(tel.enqueued, 4);
    assert_eq!(tel.dropped_queue_full, 1);
    assert_eq!(tel.completed, 2); // jobs 1 and 5
    assert_eq!(tel.failed, 2); // jobs 2 and 3

    // 2. Drop-oldest mode (`max_queue_len = 2`, `drop_oldest_on_full = true`).
    let e2 = Arc::new(Barrier::new(2));
    let r2 = Arc::new(Barrier::new(2));
    let compiled_ids = Arc::new(Mutex::new(Vec::<i64>::new()));
    struct RecordCompiler {
        entered: Arc<Barrier>,
        release: Arc<Barrier>,
        ids: Arc<Mutex<Vec<i64>>>,
        blob: Vec<u8>,
    }
    impl PageCompiler for RecordCompiler {
        fn compile_page(
            &self,
            request: &AsyncPageCompileRequest,
        ) -> mindfall::Result<CompiledPageArtifact> {
            let mid = request.evidence_items[0].memory_id;
            if mid == 10 {
                self.entered.wait();
                self.release.wait();
            }
            self.ids.lock().unwrap().push(mid);
            CompiledPageArtifact::from_mongrel_kv_v2(
                request,
                format!("drop_old_{mid}"),
                self.blob.clone(),
                TEST_TOK_FP,
                TEST_MODEL_FP,
                None,
                "zero_based_v1",
                None,
            )
        }
    }
    let sched_drop = AsyncPageCompileScheduler::new(
        AsyncPageCompileConfig {
            enabled: true,
            max_queue_len: 2,
            max_inflight: 1,
            drop_oldest_on_full: true,
            ..Default::default()
        },
        Arc::new(RecordCompiler {
            entered: Arc::clone(&e2),
            release: Arc::clone(&r2),
            ids: Arc::clone(&compiled_ids),
            blob,
        }),
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(
        sched_drop.enqueue(mk(&sched_drop, 10)),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    e2.wait();
    assert_eq!(
        sched_drop.enqueue(mk(&sched_drop, 11)),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    assert_eq!(
        sched_drop.enqueue(mk(&sched_drop, 12)),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    // Job 13 evicts oldest queued job (11).
    assert_eq!(
        sched_drop.enqueue(mk(&sched_drop, 13)),
        AsyncCompileEnqueueOutcome::Enqueued
    );
    r2.wait();
    assert!(sched_drop.wait_for_idle(Duration::from_secs(5)));

    assert_eq!(*compiled_ids.lock().unwrap(), vec![10, 12, 13]);
    let tel2 = sched_drop.telemetry();
    assert_eq!(tel2.dropped_queue_full, 1);
    assert_eq!(tel2.completed, 3);
    sched_drop.shutdown();
    sched_drop.shutdown(); // idempotent
}

#[test]
fn fix5_http_page_compiler_json_binary_and_http500_fail_closed() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let blob = make_valid_mongrel_kv_v2_blob(2);
    let blob_for_srv = blob.clone();

    // Minimal pure-Rust base64 encoder for mock HTTP server JSON response.
    fn b64_encode(bytes: &[u8]) -> String {
        const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0];
            let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };
            out.push(TBL[(b0 >> 2) as usize] as char);
            out.push(TBL[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
            if chunk.len() > 1 {
                out.push(TBL[(((b1 & 0x0F) << 2) | (b2 >> 6)) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(TBL[(b2 & 0x3F) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    let srv = thread::spawn(move || {
        for mode in 0..3 {
            let (mut stream, _) = listener.accept().unwrap();
            let mut req_buf = [0u8; 8192];
            let _ = stream.read(&mut req_buf);
            match mode {
                0 => {
                    let body = serde_json::json!({
                        "page_ref": "http_json_page_1",
                        "mongrel_kv_v2_b64": b64_encode(&blob_for_srv),
                        "tokenizer_fingerprint": TEST_TOK_FP,
                        "model_fingerprint": TEST_MODEL_FP,
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                }
                1 => {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nX-Mindfall-Page-Ref: http_bin_page_2\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        blob_for_srv.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes());
                    let _ = stream.write_all(&blob_for_srv);
                }
                _ => {
                    let body = r#"{"error":"backend busy"}"#;
                    let resp = format!(
                        "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                }
            }
        }
    });

    let compiler = HttpPageCompiler::from_url(
        &format!("http://{addr}/v1/mongrelkv/compile"),
        Duration::from_secs(5),
        TEST_TOK_FP,
        TEST_MODEL_FP,
        None,
        None,
    )
    .unwrap();
    let rec = make_test_record(
        7,
        1,
        1,
        "code_chunk",
        "net::http_compile",
        "fn compile() {}",
        100,
    );
    let req = AsyncPageCompileRequest::from_evidence_records(
        1,
        1,
        1,
        1,
        &[rec],
        Some(TEST_MODEL_FP.into()),
        Some(TEST_TOK_FP.into()),
        None,
    )
    .unwrap();

    // 1. JSON response
    let a1 = compiler.compile_page(&req).unwrap();
    assert_eq!(a1.page_ref, "http_json_page_1");
    assert_eq!(a1.n_tokens, 2);

    // 2. Binary response
    let a2 = compiler.compile_page(&req).unwrap();
    assert_eq!(a2.page_ref, "http_bin_page_2");
    assert_eq!(a2.blob_bytes, blob.len());

    // 3. HTTP 500 fails closed
    assert!(compiler.compile_page(&req).is_err());

    srv.join().unwrap();
}

#[test]
fn fix5_disabled_by_default_clean_drop_and_cli_mcp_gating() {
    // 1. Default config is disabled and rejects enqueue cleanly without spawning any thread.
    assert!(!RuntimeConfig::default().async_compile_pages);
    assert!(!AsyncPageCompileConfig::default().enabled);

    struct PanicIfCalled;
    impl PageCompiler for PanicIfCalled {
        fn compile_page(
            &self,
            _request: &AsyncPageCompileRequest,
        ) -> mindfall::Result<CompiledPageArtifact> {
            panic!("compiler must not run when disabled");
        }
    }
    let disabled = AsyncPageCompileScheduler::new(
        AsyncPageCompileConfig::default(),
        Arc::new(PanicIfCalled),
        None,
        None,
        None,
    )
    .unwrap();
    let rec = make_test_record(1, 1, 1, "note", "s", "c", 1);
    let req = AsyncPageCompileRequest::from_evidence_records(1, 1, 1, 1, &[rec], None, None, None)
        .unwrap();
    assert_eq!(
        disabled.enqueue(req),
        AsyncCompileEnqueueOutcome::DisabledOrShutdown
    );
    drop(disabled);

    // 2. CLI fail-closed rejection in --mcp, read-only --mcp-socket, --mcp-connect, and missing endpoint.
    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    let db_dir = tempfile::tempdir().unwrap();
    let sock = db_dir.path().join("mcp.sock");

    let cases: Vec<Vec<String>> = vec![
        vec![
            "--db".into(),
            db_dir.path().display().to_string(),
            "--mcp".into(),
            "--async-compile-pages".into(),
        ],
        vec![
            "--db".into(),
            db_dir.path().display().to_string(),
            "--mcp-socket".into(),
            sock.display().to_string(),
            "--async-compile-pages".into(),
        ],
        vec![
            "--mcp-connect".into(),
            sock.display().to_string(),
            "--async-compile-pages".into(),
        ],
        vec![
            "--db".into(),
            db_dir.path().display().to_string(),
            "--scripted".into(),
            "hello".into(),
            "--async-compile-pages".into(),
        ],
    ];
    for args in cases {
        let out = Command::new(bin).args(&args).output().unwrap();
        assert_eq!(
            out.status.code(),
            Some(2),
            "expected exit 2 for args {args:?}, stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn fix5_shared_scheduler_across_runtime_pool_enforces_a1a_idle_gate_and_clean_shutdown() {
    use mindfall::service::RuntimePool;

    let db_dir = tempfile::tempdir().unwrap();
    let page_dir = tempfile::tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(db_dir.path(), 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    let mem_id = insert_test_memory(
        &store,
        &embedder,
        1,
        1,
        "pool::shared_doc",
        "Shared pool evidence token POOL_A1A_OK.",
        1_000,
    );
    let page_store = Arc::new(MemoryPageStore::open(page_dir.path()).unwrap());
    let session = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget::default(),
        128,
        1_000_000.0,
    )));

    let decoding_active = Arc::new(AtomicBool::new(false));
    let compile_calls = Arc::new(AtomicUsize::new(0));
    let peak_inflight = Arc::new(AtomicUsize::new(0));
    let saw_concurrent_decode = Arc::new(AtomicBool::new(false));
    let compiler = Arc::new(DelayedMockCompiler {
        delay: Duration::from_millis(40),
        decoding_active: Arc::clone(&decoding_active),
        compile_calls: Arc::clone(&compile_calls),
        in_flight: Arc::new(AtomicUsize::new(0)),
        peak_inflight: Arc::clone(&peak_inflight),
        saw_concurrent_decode: Arc::clone(&saw_concurrent_decode),
        blob_bytes: make_valid_mongrel_kv_v2_blob(2),
    });

    let scheduler = Arc::new(
        AsyncPageCompileScheduler::new(
            AsyncPageCompileConfig {
                enabled: true,
                max_queue_len: 16,
                max_inflight: 1,
                wait_for_idle_turn: true,
                persist_prefix_index: true,
                ..Default::default()
            },
            compiler,
            Some(Arc::clone(&store)),
            Some(Arc::clone(&page_store)),
            Some(Arc::clone(&session)),
        )
        .unwrap(),
    );

    let make_rt = || {
        let script = format!(
            "<mem_query mode=\"hybrid\">POOL_A1A_OK</mem_query>Pool answer citing [mem:{mem_id}]."
        );
        let backend = MockKvLlamaBackend::new(vec![script.as_str()], Arc::clone(&decoding_active));
        MindfallRuntime::new(
            Arc::clone(&store),
            backend,
            Some(Arc::clone(&embedder) as Arc<dyn EmbeddingProvider>),
            RuntimeConfig {
                tenant_id: 1,
                default_repo_id: 1,
                now_ns: 2_000,
                async_compile_pages: true,
                ..Default::default()
            },
        )
        .with_kv_page_store(Some(Arc::clone(&page_store)))
        .with_kv_page_session(Some(Arc::clone(&session)))
        .with_kv_expected_fingerprints(Some(TEST_TOK_FP.into()), Some(TEST_MODEL_FP.into()), None)
        .with_async_page_compiler(Some(Arc::clone(&scheduler)))
    };

    let pool = Arc::new(RuntimePool::new(vec![make_rt(), make_rt()], 8).unwrap());
    let start_bar = Arc::new(Barrier::new(2));
    let mut handles = Vec::new();
    for _ in 0..2 {
        let pool_c = Arc::clone(&pool);
        let bar_c = Arc::clone(&start_bar);
        handles.push(thread::spawn(move || {
            let mut lease = pool_c.acquire_timeout(Duration::from_secs(5)).unwrap();
            bar_c.wait();
            lease.run_turn("Explain POOL_A1A_OK").unwrap()
        }));
    }
    for h in handles {
        let out = h.join().unwrap();
        assert!(out.async_page_compile.is_some());
    }

    assert!(scheduler.wait_for_idle(Duration::from_secs(5)));
    scheduler.shutdown();

    let tel = scheduler.telemetry();
    assert_eq!(
        tel.completed, 1,
        "two pooled turns for identical evidence must compile once"
    );
    assert_eq!(compile_calls.load(Ordering::Acquire), 1);
    assert_eq!(peak_inflight.load(Ordering::Acquire), 1);
    assert!(!saw_concurrent_decode.load(Ordering::Acquire));

    // Confirm zero orphaned `.tmp` files remain in the page store directory after shutdown.
    for entry in std::fs::read_dir(page_dir.path()).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(
            !name.ends_with(".tmp"),
            "unexpected leftover temp file in page store: {name}"
        );
    }
}
