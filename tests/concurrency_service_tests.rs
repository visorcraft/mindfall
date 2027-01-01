//! Phase 1–3 concurrency integration tests covering:
//! - Shared `ServiceResources` & service-wide `TurnIdAllocator` (zero ledger collisions
//!   under fixed-clock concurrent mutations across runtimes & MCP clients).
//! - Multi-client Unix domain socket MCP daemon (`--mcp-socket`) + thin stdio bridge
//!   (`--mcp-connect`): concurrent bridges, duplicate JSON-RPC IDs across clients,
//!   0600 permissions, symlink/non-socket/live-daemon refusal, stale-socket recovery,
//!   malformed-frame isolation, and inflight tool throttling.
//! - `RuntimePool` barrier-verified parallelism, queue overflow, timeout, and replacement factory.
//! - `ConversationGate` same-conversation serialization vs cross-scope parallelism.
//! - CLI fail-closed flag validation and black-box `--mcp-connect` bridge test.

use std::collections::HashSet;
use std::io::{BufRead, BufReader, Cursor, Write};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::time::Duration;

use mindfall::ledger::TurnLedger;
use mindfall::mcp::{McpServerConfig, MAX_MCP_LINE_BYTES};
use mindfall::mcp_transport::{
    connect_mcp_unix_bridge, spawn_mcp_unix_socket_server, McpSocketConfig,
};
use mindfall::runtime::{
    HashEmbeddingProvider, MindfallRuntime, RuntimeConfig, ScriptedLlamaBackend,
};
use mindfall::schema::VALID_OPEN_END;
use mindfall::service::{
    open_or_recover_turn_ledger, ConversationGate, PoolAcquireError, RuntimePool, ScopedSessionKey,
    ServiceResources, TurnIdAllocator,
};
use mindfall::store::{MemoryInput, MindfallStore, RepoRegistration};
use mindfall::tokenizer::encode_boosted_sparse_terms;
use mongreldb_core::EmbeddingProvider;
use serde_json::{json, Value};

#[test]
fn phase1_concurrent_runtimes_share_turn_ledger_with_zero_id_collisions_under_fixed_clock() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path(), 32).unwrap());
    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(HashEmbeddingProvider::new(32));
    let ledger = open_or_recover_turn_ledger(dir.path(), &store, None).unwrap();
    let turn_ids = Arc::new(TurnIdAllocator::new());

    // Fixed clock across 4 independent pooled runtimes — previously this would collide on
    // `rt-<pid>-1-<fixed_ts>` and fail TurnLedger::record_or_replay!
    let barrier = Arc::new(Barrier::new(4));
    let mut handles = Vec::new();
    for worker in 0..4usize {
        let store_c = Arc::clone(&store);
        let embedder_c = Arc::clone(&embedder);
        let ledger_c = Arc::clone(&ledger);
        let tids_c = Arc::clone(&turn_ids);
        let bar_c = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let script = format!(
                "<mem_write kind=\"fact\" symbol=\"worker::w{worker}\">recorded by worker {worker}</mem_write>Done worker {worker}."
            );
            let cfg = RuntimeConfig {
                tenant_id: 1,
                default_repo_id: 1,
                allow_mutations: true,
                now_ns: 1_700_000_000_000_000_000,
                ..Default::default()
            };
            let mut rt = MindfallRuntime::new(
                store_c,
                ScriptedLlamaBackend::from_script(&script),
                Some(embedder_c),
                cfg,
            )
            .with_turn_ledger(Some(ledger_c))
            .with_turn_id_allocator(Some(tids_c));

            bar_c.wait();
            rt.run_turn(&format!("Remember worker {worker} fact"))
                .expect("concurrent runtime mutation turn must succeed")
        }));
    }

    for h in handles {
        let out = h.join().expect("worker panicked");
        assert_eq!(out.events.len(), 1);
    }

    assert!(
        store.pending_outbox_receipts().unwrap().is_empty(),
        "no outbox receipts should remain unflushed after concurrent turns"
    );
    let (report, head_present) = TurnLedger::verify_existing_dir(dir.path(), None).unwrap();
    assert!(head_present);
    assert_eq!(report.entries_verified, 4);
}

#[test]
fn phase3_runtime_pool_barrier_parallelism_queue_bounds_and_replacement_factory() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path(), 16).unwrap());
    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(HashEmbeddingProvider::new(16));
    let factory_calls = Arc::new(AtomicUsize::new(0));

    let make_rt = {
        let store = Arc::clone(&store);
        let embedder = Arc::clone(&embedder);
        let factory_calls = Arc::clone(&factory_calls);
        move || {
            factory_calls.fetch_add(1, Ordering::AcqRel);
            Ok(MindfallRuntime::new(
                Arc::clone(&store),
                ScriptedLlamaBackend::from_script("ok"),
                Some(Arc::clone(&embedder)),
                RuntimeConfig::default(),
            ))
        }
    };

    let rt0 = make_rt().unwrap();
    let rt1 = make_rt().unwrap();
    assert_eq!(factory_calls.load(Ordering::Acquire), 2);
    let pool = Arc::new(
        RuntimePool::new(vec![rt0, rt1], 1)
            .unwrap()
            .with_replacement_factory(make_rt),
    );

    // 1. Two threads acquire simultaneously and meet at a barrier -> proves peak concurrency = 2.
    let bar = Arc::new(Barrier::new(2));
    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let mut ts = Vec::new();
    for i in 0..2 {
        let pool_c = Arc::clone(&pool);
        let bar_c = Arc::clone(&bar);
        let act_c = Arc::clone(&active);
        let peak_c = Arc::clone(&peak);
        ts.push(thread::spawn(move || {
            let mut lease = pool_c
                .acquire_timeout(Duration::from_secs(2))
                .expect("acquire slot");
            let cur = act_c.fetch_add(1, Ordering::AcqRel) + 1;
            peak_c.fetch_max(cur, Ordering::AcqRel);
            bar_c.wait();
            if i == 0 {
                // Trigger replacement factory on drop for slot 0!
                lease.mark_unhealthy();
            }
            act_c.fetch_sub(1, Ordering::AcqRel);
            drop(lease);
        }));
    }
    for t in ts {
        t.join().unwrap();
    }
    assert_eq!(peak.load(Ordering::Acquire), 2);
    assert_eq!(
        factory_calls.load(Ordering::Acquire),
        3,
        "mark_unhealthy() must invoke replacement factory without shrinking pool capacity"
    );

    // 2. Saturate both slots + 1 queued waiter => 4th caller gets immediate QueueFull,
    //    and short-timeout acquires fail cleanly with Timeout.
    let lease_a = pool.acquire_timeout(Duration::from_secs(1)).unwrap();
    let lease_b = pool.acquire_timeout(Duration::from_secs(1)).unwrap();
    let pool_wait = Arc::clone(&pool);
    let waiter = thread::spawn(move || pool_wait.acquire_timeout(Duration::from_secs(2)).err());
    let wait_deadline = std::time::Instant::now() + Duration::from_secs(2);
    while pool.waiting_count() == 0 {
        assert!(
            std::time::Instant::now() < wait_deadline,
            "waiter did not enter queue before deadline"
        );
        thread::sleep(Duration::from_millis(5));
    }
    let overflow = pool.acquire_timeout(Duration::from_secs(1)).err();
    assert_eq!(overflow, Some(PoolAcquireError::QueueFull));
    let rt_t = MindfallRuntime::new(
        Arc::clone(&store),
        ScriptedLlamaBackend::from_script("ok"),
        Some(Arc::clone(&embedder)),
        RuntimeConfig::default(),
    );
    let pool_to = RuntimePool::new(vec![rt_t], 1).unwrap();
    let hold_to = pool_to.acquire_timeout(Duration::from_secs(1)).unwrap();
    assert_eq!(
        pool_to.acquire_timeout(Duration::from_millis(50)).err(),
        Some(PoolAcquireError::Timeout)
    );
    drop(hold_to);
    drop(lease_a);
    assert_eq!(
        waiter.join().unwrap(),
        None,
        "waiter should acquire once lease_a drops"
    );
    drop(lease_b);
    // Pool remains fully usable after queue saturation & timeouts.
    assert!(pool.acquire_timeout(Duration::from_secs(1)).is_ok());
}

#[test]
fn phase3_runtime_pool_drops_unrecoverable_slot_when_factory_and_reset_both_fail() {
    struct AlwaysFailResetBackend;
    impl mindfall::runtime::LlamaBackend for AlwaysFailResetBackend {
        fn tokenize(&self, _: &str, _: bool) -> mindfall::Result<Vec<mindfall::LlamaToken>> {
            Ok(Vec::new())
        }
        fn detokenize(&self, _: mindfall::LlamaToken) -> mindfall::Result<String> {
            Ok(String::new())
        }
        fn ingest_tokens(&mut self, _: &[mindfall::LlamaToken]) -> mindfall::Result<()> {
            Ok(())
        }
        fn sample_next_token(&mut self) -> mindfall::Result<Option<mindfall::LlamaToken>> {
            Ok(None)
        }
        fn kv_position(&self) -> usize {
            0
        }
        fn reset_kv(&mut self) -> mindfall::Result<()> {
            Err(mindfall::MindfallError::Runtime("broken backend".into()))
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path(), 16).unwrap());
    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(HashEmbeddingProvider::new(16));
    let rt = MindfallRuntime::new(
        Arc::clone(&store),
        AlwaysFailResetBackend,
        Some(Arc::clone(&embedder)),
        RuntimeConfig::default(),
    );
    let pool = RuntimePool::new(vec![rt], 4)
        .unwrap()
        .with_replacement_factory(|| Err(mindfall::MindfallError::Runtime("factory down".into())));

    let mut lease = pool.acquire_timeout(Duration::from_secs(1)).unwrap();
    lease.mark_unhealthy();
    drop(lease);

    assert_eq!(
        pool.live_slots(),
        0,
        "broken slot must not be returned to idle pool"
    );
    assert_eq!(
        pool.acquire_timeout(Duration::from_millis(100)).err(),
        Some(PoolAcquireError::Exhausted)
    );
}

#[test]
fn phase3_conversation_gate_serializes_same_scope_and_parallelizes_distinct_scopes() {
    let gate = Arc::new(ConversationGate::new());
    let key_a = ScopedSessionKey {
        principal: "alice".into(),
        tenant_id: 1,
        repo_scope: "1".into(),
        conversation_id: "conv-1".into(),
    };
    let key_b_other_principal = ScopedSessionKey {
        principal: "bob".into(),
        tenant_id: 1,
        repo_scope: "1".into(),
        conversation_id: "conv-1".into(),
    };

    // Distinct principals sharing the same conversation_id overlap freely (barrier proves it!).
    let bar = Arc::new(Barrier::new(2));
    let g1 = Arc::clone(&gate);
    let g2 = Arc::clone(&gate);
    let b1 = Arc::clone(&bar);
    let b2 = Arc::clone(&bar);
    let ka = key_a.clone();
    let kb = key_b_other_principal.clone();
    let t1 = thread::spawn(move || {
        let _guard = g1
            .acquire_timeout(ka, Duration::from_secs(2))
            .unwrap()
            .unwrap();
        b1.wait();
    });
    let t2 = thread::spawn(move || {
        let _guard = g2
            .acquire_timeout(kb, Duration::from_secs(2))
            .unwrap()
            .unwrap();
        b2.wait();
    });
    t1.join().unwrap();
    t2.join().unwrap();

    // Exact same key serializes cleanly and respects timeout.
    let guard = gate
        .acquire_timeout(key_a.clone(), Duration::from_secs(1))
        .unwrap()
        .unwrap();
    assert!(gate.is_active(&key_a));
    let timed_out = gate
        .acquire_timeout(key_a.clone(), Duration::from_millis(80))
        .unwrap();
    assert!(timed_out.is_none());
    drop(guard);
    assert!(!gate.is_active(&key_a));
    assert!(gate
        .acquire_timeout(key_a, Duration::from_secs(1))
        .unwrap()
        .is_some());
}

#[cfg(unix)]
#[test]
fn phase2_unix_socket_mcp_concurrent_bridges_shared_ledger_and_duplicate_jsonrpc_ids() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let sock_path = dir.path().join("mindfall_mcp.sock");

    let store = Arc::new(MindfallStore::create(&db_dir, 32).unwrap());
    let hash_emb = Arc::new(HashEmbeddingProvider::new(32));
    let embedder: Arc<dyn EmbeddingProvider> = hash_emb.clone();
    store
        .register_repo(&RepoRegistration {
            tenant_id: 1,
            repo_id: Some(1),
            slug: "alpha".into(),
            display_name: None,
            root_path: None,
            languages: vec!["rust".into()],
            git_commit: None,
            now_ns: 1_000,
        })
        .unwrap();
    let seed_text = "fn verify_token(tok: &str) -> bool { !tok.is_empty() }";
    let seed_vec = hash_emb.embed_one(seed_text);
    store
        .insert_memory_batch(&[MemoryInput {
            id: 1,
            tenant_id: 1,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "code".into(),
            origin_lineage_id: 1,
            symbol_path: "auth::verify_token".into(),
            content: seed_text.into(),
            dense_vec: Some(seed_vec),
            sparse_terms: encode_boosted_sparse_terms(seed_text, 2.5),
            valid_from_ts: 1_000,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 1_000,
            superseded_by: None,
            trust_ring: Default::default(),
        }])
        .unwrap();

    let ledger = open_or_recover_turn_ledger(&db_dir, &store, None).unwrap();
    let resources = ServiceResources::new(Arc::clone(&store), Arc::clone(&embedder))
        .with_turn_ledger(Some(Arc::clone(&ledger)));
    let mcp_cfg = McpServerConfig {
        tenant_id: 1,
        default_repo_id: 1,
        allow_writes: true,
        allow_retire: false,
        now_ns: Some(2_000),
        guarded_supersede: false,
        ..Default::default()
    };
    let sock_cfg = McpSocketConfig {
        socket_path: sock_path.clone(),
        max_clients: 8,
        max_inflight_tools: 4,
    };
    let server = spawn_mcp_unix_socket_server(resources, mcp_cfg, sock_cfg).unwrap();

    // Verify socket permissions are strictly 0600!
    let mode = std::fs::symlink_metadata(&sock_path)
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600, "MCP Unix socket must be chmod 0600");

    // Connect 4 concurrent bridges using IDENTICAL JSON-RPC id=1, performing initialize,
    // mindfall_query, mindfall_explore, and mindfall_write concurrently!
    let barrier = Arc::new(Barrier::new(4));
    let mut handles = Vec::new();
    for client_idx in 0..4usize {
        let sp = sock_path.clone();
        let bar = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            bar.wait();
            let input = format!(
                "{}\n{}\n{}\n{}\n",
                json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}),
                json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mindfall_query","arguments":{"query":"verify_token"}}}),
                json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mindfall_explore","arguments":{"query":"verify_token"}}}),
                json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mindfall_write","arguments":{"kind":"fact","symbol":format!("client::c{client_idx}"),"content":format!("written via bridge {client_idx}")}}}),
            );
            let out_buf: Arc<Mutex<Vec<u8>>> = Arc::new(Mutex::new(Vec::new()));
            struct SharedVecWriter(Arc<Mutex<Vec<u8>>>);
            impl Write for SharedVecWriter {
                fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                    self.0.lock().unwrap().extend_from_slice(buf);
                    Ok(buf.len())
                }
                fn flush(&mut self) -> std::io::Result<()> {
                    Ok(())
                }
            }
            connect_mcp_unix_bridge(&sp, Cursor::new(input.into_bytes()), SharedVecWriter(Arc::clone(&out_buf)))
                .expect("bridge session must succeed");
            let raw = String::from_utf8(out_buf.lock().unwrap().clone()).unwrap();
            let frames: Vec<Value> = raw
                .lines()
                .map(|l| serde_json::from_str(l).expect("valid JSON-RPC frame"))
                .collect();
            assert_eq!(frames.len(), 4, "client {client_idx} expected 4 responses");
            assert_eq!(frames[0]["id"], json!(1));
            assert_eq!(frames[0]["result"]["serverInfo"]["name"], json!("mindfall"));
            assert!(
                frames[1]["result"]["content"][0]["text"]
                    .as_str()
                    .unwrap()
                    .contains("verify_token"),
                "query response missing hit: {}",
                frames[1]
            );
            assert_eq!(frames[2]["id"], json!(3));
            assert!(frames[2]["result"].get("isError").is_none());
            assert_eq!(frames[3]["id"], json!(4));
            assert!(
                frames[3]["result"].get("isError").is_none(),
                "concurrent write failed for client {client_idx}: {}",
                frames[3]
            );
        }));
    }

    for h in handles {
        h.join().expect("bridge client thread panicked");
    }

    // Verify all 4 concurrent writes landed with unique ledger identities & intact chain!
    assert!(store.pending_outbox_receipts().unwrap().is_empty());
    let (rep, head_ok) = TurnLedger::verify_existing_dir(&db_dir, None).unwrap();
    assert!(head_ok);
    assert_eq!(rep.entries_verified, 4);

    server.shutdown_and_join().unwrap();
    assert!(
        !sock_path.exists(),
        "clean daemon shutdown must unlink its owned Unix socket"
    );
}

#[cfg(unix)]
#[test]
fn phase2_unix_socket_security_refusals_stale_recovery_and_malformed_isolation() {
    use std::os::unix::net::UnixStream;

    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let store = Arc::new(MindfallStore::create(&db_dir, 16).unwrap());
    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(HashEmbeddingProvider::new(16));
    let resources = ServiceResources::new(Arc::clone(&store), Arc::clone(&embedder));

    // 1. Refuse non-socket regular file.
    let reg_file = dir.path().join("not_a_socket");
    std::fs::write(&reg_file, b"keep-me").unwrap();
    let err = spawn_mcp_unix_socket_server(
        resources.clone(),
        McpServerConfig::default(),
        McpSocketConfig::new(&reg_file),
    )
    .err()
    .expect("must refuse overwriting a regular file");
    assert!(err.to_string().contains("non-socket"), "err={err}");
    assert_eq!(std::fs::read(&reg_file).unwrap(), b"keep-me");

    // 2. Refuse symlink target.
    let link_path = dir.path().join("sym.sock");
    std::os::unix::fs::symlink(&reg_file, &link_path).unwrap();
    let err = spawn_mcp_unix_socket_server(
        resources.clone(),
        McpServerConfig::default(),
        McpSocketConfig::new(&link_path),
    )
    .err()
    .expect("must refuse binding over symlink");
    assert!(err.to_string().contains("symlink"), "err={err}");

    // 3. Live daemon refusal: second daemon on same socket path must fail closed!
    let sock_path = dir.path().join("live.sock");
    let server = spawn_mcp_unix_socket_server(
        resources.clone(),
        McpServerConfig::default(),
        McpSocketConfig {
            socket_path: sock_path.clone(),
            max_clients: 2,
            max_inflight_tools: 2,
        },
    )
    .unwrap();
    let dup_err = spawn_mcp_unix_socket_server(
        resources.clone(),
        McpServerConfig::default(),
        McpSocketConfig::new(&sock_path),
    )
    .err()
    .expect("second daemon on live socket must fail closed");
    assert!(
        dup_err.to_string().contains("already listening"),
        "dup_err={dup_err}"
    );

    // 4. Malformed JSON & oversized (>1 MiB) frame on client A must NOT disturb client B.
    let mut bad = UnixStream::connect(&sock_path).unwrap();
    bad.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    bad.write_all(b"{not-valid-json\n").unwrap();
    let big = vec![b'a'; MAX_MCP_LINE_BYTES + 32];
    bad.write_all(&big).unwrap();
    bad.write_all(b"\n").unwrap();
    bad.flush().unwrap();
    let mut bad_reader = BufReader::new(bad.try_clone().unwrap());
    let mut l1 = String::new();
    let mut l2 = String::new();
    bad_reader.read_line(&mut l1).unwrap();
    bad_reader.read_line(&mut l2).unwrap();
    let e1: Value = serde_json::from_str(&l1).unwrap();
    let e2: Value = serde_json::from_str(&l2).unwrap();
    assert_eq!(e1["error"]["code"], json!(-32700));
    assert_eq!(e2["error"]["code"], json!(-32600));

    // Sibling client B still gets clean ping & rejects unauthorized writes.
    let mut good = UnixStream::connect(&sock_path).unwrap();
    good.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    good.write_all(
        format!(
            "{}\n{}\n",
            json!({"jsonrpc":"2.0","id":7,"method":"ping"}),
            json!({"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"mindfall_write","arguments":{"kind":"fact","symbol":"x","content":"y"}}})
        )
        .as_bytes(),
    )
    .unwrap();
    good.flush().unwrap();
    let mut good_reader = BufReader::new(good.try_clone().unwrap());
    let mut g1 = String::new();
    let mut g2 = String::new();
    good_reader.read_line(&mut g1).unwrap();
    good_reader.read_line(&mut g2).unwrap();
    let vg1: Value = serde_json::from_str(&g1).unwrap();
    let vg2: Value = serde_json::from_str(&g2).unwrap();
    assert_eq!(vg1["id"], json!(7));
    assert_eq!(vg1["result"], json!({}));
    assert_eq!(vg2["result"]["isError"], json!(true));

    // 5. Third simultaneous client exceeds max_clients=2 and receives -32000 error frame.
    let third = UnixStream::connect(&sock_path).unwrap();
    third
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut third_reader = BufReader::new(third);
    let mut t_line = String::new();
    third_reader.read_line(&mut t_line).unwrap();
    let vt: Value = serde_json::from_str(&t_line).unwrap();
    assert_eq!(vt["error"]["code"], json!(-32000));

    drop(bad);
    drop(good);
    server.shutdown_and_join().unwrap();

    // 6. Stale unowned-listener socket recovery: create a bound socket, drop listener
    //    without removing file, then verify a fresh daemon cleanly replaces & binds it.
    let stale_sock = dir.path().join("stale.sock");
    {
        let _stale_listener = std::os::unix::net::UnixListener::bind(&stale_sock).unwrap();
    }
    assert!(stale_sock.exists());
    let recovered = spawn_mcp_unix_socket_server(
        resources,
        McpServerConfig::default(),
        McpSocketConfig::new(&stale_sock),
    )
    .expect("daemon must recover stale unowned-listener socket");
    recovered.shutdown_and_join().unwrap();
}

#[cfg(unix)]
#[test]
fn phase2_cli_mcp_connect_bridge_and_fail_closed_concurrency_flags() {
    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let sock_path = dir.path().join("cli.sock");

    // 1. Fail-closed CLI validation checks (exit code 2).
    let bad_cases: &[&[&str]] = &[
        &["--mcp-connect", "/tmp/x.sock", "--db", "/tmp/db"],
        &["--mcp-connect", "/tmp/x.sock", "--allow-writes"],
        &[
            "--mcp-connect",
            "/tmp/x.sock",
            "--max-concurrent-turns",
            "2",
        ],
        &["--mcp", "--mcp-socket", "/tmp/x.sock"],
        &[
            "--max-concurrent-turns",
            "2",
            "--llama-server",
            "127.0.0.1:8080",
        ],
        &[
            "--serve",
            "127.0.0.1:0",
            "--max-concurrent-turns",
            "2",
            "--scripted",
            "hi",
        ],
        &[
            "--serve",
            "127.0.0.1:0",
            "--max-concurrent-turns",
            "2",
            "--scripted",
            "hi",
            "--llama-server",
            "127.0.0.1:8080",
        ],
        &[
            "--serve",
            "127.0.0.1:0",
            "--max-concurrent-turns",
            "2",
            "--llama-server",
            "127.0.0.1:8080",
            "--kv-page",
            "/tmp/p.lat",
        ],
    ];
    for args in bad_cases {
        let out = Command::new(bin).args(*args).output().unwrap();
        assert_eq!(
            out.status.code(),
            Some(2),
            "expected exit 2 for args {args:?}, got {:?}, stderr={}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 2. Start in-process MCP socket server, then launch TWO real `mindfall_runtime --mcp-connect`
    //    subprocesses simultaneously and confirm both get clean pure-JSON-RPC responses on stdout
    //    without touching DB or embedder!
    let store = Arc::new(MindfallStore::create(&db_dir, 16).unwrap());
    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(HashEmbeddingProvider::new(16));
    let resources = ServiceResources::new(Arc::clone(&store), Arc::clone(&embedder));
    let server = spawn_mcp_unix_socket_server(
        resources,
        McpServerConfig::default(),
        McpSocketConfig::new(&sock_path),
    )
    .unwrap();

    let mut procs = Vec::new();
    for idx in 0..2 {
        let mut child = Command::new(bin)
            .args(["--mcp-connect", sock_path.to_str().unwrap()])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc":"2.0","id":10 + idx,"method":"ping"})
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc":"2.0","id":20 + idx,"method":"tools/list"})
        )
        .unwrap();
        drop(stdin);
        procs.push((idx, child));
    }

    let mut seen_ids = HashSet::new();
    for (idx, child) in procs {
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "bridge {idx} failed: stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).unwrap();
        let lines: Vec<Value> = stdout
            .lines()
            .map(|l| serde_json::from_str(l).expect("stdout must be pure JSON-RPC"))
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["id"], json!(10 + idx));
        assert_eq!(lines[1]["id"], json!(20 + idx));
        assert!(lines[1]["result"]["tools"].as_array().unwrap().len() >= 4);
        seen_ids.insert(10 + idx);
    }
    assert_eq!(seen_ids.len(), 2);
    server.shutdown_and_join().unwrap();
}

#[cfg(unix)]
#[test]
fn phase2_concurrent_socket_publication_pathname_removal_shutdown_and_daemon_first_disconnect() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let store = Arc::new(MindfallStore::create(&db_dir, 16).unwrap());
    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(HashEmbeddingProvider::new(16));
    let resources = ServiceResources::new(Arc::clone(&store), Arc::clone(&embedder));

    // 1. Concurrent socket publication race: 4 threads race to bind the same path;
    //    exactly ONE wins and 3 fail closed without clobbering the live listener!
    let race_sock = dir.path().join("race.sock");
    let start_bar = Arc::new(Barrier::new(4));
    let mut racers = Vec::new();
    for _ in 0..4 {
        let res = resources.clone();
        let sp = race_sock.clone();
        let bar = Arc::clone(&start_bar);
        racers.push(thread::spawn(move || {
            bar.wait();
            spawn_mcp_unix_socket_server(res, McpServerConfig::default(), McpSocketConfig::new(&sp))
        }));
    }
    let mut winners = Vec::new();
    let mut errs = 0usize;
    for r in racers {
        match r.join().unwrap() {
            Ok(h) => winners.push(h),
            Err(_) => errs += 1,
        }
    }
    assert_eq!(
        winners.len(),
        1,
        "exactly one concurrent daemon must win publication lock"
    );
    assert_eq!(errs, 3);
    let winner = winners.pop().unwrap();

    // 2. External pathname removal before shutdown_and_join must NOT deadlock!
    std::fs::remove_file(&race_sock).unwrap();
    let t0 = std::time::Instant::now();
    winner.shutdown_and_join().unwrap();
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "shutdown after external socket unlink must complete promptly"
    );

    // 3. Daemon-first disconnect while client stdin stays open: bridge must exit promptly!
    let disc_sock = dir.path().join("disc.sock");
    let server = spawn_mcp_unix_socket_server(
        resources,
        McpServerConfig::default(),
        McpSocketConfig::new(&disc_sock),
    )
    .unwrap();

    struct NeverEofStdin(Arc<(Mutex<bool>, std::sync::Condvar)>);
    impl std::io::Read for NeverEofStdin {
        fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
            let (lock, cv) = &*self.0;
            let mut done = lock.lock().unwrap();
            while !*done {
                done = cv.wait(done).unwrap();
            }
            Ok(0)
        }
    }
    let release_stdin = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
    let blocking_stdin = BufReader::new(NeverEofStdin(Arc::clone(&release_stdin)));
    let disc_sock_c = disc_sock.clone();
    let bridge_done = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
    let bridge_done_c = Arc::clone(&bridge_done);
    let bridge_thread = thread::spawn(move || {
        let mut sink = Vec::new();
        let res = connect_mcp_unix_bridge(&disc_sock_c, blocking_stdin, &mut sink);
        let (lock, cv) = &*bridge_done_c;
        *lock.lock().unwrap() = true;
        cv.notify_all();
        res
    });

    thread::sleep(Duration::from_millis(60));
    server.shutdown_and_join().unwrap();

    {
        let (lock, cv) = &*bridge_done;
        let mut done = lock.lock().unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !*done {
            let rem = deadline.saturating_duration_since(std::time::Instant::now());
            assert!(
                !rem.is_zero(),
                "bridge hung after daemon disconnected while stdin stayed open"
            );
            let (g, _) = cv.wait_timeout(done, rem).unwrap();
            done = g;
        }
    }
    bridge_thread.join().unwrap().unwrap();
    {
        let (lock, cv) = &*release_stdin;
        *lock.lock().unwrap() = true;
        cv.notify_all();
    }
}
