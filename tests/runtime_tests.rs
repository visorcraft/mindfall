use std::io::{Read as _, Write as _};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;

use mindfall::protocol::MemoryControlOp;
use mindfall::runtime::{
    HashEmbeddingProvider, MindfallRuntime, RuntimeConfig, ScriptedLlamaBackend, TriPiBackend,
    TriPiConfig, TriPiMode,
};
use mindfall::store::MindfallStore;
use tempfile::tempdir;

#[test]
fn runtime_intercepts_control_spans_mid_stream_and_injects_mem_results_into_kv_cache() {
    let dir = tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path(), 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));

    let script = concat!(
        "Recording timeout setting. ",
        "<mem_write kind=\"symbol\" symbol=\"src/cfg.rs::TIMEOUT\">timeout is 30s</mem_write>",
        " Checking stored value. ",
        "<mem_query mode=\"hybrid\">timeout</mem_query>",
        " Updating timeout. ",
        "<mem_supersede id=\"1\">timeout is 60s</mem_supersede>",
        " Verifying historical value. ",
        "<mem_query mode=\"as_of\" as_of=\"1000\">timeout</mem_query>",
        " Nothing else to store. ",
        "<mem_noop/>",
        " Done: timeout updated to 60s."
    );

    let backend = ScriptedLlamaBackend::from_script(script);
    let mut runtime = MindfallRuntime::new(
        Arc::clone(&store),
        backend,
        Some(embedder),
        RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 1_000,
            ..Default::default()
        },
    );

    let prompt = "Update the timeout memory.";
    let out = runtime.run_turn(prompt).unwrap();

    // All 5 memory operations intercepted mid-stream.
    assert_eq!(out.events.len(), 5);
    assert!(matches!(out.events[0].op, MemoryControlOp::Write(_)));
    assert!(matches!(out.events[1].op, MemoryControlOp::Query(_)));
    assert!(matches!(out.events[2].op, MemoryControlOp::Supersede(_)));
    assert!(matches!(out.events[3].op, MemoryControlOp::Query(_)));
    assert!(matches!(out.events[4].op, MemoryControlOp::Noop));

    // Verify <mem_result> payloads were injected straight into the active KV cache
    // (ingested[0] = prompt, ingested[1..=5] = the 5 <mem_result> blocks).
    let ingested = runtime.backend().ingested_texts();
    assert_eq!(ingested.len(), 6);
    assert_eq!(ingested[0], prompt);
    assert!(ingested[1].contains("<mem_result op=\"write\" status=\"ok\" id=\"1\""));
    assert!(ingested[2].contains("<mem_result op=\"query\" mode=\"hybrid\" count=\"1\">"));
    assert!(ingested[2].contains("[mem:1 "));
    assert!(ingested[2].contains("timeout is 30s"));
    assert!(ingested[3]
        .contains("<mem_result op=\"supersede\" status=\"ok\" old_id=\"1\" new_id=\"2\"/>"));
    assert!(ingested[4].contains("<mem_result op=\"query\" mode=\"as_of\""));
    assert!(ingested[5] == "<mem_result op=\"noop\" status=\"ok\"/>");

    // KV cache position matches prompt + generated tokens + injected result tokens.
    let expected_kv = out.tokens_generated + out.kv_tokens_ingested;
    assert_eq!(out.final_kv_position, expected_kv);

    // Final user-visible answer strips control spans cleanly.
    assert!(!out.final_answer.contains("<mem_write"));
    assert!(!out.final_answer.contains("<mem_query"));
    assert!(!out.final_answer.contains("<mem_supersede"));
    assert!(!out.final_answer.contains("<mem_noop"));
    assert!(out.final_answer.contains("Done: timeout updated to 60s."));

    // Underlying MongrelDB store reflects the persisted write + supersession.
    let m1 = store.get_memory(1).unwrap().unwrap();
    let m2 = store.get_memory(2).unwrap().unwrap();
    assert_eq!(m1.state, "superseded");
    assert_eq!(m1.superseded_by, Some(2));
    assert_eq!(m2.state, "active");
    assert_eq!(m2.content, "timeout is 60s");
}

#[test]
fn runtime_injects_structured_error_result_into_kv_cache_when_enabled() {
    let dir = tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path(), 16).unwrap());
    let script = "Trying bad supersede <mem_supersede id=\"9999\">nope</mem_supersede> recovered.";

    let backend = ScriptedLlamaBackend::from_script(script);
    let mut runtime = MindfallRuntime::new(
        store,
        backend,
        None,
        RuntimeConfig {
            inject_errors_into_kv: true,
            ..Default::default()
        },
    );

    let out = runtime.run_turn("test").unwrap();
    assert_eq!(out.events.len(), 1);
    assert!(out.events[0].outcome.is_none());
    assert!(out.events[0]
        .injected_xml
        .contains("<mem_result op=\"error\" code=\"not_found\""));
    assert!(out.final_answer.contains("recovered."));
}

#[test]
fn tripi_backend_cli_args_and_server_mid_stream_memory_loop() {
    // 1. Verify nemotron-bolt-e4b-accel-spec CLI flags (`--drafter`, `--drafter-k 3`, `--mmproj`).
    let mut cfg = TriPiConfig::nemotron_bolt_e4b_accel_spec(
        "/opt/tripi/build/tripi-cli",
        "/models/Mindfall-Bolt-E4B-Q4_K_M.gguf",
        "/models/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf",
        Some(PathBuf::from(
            "/models/Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf",
        )),
    );
    cfg.image_path = Some(PathBuf::from("/tmp/arch.png"));
    cfg.npu_cache_path = Some(PathBuf::from("/tmp/npu_cache"));
    let args = cfg.build_cli_args("Hello").unwrap();
    assert_eq!(cfg.profile.as_deref(), Some("nemotron-bolt-e4b-accel-spec"));
    assert!(args
        .windows(2)
        .any(|w| w == ["-m", "/models/Mindfall-Bolt-E4B-Q4_K_M.gguf"]));
    assert!(args.windows(2).any(|w| w
        == [
            "--drafter",
            "/models/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf"
        ]));
    assert!(args.windows(2).any(|w| w == ["--drafter-k", "3"]));
    assert!(args
        .windows(2)
        .any(|w| w == ["--mmproj", "/models/Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf"]));
    assert!(args.windows(2).any(|w| w == ["--image", "/tmp/arch.png"]));
    assert!(args
        .windows(2)
        .any(|w| w == ["--npu-cache", "/tmp/npu_cache"]));

    // 2. End-to-end TriPiBackend Server mode test with a local HTTP/1.1 mock tripi-server.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let received_prompts: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let prompts_srv = Arc::clone(&received_prompts);

    let srv = thread::spawn(move || {
        // Step 1: emit <mem_write> + trailing lookahead that MUST be discarded after interception.
        // Step 2: emit <mem_query> after seeing <mem_result op="write">.
        // Step 3: emit final grounded answer after seeing <mem_result op="query">.
        let replies = [
            "Saving <mem_write kind=\"note\" symbol=\"tripi.rs\">TriPi DFlash k=3 works</mem_write> UNUSED_TAIL",
            " Looking up <mem_query mode=\"hybrid\">DFlash</mem_query> UNUSED_TAIL_2",
            " Confirmed from [mem:1]: TriPi DFlash k=3 works.",
        ];
        for reply in replies {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = vec![0u8; 8192];
            let n = stream.read(&mut buf).unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            if let Some(idx) = req.find("\r\n\r\n") {
                let body: serde_json::Value = serde_json::from_str(&req[idx + 4..]).unwrap();
                if let Some(p) = body.get("prompt").and_then(|v| v.as_str()) {
                    prompts_srv.lock().unwrap().push(p.to_string());
                }
            }
            let resp_body = serde_json::json!({
                "choices": [{ "text": reply }]
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            stream.write_all(resp.as_bytes()).unwrap();
        }
    });

    let dir = tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path(), 32).unwrap());
    let embedder = Arc::new(HashEmbeddingProvider::new(32));
    let backend = TriPiBackend::new(TriPiConfig {
        mode: TriPiMode::Server {
            host: "127.0.0.1".into(),
            port,
            model_name: "nemotron-bolt-e4b".into(),
        },
        drafter_path: None,
        drafter_k: Some(3),
        mmproj_path: None,
        image_path: None,
        npu_cache_path: None,
        profile: Some("nemotron-bolt-e4b-accel-spec".into()),
        max_tokens_per_step: 128,
        extra_cli_args: Vec::new(),
    });

    let mut rt = MindfallRuntime::new(store, backend, Some(embedder), RuntimeConfig::default());
    let out = rt.run_turn("Test TriPi memory loop.").unwrap();
    srv.join().unwrap();

    assert_eq!(out.events.len(), 2);
    assert_eq!(rt.backend().step_count(), 3);
    assert!(out.final_answer.contains("Confirmed from [mem:1]"));
    assert!(!out.final_answer.contains("UNUSED_TAIL"));

    let prompts = received_prompts.lock().unwrap();
    assert_eq!(prompts.len(), 3);
    assert!(prompts[1].contains("<mem_result op=\"write\" status=\"ok\" id=\"1\""));
    assert!(!prompts[1].contains("UNUSED_TAIL"));
    assert!(prompts[2].contains("<mem_result op=\"query\" mode=\"hybrid\" count=\"1\">"));
    assert!(prompts[2].contains("TriPi DFlash k=3 works"));
}
