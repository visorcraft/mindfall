use std::sync::Arc;

use mindfall::protocol::{
    parse_control_span, MemoryControlOp, ProtocolContext, ProtocolExecutor, ProtocolOutcome,
};
use mindfall::reranker::{LexicalSymbolReranker, RerankCandidate, Reranker};
use mindfall::runtime::{
    HashEmbeddingProvider, MindfallRuntime, RuntimeConfig, ScriptedLlamaBackend,
};
use mindfall::schema::VALID_OPEN_END;
use mindfall::store::{MemoryInput, MindfallStore};
use mindfall::tokenizer::{encode_boosted_sparse_terms, extract_exact_symbols};
use tempfile::tempdir;

#[test]
fn extract_exact_symbols_captures_code_flags_paths_errors_and_versions() {
    let text = "In src/store.rs, MindfallStore::supersede_memory failed with ERR_LOCK_CONFLICT \
                under --drafter-k 3 on mongreldb-core 0.70.3 (commit 8fae1db9a).";
    let syms = extract_exact_symbols(text);
    assert!(syms.iter().any(|s| s == "src/store.rs"), "syms={syms:?}");
    assert!(
        syms.iter().any(|s| s == "MindfallStore::supersede_memory"),
        "syms={syms:?}"
    );
    assert!(
        syms.iter().any(|s| s == "ERR_LOCK_CONFLICT"),
        "syms={syms:?}"
    );
    assert!(syms.iter().any(|s| s == "--drafter-k"), "syms={syms:?}");
    assert!(syms.iter().any(|s| s == "0.70.3"), "syms={syms:?}");
    assert!(syms.iter().any(|s| s == "8fae1db9a"), "syms={syms:?}");
}

#[test]
fn lexical_symbol_reranker_promotes_exact_symbol_over_semantic_distractor() {
    let rr = LexicalSymbolReranker::default();
    let cands = vec![
        RerankCandidate {
            id: 1,
            symbol_path: "src/other.rs#chunk0".into(),
            content: "General retrieval discussion about filtering and vectors.".into(),
            base_score: 0.95,
        },
        RerankCandidate {
            id: 2,
            symbol_path: "src/engine.rs#chunk4".into(),
            content: "fn retrieve_filtered_with_ctx uses ExactVector rerank.".into(),
            base_score: 0.50,
        },
    ];
    let scores = rr
        .score(
            "Where is retrieve_filtered_with_ctx implemented?",
            &["retrieve_filtered_with_ctx".into(), "ExactVector".into()],
            &cands,
        )
        .unwrap();
    assert_eq!(scores.len(), 2);
    assert!(
        scores[1] > scores[0],
        "expected exact-symbol hit ({}) > distractor ({})",
        scores[1],
        scores[0]
    );
}

#[test]
fn mem_query_symbols_attr_stage2_rerank_and_parent_window_expansion() {
    let op = parse_control_span(
        "<mem_query mode=\"hybrid\" symbols=\"ExactVector,retrieve_filtered_with_ctx\" limit=\"2\">vector rerank</mem_query>",
    )
    .unwrap();
    let MemoryControlOp::Query(q) = op else {
        panic!("expected Query op");
    };
    assert_eq!(q.symbols, vec!["ExactVector", "retrieve_filtered_with_ctx"]);

    // Reject empty symbols attribute fail-closed.
    assert!(
        parse_control_span("<mem_query mode=\"hybrid\" symbols=\"  , \">test</mem_query>").is_err()
    );

    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 32).unwrap();
    let emb = Arc::new(HashEmbeddingProvider::new(32));

    // Insert 3 sibling chunks of the same file so parent-window expansion can stitch chunk0+chunk1+chunk2
    for (idx, body) in [
        "line 1: header setup for engine.rs",
        "line 2: fn retrieve_filtered_with_ctx handles ExactVector fusion",
        "line 3: footer post-processing after rerank",
    ]
    .iter()
    .enumerate()
    {
        let id = (idx + 1) as i64;
        let sym = format!("src/engine.rs#chunk{idx}");
        store
            .insert_memory(&MemoryInput {
                id,
                tenant_id: 1,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "code".into(),
                origin_lineage_id: id,
                symbol_path: sym.clone(),
                content: (*body).to_string(),
                dense_vec: Some(emb.embed_one(body)),
                sparse_terms: encode_boosted_sparse_terms(&format!("{sym} {body}"), 2.5),
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
                superseded_by: None,
            })
            .unwrap();
    }

    let exec = ProtocolExecutor::new(
        &store,
        Some(emb),
        ProtocolContext {
            expand_parent_window: true,
            ..Default::default()
        },
    )
    .with_reranker(Some(Arc::new(LexicalSymbolReranker::default())));

    let out = exec
        .execute_span(
            "<mem_query mode=\"hybrid\" symbols=\"retrieve_filtered_with_ctx,ExactVector\" limit=\"1\">rerank</mem_query>",
        )
        .unwrap();
    let ProtocolOutcome::Query { hits, .. } = out else {
        panic!("expected Query outcome");
    };
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, 2);
    // Parent window expanded chunk1 with chunk0 + chunk2!
    assert!(hits[0].content.contains("line 1: header setup"));
    assert!(hits[0].content.contains("retrieve_filtered_with_ctx"));
    assert!(hits[0].content.contains("line 3: footer post-processing"));
}

#[test]
fn write_time_dedup_and_collision_hint_work_fail_closed() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 32).unwrap();
    let emb = Arc::new(HashEmbeddingProvider::new(32));
    let exec = ProtocolExecutor::new(&store, Some(emb), ProtocolContext::default());

    // 1. First write succeeds with status="ok"
    let o1 = exec
        .execute_span(
            "<mem_write kind=\"note\" symbol=\"cfg::port\">listen_port is 8080</mem_write>",
        )
        .unwrap();
    let xml1 = o1.to_xml();
    assert!(xml1.contains("status=\"ok\""), "xml1={xml1}");
    assert!(!xml1.contains("collision_hint"), "xml1={xml1}");

    // 2. Identical repeat write deduplicates without inserting a duplicate row
    let o2 = exec
        .execute_span(
            "<mem_write kind=\"note\" symbol=\"cfg::port\">listen_port is 8080</mem_write>",
        )
        .unwrap();
    let xml2 = o2.to_xml();
    assert!(xml2.contains("status=\"dedup\""), "xml2={xml2}");
    assert!(xml2.contains("id=\"1\""), "xml2={xml2}");
    assert!(store.get_memory(2).unwrap().is_none());

    // 3. Conflicting content on same symbol emits collision_hint pointing to id=1
    let o3 = exec
        .execute_span(
            "<mem_write kind=\"note\" symbol=\"cfg::port\">listen_port is 49173</mem_write>",
        )
        .unwrap();
    let xml3 = o3.to_xml();
    assert!(xml3.contains("status=\"ok\""), "xml3={xml3}");
    assert!(
        xml3.contains(
            "collision_hint=\"existing_id=1; consider &lt;mem_supersede id=&quot;1&quot;&gt;\""
        ),
        "expected properly XML-escaped collision_hint in {xml3}"
    );
}

#[test]
fn speculative_prefetch_fuses_candidates_and_never_resurrects_superseded_memories() {
    let dir = tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path(), 32).unwrap());
    let emb = Arc::new(HashEmbeddingProvider::new(32));

    let target = "The canonical DFlash block length for Nemotron-3.5-Bolt-E4B is --drafter-k 3.";
    let distractor = "speculative decoding general overview without model parameters";
    for (id, sym, body) in [
        (1, "docs/tripi.md#chunk0", target),
        (2, "docs/overview.md#chunk0", distractor),
    ] {
        store
            .insert_memory(&MemoryInput {
                id,
                tenant_id: 1,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "note".into(),
                origin_lineage_id: id,
                symbol_path: sym.into(),
                content: body.into(),
                dense_vec: Some(emb.embed_one(body)),
                sparse_terms: encode_boosted_sparse_terms(body, 2.5),
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
                superseded_by: None,
            })
            .unwrap();
    }

    // 1. With prefetch disabled and a broad foreground query, distractor id=2 wins limit=1
    let script_q =
        "<mem_query mode=\"hybrid\" limit=\"1\">speculative decoding overview</mem_query> Done.";
    let mut rt_no_pf = MindfallRuntime::new(
        Arc::clone(&store),
        ScriptedLlamaBackend::from_script(script_q),
        Some(emb.clone() as Arc<dyn mongreldb_core::EmbeddingProvider>),
        RuntimeConfig {
            speculative_prefetch: false,
            ..Default::default()
        },
    )
    .with_reranker(Some(Arc::new(LexicalSymbolReranker::default())));
    let out_no_pf = rt_no_pf
        .run_turn("What is the DFlash --drafter-k 3 setting for Nemotron-3.5-Bolt-E4B?")
        .unwrap();
    assert!(out_no_pf.events[0].injected_xml.contains("[mem:2 "));

    // 2. Regression: supersede id=1 BEFORE querying in the same turn with prefetch enabled;
    //    superseded id=1 MUST NOT be resurrected!
    let script_sup = "<mem_supersede id=\"1\">Updated DFlash block length is --drafter-k 4.</mem_supersede><mem_query mode=\"hybrid\" limit=\"5\">DFlash drafter</mem_query> Done.";
    let mut rt_sup = MindfallRuntime::new(
        Arc::clone(&store),
        ScriptedLlamaBackend::from_script(script_sup),
        Some(emb),
        RuntimeConfig {
            speculative_prefetch: true,
            ..Default::default()
        },
    )
    .with_reranker(Some(Arc::new(LexicalSymbolReranker::default())));
    let out_sup = rt_sup
        .run_turn("DFlash --drafter-k 3 Nemotron-3.5-Bolt-E4B")
        .unwrap();
    assert_eq!(out_sup.events.len(), 2);
    let q_xml = &out_sup.events[1].injected_xml;
    assert!(
        !q_xml.contains("[mem:1 "),
        "superseded id=1 must NEVER be resurrected by speculative prefetch: {q_xml}"
    );
    assert!(
        q_xml.contains("--drafter-k 4"),
        "expected updated record in {q_xml}"
    );
}

#[test]
fn lexical_reranker_enforces_exact_symbol_boundaries_and_trailing_punct() {
    use mindfall::reranker::RerankCandidate;
    use mindfall::tokenizer::extract_exact_symbols;

    let syms = extract_exact_symbols("Check ExactVector. and foo_bar: and --port.");
    assert!(syms.contains(&"ExactVector".to_string()), "syms={syms:?}");
    assert!(syms.contains(&"foo_bar".to_string()), "syms={syms:?}");
    assert!(syms.contains(&"--port".to_string()), "syms={syms:?}");

    let rr = LexicalSymbolReranker::default();
    let cands = vec![
        RerankCandidate {
            id: 1,
            symbol_path: "src/a.rs".into(),
            content: "FooBarBackup uses --portfolio on port 1404".into(),
            base_score: 0.9,
        },
        RerankCandidate {
            id: 2,
            symbol_path: "src/b.rs".into(),
            content: "FooBar uses --port 404".into(),
            base_score: 0.5,
        },
    ];
    let scores = rr
        .score(
            "FooBar --port 404",
            &["FooBar".into(), "--port".into(), "404".into()],
            &cands,
        )
        .unwrap();
    assert!(
        scores[1] > scores[0] + 0.25,
        "exact boundary match must beat substring match: scores={scores:?}"
    );
}

#[test]
fn two_hop_low_confidence_hint_and_idle_consolidation_preserve_provenance() {
    let dir = tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path(), 32).unwrap());
    let emb = Arc::new(HashEmbeddingProvider::new(32));

    // Write 2 near-duplicate episodic notes + 1 distinct note
    for (id, sym, body) in [
        (
            1,
            "ops/cache",
            "TriPi NPU cache requires tripi-pack with TNPU0004 format",
        ),
        (
            2,
            "ops/cache",
            "TriPi NPU cache requires tripi-pack with TNPU0004 format and --npu-cache flag",
        ),
        (
            3,
            "ops/auth",
            "Argon2id password hashing is enforced for daemon principals",
        ),
    ] {
        store
            .insert_memory(&MemoryInput {
                id,
                tenant_id: 1,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "note".into(),
                origin_lineage_id: id,
                symbol_path: sym.into(),
                content: body.into(),
                dense_vec: Some(emb.embed_one(body)),
                sparse_terms: encode_boosted_sparse_terms(body, 2.5),
                valid_from_ts: 100 + id,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100 + id,
                superseded_by: None,
            })
            .unwrap();
    }

    // 2-hop low_confidence hint emitted when explicit symbol is absent and remaining_memory_ops >= 1
    let exec = ProtocolExecutor::new(
        &store,
        Some(emb.clone() as Arc<dyn mongreldb_core::EmbeddingProvider>),
        ProtocolContext {
            remaining_memory_ops: 2,
            ..Default::default()
        },
    );
    let q_out = exec
        .execute_span(
            "<mem_query mode=\"hybrid\" symbols=\"NonExistentSymbol99\">cache</mem_query>",
        )
        .unwrap();
    let q_xml = q_out.to_xml();
    assert!(
        q_xml.contains("low_confidence=\"true\""),
        "expected 2-hop low_confidence hint in {q_xml}"
    );

    // Idle consolidation clusters episodes 1 & 2 into one canonical summary, leaving episode 3 active
    let rep1 = store.consolidate_episodes(1, 1, 0.55, 2, 500).unwrap();
    assert_eq!(rep1.clusters_consolidated, 1);
    assert_eq!(rep1.episodes_superseded, 2);
    assert_eq!(rep1.canonical_ids.len(), 1);
    let canonical = store.get_memory(rep1.canonical_ids[0]).unwrap().unwrap();
    assert_eq!(canonical.memory_kind, "summary");
    assert!(canonical.content.starts_with("[consolidated_from:1,2]"));
    assert_eq!(store.get_memory(1).unwrap().unwrap().state, "superseded");
    assert_eq!(store.get_memory(2).unwrap().unwrap().state, "superseded");
    assert_eq!(store.get_memory(3).unwrap().unwrap().state, "active");

    // Re-running consolidation is idempotent
    let rep2 = store.consolidate_episodes(1, 1, 0.55, 2, 600).unwrap();
    assert_eq!(rep2.clusters_consolidated, 0);
}

#[test]
fn candle_cross_encoder_scores_real_minilm_checkpoint_when_present() {
    use mindfall::reranker::{CandleCrossEncoderReranker, RerankCandidate};
    let dir = std::path::Path::new("/tmp/mindfall_reranker/ms-marco-MiniLM-L-6-v2");
    if !dir.join("model.safetensors").is_file() {
        return;
    }
    let rr = CandleCrossEncoderReranker::from_dir(dir).expect("load real ms-marco-MiniLM-L-6-v2");
    let cands = vec![
        RerankCandidate {
            id: 1,
            symbol_path: "docs/unrelated.md".into(),
            content: "Banana bread baking recipe with cinnamon and walnuts at 350F.".into(),
            base_score: 0.9,
        },
        RerankCandidate {
            id: 2,
            symbol_path: "docs/tripi.md".into(),
            content:
                "Enable DFlash speculative decoding on Nemotron-3.5-Bolt-E4B with --drafter-k 3."
                    .into(),
            base_score: 0.4,
        },
    ];
    let scores = rr
        .score(
            "What flag enables DFlash speculative decoding?",
            &["--drafter-k".into()],
            &cands,
        )
        .unwrap();
    assert!(
        scores[1] > scores[0],
        "real MiniLM cross-encoder must rank relevant passage above distractor: scores={scores:?}"
    );
}
