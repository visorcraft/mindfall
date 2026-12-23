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
                trust_ring: Default::default(),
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
    let xml = out.to_xml();
    let ProtocolOutcome::Query { hits, .. } = out else {
        panic!("expected Query outcome");
    };
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, 2);
    // Parent window attaches chunk0 + chunk2 as source-attributed neighbors!
    assert!(hits[0].content.contains("retrieve_filtered_with_ctx"));
    assert_eq!(hits[0].neighbors.len(), 2);
    assert!(xml.contains("line 1: header setup"));
    assert!(xml.contains("line 3: footer post-processing"));
    assert!(xml.contains("parent_of=\"2\""));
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
                trust_ring: Default::default(),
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
                trust_ring: Default::default(),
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
fn consolidate_episodes_preserves_unique_hard_literals_without_reembedding() {
    let dir = tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path(), 32).unwrap());
    let emb = Arc::new(HashEmbeddingProvider::new(32));

    let pairs: &[(&str, &str, &str)] = &[
        (
            "ops/port",
            "Gateway service listener bind configuration updated for port 8080 in cluster",
            "Gateway service listener bind configuration updated for port 9090 in cluster",
        ),
        (
            "ops/sha",
            "Hotfix release commit deployed for billing gateway issue a1b2c3d today",
            "Hotfix release commit deployed for billing gateway issue f9e8d7c today",
        ),
        (
            "ops/err",
            "Upstream RPC handler repeatedly crashed with fatal error ECONNREFUSED during sync",
            "Upstream RPC handler repeatedly crashed with fatal error ETIMEDOUT during sync",
        ),
        (
            "ops/ver",
            "Production worker runtime binary pinned to exact release version v1.2.3 here",
            "Production worker runtime binary pinned to exact release version v1.2.4 here",
        ),
        (
            "ops/path",
            "Primary daemon loads TLS certificate config strictly from /etc/app/prod.toml now",
            "Primary daemon loads TLS certificate config strictly from /etc/app/staging.toml now",
        ),
    ];

    let mut next_id = 1i64;
    for &(sym, body_a, body_b) in pairs {
        for body in [body_a, body_b] {
            store
                .insert_memory(&MemoryInput {
                    id: next_id,
                    tenant_id: 1,
                    repo_id: 1,
                    state: "active".into(),
                    memory_kind: "bug".into(),
                    origin_lineage_id: next_id,
                    symbol_path: sym.into(),
                    content: body.into(),
                    dense_vec: Some(emb.embed_one(body)),
                    sparse_terms: encode_boosted_sparse_terms(body, 2.5),
                    valid_from_ts: 100 + next_id,
                    valid_to_ts: VALID_OPEN_END,
                    ingested_at: 100 + next_id,
                    superseded_by: None,
                    trust_ring: Default::default(),
                })
                .unwrap();
            next_id += 1;
        }
    }

    // All 5 pairs differ only by a unique hard technical literal: zero episodes may be retired.
    let rep_pairs = store.consolidate_episodes(1, 1, 0.55, 2, 500).unwrap();
    assert_eq!(rep_pairs.clusters_consolidated, 0);
    assert_eq!(rep_pairs.episodes_superseded, 0);
    assert!(rep_pairs.episodes_preserved_for_unique_literals >= 5);
    for id in 1..next_id {
        assert_eq!(
            store.get_memory(id).unwrap().unwrap().state,
            "active",
            "episode {id} with unique literal was wrongly retired"
        );
    }

    // 3-episode cluster: two share identical literals (port=8080, v1.2.3); the third has unique port=9090.
    let base_id = next_id;
    let m_short = "Service restart note for gateway port=8080 on v1.2.3";
    let m_long =
        "Service restart note for gateway port=8080 on v1.2.3 after rolling deploy verified";
    let m_unique = "Service restart note for gateway port=9090 on v1.2.3 after rolling deploy";
    for (off, body) in [m_short, m_long, m_unique].into_iter().enumerate() {
        let id = base_id + off as i64;
        store
            .insert_memory(&MemoryInput {
                id,
                tenant_id: 1,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "note".into(),
                origin_lineage_id: id,
                symbol_path: "ops/mixed".into(),
                content: body.into(),
                dense_vec: Some(emb.embed_one(body)),
                sparse_terms: encode_boosted_sparse_terms(body, 2.5),
                valid_from_ts: 100 + id,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100 + id,
                superseded_by: None,
                trust_ring: Default::default(),
            })
            .unwrap();
    }

    let rep_mixed = store.consolidate_episodes(1, 1, 0.55, 2, 700).unwrap();
    assert_eq!(rep_mixed.clusters_consolidated, 1);
    assert_eq!(rep_mixed.episodes_superseded, 2);
    assert!(rep_mixed.episodes_preserved_for_unique_literals >= 1);

    let cid = rep_mixed.canonical_ids[0];
    let canonical = store.get_memory(cid).unwrap().unwrap();
    assert!(canonical.content.contains("port=8080"));
    assert!(canonical.content.contains("v1.2.3"));
    assert_eq!(
        store.get_memory(base_id).unwrap().unwrap().state,
        "superseded"
    );
    assert_eq!(
        store.get_memory(base_id + 1).unwrap().unwrap().state,
        "superseded"
    );
    assert_eq!(
        store.get_memory(base_id + 2).unwrap().unwrap().state,
        "active",
        "episode with unique port=9090 must stay active"
    );

    // Re-running consolidation is idempotent.
    let rep_idem = store.consolidate_episodes(1, 1, 0.55, 2, 800).unwrap();
    assert_eq!(rep_idem.clusters_consolidated, 0);

    // Ordinary uppercase prose words (ERROR/EVENT/ENABLE/EMAIL) must NOT trigger the errno guard.
    let w1 = store.next_memory_id();
    let w2 = store.next_memory_id();
    for (id, body) in [
        (
            w1,
            "Scheduler logged an uppercase ERROR notification during startup check now",
        ),
        (
            w2,
            "Scheduler logged an uppercase EVENT notification during startup check now",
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
                symbol_path: "ops/prose_upper".into(),
                content: body.into(),
                dense_vec: Some(emb.embed_one(body)),
                sparse_terms: encode_boosted_sparse_terms(body, 2.5),
                valid_from_ts: 100 + id,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100 + id,
                superseded_by: None,
                trust_ring: Default::default(),
            })
            .unwrap();
    }
    let rep_prose = store.consolidate_episodes(1, 1, 0.55, 2, 900).unwrap();
    assert_eq!(
        rep_prose.clusters_consolidated, 1,
        "ERROR vs EVENT must not be blocked as POSIX errno"
    );
    assert_eq!(rep_prose.episodes_superseded, 2);

    // Hex and port namespaces normalize across 0x-prefix and leading zeros so identical literals consolidate.
    let h1 = store.next_memory_id();
    let h2 = store.next_memory_id();
    for (id, body) in [
        (
            h1,
            "Kernel panic dump referenced address 0xdeadbeef on service port 00080 during boot",
        ),
        (
            h2,
            "Kernel panic dump referenced address deadbeef on service port 80 during boot",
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
                symbol_path: "ops/norm".into(),
                content: body.into(),
                dense_vec: Some(emb.embed_one(body)),
                sparse_terms: encode_boosted_sparse_terms(body, 2.5),
                valid_from_ts: 100 + id,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100 + id,
                superseded_by: None,
                trust_ring: Default::default(),
            })
            .unwrap();
    }
    let rep_norm = store.consolidate_episodes(1, 1, 0.55, 2, 1000).unwrap();
    assert_eq!(
        rep_norm.clusters_consolidated, 1,
        "0xdeadbeef/00080 vs deadbeef/80 must normalize into one namespace"
    );
    assert_eq!(rep_norm.episodes_superseded, 2);

    // Monotonic last_accessed_at under historical as_of replay in touch_memory_stats_batch.
    let stat_id = rep_norm.canonical_ids[0];
    store.touch_memory_stats_batch(&[stat_id], 5_000).unwrap();
    store.touch_memory_stats_batch(&[stat_id], 1_234).unwrap();
    let (count, last_ts, _util, _fb) = store.read_stats(stat_id).unwrap().expect("stats row");
    assert_eq!(count, 2);
    assert_eq!(
        last_ts, 5_000,
        "older as_of replay must not rewind last_accessed_at"
    );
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

#[test]
fn sprint1_opt_in_stage2_prefetch_invariance_and_exact_mode() {
    use mindfall::protocol::{MemQueryOp, QueryMode};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingReranker {
        calls: Arc<AtomicUsize>,
    }
    impl Reranker for CountingReranker {
        fn name(&self) -> &str {
            "counting-mock"
        }
        fn score(
            &self,
            _query: &str,
            _symbols: &[String],
            candidates: &[mindfall::reranker::RerankCandidate],
        ) -> mindfall::error::Result<Vec<f64>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(candidates.iter().map(|c| c.base_score + 0.5).collect())
        }
    }

    let tmp = tempdir().unwrap();
    let store = MindfallStore::create(tmp.path(), 32).unwrap();
    let emb = Arc::new(HashEmbeddingProvider::new(32));
    for (id, tenant, sym, body) in [
        (1, 1, "src/alpha.rs", "alpha_token shared context primary"),
        (2, 1, "src/beta.rs", "beta_token shared context secondary"),
        (3, 1, "src/stale.rs", "stale_token prefetched superseded"),
        (4, 2, "src/secret.rs", "cross_tenant_token secret tenant 2"),
    ] {
        store
            .insert_memory(&MemoryInput {
                id,
                tenant_id: tenant,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "code".into(),
                origin_lineage_id: id,
                symbol_path: sym.into(),
                content: body.into(),
                dense_vec: Some(emb.embed_one(body)),
                sparse_terms: encode_boosted_sparse_terms(body, 2.5),
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
                superseded_by: None,
                trust_ring: Default::default(),
            })
            .unwrap();
    }
    // Retire id=3 so it is stale
    store.retire_memory(3, 200).unwrap();

    // Collect RowIds for ids 2, 3 (stale), and 4 (tenant 2)
    let mut rids = Vec::new();
    for row in store
        .db()
        .rows_for(mindfall::schema::MEMORIES_TABLE, None)
        .unwrap()
    {
        if let Some(mongreldb_core::Value::Int64(id)) =
            row.columns.get(&mindfall::schema::mem_col::ID)
        {
            if matches!(id, 2..=4) {
                rids.push(row.row_id);
            }
        }
    }

    // 1. Ordinary query: absent vs ready prefetch produce IDENTICAL hits, stage2_used=false, prefetch_merged=0
    let exec_plain = ProtocolExecutor::new(
        &store,
        Some(emb.clone() as Arc<dyn mongreldb_core::EmbeddingProvider>),
        ProtocolContext::default(),
    );
    let q_ordinary = MemQueryOp {
        mode: QueryMode::Hybrid,
        repo: None,
        as_of: None,
        prefix: None,
        symbols: Vec::new(),
        limit: Some(5),
        query: "alpha_token shared context".into(),
    };
    let (out_absent, tr_absent) = exec_plain
        .execute_query_with_prefetched_row_ids_traced(&q_ordinary, &[])
        .unwrap();
    let (out_ready, tr_ready) = exec_plain
        .execute_query_with_prefetched_row_ids_traced(&q_ordinary, &rids)
        .unwrap();
    assert!(!tr_absent.stage2_used);
    assert!(!tr_ready.stage2_used);
    assert_eq!(tr_ready.prefetch_merged, 0);
    assert_eq!(out_absent.to_xml(), out_ready.to_xml());

    // 2. Explicit symbols activate Stage 2, reject stale (3) & cross-tenant (4) prefetched RowIds
    let q_sym = MemQueryOp {
        mode: QueryMode::Hybrid,
        repo: None,
        as_of: None,
        prefix: None,
        symbols: vec!["beta_token".into()],
        limit: Some(5),
        query: "shared context".into(),
    };
    let (out_sym, tr_sym) = exec_plain
        .execute_query_with_prefetched_row_ids_traced(&q_sym, &rids)
        .unwrap();
    assert!(tr_sym.stage2_used);
    let sym_xml = out_sym.to_xml();
    assert!(!sym_xml.contains("[mem:3 "), "stale prefetched row leaked");
    assert!(
        !sym_xml.contains("[mem:4 "),
        "cross-tenant prefetched row leaked"
    );

    // 3. Configured Reranker invokes scorer once; Exact mode never merges prefetched RowIds
    let calls = Arc::new(AtomicUsize::new(0));
    let exec_rr = ProtocolExecutor::new(
        &store,
        Some(emb.clone() as Arc<dyn mongreldb_core::EmbeddingProvider>),
        ProtocolContext::default(),
    )
    .with_reranker(Some(Arc::new(CountingReranker {
        calls: Arc::clone(&calls),
    })));
    let (_out_rr, tr_rr) = exec_rr
        .execute_query_with_prefetched_row_ids_traced(&q_ordinary, &rids)
        .unwrap();
    assert!(tr_rr.stage2_used);
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let q_exact = MemQueryOp {
        mode: QueryMode::Exact,
        repo: None,
        as_of: None,
        prefix: None,
        symbols: Vec::new(),
        limit: Some(5),
        query: "alpha_token".into(),
    };
    let (_out_ex, tr_ex) = exec_rr
        .execute_query_with_prefetched_row_ids_traced(&q_exact, &rids)
        .unwrap();
    assert_eq!(
        tr_ex.prefetch_merged, 0,
        "exact mode must never merge prefetched candidates"
    );
}

#[test]
fn sprint1_fresh_read_parity_source_attributed_parent_window_and_compact_evidence() {
    use mindfall::protocol::{format_match_centered_excerpt, EvidenceFormat};

    let tmp = tempdir().unwrap();
    let store = MindfallStore::create(tmp.path(), 32).unwrap();
    let emb = Arc::new(HashEmbeddingProvider::new(32));

    // Insert 3 adjacent chunks of the same file with an overlapping line, plus an out-of-window chunk
    for (id, sym, body, vf, vt) in [
        (
            10,
            "src/mod.rs#chunk0",
            "file: src/mod.rs (lines 1-3)\nfn helper_before() {}\nshared_boundary_line();",
            100,
            VALID_OPEN_END,
        ),
        (
            11,
            "src/mod.rs#chunk1",
            "file: src/mod.rs (lines 3-5)\nshared_boundary_line();\nfn target_exact_symbol_xyz() -> i64 { 42 }",
            100,
            VALID_OPEN_END,
        ),
        (
            12,
            "src/mod.rs#chunk2",
            "file: src/mod.rs (lines 5-7)\nfn target_exact_symbol_xyz() -> i64 { 42 }\nfn helper_after() {}",
            100,
            VALID_OPEN_END,
        ),
    ] {
        store
            .insert_memory(&MemoryInput {
                id,
                tenant_id: 1,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "code".into(),
                origin_lineage_id: id,
                symbol_path: sym.into(),
                content: body.into(),
                dense_vec: Some(emb.embed_one(body)),
                sparse_terms: encode_boosted_sparse_terms(body, 2.5),
                valid_from_ts: vf,
                valid_to_ts: vt,
                ingested_at: vf,
                superseded_by: None,
                trust_ring: Default::default(),
            })
            .unwrap();
    }

    // Fresh read parity: get_memories vs get_memories_by_row_ids + search_with_records
    let rows = store
        .db()
        .rows_for(mindfall::schema::MEMORIES_TABLE, None)
        .unwrap();
    let rids: Vec<mongreldb_core::RowId> = rows.iter().map(|r| r.row_id).collect();
    let by_id = store.get_memories(&[10, 11, 12, 999]).unwrap();
    let by_rid = store.get_memories_by_row_ids(&rids).unwrap();
    assert_eq!(by_id, by_rid);
    assert_eq!(by_id.len(), 3);

    // Source-attributed parent window: neighbors carry their own [mem:10] / [mem:12] IDs and dedup overlapping lines
    let exec_pw = ProtocolExecutor::new(
        &store,
        Some(emb.clone() as Arc<dyn mongreldb_core::EmbeddingProvider>),
        ProtocolContext {
            expand_parent_window: true,
            ..Default::default()
        },
    );
    let pw_out = exec_pw
        .execute_span("<mem_query mode=\"exact\" limit=\"1\">target_exact_symbol_xyz</mem_query>")
        .unwrap();
    let pw_xml = pw_out.to_xml();
    assert!(pw_xml.contains("[mem:11 "), "center hit missing: {pw_xml}");
    assert!(
        pw_xml.contains(
            "[mem:10 kind=\"context\" symbol=\"src/mod.rs#chunk0\" repo=\"1\" parent_of=\"11\"]"
        ),
        "prev neighbor must keep its own source ID: {pw_xml}"
    );
    assert!(
        pw_xml.contains(
            "[mem:12 kind=\"context\" symbol=\"src/mod.rs#chunk2\" repo=\"1\" parent_of=\"11\"]"
        ),
        "next neighbor must keep its own source ID: {pw_xml}"
    );
    // Overlapping shared_boundary_line should appear only once (in center chunk 11, deduplicated from chunk 10)
    assert_eq!(pw_xml.matches("shared_boundary_line();").count(), 1);

    // Match-centered compact evidence preserves file header, UTF-8, and target symbol
    let long_doc = format!(
        "file: src/big.rs (lines 1-100)\n{}\nfn target_exact_symbol_xyz() {{ /* café */ }}\n{}",
        (0..40)
            .map(|i| format!("let filler_before_{i} = {i};"))
            .collect::<Vec<_>>()
            .join("\n"),
        (0..40)
            .map(|i| format!("let filler_after_{i} = {i};"))
            .collect::<Vec<_>>()
            .join("\n")
    );
    let compact = format_match_centered_excerpt(
        &long_doc,
        "where is target_exact_symbol_xyz defined",
        &["target_exact_symbol_xyz".into()],
        40,
    );
    assert!(compact.starts_with("file: src/big.rs (lines 1-100)"));
    assert!(compact.contains("target_exact_symbol_xyz"));
    assert!(compact.len() < long_doc.len() / 2);

    // Unmatched query falls back deterministically to leading excerpt
    let fallback = format_match_centered_excerpt(&long_doc, "unrelated_zzz", &[], 30);
    assert!(fallback.contains("filler_before_0"));

    // Verify EvidenceFormat::MatchCentered wires cleanly through ProtocolContext
    let exec_compact = ProtocolExecutor::new(
        &store,
        Some(emb as Arc<dyn mongreldb_core::EmbeddingProvider>),
        ProtocolContext {
            evidence_format: EvidenceFormat::MatchCentered { max_tokens: 120 },
            ..Default::default()
        },
    );
    let c_out = exec_compact
        .execute_span("<mem_query mode=\"exact\" limit=\"1\">target_exact_symbol_xyz</mem_query>")
        .unwrap();
    assert!(c_out.to_xml().contains("target_exact_symbol_xyz"));
}

#[test]
fn sprint1_regression_matrix_candidate_limits_from_cells_fail_closed_and_as_of_reopen() {
    use mindfall::protocol::{MemQueryOp, QueryMode};
    use mindfall::schema::mem_col;
    use mindfall::store::MemoryRecord;
    use mongreldb_core::Value;

    // 1. MemoryRecord::from_cells fails closed when any scope/temporal field is masked/omitted
    let incomplete_cells = vec![
        (mem_col::ID, Value::Int64(1)),
        (mem_col::TENANT_ID, Value::Int64(1)),
        (mem_col::REPO_ID, Value::Int64(1)),
        (mem_col::STATE, Value::Bytes(b"active".to_vec())),
        // missing VALID_FROM_TS and VALID_TO_TS
    ];
    assert!(
        MemoryRecord::from_cells(&incomplete_cells).is_none(),
        "from_cells must fail closed when temporal fields are missing"
    );

    let tmp = tempdir().unwrap();
    let emb = Arc::new(HashEmbeddingProvider::new(32));
    {
        let store = MindfallStore::create(tmp.path(), 32).unwrap();
        for id in 1..=8 {
            let body = format!("shared_matrix_term item_{id}");
            store
                .insert_memory(&MemoryInput {
                    id,
                    tenant_id: 1,
                    repo_id: 1,
                    state: "active".into(),
                    memory_kind: "code".into(),
                    origin_lineage_id: id,
                    symbol_path: format!("src/f.rs#chunk{id}"),
                    content: body.clone(),
                    dense_vec: Some(emb.embed_one(&body)),
                    sparse_terms: encode_boosted_sparse_terms(&body, 2.5),
                    valid_from_ts: 1_000,
                    valid_to_ts: VALID_OPEN_END,
                    ingested_at: 1_000,
                    superseded_by: None,
                    trust_ring: Default::default(),
                })
                .unwrap();
        }
        // Supersede id=1 at ts=2_000 so old revision covers [1_000, 1_999] and new id=100 covers [2_000, i64::MAX]
        let new_body = "shared_matrix_term item_1_revised";
        store
            .supersede_memory(
                1,
                &MemoryInput {
                    id: 100,
                    tenant_id: 1,
                    repo_id: 1,
                    state: "active".into(),
                    memory_kind: "code".into(),
                    origin_lineage_id: 1,
                    symbol_path: "src/f.rs#chunk1".into(),
                    content: new_body.into(),
                    dense_vec: Some(emb.embed_one(new_body)),
                    sparse_terms: encode_boosted_sparse_terms(new_body, 2.5),
                    valid_from_ts: 2_000,
                    valid_to_ts: VALID_OPEN_END,
                    ingested_at: 2_000,
                    superseded_by: None,
                    trust_ring: Default::default(),
                },
                2_000,
            )
            .unwrap();
        store.flush_all().unwrap();
    }

    // 2. Reopen DB and verify candidate limits, prefix-scoped parent window, and inclusive as_of boundaries
    let store = Arc::new(MindfallStore::open(tmp.path()).unwrap());
    let exec = ProtocolExecutor::new(
        &store,
        Some(emb.clone() as Arc<dyn mongreldb_core::EmbeddingProvider>),
        ProtocolContext {
            expand_parent_window: true,
            ..Default::default()
        },
    );

    // Ordinary query with limit=2: stage1_candidates <= 2 and stage2_used == false
    let q_ord = MemQueryOp {
        mode: QueryMode::Hybrid,
        repo: None,
        as_of: None,
        prefix: None,
        symbols: Vec::new(),
        limit: Some(2),
        query: "shared_matrix_term".into(),
    };
    let (_out_ord, tr_ord) = exec
        .execute_query_with_prefetched_row_ids_traced(&q_ord, &[])
        .unwrap();
    assert!(!tr_ord.stage2_used);
    assert!(tr_ord.stage1_candidates <= 2);

    // Stage 2 active (explicit symbol): stage1_candidates expands beyond limit=2
    let q_s2 = MemQueryOp {
        mode: QueryMode::Hybrid,
        repo: None,
        as_of: None,
        prefix: None,
        symbols: vec!["item_1_revised".into()],
        limit: Some(2),
        query: "shared_matrix_term".into(),
    };
    let (_out_s2, tr_s2) = exec
        .execute_query_with_prefetched_row_ids_traced(&q_s2, &[])
        .unwrap();
    assert!(tr_s2.stage2_used);
    assert!(tr_s2.stage1_candidates > 2);

    // Prefix-scoped parent window: prefix="src/f.rs#chunk3" must NOT pull #chunk2 or #chunk4
    let q_pfx = MemQueryOp {
        mode: QueryMode::Exact,
        repo: None,
        as_of: None,
        prefix: Some("src/f.rs#chunk3".into()),
        symbols: Vec::new(),
        limit: Some(1),
        query: "item_3".into(),
    };
    let (out_pfx, _) = exec
        .execute_query_with_prefetched_row_ids_traced(&q_pfx, &[])
        .unwrap();
    let ProtocolOutcome::Query { hits, .. } = out_pfx else {
        panic!("expected query");
    };
    assert_eq!(hits.len(), 1);
    assert!(
        hits[0].neighbors.is_empty(),
        "prefix-scoped parent window must exclude out-of-prefix siblings"
    );

    // Inclusive as_of nanosecond boundary: ts=1_999 sees id=1 (not 100); ts=2_000 sees id=100 (not 1)
    let q_old = exec
        .execute_span("<mem_query mode=\"as_of\" as_of=\"1999\" limit=\"5\">item_1</mem_query>")
        .unwrap()
        .to_xml();
    assert!(q_old.contains("[mem:1 "));
    assert!(!q_old.contains("[mem:100 "));

    let q_new = exec
        .execute_span(
            "<mem_query mode=\"as_of\" as_of=\"2000\" limit=\"5\">item_1_revised</mem_query>",
        )
        .unwrap()
        .to_xml();
    assert!(q_new.contains("[mem:100 "));
    assert!(!q_new.contains("[mem:1 "));

    // Runtime-level prefetch invariance on ordinary query: speculative_prefetch=true vs false -> identical output
    let script = "<mem_query mode=\"hybrid\" limit=\"2\">shared_matrix_term</mem_query>Done.";
    let mut rt_off = MindfallRuntime::new(
        Arc::clone(&store),
        ScriptedLlamaBackend::from_script(script),
        Some(emb.clone() as Arc<dyn mongreldb_core::EmbeddingProvider>),
        RuntimeConfig {
            speculative_prefetch: false,
            ..Default::default()
        },
    );
    let mut rt_on = MindfallRuntime::new(
        Arc::clone(&store),
        ScriptedLlamaBackend::from_script(script),
        Some(emb as Arc<dyn mongreldb_core::EmbeddingProvider>),
        RuntimeConfig {
            speculative_prefetch: true,
            ..Default::default()
        },
    );
    let o_off = rt_off.run_turn("shared_matrix_term").unwrap();
    let o_on = rt_on.run_turn("shared_matrix_term").unwrap();
    assert_eq!(o_off.events[0].injected_xml, o_on.events[0].injected_xml);
}

#[test]
fn memory_stats_monotonic_last_accessed_and_unified_ema() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 16).unwrap();
    let emb = HashEmbeddingProvider::new(16);
    let id = store.next_memory_id();
    store
        .insert_memory(&MemoryInput {
            id,
            tenant_id: 1,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "note".into(),
            origin_lineage_id: id,
            symbol_path: "ops/ema".into(),
            content: "Unified EMA and monotonic timestamp check".into(),
            dense_vec: Some(emb.embed_one("Unified EMA")),
            sparse_terms: encode_boosted_sparse_terms("Unified EMA", 2.0),
            valid_from_ts: 1_000,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 1_000,
            superseded_by: None,
            trust_ring: Default::default(),
        })
        .unwrap();

    // First touch at 5_000 with no feedback -> access_count=1, last=5_000, utility=0.0, feedback=0.
    store.touch_memory_stats(id, 5_000, None).unwrap();
    let (c0, l0, u0, f0) = store.read_stats(id).unwrap().unwrap();
    assert_eq!((c0, l0, f0), (1, 5_000, 0));
    assert!((u0 - 0.0).abs() < 1e-12);

    // Out-of-order touch at 2_000 with first feedback 1.0:
    // - last_accessed_at MUST stay 5_000 (monotonic)
    // - utility MUST initialize to 1.0 (NOT 0.2 from 0.0-decayed attenuation)
    store.touch_memory_stats(id, 2_000, Some(1.0)).unwrap();
    let (c1, l1, u1, f1) = store.read_stats(id).unwrap().unwrap();
    assert_eq!((c1, l1, f1), (2, 5_000, 1));
    assert!((u1 - 1.0).abs() < 1e-12);

    // Out-of-order record_citation_feedback at 1_500 with 0.0:
    // - last_accessed_at MUST stay 5_000
    // - access_count MUST stay 2 (P1.10)
    // - utility = 0.8 * 1.0 + 0.2 * 0.0 = 0.8
    store.record_citation_feedback(id, 1_500, 0.0).unwrap();
    let (c2, l2, u2, f2) = store.read_stats(id).unwrap().unwrap();
    assert_eq!((c2, l2, f2), (2, 5_000, 2));
    assert!((u2 - 0.8).abs() < 1e-12);

    // Over-range observation 5.0 is clamped to 1.0 -> 0.8 * 0.8 + 0.2 * 1.0 = 0.84, last advances to 6_000.
    store.touch_memory_stats(id, 6_000, Some(5.0)).unwrap();
    let (c3, l3, u3, f3) = store.read_stats(id).unwrap().unwrap();
    assert_eq!((c3, l3, f3), (3, 6_000, 3));
    assert!((u3 - 0.84).abs() < 1e-12);

    // Replay parity: first feedback initializes directly to clamped observation (1.0), not alpha * 1.0.
    assert!((mindfall::update_utility_ema(0.0, 0, 1.0, 0.2) - 1.0).abs() < 1e-12);
    assert!((mindfall::update_utility_ema(0.0, 0, 3.0, 0.2) - 1.0).abs() < 1e-12);
    assert!((mindfall::update_utility_ema(1.0, 1, 0.0, 0.2) - 0.8).abs() < 1e-12);

    // With feedback_count=0 initializing utility directly to 1.0 (not 0.25), step 1 immediately
    // outranks distractor 10 (0.82 < 0.78 + 0.20 * 1.0 = 0.98) while step 0 still sees zero leakage.
    let events = vec![
        mindfall::ReplayEvent {
            timestamp_ns: 1_000,
            query_id: 0,
            candidates: vec![(10, 0.82), (20, 0.78)],
            gold_ids: vec![20],
            outcome_rewards: vec![(10, 0.0), (20, 1.0)],
        },
        mindfall::ReplayEvent {
            timestamp_ns: 2_000,
            query_id: 1,
            candidates: vec![(10, 0.82), (20, 0.78)],
            gold_ids: vec![20],
            outcome_rewards: vec![],
        },
    ];
    let rep = mindfall::evaluate_utility_replay(
        &events,
        &[mindfall::UtilityPolicy::EpisodicUtilityEma {
            alpha: 0.10,
            weight: 0.20,
        }],
        2,
    )
    .unwrap();
    // Step 0 MRR = 0.5 (no leakage), step 1 MRR = 1.0 (direct 1.0 init beats 0.82 even with small alpha=0.10).
    assert!((rep[0].mrr_at_k - 0.75).abs() < 1e-12);
}

#[test]
fn memory_stats_batch_uses_rowid_cache_without_per_id_scans() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 16).unwrap();
    let emb = HashEmbeddingProvider::new(16);
    let mut ids = Vec::with_capacity(64);
    for i in 0..64i64 {
        let id = store.next_memory_id();
        ids.push(id);
        store
            .insert_memory(&MemoryInput {
                id,
                tenant_id: 1,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "note".into(),
                origin_lineage_id: id,
                symbol_path: format!("ops/batch_{i}"),
                content: format!("batch stats item {i}"),
                dense_vec: Some(emb.embed_one(&format!("batch {i}"))),
                sparse_terms: encode_boosted_sparse_terms(&format!("batch {i}"), 2.0),
                valid_from_ts: 100 + i,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100 + i,
                superseded_by: None,
                trust_ring: Default::default(),
            })
            .unwrap();
    }

    // First batch hydrates all 64 rows in ONE fallback scan (not 64 scans).
    store.touch_memory_stats_batch(&ids, 5_000).unwrap();
    // Subsequent batches across subsets hit the RowId cache with zero extra fallback scans.
    store.touch_memory_stats_batch(&ids[..32], 4_000).unwrap();
    store.touch_memory_stats_batch(&ids[16..], 6_000).unwrap();
    store.touch_memory_stats_batch(&ids[..16], 3_000).unwrap();

    let (hits, fallbacks) = store.stats_rowid_cache_stats();
    assert!(
        fallbacks <= 2,
        "expected O(1) bulk hydration, got {fallbacks} fallback scans"
    );
    assert!(
        hits >= 96,
        "expected >= 96 cache hits across repeated batches, got {hits}"
    );

    let (c0, l0, _, _) = store.read_stats(ids[0]).unwrap().unwrap();
    assert_eq!((c0, l0), (3, 5_000));
    let (c20, l20, _, _) = store.read_stats(ids[20]).unwrap().unwrap();
    assert_eq!((c20, l20), (3, 6_000));
    let (c63, l63, _, _) = store.read_stats(ids[63]).unwrap().unwrap();
    assert_eq!((c63, l63), (2, 6_000));
}

#[test]
fn consolidate_episodes_skips_ingested_chunk_paths_and_unique_buckets() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 16).unwrap();
    let emb = HashEmbeddingProvider::new(16);

    let rows: &[(&str, &str)] = &[
        // Duplicate ingested file chunk paths (#chunk0) — MUST be ignored.
        (
            "docs/spec.md#chunk0",
            "Repeated benchmark note paragraph about gateway retries and backoff policy",
        ),
        (
            "docs/spec.md#chunk0",
            "Repeated benchmark note paragraph about gateway retries and backoff policy",
        ),
        // Duplicate corpus line-range chunk paths (:L1-45) — MUST be ignored.
        (
            "lme_test/e47becba/sharegpt_yywfIrx_0:L1-45",
            "User discussed museum tickets and transit passes on Saturday morning",
        ),
        (
            "lme_test/e47becba/sharegpt_yywfIrx_0:L1-45",
            "User discussed museum tickets and transit passes on Saturday morning",
        ),
        // Genuine duplicate episodic notes — MUST be consolidated.
        (
            "ops/dup",
            "Restart worker after changing queue prefetch buffer size in staging",
        ),
        (
            "ops/dup",
            "Restart worker after changing queue prefetch buffer size in staging now",
        ),
        // Singleton bucket — skipped without consolidating.
        (
            "ops/singleton",
            "Unrelated standalone operational note about DNS cache invalidation",
        ),
    ];

    let mut ids = Vec::with_capacity(rows.len());
    for (i, (sym, body)) in rows.iter().enumerate() {
        let id = store.next_memory_id();
        ids.push(id);
        store
            .insert_memory(&MemoryInput {
                id,
                tenant_id: 1,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "note".into(),
                origin_lineage_id: id,
                symbol_path: (*sym).into(),
                content: (*body).into(),
                dense_vec: Some(emb.embed_one(body)),
                sparse_terms: encode_boosted_sparse_terms(body, 2.0),
                valid_from_ts: 100 + i as i64,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100 + i as i64,
                superseded_by: None,
                trust_ring: Default::default(),
            })
            .unwrap();
    }

    let report = store.consolidate_episodes(1, 1, 0.55, 2, 1_000).unwrap();
    assert_eq!(report.active_episodes_scanned, 3);
    assert_eq!(report.clusters_consolidated, 1);
    assert_eq!(report.episodes_superseded, 2);

    for &chunk_id in &ids[..4] {
        assert_eq!(
            store.get_memory(chunk_id).unwrap().unwrap().state,
            "active",
            "ingested corpus chunk {chunk_id} must never be retired by consolidate_episodes"
        );
    }
    assert_eq!(
        store.get_memory(ids[4]).unwrap().unwrap().state,
        "superseded"
    );
    assert_eq!(
        store.get_memory(ids[5]).unwrap().unwrap().state,
        "superseded"
    );
    assert_eq!(store.get_memory(ids[6]).unwrap().unwrap().state, "active");
}
