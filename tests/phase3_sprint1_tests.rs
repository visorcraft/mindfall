use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

use mindfall::batch_replay::{BatchReplayRequest, BatchReplayResponse};
use mindfall::evidence_compress::{compress_evidence_hits, CompressionStrategy, EvidenceSourceHit};
use mindfall::memo_retrieval::{
    should_admit_speculative_branch, BranchAdmissionParams, CanonicalRetrievalKey,
    MemoizedRetrievalResult, RetrievalMemoCache,
};
use mindfall::memory_os::{
    estimate_residency_value, plan_sleep_maintenance, ArtifactTier, ResidencyEntry,
    ResidencyWeights, SleepBudget,
};
use mindfall::runtime::HashEmbeddingProvider;
use mindfall::schema::VALID_OPEN_END;
use mindfall::store::{ConflictKind, MemoryInput, MindfallStore};
use mindfall::tokenizer::encode_boosted_sparse_terms;
use tempfile::tempdir;

fn make_input(id: i64, sym: &str, content: &str, emb: &HashEmbeddingProvider) -> MemoryInput {
    MemoryInput {
        id,
        tenant_id: 1,
        repo_id: 1,
        state: "active".into(),
        memory_kind: "code".into(),
        origin_lineage_id: id,
        symbol_path: sym.into(),
        content: content.into(),
        dense_vec: Some(emb.embed_one(content)),
        sparse_terms: encode_boosted_sparse_terms(content, 2.5),
        valid_from_ts: 100,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: 100,
        superseded_by: None,
        trust_ring: Default::default(),
    }
}

#[test]
fn p211_memo_retrieval_exact_key_equivalence_and_branch_admission() {
    let mut cache = RetrievalMemoCache::new(2);
    let base_key = CanonicalRetrievalKey {
        tenant_id: 1,
        repo_id: Some(1),
        mode: "exact".into(),
        normalized_query: "port=8080".into(),
        snapshot_epoch: 10,
        as_of_ts: None,
        symbol_prefix: None,
        embedder_fingerprint: "fp-v1".into(),
        ranking_version: 1,
    };
    let val = MemoizedRetrievalResult {
        memory_ids: vec![42],
        scores: vec![1.0],
        xml: "<mem_result>[mem:42] port=8080</mem_result>".into(),
    };
    cache.insert(base_key.clone(), val.clone());
    assert_eq!(cache.get(&base_key), Some(val));
    assert_eq!(cache.hit_count(), 1);

    // Changing any single canonical dimension must miss (fail closed).
    let mut wrong_epoch = base_key.clone();
    wrong_epoch.snapshot_epoch = 11;
    assert_eq!(cache.get(&wrong_epoch), None);
    let mut wrong_fp = base_key.clone();
    wrong_fp.embedder_fingerprint = "fp-v2".into();
    assert_eq!(cache.get(&wrong_fp), None);
    let mut wrong_tenant = base_key.clone();
    wrong_tenant.tenant_id = 2;
    assert_eq!(cache.get(&wrong_tenant), None);
    assert_eq!(cache.miss_count(), 3);

    // Bounded capacity evicts oldest entry; invalidate_below_epoch drops stale entries.
    let mut k2 = base_key.clone();
    k2.snapshot_epoch = 15;
    cache.insert(
        k2.clone(),
        MemoizedRetrievalResult {
            memory_ids: vec![43],
            scores: vec![0.9],
            xml: "k2".into(),
        },
    );
    let mut k3 = base_key.clone();
    k3.snapshot_epoch = 20;
    cache.insert(
        k3.clone(),
        MemoizedRetrievalResult {
            memory_ids: vec![44],
            scores: vec![0.8],
            xml: "k3".into(),
        },
    );
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.get(&base_key), None);
    assert_eq!(cache.invalidate_below_epoch(18), 1);
    assert_eq!(cache.len(), 1);

    // Branch admission formula: p*T_saved > (1-p)*C_wasted + C_contention.
    assert!(should_admit_speculative_branch(&BranchAdmissionParams {
        match_prob: 0.8,
        expected_saved_ms: 20.0,
        wasted_cost_ms: 10.0,
        contention_cost_ms: 2.0,
    })); // 16 > 2 + 2
    assert!(!should_admit_speculative_branch(&BranchAdmissionParams {
        match_prob: 0.2,
        expected_saved_ms: 20.0,
        wasted_cost_ms: 10.0,
        contention_cost_ms: 2.0,
    })); // 4 <= 8 + 2
    assert!(!should_admit_speculative_branch(&BranchAdmissionParams {
        match_prob: f64::NAN,
        expected_saved_ms: 20.0,
        wasted_cost_ms: 1.0,
        contention_cost_ms: 0.0,
    }));
}

#[test]
fn p31_batch_replay_in_process_and_subprocess_cli_isolated_simulation() {
    let dir = tempdir().unwrap();
    let emb = HashEmbeddingProvider::new(16);
    let target_id;
    {
        let store = MindfallStore::create(dir.path(), 16).unwrap();
        target_id = store.try_next_memory_id().unwrap();
        store
            .insert_memory(&make_input(
                target_id,
                "cfg::timeout",
                "timeout_ms=4500",
                &emb,
            ))
            .unwrap();
        store
            .check_or_persist_embedder_fingerprint(&emb.fingerprint(), true)
            .unwrap();
        store.flush_all().unwrap();
    }

    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    let mut child = Command::new(bin)
        .args([
            "--db",
            dir.path().to_str().unwrap(),
            "--allow-hash-embedder",
            "--dim",
            "16",
            "--batch-exec-jsonl",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn mindfall_runtime --batch-exec-jsonl");

    let mut stdin = child.stdin.take().unwrap();
    let reqs = vec![
        serde_json::to_string(&BatchReplayRequest {
            request_id: "q1".into(),
            span_xml: r#"<mem_query mode="exact">timeout_ms=4500</mem_query>"#.into(),
            tenant_id: Some(1),
            repo_id: Some(1),
            now_ns: Some(500),
            simulate_only: Some(true),
            allow_mutations: Some(false),
            allow_retire: Some(false),
            pin_snapshot: Some(true),
        })
        .unwrap(),
        serde_json::to_string(&BatchReplayRequest {
            request_id: "q2".into(),
            span_xml: r#"<mem_query mode="exact">timeout_ms=4500</mem_query>"#.into(),
            tenant_id: Some(1),
            repo_id: Some(1),
            now_ns: Some(500),
            simulate_only: Some(true),
            allow_mutations: Some(false),
            allow_retire: Some(false),
            pin_snapshot: Some(true),
        })
        .unwrap(),
        "{not valid json".to_string(),
        serde_json::to_string(&BatchReplayRequest {
            request_id: "w_dup".into(),
            span_xml: r#"<mem_write kind="config" symbol="cfg::timeout">timeout_ms=4500</mem_write>"#.into(),
            tenant_id: Some(1),
            repo_id: Some(1),
            now_ns: Some(600),
            simulate_only: Some(true),
            allow_mutations: Some(false),
            allow_retire: Some(false),
            pin_snapshot: Some(true),
        })
        .unwrap(),
        serde_json::to_string(&BatchReplayRequest {
            request_id: "sup_stale".into(),
            span_xml: r#"<mem_supersede id="9999" symbol="cfg::timeout">timeout_ms=9000</mem_supersede>"#.into(),
            tenant_id: Some(1),
            repo_id: Some(1),
            now_ns: Some(600),
            simulate_only: Some(true),
            allow_mutations: Some(false),
            allow_retire: Some(false),
            pin_snapshot: Some(true),
        })
        .unwrap(),
        serde_json::to_string(&BatchReplayRequest {
            request_id: "sup_ok".into(),
            span_xml: format!(
                r#"<mem_supersede id="{target_id}" symbol="cfg::timeout">timeout_ms=9000</mem_supersede>"#
            ),
            tenant_id: Some(1),
            repo_id: Some(1),
            now_ns: Some(600),
            simulate_only: Some(true),
            allow_mutations: Some(false),
            allow_retire: Some(false),
            pin_snapshot: Some(true),
        })
        .unwrap(),
    ];
    for line in &reqs {
        writeln!(stdin, "{line}").unwrap();
    }
    stdin.flush().unwrap();
    drop(stdin);

    let stdout = child.stdout.take().unwrap();
    let responses: Vec<BatchReplayResponse> = BufReader::new(stdout)
        .lines()
        .map(|l| serde_json::from_str(&l.unwrap()).unwrap())
        .collect();
    let status = child.wait().unwrap();
    assert!(status.success());
    assert_eq!(responses.len(), 6);

    // Deterministic identical query results across repeated requests.
    assert!(responses[0].ok && responses[1].ok);
    assert_eq!(responses[0].cited_ids, vec![target_id]);
    assert_eq!(responses[0].cited_ids, responses[1].cited_ids);
    assert_eq!(responses[0].xml, responses[1].xml);

    // Malformed line produces ok=false without crashing subsequent requests.
    assert!(!responses[2].ok);
    assert_eq!(responses[2].canonical_op, "malformed_json");

    // Simulated duplicate write reports conflict.
    assert!(responses[3].ok);
    let sim_w = responses[3].simulated_mutation.as_ref().unwrap();
    assert!(!sim_w.would_commit);
    assert_eq!(sim_w.conflicts[0].kind, ConflictKind::DuplicateActiveSymbol);

    // Simulated stale supersede reports StaleBaseRevision.
    let sim_stale = responses[4].simulated_mutation.as_ref().unwrap();
    assert!(!sim_stale.would_commit);
    assert!(sim_stale
        .conflicts
        .iter()
        .any(|c| c.kind == ConflictKind::StaleBaseRevision));

    // Simulated valid supersede reports would_commit=true WITHOUT mutating DB.
    let sim_ok = responses[5].simulated_mutation.as_ref().unwrap();
    assert!(sim_ok.would_commit);

    let verify_store = MindfallStore::open(dir.path()).unwrap();
    let rec = verify_store.get_memory(target_id).unwrap().unwrap();
    assert_eq!(rec.state, "active");
    assert_eq!(rec.content, "timeout_ms=4500");
}

#[test]
fn p35_evidence_compression_strategies_reduction_and_literal_survival() {
    let mut lines = vec!["file: src/config.rs (lines 1-30)".to_string()];
    for i in 0..15 {
        lines.push(format!(
            "// filler comment line {i} about unrelated initialization"
        ));
    }
    lines.push("pub const RETRY_LIMIT: usize = 7; // do not exceed without audit".to_string());
    for i in 16..30 {
        lines.push(format!(
            "// trailing filler line {i} — unicode em-dash check"
        ));
    }
    let body = lines.join("\n");
    let hit = EvidenceSourceHit {
        memory_id: 77,
        alias: 1,
        revision_ts: 1000,
        symbol_path: "src/config.rs::RETRY_LIMIT".into(),
        content: body,
    };
    let req_lits = vec!["RETRY_LIMIT".to_string(), "7".to_string()];

    let full = compress_evidence_hits(
        "What is RETRY_LIMIT?",
        &req_lits,
        std::slice::from_ref(&hit),
        CompressionStrategy::Full,
    );
    assert_eq!(full.preserved_literals, 2);
    assert_eq!(full.reduction_ratio, 0.0);

    let lex = compress_evidence_hits(
        "What is RETRY_LIMIT?",
        &req_lits,
        std::slice::from_ref(&hit),
        CompressionStrategy::QueryLexicalWindow { max_chars: 180 },
    );
    assert!(lex.reduction_ratio > 0.50);
    assert_eq!(lex.preserved_literals, 2);
    assert!(lex.items[0].text.contains("do not exceed"));
    assert!(lex.items[0].truncated);

    let decl = compress_evidence_hits(
        "What is RETRY_LIMIT?",
        &req_lits,
        std::slice::from_ref(&hit),
        CompressionStrategy::DeclarationParentWindow { max_chars: 220 },
    );
    assert!(decl.reduction_ratio > 0.50);
    assert_eq!(decl.preserved_literals, 2);
    assert!(decl.items[0].text.starts_with("file: src/config.rs"));
}

#[test]
fn p36_memory_os_residency_value_never_evicts_authoritative_and_sleep_budget() {
    let weights = ResidencyWeights::default();
    let entries = vec![
        ResidencyEntry {
            artifact_id: "wal_source".into(),
            tier: ArtifactTier::AuthoritativeSource,
            reuse_prob: 0.01,
            rebuild_cost: 0.0,
            bytes: 800,
            energy_cost: 0.0,
            staleness_risk: 0.0,
        },
        ResidencyEntry {
            artifact_id: "hot_ann_index".into(),
            tier: ArtifactTier::DerivedIndex,
            reuse_prob: 0.90,
            rebuild_cost: 10.0,
            bytes: 150,
            energy_cost: 2.0,
            staleness_risk: 0.85,
        },
        ResidencyEntry {
            artifact_id: "spec_tmp".into(),
            tier: ArtifactTier::DisposableSpeculative,
            reuse_prob: 0.05,
            rebuild_cost: 1.0,
            bytes: 200,
            energy_cost: 1.0,
            staleness_risk: 0.90,
        },
    ];
    assert!(
        estimate_residency_value(&entries[1], &weights)
            > estimate_residency_value(&entries[2], &weights)
    );

    // Budget is tighter than total bytes (800 + 150 + 200 = 1150), so spec_tmp must be evicted
    // while wal_source is NEVER evicted even if budget were smaller than 800.
    let plan = plan_sleep_maintenance(
        &entries,
        &weights,
        &SleepBudget {
            max_retained_bytes: 1000,
            max_rebuild_energy: 5.0,
        },
    );
    assert!(plan.kept_ids.contains(&"wal_source".to_string()));
    assert!(plan.kept_ids.contains(&"hot_ann_index".to_string()));
    assert!(plan.evicted_ids.contains(&"spec_tmp".to_string()));
    assert_eq!(plan.rebuild_ids, vec!["hot_ann_index".to_string()]);
    assert_eq!(plan.retained_bytes, 950);

    let tiny_plan = plan_sleep_maintenance(
        &entries,
        &weights,
        &SleepBudget {
            max_retained_bytes: 10,
            max_rebuild_energy: 0.0,
        },
    );
    assert_eq!(tiny_plan.kept_ids, vec!["wal_source".to_string()]);
    assert!(tiny_plan.rebuild_ids.is_empty());
}
