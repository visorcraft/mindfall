use std::fs;
use std::path::Path;

use mindfall::embedder::CandleBertEmbeddingProvider;
use mindfall::ingest::{ingest_repo, sync_repo};
use mindfall::runtime::HashEmbeddingProvider;
use mindfall::store::{MindfallSearch, MindfallStore};
use mongreldb_core::EmbeddingProvider;
use tempfile::TempDir;

#[test]
fn ingest_and_sync_repo_supersedes_edits_and_retires_deletes() {
    let db_dir = TempDir::new().unwrap();
    let repo_dir = TempDir::new().unwrap();

    fs::write(
        repo_dir.path().join("alpha.rs"),
        "pub fn compute_alpha(x: i64) -> i64 { x * 2 }\n",
    )
    .unwrap();
    fs::write(
        repo_dir.path().join("beta.rs"),
        "pub fn compute_beta() -> &'static str { \"beta_v1\" }\n",
    )
    .unwrap();

    let embedder = HashEmbeddingProvider::new(64);
    let store = MindfallStore::create(db_dir.path(), 64).unwrap();

    let r1 = ingest_repo(&store, &embedder, repo_dir.path(), 1, 7, 1_000).unwrap();
    assert_eq!(r1.files_scanned, 2);
    assert_eq!(r1.chunks_inserted, 2);
    assert_eq!(r1.chunks_superseded, 0);
    assert_eq!(r1.chunks_deleted, 0);

    // Unchanged sync must skip all chunks (zero re-embedding / zero supersession)
    let r2 = sync_repo(&store, &embedder, repo_dir.path(), 1, 7, 2_000).unwrap();
    assert_eq!(r2.chunks_inserted, 0);
    assert_eq!(r2.chunks_superseded, 0);
    assert_eq!(r2.chunks_unchanged, 2);
    assert_eq!(r2.chunks_deleted, 0);

    // Modify alpha.rs and delete beta.rs
    fs::write(
        repo_dir.path().join("alpha.rs"),
        "pub fn compute_alpha(x: i64) -> i64 { x * 3 + 1 }\n",
    )
    .unwrap();
    fs::remove_file(repo_dir.path().join("beta.rs")).unwrap();

    let r3 = sync_repo(&store, &embedder, repo_dir.path(), 1, 7, 3_000).unwrap();
    assert_eq!(r3.chunks_inserted, 0);
    assert_eq!(r3.chunks_superseded, 1);
    assert_eq!(r3.chunks_deleted, 1);

    // Active search must return ONLY the new alpha.rs content, zero stale beta_v1 or old alpha
    let q_vec = embedder.embed_one("compute_alpha x * 3");
    let hits = store
        .search(&MindfallSearch {
            tenant_id: 1,
            repo_id: Some(7),
            dense_query: Some(q_vec),
            limit: 10,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(hits.len(), 1);
    let rec = store.get_memory(hits[0].row_id.0 as i64).unwrap().unwrap();
    assert_eq!(rec.state, "active");
    assert!(rec.content.contains("x * 3 + 1"));
    assert!(!rec.content.contains("x * 2"));
}

#[test]
fn candle_bert_embedder_loads_p2c_768d_weights_when_present() {
    let dir = Path::new("/tmp/mindfall_p2c_retriever");
    if !dir.join("model.safetensors").exists() || !dir.join("tokenizer.json").exists() {
        return;
    }
    let provider = CandleBertEmbeddingProvider::from_dir(dir).unwrap();
    assert_eq!(provider.dimension(), 768);

    let vecs = provider
        .embed_texts(&[
            "How does MongrelDB perform hybrid RRF vector and sparse search?",
            "fn retrieve_filtered_with_ctx fuses dense HNSW and sparse BM25 via RRF",
            "Preheat oven to 350 degrees and bake chocolate chip cookies for 12 minutes",
        ])
        .unwrap();
    assert_eq!(vecs.len(), 3);
    for v in &vecs {
        assert_eq!(v.len(), 768);
        assert!(v.iter().all(|x| x.is_finite()));
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");
    }
    let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    let sim_rel = dot(&vecs[0], &vecs[1]);
    let sim_irrel = dot(&vecs[0], &vecs[2]);
    assert!(
        sim_rel > sim_irrel + 0.15,
        "expected relevant similarity ({sim_rel}) >> irrelevant ({sim_irrel})"
    );
}

struct FailAfterCallsEmbedder {
    inner: HashEmbeddingProvider,
    fail_after_texts: Option<usize>,
    embedded_count: std::sync::atomic::AtomicUsize,
}

impl EmbeddingProvider for FailAfterCallsEmbedder {
    fn provider_id(&self) -> &str {
        self.inner.provider_id()
    }
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }
    fn model_version(&self) -> &str {
        self.inner.model_version()
    }
    fn dimension(&self) -> u32 {
        self.inner.dimension()
    }
    fn normalization(&self) -> mongreldb_core::EmbeddingNormalization {
        self.inner.normalization()
    }
    fn preprocessing_version(&self) -> &str {
        self.inner.preprocessing_version()
    }
    fn embed(
        &self,
        request: mongreldb_core::EmbeddingRequest<'_>,
    ) -> std::result::Result<mongreldb_core::EmbeddingResponse, mongreldb_core::EmbeddingError>
    {
        let prev = self
            .embedded_count
            .fetch_add(request.texts.len(), std::sync::atomic::Ordering::AcqRel);
        if let Some(limit) = self.fail_after_texts {
            if prev >= limit {
                return Err(mongreldb_core::EmbeddingError::ProviderFailed {
                    provider: "failing-test-embedder".into(),
                    message: "injected mid-ingest failure".into(),
                });
            }
        }
        self.inner.embed(request)
    }
}

#[test]
fn streaming_sync_repo_commits_batches_incrementally_and_resumes() {
    use mindfall::ingest::{sync_repo_with_progress, IngestProgress, COMMIT_BATCH_SIZE};
    use std::sync::atomic::Ordering;

    let db_dir = TempDir::new().unwrap();
    let repo_dir = TempDir::new().unwrap();
    let total_files = COMMIT_BATCH_SIZE + 10;
    for i in 0..total_files {
        fs::write(
            repo_dir.path().join(format!("mod_{i:03}.rs")),
            format!("pub fn func_{i}() -> usize {{ {i} }}\n"),
        )
        .unwrap();
    }

    let store = MindfallStore::create(db_dir.path(), 64).unwrap();
    let failing = FailAfterCallsEmbedder {
        inner: HashEmbeddingProvider::new(64),
        fail_after_texts: Some(COMMIT_BATCH_SIZE),
        embedded_count: std::sync::atomic::AtomicUsize::new(0),
    };
    let mut progress_1: Vec<IngestProgress> = Vec::new();
    let res = sync_repo_with_progress(&store, &failing, repo_dir.path(), 1, 9, 1_000, |p| {
        progress_1.push(p)
    });
    assert!(res.is_err(), "expected injected error on second batch");
    assert_eq!(progress_1.len(), 1);
    assert_eq!(progress_1[0].phase, "insert");
    assert_eq!(progress_1[0].completed, COMMIT_BATCH_SIZE);
    assert_eq!(progress_1[0].total, total_files);

    // Retry with a healthy embedder: must skip the committed batch and embed ONLY the remaining 10 chunks.
    let healthy = FailAfterCallsEmbedder {
        inner: HashEmbeddingProvider::new(64),
        fail_after_texts: None,
        embedded_count: std::sync::atomic::AtomicUsize::new(0),
    };
    let mut progress_2: Vec<IngestProgress> = Vec::new();
    let rep = sync_repo_with_progress(&store, &healthy, repo_dir.path(), 1, 9, 2_000, |p| {
        progress_2.push(p)
    })
    .unwrap();
    assert_eq!(rep.chunks_unchanged, COMMIT_BATCH_SIZE);
    assert_eq!(rep.chunks_inserted, 10);
    assert_eq!(rep.chunks_deleted, 0);
    assert_eq!(healthy.embedded_count.load(Ordering::Acquire), 10);
    assert_eq!(progress_2.len(), 1);
    assert_eq!(progress_2[0].completed, 10);
    assert_eq!(progress_2[0].total, 10);
}

#[test]
fn streaming_sync_repo_interrupted_supersession_resumes_cleanly() {
    use mindfall::ingest::{sync_repo_with_progress, IngestProgress, COMMIT_BATCH_SIZE};
    use std::sync::atomic::Ordering;

    let db_dir = TempDir::new().unwrap();
    let repo_dir = TempDir::new().unwrap();
    let total_files = COMMIT_BATCH_SIZE + 6;
    for i in 0..total_files {
        fs::write(
            repo_dir.path().join(format!("sup_{i:03}.rs")),
            format!("pub fn ver_{i}() -> usize {{ 1 }}\n"),
        )
        .unwrap();
    }

    let store = MindfallStore::create(db_dir.path(), 64).unwrap();
    let init_emb = HashEmbeddingProvider::new(64);
    let r0 =
        sync_repo_with_progress(&store, &init_emb, repo_dir.path(), 1, 12, 1_000, |_| {}).unwrap();
    assert_eq!(r0.chunks_inserted, total_files);

    // Modify every file so all chunks must be superseded.
    for i in 0..total_files {
        fs::write(
            repo_dir.path().join(format!("sup_{i:03}.rs")),
            format!("pub fn ver_{i}() -> usize {{ 2 }}\n"),
        )
        .unwrap();
    }

    let failing = FailAfterCallsEmbedder {
        inner: HashEmbeddingProvider::new(64),
        fail_after_texts: Some(COMMIT_BATCH_SIZE),
        embedded_count: std::sync::atomic::AtomicUsize::new(0),
    };
    let mut p1: Vec<IngestProgress> = Vec::new();
    let res = sync_repo_with_progress(&store, &failing, repo_dir.path(), 1, 12, 2_000, |p| {
        p1.push(p)
    });
    assert!(
        res.is_err(),
        "expected injected failure on second supersede batch"
    );
    assert_eq!(p1.len(), 1);
    assert_eq!(p1[0].phase, "supersede");
    assert_eq!(p1[0].completed, COMMIT_BATCH_SIZE);

    let healthy = FailAfterCallsEmbedder {
        inner: HashEmbeddingProvider::new(64),
        fail_after_texts: None,
        embedded_count: std::sync::atomic::AtomicUsize::new(0),
    };
    let rep =
        sync_repo_with_progress(&store, &healthy, repo_dir.path(), 1, 12, 3_000, |_| {}).unwrap();
    assert_eq!(rep.chunks_unchanged, COMMIT_BATCH_SIZE);
    assert_eq!(rep.chunks_superseded, 6);
    assert_eq!(rep.chunks_deleted, 0);
    assert_eq!(healthy.embedded_count.load(Ordering::Acquire), 6);
}

#[test]
fn ingest_mutated_memory_ids_invalidate_kv_cache_entries() {
    use mindfall::ingest::sync_repo_structural_with_edges;
    use mindfall::kv_economics::MongrelKvScope;
    use mindfall::memory_page::{
        invalidate_sync_report_kv_cache, KvQuantKind, MemoryPageStore, MongrelKvPrefixKeyInput,
        PrefixKvCacheIndex,
    };

    let db_dir = TempDir::new().unwrap();
    let repo_dir = TempDir::new().unwrap();
    let page_dir = TempDir::new().unwrap();

    fs::write(
        repo_dir.path().join("alpha.rs"),
        "pub fn alpha_fn(x: i64) -> i64 { x + 1 }\n",
    )
    .unwrap();
    fs::write(
        repo_dir.path().join("beta.rs"),
        "pub fn beta_fn() -> &'static str { \"v1\" }\n",
    )
    .unwrap();
    fs::write(
        repo_dir.path().join("gamma.rs"),
        "pub fn gamma_fn() -> usize { 7 }\n",
    )
    .unwrap();

    let embedder = HashEmbeddingProvider::new(64);
    let store = MindfallStore::create(db_dir.path(), 64).unwrap();
    let r1 = sync_repo(&store, &embedder, repo_dir.path(), 1, 5, 1_000).unwrap();
    assert_eq!(r1.chunks_inserted, 3);
    assert!(r1.mutated_memory_ids.is_empty());

    // Record exact active memory IDs.
    let find_id = |sym: &str| -> i64 {
        let hits = store
            .search(&MindfallSearch {
                tenant_id: 1,
                repo_id: Some(5),
                symbol_prefix: Some(sym.to_string()),
                use_fm_for_symbol_prefix: true,
                dense_query: Some(embedder.embed_one(sym)),
                limit: 5,
                ..Default::default()
            })
            .unwrap();
        let map = store.get_memories_by_row_ids(&[hits[0].row_id]).unwrap();
        let rec = map.values().next().unwrap();
        assert!(rec.symbol_path.starts_with(sym));
        rec.id
    };
    let alpha_id = find_id("alpha.rs");
    let beta_id = find_id("beta.rs");
    let gamma_id = find_id("gamma.rs");

    // Seed PrefixKvCacheIndex with one entry per memory ID.
    let ps = MemoryPageStore::open(page_dir.path()).unwrap();
    let mut idx = PrefixKvCacheIndex::new();
    for (mid, pref) in [
        (alpha_id, "p_alpha"),
        (beta_id, "p_beta"),
        (gamma_id, "p_gamma"),
    ] {
        let key_in = MongrelKvPrefixKeyInput {
            tenant_id: 1,
            repo_id: 5,
            snapshot_epoch: 1,
            policy_generation: 1,
            ordered_revisions: vec![(mid, 1, format!("hash_{mid}"))],
            tokenizer_fingerprint: "tok".into(),
            model_fingerprint: "bolt".into(),
            adapter_fingerprint: None,
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: KvQuantKind::Bf16,
            position_contract: "abs_rope_sw512".into(),
            format_version: None,
            layer_quants: None,
            system_prompt_sha256: None,
        };
        idx.insert(&key_in, pref, 128, 8, None).unwrap();
    }
    idx.save_to_store(&ps).unwrap();
    assert_eq!(idx.stats().entries, 3);

    // Modify alpha, delete beta, leave gamma unchanged -> mutated_memory_ids = [alpha_id, beta_id].
    fs::write(
        repo_dir.path().join("alpha.rs"),
        "pub fn alpha_fn(x: i64) -> i64 { x + 99 }\n",
    )
    .unwrap();
    fs::remove_file(repo_dir.path().join("beta.rs")).unwrap();
    let r2 = sync_repo(&store, &embedder, repo_dir.path(), 1, 5, 2_000).unwrap();
    assert_eq!(r2.chunks_superseded, 1);
    assert_eq!(r2.chunks_deleted, 1);
    assert!(r2.mutated_memory_ids.contains(&alpha_id));
    assert!(r2.mutated_memory_ids.contains(&beta_id));
    assert!(!r2.mutated_memory_ids.contains(&gamma_id));

    let evicted = invalidate_sync_report_kv_cache(&ps, 1, &r2.mutated_memory_ids).unwrap();
    assert_eq!(evicted, 2);
    let reloaded = PrefixKvCacheIndex::load_from_store(&ps).unwrap();
    assert_eq!(reloaded.stats().entries, 1);

    // Structural sync also reports mutated_memory_ids on edit/delete.
    let db_dir2 = TempDir::new().unwrap();
    let repo_dir2 = TempDir::new().unwrap();
    fs::write(
        repo_dir2.path().join("svc.rs"),
        "pub fn handle_req() -> i32 { 1 }\n",
    )
    .unwrap();
    let store2 = MindfallStore::create(db_dir2.path(), 64).unwrap();
    let sr1 =
        sync_repo_structural_with_edges(&store2, &embedder, repo_dir2.path(), 1, 6, 1_000).unwrap();
    assert!(sr1.mutated_memory_ids.is_empty());
    fs::write(
        repo_dir2.path().join("svc.rs"),
        "pub fn handle_req() -> i32 { 2 }\n",
    )
    .unwrap();
    let sr2 =
        sync_repo_structural_with_edges(&store2, &embedder, repo_dir2.path(), 1, 6, 2_000).unwrap();
    assert_eq!(sr2.chunks_superseded, 1);
    assert_eq!(sr2.mutated_memory_ids.len(), 1);

    // Codex R15 P1-04: Durable kv_invalidation_outbox reconciles committed mutations even when
    // no fresh sync delta is returned.
    let outbox_page_dir = TempDir::new().unwrap();
    let ps_outbox = MemoryPageStore::open(outbox_page_dir.path()).unwrap();
    let mut idx2 = PrefixKvCacheIndex::new();
    let mid_mut = sr2.mutated_memory_ids[0];
    idx2.insert(
        &MongrelKvPrefixKeyInput {
            tenant_id: 1,
            repo_id: 6,
            snapshot_epoch: 1,
            policy_generation: 1,
            ordered_revisions: vec![(mid_mut, 1, "h_mut".into())],
            tokenizer_fingerprint: "tok".into(),
            model_fingerprint: "bolt".into(),
            adapter_fingerprint: None,
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: KvQuantKind::Bf16,
            position_contract: "abs_rope_sw512".into(),
            format_version: None,
            layer_quants: None,
            system_prompt_sha256: None,
        },
        "p_mut_outbox",
        64,
        4,
        None,
    )
    .unwrap();
    idx2.save_to_store(&ps_outbox).unwrap();
    let pending = store2.pending_kv_invalidation_receipts(1).unwrap();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].1, mid_mut);
    let (acked, ev) =
        mindfall::memory_page::reconcile_store_kv_cache_invalidations(&store2, &ps_outbox, 1)
            .unwrap();
    assert_eq!(acked, 1);
    assert_eq!(ev, 1);
    assert!(store2
        .pending_kv_invalidation_receipts(1)
        .unwrap()
        .is_empty());
    assert_eq!(
        PrefixKvCacheIndex::load_from_store(&ps_outbox)
            .unwrap()
            .stats()
            .entries,
        0
    );
}

#[test]
fn supersede_memory_batch_is_atomic_bi_temporal_and_fail_closed() {
    use mindfall::error::MindfallError;
    use mindfall::schema::VALID_OPEN_END;
    use mindfall::store::{MemoryInput, MemoryTrustRing};

    let db_dir = TempDir::new().unwrap();
    let store = MindfallStore::create(db_dir.path(), 8).unwrap();

    let mk = |id: i64, lineage: i64, sym: &str, body: &str, ring: MemoryTrustRing, ts: i64| {
        MemoryInput {
            id,
            tenant_id: 1,
            repo_id: 7,
            state: "active".into(),
            memory_kind: "code".into(),
            origin_lineage_id: lineage,
            symbol_path: sym.into(),
            content: body.into(),
            dense_vec: Some(vec![0.1; 8]),
            sparse_terms: vec![(1, 1.0)],
            valid_from_ts: ts,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: ts,
            superseded_by: None,
            trust_ring: ring,
        }
    };

    let m1 = mk(
        1,
        1,
        "a.rs::f1",
        "fn f1() { 1 }",
        MemoryTrustRing::AssistantDerived,
        1_000,
    );
    let m2 = mk(
        2,
        2,
        "a.rs::f2",
        "fn f2() { 2 }",
        MemoryTrustRing::AssistantDerived,
        1_000,
    );
    let m3 = mk(
        3,
        3,
        "a.rs::f3",
        "fn f3() { 3 }",
        MemoryTrustRing::AssistantDerived,
        1_000,
    );
    let m_user = mk(
        4,
        4,
        "a.rs::rule",
        "always check",
        MemoryTrustRing::UserAsserted,
        1_000,
    );
    store.insert_memory_batch(&[m1, m2, m3, m_user]).unwrap();

    // Fail-closed: duplicate old_id -> zero mutations.
    let err = store
        .supersede_memory_batch(
            &[
                (
                    1,
                    mk(
                        10,
                        1,
                        "a.rs::f1",
                        "v2",
                        MemoryTrustRing::AssistantDerived,
                        2_000,
                    ),
                ),
                (
                    1,
                    mk(
                        11,
                        1,
                        "a.rs::f1",
                        "v3",
                        MemoryTrustRing::AssistantDerived,
                        2_000,
                    ),
                ),
            ],
            2_000,
        )
        .unwrap_err();
    assert!(matches!(err, MindfallError::Validation(_)));

    // Fail-closed: duplicate replacement id -> zero mutations.
    let err = store
        .supersede_memory_batch(
            &[
                (
                    1,
                    mk(
                        10,
                        1,
                        "a.rs::f1",
                        "v2",
                        MemoryTrustRing::AssistantDerived,
                        2_000,
                    ),
                ),
                (
                    2,
                    mk(
                        10,
                        2,
                        "a.rs::f2",
                        "v2",
                        MemoryTrustRing::AssistantDerived,
                        2_000,
                    ),
                ),
            ],
            2_000,
        )
        .unwrap_err();
    assert!(matches!(err, MindfallError::Validation(_)));

    // Fail-closed: non-positive replacement id and collision with old_id.
    assert!(matches!(
        store.supersede_memory_batch(
            &[(
                1,
                mk(
                    0,
                    1,
                    "a.rs::f1",
                    "v2",
                    MemoryTrustRing::AssistantDerived,
                    2_000
                )
            )],
            2_000,
        ),
        Err(MindfallError::Validation(_))
    ));
    assert!(matches!(
        store.supersede_memory_batch(
            &[
                (
                    1,
                    mk(
                        2,
                        1,
                        "a.rs::f1",
                        "v2",
                        MemoryTrustRing::AssistantDerived,
                        2_000
                    )
                ),
                (
                    2,
                    mk(
                        12,
                        2,
                        "a.rs::f2",
                        "v2",
                        MemoryTrustRing::AssistantDerived,
                        2_000
                    )
                ),
            ],
            2_000,
        ),
        Err(MindfallError::Validation(_))
    ));

    // Fail-closed: missing old_id on 2nd entry must not mutate 1st entry.
    assert!(matches!(
        store.supersede_memory_batch(
            &[
                (
                    1,
                    mk(
                        10,
                        1,
                        "a.rs::f1",
                        "v2",
                        MemoryTrustRing::AssistantDerived,
                        2_000
                    )
                ),
                (
                    999,
                    mk(11, 999, "x", "v2", MemoryTrustRing::AssistantDerived, 2_000)
                ),
            ],
            2_000,
        ),
        Err(MindfallError::NotFound(999))
    ));

    // Fail-closed: trust-ring downgrade on 2nd entry must not mutate 1st entry.
    assert!(matches!(
        store.supersede_memory_batch(
            &[
                (
                    1,
                    mk(
                        10,
                        1,
                        "a.rs::f1",
                        "v2",
                        MemoryTrustRing::AssistantDerived,
                        2_000
                    )
                ),
                (
                    4,
                    mk(
                        11,
                        4,
                        "a.rs::rule",
                        "override",
                        MemoryTrustRing::AssistantDerived,
                        2_000
                    )
                ),
            ],
            2_000,
        ),
        Err(MindfallError::Authorization(_))
    ));

    // Fail-closed: lineage mismatch on 2nd entry must not mutate 1st entry.
    assert!(matches!(
        store.supersede_memory_batch(
            &[
                (
                    1,
                    mk(
                        10,
                        1,
                        "a.rs::f1",
                        "v2",
                        MemoryTrustRing::AssistantDerived,
                        2_000
                    )
                ),
                (
                    2,
                    mk(
                        11,
                        999,
                        "a.rs::f2",
                        "v2",
                        MemoryTrustRing::AssistantDerived,
                        2_000
                    )
                ),
            ],
            2_000,
        ),
        Err(MindfallError::Validation(_))
    ));

    // Verify ZERO mutations and ZERO KV invalidation receipts occurred across all rejected batches.
    for id in [1, 2, 3, 4] {
        assert_eq!(store.get_memory(id).unwrap().unwrap().state, "active");
    }
    assert!(store.get_memory(10).unwrap().is_none());
    assert!(store
        .pending_kv_invalidation_receipts(1)
        .unwrap()
        .is_empty());

    // Happy path: atomically supersede 1, 2, 3 in a single transaction.
    let n1 = mk(
        10,
        1,
        "a.rs::f1",
        "fn f1() { 10 }",
        MemoryTrustRing::AssistantDerived,
        2_000,
    );
    let n2 = mk(
        11,
        2,
        "a.rs::f2",
        "fn f2() { 20 }",
        MemoryTrustRing::AssistantDerived,
        2_000,
    );
    let n3 = mk(
        12,
        3,
        "a.rs::f3",
        "fn f3() { 30 }",
        MemoryTrustRing::AssistantDerived,
        2_000,
    );
    store
        .supersede_memory_batch(&[(1, n1), (2, n2), (3, n3)], 2_000)
        .unwrap();

    for (old_id, new_id) in [(1, 10), (2, 11), (3, 12)] {
        let old_rec = store.get_memory(old_id).unwrap().unwrap();
        assert_eq!(old_rec.state, "superseded");
        assert_eq!(old_rec.valid_to_ts, 1_999);
        assert_eq!(old_rec.superseded_by, Some(new_id));

        let new_rec = store.get_memory(new_id).unwrap().unwrap();
        assert_eq!(new_rec.state, "active");
        assert_eq!(new_rec.valid_from_ts, 2_000);
        assert_eq!(new_rec.valid_to_ts, VALID_OPEN_END);
        assert_eq!(new_rec.origin_lineage_id, old_id);
        assert_eq!(new_rec.superseded_by, None);
    }
    let pending: Vec<i64> = store
        .pending_kv_invalidation_receipts(1)
        .unwrap()
        .into_iter()
        .map(|(_, mid)| mid)
        .collect();
    assert_eq!(pending, vec![1, 2, 3]);

    // Bi-temporal as_of check: t=1500 sees old IDs, active search sees new IDs.
    let hist_hits = store
        .search(&MindfallSearch {
            tenant_id: 1,
            repo_id: Some(7),
            as_of_ts: Some(1_500),
            dense_query: Some(vec![0.1; 8]),
            limit: 10,
            ..Default::default()
        })
        .unwrap();
    let hist_map = store
        .get_memories_by_row_ids(&hist_hits.iter().map(|h| h.row_id).collect::<Vec<_>>())
        .unwrap();
    for old_id in [1, 2, 3, 4] {
        assert!(
            hist_map.contains_key(&old_id),
            "missing old_id={old_id} at t=1500"
        );
    }
    for new_id in [10, 11, 12] {
        assert!(
            !hist_map.contains_key(&new_id),
            "future new_id={new_id} leaked at t=1500"
        );
    }

    // Reject superseding an already-superseded head alongside a live head (atomicity).
    assert!(matches!(
        store.supersede_memory_batch(
            &[
                (
                    10,
                    mk(
                        20,
                        1,
                        "a.rs::f1",
                        "v3",
                        MemoryTrustRing::AssistantDerived,
                        3_000
                    )
                ),
                (
                    1,
                    mk(
                        21,
                        1,
                        "a.rs::f1",
                        "v3",
                        MemoryTrustRing::AssistantDerived,
                        3_000
                    )
                ),
            ],
            3_000,
        ),
        Err(MindfallError::Validation(_))
    ));
    assert_eq!(store.get_memory(10).unwrap().unwrap().state, "active");
    assert!(store.get_memory(20).unwrap().is_none());
}

#[test]
fn retire_memory_batch_is_atomic_trust_checked_and_fail_closed() {
    use mindfall::error::MindfallError;
    use mindfall::schema::VALID_OPEN_END;
    use mindfall::store::{MemoryInput, MemoryTrustRing};

    let db_dir = TempDir::new().unwrap();
    let store = MindfallStore::create(db_dir.path(), 8).unwrap();

    let mk = |id: i64, ring: MemoryTrustRing| MemoryInput {
        id,
        tenant_id: 1,
        repo_id: 9,
        state: "active".into(),
        memory_kind: "code".into(),
        origin_lineage_id: id,
        symbol_path: format!("f{id}.rs"),
        content: format!("fn f{id}() {{}}"),
        dense_vec: Some(vec![0.2; 8]),
        sparse_terms: vec![(1, 1.0)],
        valid_from_ts: 1_000,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: 1_000,
        superseded_by: None,
        trust_ring: ring,
    };
    store
        .insert_memory_batch(&[
            mk(1, MemoryTrustRing::AssistantDerived),
            mk(2, MemoryTrustRing::AssistantDerived),
            mk(3, MemoryTrustRing::AssistantDerived),
            mk(4, MemoryTrustRing::UserAsserted),
        ])
        .unwrap();

    // Duplicate ID -> fail closed, zero retirements.
    assert!(matches!(
        store.retire_memory_batch(&[1, 1], 2_000),
        Err(MindfallError::Validation(_))
    ));
    // Missing ID -> fail closed, zero retirements.
    assert!(matches!(
        store.retire_memory_batch(&[1, 999], 2_000),
        Err(MindfallError::NotFound(999))
    ));
    // Trust-ring violation on 2nd ID -> fail closed, 1st ID must remain active!
    assert!(matches!(
        store.retire_memory_batch(&[1, 4], 2_000),
        Err(MindfallError::Authorization(_))
    ));
    assert_eq!(store.get_memory(1).unwrap().unwrap().state, "active");
    assert_eq!(store.get_memory(4).unwrap().unwrap().state, "active");
    assert!(store
        .pending_kv_invalidation_receipts(1)
        .unwrap()
        .is_empty());

    // Happy path: batch retire 1 and 2, then UserAsserted retire 4.
    store.retire_memory_batch(&[1, 2], 2_000).unwrap();
    for id in [1, 2] {
        let rec = store.get_memory(id).unwrap().unwrap();
        assert_eq!(rec.state, "superseded");
        assert_eq!(rec.valid_to_ts, 1_999);
        assert_eq!(rec.superseded_by, None);
    }
    assert_eq!(store.get_memory(3).unwrap().unwrap().state, "active");

    // Re-retiring an already-retired ID alongside live ID 3 must fail closed atomically.
    assert!(matches!(
        store.retire_memory_batch(&[3, 1], 3_000),
        Err(MindfallError::Validation(_))
    ));
    assert_eq!(store.get_memory(3).unwrap().unwrap().state, "active");

    store
        .retire_memory_batch_with_trust(&[3, 4], MemoryTrustRing::UserAsserted, 3_000)
        .unwrap();
    let pending: Vec<i64> = store
        .pending_kv_invalidation_receipts(1)
        .unwrap()
        .into_iter()
        .map(|(_, mid)| mid)
        .collect();
    assert_eq!(pending, vec![1, 2, 3, 4]);
}

#[test]
fn batched_structural_and_plain_sync_handle_multi_batch_supersede_rename_retire() {
    use mindfall::ingest::sync_repo_structural_with_edges;

    // Exercise >256 chunks (> STRUCTURAL_COMMIT_BATCH_SIZE) across insert, supersede, rename, retire.
    let db_dir = TempDir::new().unwrap();
    let repo_dir = TempDir::new().unwrap();
    let embedder = HashEmbeddingProvider::new(32);
    let store = MindfallStore::create(db_dir.path(), 32).unwrap();

    let n_files = 270usize;
    for i in 0..n_files {
        fs::write(
            repo_dir.path().join(format!("mod_{i:03}.rs")),
            format!("pub fn func_{i:03}() -> usize {{ {i} }}\n"),
        )
        .unwrap();
    }
    let r1 =
        sync_repo_structural_with_edges(&store, &embedder, repo_dir.path(), 1, 20, 1_000).unwrap();
    assert_eq!(r1.chunks_inserted, n_files);
    assert_eq!(r1.chunks_superseded, 0);
    assert_eq!(r1.chunks_deleted, 0);

    // Commit 2: modify 260 files (spans 2 structural supersede batches), rename 5 files, delete 5 files.
    for i in 0..260 {
        fs::write(
            repo_dir.path().join(format!("mod_{i:03}.rs")),
            format!("pub fn func_{i:03}() -> usize {{ {} }}\n", i + 10_000),
        )
        .unwrap();
    }
    for i in 260..265 {
        let old_p = repo_dir.path().join(format!("mod_{i:03}.rs"));
        let new_p = repo_dir.path().join(format!("renamed_{i:03}.rs"));
        fs::rename(old_p, new_p).unwrap();
    }
    for i in 265..270 {
        fs::remove_file(repo_dir.path().join(format!("mod_{i:03}.rs"))).unwrap();
    }
    let r2 =
        sync_repo_structural_with_edges(&store, &embedder, repo_dir.path(), 1, 20, 2_000).unwrap();
    assert_eq!(r2.chunks_superseded, 260);
    assert_eq!(r2.chunks_renamed, 5);
    // 5 deleted code chunks + 10 deleted old file nodes (5 renamed + 5 deleted) = 15 retired records.
    assert_eq!(r2.chunks_deleted, 15);
    assert_eq!(r2.mutated_memory_ids.len(), 260 + 5 + 15);

    let pending: Vec<i64> = store
        .pending_kv_invalidation_receipts(1)
        .unwrap()
        .into_iter()
        .map(|(_, mid)| mid)
        .collect();
    assert_eq!(pending.len(), 280);

    // Commit 3: delete all 265 remaining files (>256 retired code+file records -> spans 3 retire batches!).
    for i in 0..260 {
        fs::remove_file(repo_dir.path().join(format!("mod_{i:03}.rs"))).unwrap();
    }
    for i in 260..265 {
        fs::remove_file(repo_dir.path().join(format!("renamed_{i:03}.rs"))).unwrap();
    }
    let r3 =
        sync_repo_structural_with_edges(&store, &embedder, repo_dir.path(), 1, 20, 3_000).unwrap();
    // 265 active code chunks + 265 active file nodes = 530 retired records.
    assert_eq!(r3.chunks_deleted, 530);
    assert_eq!(r3.mutated_memory_ids.len(), 530);

    // Zero active hits remain after full retirement, while t=1500 historical query still finds v1.
    let active_hits = store
        .search(&MindfallSearch {
            tenant_id: 1,
            repo_id: Some(20),
            dense_query: Some(embedder.embed_one("func_000")),
            limit: 10,
            ..Default::default()
        })
        .unwrap();
    assert!(active_hits.is_empty());

    let hist_hits = store
        .search(&MindfallSearch {
            tenant_id: 1,
            repo_id: Some(20),
            as_of_ts: Some(1_500),
            dense_query: Some(embedder.embed_one("func_000")),
            limit: 10,
            ..Default::default()
        })
        .unwrap();
    assert!(!hist_hits.is_empty());

    // Plain (non-structural) sync_repo across > COMMIT_BATCH_SIZE (64) supersessions and deletes.
    let db_dir_plain = TempDir::new().unwrap();
    let repo_dir_plain = TempDir::new().unwrap();
    let store_plain = MindfallStore::create(db_dir_plain.path(), 32).unwrap();
    for i in 0..80 {
        fs::write(
            repo_dir_plain.path().join(format!("p_{i:03}.rs")),
            format!("pub fn plain_{i:03}() -> usize {{ {i} }}\n"),
        )
        .unwrap();
    }
    let p1 = sync_repo(&store_plain, &embedder, repo_dir_plain.path(), 1, 21, 1_000).unwrap();
    assert_eq!(p1.chunks_inserted, 80);

    for i in 0..70 {
        fs::write(
            repo_dir_plain.path().join(format!("p_{i:03}.rs")),
            format!("pub fn plain_{i:03}() -> usize {{ {} }}\n", i + 500),
        )
        .unwrap();
    }
    for i in 70..80 {
        fs::remove_file(repo_dir_plain.path().join(format!("p_{i:03}.rs"))).unwrap();
    }
    let p2 = sync_repo(&store_plain, &embedder, repo_dir_plain.path(), 1, 21, 2_000).unwrap();
    assert_eq!(p2.chunks_superseded, 70);
    assert_eq!(p2.chunks_deleted, 10);
    assert_eq!(p2.mutated_memory_ids.len(), 80);
    assert_eq!(
        store_plain
            .pending_kv_invalidation_receipts(1)
            .unwrap()
            .len(),
        80
    );
}

#[test]
fn batched_supersede_and_retire_reject_pk_overwrite_commit_errors_and_cold_reopen() {
    use mindfall::error::MindfallError;
    use mindfall::schema::VALID_OPEN_END;
    use mindfall::store::{MemoryInput, MemoryTrustRing};

    let db_dir = TempDir::new().unwrap();
    let mk =
        |id: i64, tenant_id: i64, lineage: i64, ring: MemoryTrustRing, ts: i64, vec_dim: usize| {
            MemoryInput {
                id,
                tenant_id,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "code".into(),
                origin_lineage_id: lineage,
                symbol_path: format!("s_{id}.rs"),
                content: format!("fn s_{id}() {{}}"),
                dense_vec: Some(vec![0.25; vec_dim]),
                sparse_terms: vec![(1, 1.0)],
                valid_from_ts: ts,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: ts,
                superseded_by: None,
                trust_ring: ring,
            }
        };

    {
        let store = MindfallStore::create(db_dir.path(), 8).unwrap();
        store
            .insert_memory_batch(&[
                mk(1, 1, 1, MemoryTrustRing::AssistantDerived, 1_000, 8),
                mk(2, 1, 2, MemoryTrustRing::AssistantDerived, 1_000, 8),
                mk(4, 1, 4, MemoryTrustRing::UserAsserted, 1_000, 8),
                mk(50, 2, 50, MemoryTrustRing::AssistantDerived, 1_000, 8),
                mk(100, 1, 100, MemoryTrustRing::AssistantDerived, i64::MAX, 8),
            ])
            .unwrap();

        // P0: AssistantDerived superseding its own row 1 with replacement id=4 (UserAsserted)
        // MUST fail closed instead of silently PK-upserting over higher-trust row 4.
        assert!(matches!(
            store.supersede_memory_batch(
                &[(1, mk(4, 1, 1, MemoryTrustRing::AssistantDerived, 2_000, 8))],
                2_000,
            ),
            Err(MindfallError::Validation(_))
        ));
        assert!(matches!(
            store.supersede_memory(
                1,
                &mk(4, 1, 1, MemoryTrustRing::AssistantDerived, 2_000, 8),
                2_000,
            ),
            Err(MindfallError::Validation(_))
        ));
        // P0: Replacement id colliding with another tenant's row (id=50) MUST fail closed.
        assert!(matches!(
            store.supersede_memory_batch(
                &[(1, mk(50, 1, 1, MemoryTrustRing::AssistantDerived, 2_000, 8))],
                2_000,
            ),
            Err(MindfallError::Validation(_))
        ));
        assert_eq!(
            store.get_memory(4).unwrap().unwrap().trust_ring,
            MemoryTrustRing::UserAsserted
        );
        assert_eq!(store.get_memory(50).unwrap().unwrap().tenant_id, 2);

        // P1: Commit-time failure (wrong dense_vec dim on 2nd entry) must NOT mutate DB or
        // burn kv_invalidation_outbox IDs!
        assert!(store
            .supersede_memory_batch(
                &[
                    (1, mk(10, 1, 1, MemoryTrustRing::AssistantDerived, 2_000, 8)),
                    (2, mk(11, 1, 2, MemoryTrustRing::AssistantDerived, 2_000, 4)),
                ],
                2_000,
            )
            .is_err());
        assert_eq!(store.get_memory(1).unwrap().unwrap().state, "active");
        assert!(store.get_memory(10).unwrap().is_none());
        assert!(store
            .pending_kv_invalidation_receipts(1)
            .unwrap()
            .is_empty());

        // Timestamp clamping (ts_ns <= valid_from_ts) clamps to valid_from_ts + 1,
        // and valid_from_ts == i64::MAX fails closed with overflow!
        assert!(matches!(
            store.supersede_memory_batch(
                &[(
                    100,
                    mk(101, 1, 100, MemoryTrustRing::AssistantDerived, 2_000, 8)
                )],
                2_000,
            ),
            Err(MindfallError::Validation(_))
        ));
        assert!(matches!(
            store.retire_memory_batch(&[100], 2_000),
            Err(MindfallError::Validation(_))
        ));

        store
            .supersede_memory_batch(
                &[(1, mk(10, 1, 1, MemoryTrustRing::AssistantDerived, 500, 8))],
                500,
            )
            .unwrap();
        let old1 = store.get_memory(1).unwrap().unwrap();
        let new10 = store.get_memory(10).unwrap().unwrap();
        assert_eq!(old1.valid_to_ts, 1_000);
        assert_eq!(new10.valid_from_ts, 1_001);
        // Outbox ID starts cleanly at 1 (proving earlier commit-time failure burned zero IDs!).
        let pending = store.pending_kv_invalidation_receipts(1).unwrap();
        assert_eq!(pending, vec![(1, 1)]);

        // P0: Replacement id colliding with already-superseded historical row (id=1) MUST fail closed.
        assert!(matches!(
            store.supersede_memory_batch(
                &[(2, mk(1, 1, 2, MemoryTrustRing::AssistantDerived, 3_000, 8))],
                3_000,
            ),
            Err(MindfallError::Validation(_))
        ));
        assert_eq!(store.get_memory(1).unwrap().unwrap().state, "superseded");
        assert_eq!(store.get_memory(2).unwrap().unwrap().state, "active");
    }

    // Read-only store rejects batched supersede & retire fail-closed.
    {
        let ro = MindfallStore::open_existing_read_only(db_dir.path()).unwrap();
        assert!(ro
            .supersede_memory_batch(
                &[(2, mk(20, 1, 2, MemoryTrustRing::AssistantDerived, 4_000, 8))],
                4_000,
            )
            .is_err());
        assert!(ro.retire_memory_batch(&[2], 4_000).is_err());
    }

    // Cold-cache reopen (empty id_to_rowid cache) with sparse IDs resolves cleanly via Query::pk.
    {
        let reopened = MindfallStore::open(db_dir.path()).unwrap();
        reopened
            .supersede_memory_batch(
                &[
                    (2, mk(20, 1, 2, MemoryTrustRing::AssistantDerived, 4_000, 8)),
                    (
                        50,
                        mk(51, 2, 50, MemoryTrustRing::AssistantDerived, 4_000, 8),
                    ),
                ],
                4_000,
            )
            .unwrap();
        reopened.retire_memory_batch(&[10, 20], 5_000).unwrap();
        assert_eq!(
            reopened.get_memory(20).unwrap().unwrap().state,
            "superseded"
        );
        assert_eq!(reopened.get_memory(51).unwrap().unwrap().state, "active");
    }
}

#[test]
fn streaming_sync_repo_batched_supersede_reports_progress_and_resumes() {
    use mindfall::ingest::{sync_repo_with_progress, COMMIT_BATCH_SIZE};
    use std::sync::atomic::Ordering;

    let db_dir = TempDir::new().unwrap();
    let repo_dir = TempDir::new().unwrap();
    let total_files = COMMIT_BATCH_SIZE + 8;
    for i in 0..total_files {
        fs::write(
            repo_dir.path().join(format!("p_{i:03}.rs")),
            format!("pub fn p_{i:03}() -> usize {{ {i} }}\n"),
        )
        .unwrap();
    }
    let store = MindfallStore::create(db_dir.path(), 64).unwrap();
    let healthy = HashEmbeddingProvider::new(64);
    let r1 = sync_repo(&store, &healthy, repo_dir.path(), 1, 30, 1_000).unwrap();
    assert_eq!(r1.chunks_inserted, total_files);

    // Modify all files so supersession spans 2 COMMIT_BATCH_SIZE batches.
    for i in 0..total_files {
        fs::write(
            repo_dir.path().join(format!("p_{i:03}.rs")),
            format!("pub fn p_{i:03}() -> usize {{ {} }}\n", i + 5_000),
        )
        .unwrap();
    }
    let flaky = FailAfterCallsEmbedder {
        inner: HashEmbeddingProvider::new(64),
        fail_after_texts: Some(COMMIT_BATCH_SIZE),
        embedded_count: std::sync::atomic::AtomicUsize::new(0),
    };
    let mut events: Vec<(&'static str, usize, usize, usize)> = Vec::new();
    let err = sync_repo_with_progress(&store, &flaky, repo_dir.path(), 1, 30, 2_000, |p| {
        events.push((p.phase, p.completed, p.total, p.batch_size));
    });
    assert!(err.is_err());
    assert_eq!(
        events,
        vec![(
            "supersede",
            COMMIT_BATCH_SIZE,
            total_files,
            COMMIT_BATCH_SIZE
        )]
    );

    // Resume commits only the remaining 8 modified chunks with zero re-embed of first batch.
    let resume_emb = FailAfterCallsEmbedder {
        inner: HashEmbeddingProvider::new(64),
        fail_after_texts: None,
        embedded_count: std::sync::atomic::AtomicUsize::new(0),
    };
    let mut resume_events = Vec::new();
    let r2 = sync_repo_with_progress(&store, &resume_emb, repo_dir.path(), 1, 30, 3_000, |p| {
        resume_events.push((p.phase, p.completed, p.total, p.batch_size));
    })
    .unwrap();
    assert_eq!(r2.chunks_unchanged, COMMIT_BATCH_SIZE);
    assert_eq!(r2.chunks_superseded, 8);
    assert_eq!(resume_emb.embedded_count.load(Ordering::Acquire), 8);
    assert_eq!(resume_events, vec![("supersede", 8, 8, 8)]);
}
