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
