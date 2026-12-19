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
