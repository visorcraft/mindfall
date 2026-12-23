//! Pure-Rust locked-corpus retrieval & Stage-2 reranker benchmark comparing:
//!   (A) v0.1.1 hybrid baseline (plain tokenize_code sparse + dense + ExactVector rerank)
//!   (B) v0.2.0 exact-symbol 2.5x sparse boost + LexicalSymbolReranker (top-30 -> top-10)
//!   (C) v0.2.0 exact-symbol 2.5x sparse boost + CandleCrossEncoderReranker (top-30 -> top-10)

use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

use mindfall::embedder::CandleBertEmbeddingProvider;
use mindfall::protocol::{
    format_match_centered_excerpt, EvidenceFormat, MemQueryOp, ProtocolContext, ProtocolExecutor,
    ProtocolOutcome, QueryMode,
};
use mindfall::reranker::{
    AdaptiveHybridReranker, CandleCrossEncoderReranker, LexicalSymbolReranker, RerankCandidate,
    Reranker,
};
use mindfall::schema::{mem_col, VALID_OPEN_END};
use mindfall::sha256_bytes_hex;
use mindfall::store::{MemoryInput, MindfallSearch, MindfallStore};
use mindfall::tokenizer::{
    encode_boosted_sparse_terms, encode_query_sparse_terms, is_english_stopword, term_id,
    tokenize_code, CutoffBm25Index,
};
use mongreldb_core::query::VectorMetric;
use mongreldb_core::{EmbeddingProvider, EmbeddingRequest, ExecutionControl, RowId, Value};
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
struct CorpusRow {
    id: i64,
    #[serde(default = "default_one")]
    tenant_id: i64,
    #[serde(default = "default_one")]
    repo_id: i64,
    #[serde(default = "default_active")]
    state: String,
    #[serde(default = "default_note")]
    memory_kind: String,
    #[serde(default)]
    origin_lineage_id: Option<i64>,
    #[serde(default)]
    symbol_path: String,
    content: String,
    #[serde(default = "default_ts")]
    valid_from_ts: i64,
    #[serde(default = "default_open_end")]
    valid_to_ts: i64,
    #[serde(default = "default_ts")]
    ingested_at: i64,
    #[serde(default)]
    superseded_by: Option<i64>,
}

fn default_one() -> i64 {
    1
}
fn default_active() -> String {
    "active".to_string()
}
fn default_note() -> String {
    "note".to_string()
}
fn default_ts() -> i64 {
    100
}
fn default_open_end() -> i64 {
    VALID_OPEN_END
}

#[derive(Debug, Deserialize)]
struct EvalQuery {
    query_id: i64,
    #[serde(default)]
    tenant_id: Option<i64>,
    #[serde(default)]
    domain: Option<String>,
    #[serde(default)]
    repo_id: Option<i64>,
    #[serde(default)]
    as_of_ts: Option<i64>,
    #[serde(default)]
    symbol_prefix: Option<String>,
    #[serde(default)]
    abstain: Option<bool>,
    query_text: String,
    #[serde(default)]
    gold_ids: Vec<i64>,
    #[serde(default)]
    stale_ids: Vec<i64>,
}

#[derive(Debug, Serialize)]
struct ExportedHit {
    id: i64,
    tenant_id: i64,
    repo_id: i64,
    state: String,
    symbol_path: String,
    content: String,
    valid_from_ts: i64,
    valid_to_ts: i64,
    #[serde(rename = "_score")]
    score: f64,
}

#[derive(Debug, Serialize)]
struct ExportedManifestRow {
    query_id: i64,
    domain: String,
    rust_retriever_mode: String,
    retrieval_ms: f64,
    hit_ids: Vec<i64>,
    hits: Vec<ExportedHit>,
}

#[derive(Debug, Clone, Serialize)]
struct ModeMetrics {
    mode: String,
    queries: usize,
    recall_at_3: f64,
    recall_at_5: f64,
    hit_at_10: f64,
    ndcg_at_10: f64,
    mrr_at_10: f64,
    stale_at_10: f64,
    p50_ms: f64,
    p95_ms: f64,
}

fn encode_plain_sparse(text: &str) -> Vec<(u32, f32)> {
    let tokens = tokenize_code(text);
    if tokens.is_empty() {
        return vec![(1, 1.0)];
    }
    let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
    for t in tokens {
        *counts.entry(term_id(&t)).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .map(|(tid, cnt)| (tid, 1.0 + (cnt as f32).ln()))
        .collect()
}

fn load_corpus(path: &Path) -> Vec<CorpusRow> {
    let mut rows = Vec::new();
    if path.extension().and_then(|s| s.to_str()) == Some("gz") {
        let mut child = Command::new("gzip")
            .arg("-dc")
            .arg(path)
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn gzip -dc");
        let stdout = child.stdout.take().expect("gzip stdout");
        let reader = BufReader::new(stdout);
        for line in reader.lines() {
            let line = line.expect("read line");
            if !line.trim().is_empty() {
                rows.push(serde_json::from_str(&line).expect("parse corpus row"));
            }
        }
        let status = child.wait().expect("wait gzip");
        assert!(status.success(), "gzip -dc failed");
    } else {
        let f = File::open(path).expect("open corpus");
        for line in BufReader::new(f).lines() {
            let line = line.expect("read line");
            if !line.trim().is_empty() {
                rows.push(serde_json::from_str(&line).expect("parse corpus row"));
            }
        }
    }
    rows
}

fn load_queries(path: &Path) -> Vec<EvalQuery> {
    let f = File::open(path).expect("open queries");
    BufReader::new(f)
        .lines()
        .filter_map(|l| {
            let s = l.ok()?;
            if s.trim().is_empty() {
                None
            } else {
                Some(serde_json::from_str(&s).expect("parse query"))
            }
        })
        .collect()
}

fn load_f32_matrix(path: &Path, rows: usize, dim: usize) -> Vec<f32> {
    let mut f = File::open(path).expect("open embeddings f32");
    let expected_bytes = rows * dim * 4;
    let mut buf = vec![0u8; expected_bytes];
    f.read_exact(&mut buf).expect("read embeddings f32");
    let mut out = Vec::with_capacity(rows * dim);
    for &chunk in buf.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    out
}

fn ingest_store(
    db_dir: &Path,
    corpus: &[CorpusRow],
    embs: &[f32],
    dim: usize,
    boosted_sparse: bool,
) -> MindfallStore {
    let store = MindfallStore::create_for_bench(
        db_dir,
        dim as u32,
        mongreldb_core::schema::AnnQuantization::Dense,
    )
    .expect("create bench store");
    let batch_size = 512;
    let mut skipped_non_positive = 0usize;
    for chunk_start in (0..corpus.len()).step_by(batch_size) {
        let chunk_end = (chunk_start + batch_size).min(corpus.len());
        let mut batch = Vec::with_capacity(chunk_end - chunk_start);
        for (offset, row) in corpus[chunk_start..chunk_end].iter().enumerate() {
            if row.id <= 0 {
                skipped_non_positive += 1;
                continue;
            }
            let idx = chunk_start + offset;
            let vec_slice = &embs[idx * dim..(idx + 1) * dim];
            let sparse_text = if row.symbol_path.is_empty() {
                row.content.clone()
            } else {
                format!("{} {}", row.symbol_path, row.content)
            };
            let sparse_terms = if boosted_sparse {
                encode_boosted_sparse_terms(&sparse_text, 2.5)
            } else {
                encode_plain_sparse(&sparse_text)
            };
            batch.push(MemoryInput {
                id: row.id,
                tenant_id: row.tenant_id,
                repo_id: row.repo_id,
                state: row.state.clone(),
                memory_kind: row.memory_kind.clone(),
                origin_lineage_id: row.origin_lineage_id.unwrap_or(row.id),
                symbol_path: row.symbol_path.clone(),
                content: row.content.clone(),
                dense_vec: Some(vec_slice.to_vec()),
                sparse_terms,
                valid_from_ts: row.valid_from_ts,
                valid_to_ts: row.valid_to_ts,
                ingested_at: row.ingested_at,
                superseded_by: row.superseded_by,
            });
        }
        if !batch.is_empty() {
            store.insert_memory_batch(&batch).expect("insert batch");
        }
    }
    if skipped_non_positive > 0 {
        eprintln!(
            "[bench] skipped {skipped_non_positive} corpus row(s) with non-positive id (preserving existing ids)"
        );
    }
    store.flush_all().expect("flush bench store");
    store
}

fn build_boosted_bm25_index(corpus: &[CorpusRow]) -> CutoffBm25Index {
    let t0 = Instant::now();
    let mut bm25 = CutoffBm25Index::new();
    for row in corpus {
        if row.id <= 0 {
            continue;
        }
        let sparse_text = if row.symbol_path.is_empty() {
            row.content.clone()
        } else {
            format!("{} {}", row.symbol_path, row.content)
        };
        bm25.add_document_boosted(row.ingested_at, &sparse_text);
    }
    eprintln!(
        "[bench] Built CutoffBm25Index (boosted sym: terms) over {} docs in {:.2}s",
        corpus.len(),
        t0.elapsed().as_secs_f64()
    );
    bm25
}

fn ingest_store_bm25(
    db_dir: &Path,
    corpus: &[CorpusRow],
    embs: &[f32],
    dim: usize,
    bm25: &CutoffBm25Index,
) -> MindfallStore {
    let store = MindfallStore::create_for_bench(
        db_dir,
        dim as u32,
        mongreldb_core::schema::AnnQuantization::Dense,
    )
    .expect("create bm25 bench store");
    let batch_size = 512;
    let mut skipped_non_positive = 0usize;
    for chunk_start in (0..corpus.len()).step_by(batch_size) {
        let chunk_end = (chunk_start + batch_size).min(corpus.len());
        let mut batch = Vec::with_capacity(chunk_end - chunk_start);
        for (offset, row) in corpus[chunk_start..chunk_end].iter().enumerate() {
            if row.id <= 0 {
                skipped_non_positive += 1;
                continue;
            }
            let idx = chunk_start + offset;
            let vec_slice = &embs[idx * dim..(idx + 1) * dim];
            let sparse_text = if row.symbol_path.is_empty() {
                row.content.clone()
            } else {
                format!("{} {}", row.symbol_path, row.content)
            };
            let sparse_terms = bm25.encode_doc_boosted_at(&sparse_text, i64::MAX, 2.5);
            batch.push(MemoryInput {
                id: row.id,
                tenant_id: row.tenant_id,
                repo_id: row.repo_id,
                state: row.state.clone(),
                memory_kind: row.memory_kind.clone(),
                origin_lineage_id: row.origin_lineage_id.unwrap_or(row.id),
                symbol_path: row.symbol_path.clone(),
                content: row.content.clone(),
                dense_vec: Some(vec_slice.to_vec()),
                sparse_terms,
                valid_from_ts: row.valid_from_ts,
                valid_to_ts: row.valid_to_ts,
                ingested_at: row.ingested_at,
                superseded_by: row.superseded_by,
            });
        }
        if !batch.is_empty() {
            store
                .insert_memory_batch(&batch)
                .expect("insert bm25 batch");
        }
    }
    if skipped_non_positive > 0 {
        eprintln!(
            "[bench] skipped {skipped_non_positive} corpus row(s) with non-positive id (preserving existing ids)"
        );
    }
    store.flush_all().expect("flush bm25 bench store");
    store
}

fn approx_tokens(text: &str) -> usize {
    // Conservative approximation matching SentencePiece/BPE ratio on code + prose.
    text.split_whitespace().count().max(text.len() / 4)
}

fn best_query_window_offset_tokens(content: &str, query_terms: &HashSet<String>) -> usize {
    if query_terms.is_empty() {
        return 0;
    }
    let words: Vec<&str> = content.split_whitespace().collect();
    if words.len() <= 200 {
        return 0;
    }
    let win = 160usize.min(words.len());
    let mut best_start = 0usize;
    let mut best_hits = 0usize;
    for start in (0..words.len()).step_by(40) {
        let end = (start + win).min(words.len());
        let mut hits = 0usize;
        for w in &words[start..end] {
            let norm = w
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '_')
                .to_ascii_lowercase();
            if query_terms.contains(&norm) {
                hits += 1;
            }
        }
        if hits > best_hits {
            best_hits = hits;
            best_start = start;
        }
    }
    best_start
}

fn extract_hit_ids(hits: &[mongreldb_core::query::SearchHit]) -> Vec<(i64, f64)> {
    hits.iter()
        .filter_map(|h| {
            let id = h.cells.iter().find_map(|(cid, val)| {
                if *cid == mem_col::ID {
                    match val {
                        Value::Int64(id) => Some(*id),
                        _ => None,
                    }
                } else {
                    None
                }
            })?;
            Some((id, h.final_score))
        })
        .collect()
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn eval_mode(
    mode_name: &str,
    store: &MindfallStore,
    queries: &[EvalQuery],
    query_vecs: &[Vec<f32>],
    boosted_sparse: bool,
    reranker: Option<&dyn Reranker>,
    stage1_limit: usize,
) -> ModeMetrics {
    let mut sum_r3 = 0.0;
    let mut sum_r5 = 0.0;
    let mut sum_h10 = 0.0;
    let mut sum_ndcg10 = 0.0;
    let mut sum_mrr10 = 0.0;
    let mut sum_stale10 = 0.0;
    let mut valid_n = 0usize;
    let mut latencies_ms = Vec::with_capacity(queries.len());

    for (q, qvec) in queries.iter().zip(query_vecs.iter()) {
        if q.gold_ids.is_empty() {
            continue;
        }
        valid_n += 1;
        let t0 = Instant::now();
        let sparse_query = if boosted_sparse {
            encode_boosted_sparse_terms(&q.query_text, 2.5)
        } else {
            encode_plain_sparse(&q.query_text)
        };
        let req = MindfallSearch {
            tenant_id: 1,
            repo_id: q.repo_id,
            as_of_ts: q.as_of_ts,
            symbol_prefix: None,
            use_fm_for_symbol_prefix: false,
            content_contains: None,
            dense_query: Some(qvec.clone()),
            sparse_query: Some(sparse_query),
            minhash_members: None,
            rerank_exact_vector: true,
            rerank_metric: VectorMetric::Cosine,
            rerank_weight: 1.0,
            fusion_constant: 60,
            limit: stage1_limit,
            candidate_k: 64.max(stage1_limit),
        };
        let raw_hits = store.search(&req).expect("search");
        let pairs: Vec<(i64, f64)> = raw_hits
            .iter()
            .filter_map(|h| {
                let id = h.cells.iter().find_map(|(cid, val)| {
                    if *cid == mem_col::ID {
                        match val {
                            Value::Int64(id) => Some(*id),
                            _ => None,
                        }
                    } else {
                        None
                    }
                })?;
                Some((id, h.final_score))
            })
            .collect();

        let ranked_ids: Vec<i64> = if let Some(rr) = reranker {
            let ids: Vec<i64> = pairs.iter().map(|(id, _)| *id).collect();
            let recs = store.get_memories(&ids).expect("get_memories");
            let cands: Vec<RerankCandidate> = pairs
                .iter()
                .filter_map(|(id, base)| {
                    let rec = recs.get(id)?;
                    Some(RerankCandidate {
                        id: *id,
                        symbol_path: rec.symbol_path.clone(),
                        content: rec.content.clone(),
                        base_score: *base,
                    })
                })
                .collect();
            let scores = rr
                .score(&q.query_text, &[], &cands)
                .expect("reranker score");
            let mut scored: Vec<(i64, f64)> =
                cands.iter().zip(scores).map(|(c, s)| (c.id, s)).collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            scored.into_iter().take(10).map(|(id, _)| id).collect()
        } else {
            pairs.into_iter().take(10).map(|(id, _)| id).collect()
        };
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        latencies_ms.push(dt_ms);

        let gold: HashSet<i64> = q.gold_ids.iter().copied().collect();
        let stale: HashSet<i64> = q.stale_ids.iter().copied().collect();

        let hits3 = ranked_ids
            .iter()
            .take(3)
            .filter(|id| gold.contains(id))
            .count();
        let hits5 = ranked_ids
            .iter()
            .take(5)
            .filter(|id| gold.contains(id))
            .count();
        let hits10 = ranked_ids
            .iter()
            .take(10)
            .filter(|id| gold.contains(id))
            .count();
        let stale10 = ranked_ids
            .iter()
            .take(10)
            .filter(|id| stale.contains(id))
            .count();

        sum_r3 += (hits3 as f64) / (gold.len() as f64);
        sum_r5 += (hits5 as f64) / (gold.len() as f64);
        if hits10 > 0 {
            sum_h10 += 1.0;
        }
        if stale10 > 0 {
            sum_stale10 += 1.0;
        }
        if let Some(pos) = ranked_ids.iter().take(10).position(|id| gold.contains(id)) {
            sum_mrr10 += 1.0 / ((pos + 1) as f64);
        }
        let mut dcg = 0.0;
        for (rank, id) in ranked_ids.iter().take(10).enumerate() {
            if gold.contains(id) {
                dcg += 1.0 / ((rank as f64) + 2.0).log2();
            }
        }
        let mut idcg = 0.0;
        for rank in 0..gold.len().min(10) {
            idcg += 1.0 / ((rank as f64) + 2.0).log2();
        }
        if idcg > 0.0 {
            sum_ndcg10 += dcg / idcg;
        }
        let _ = q.query_id;
    }

    latencies_ms.sort_by(|a, b| a.total_cmp(b));
    let n = valid_n.max(1) as f64;
    ModeMetrics {
        mode: mode_name.to_string(),
        queries: valid_n,
        recall_at_3: sum_r3 / n,
        recall_at_5: sum_r5 / n,
        hit_at_10: sum_h10 / n,
        ndcg_at_10: sum_ndcg10 / n,
        mrr_at_10: sum_mrr10 / n,
        stale_at_10: sum_stale10 / n,
        p50_ms: percentile(&latencies_ms, 0.50),
        p95_ms: percentile(&latencies_ms, 0.95),
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut corpus_path: Option<PathBuf> = None;
    let mut queries_path: Option<PathBuf> = None;
    let mut embs_f32_path: Option<PathBuf> = None;
    let mut embedder_dir: Option<PathBuf> = None;
    let mut reranker_dir: Option<PathBuf> = None;
    let mut work_dir = PathBuf::from("/tmp/mindfall_bench_work");
    let mut replay_protocol = false;
    let mut bench_get_memories = false;
    let mut parent_window = false;
    let mut compact_tokens: Option<usize> = None;
    let mut export_manifest: Option<PathBuf> = None;
    let mut export_mode = String::from("stopword_rrf");
    let mut export_top_k: usize = 5;
    let mut export_use_symbol_prefix = false;
    let mut reuse_db = false;
    let mut compact_hit_tokens: Option<usize> = None;
    let mut audit_misses = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--corpus" => {
                i += 1;
                corpus_path = Some(PathBuf::from(&args[i]));
            }
            "--queries" => {
                i += 1;
                queries_path = Some(PathBuf::from(&args[i]));
            }
            "--embeddings-f32" => {
                i += 1;
                embs_f32_path = Some(PathBuf::from(&args[i]));
            }
            "--embedder-dir" => {
                i += 1;
                embedder_dir = Some(PathBuf::from(&args[i]));
            }
            "--reranker-dir" => {
                i += 1;
                reranker_dir = Some(PathBuf::from(&args[i]));
            }
            "--work-dir" => {
                i += 1;
                work_dir = PathBuf::from(&args[i]);
            }
            "--replay-protocol" => {
                replay_protocol = true;
            }
            "--bench-get-memories" => {
                bench_get_memories = true;
            }
            "--parent-window" => {
                parent_window = true;
            }
            "--compact-tokens" => {
                i += 1;
                compact_tokens = Some(args[i].parse().expect("invalid --compact-tokens"));
            }
            "--export-manifest" => {
                i += 1;
                export_manifest = Some(PathBuf::from(&args[i]));
            }
            "--export-mode" => {
                i += 1;
                export_mode = args[i].clone();
            }
            "--top-k" => {
                i += 1;
                export_top_k = args[i].parse().expect("invalid --top-k");
                assert!(export_top_k >= 1, "--top-k must be >= 1");
            }
            "--use-symbol-prefix" => {
                export_use_symbol_prefix = true;
            }
            "--reuse-db" => {
                reuse_db = true;
            }
            "--compact-hit-tokens" => {
                i += 1;
                compact_hit_tokens = Some(args[i].parse().expect("invalid --compact-hit-tokens"));
            }
            "--audit-misses" => {
                audit_misses = true;
            }
            other => {
                eprintln!("unknown arg: {other}");
                process::exit(2);
            }
        }
        i += 1;
    }

    let corpus_path = corpus_path.expect("--corpus required");
    let queries_path = queries_path.expect("--queries required");
    let embs_f32_path = embs_f32_path.expect("--embeddings-f32 required");
    let embedder_dir = embedder_dir.expect("--embedder-dir required");

    let t_start = Instant::now();
    eprintln!("[bench] Loading corpus from {}...", corpus_path.display());
    let corpus = load_corpus(&corpus_path);
    let queries = load_queries(&queries_path);
    eprintln!(
        "[bench] Loaded {} corpus rows, {} queries in {:.1}s",
        corpus.len(),
        queries.len(),
        t_start.elapsed().as_secs_f64()
    );

    let embedder =
        Arc::new(CandleBertEmbeddingProvider::from_dir(&embedder_dir).expect("load embedder"));
    let dim = embedder.dimension() as usize;
    let embs = load_f32_matrix(&embs_f32_path, corpus.len(), dim);

    eprintln!(
        "[bench] Embedding {} queries with Mindfall-P2c-{}d...",
        queries.len(),
        dim
    );
    let ctrl = ExecutionControl::new(None);
    let mut query_vecs = Vec::with_capacity(queries.len());
    for chunk in queries.chunks(16) {
        let refs: Vec<&str> = chunk.iter().map(|q| q.query_text.as_str()).collect();
        let resp = embedder
            .embed(EmbeddingRequest {
                texts: &refs,
                control: &ctrl,
                trace_id: "bench-queries",
            })
            .expect("embed queries");
        query_vecs.extend(resp.vectors);
    }

    let is_bm25_mode = export_mode.starts_with("bm25_idf_");
    let db_export_dir = if is_bm25_mode {
        work_dir.join("db_export_bm25")
    } else {
        work_dir.join("db_export")
    };
    let can_reuse = reuse_db && export_manifest.is_some() && db_export_dir.exists();
    if !can_reuse {
        let _ = std::fs::remove_dir_all(&work_dir);
    }
    std::fs::create_dir_all(&work_dir).expect("create work_dir");

    if let Some(manifest_path) = export_manifest {
        let bm25_index = if is_bm25_mode {
            Some(build_boosted_bm25_index(&corpus))
        } else {
            None
        };
        let store_exp = if can_reuse {
            eprintln!(
                "[bench] Reusing existing DB at {}...",
                db_export_dir.display()
            );
            MindfallStore::open(&db_export_dir).expect("reuse export db")
        } else if let Some(bm25) = bm25_index.as_ref() {
            ingest_store_bm25(&db_export_dir, &corpus, &embs, dim, bm25)
        } else {
            let use_boosted = export_mode != "v011";
            ingest_store(&db_export_dir, &corpus, &embs, dim, use_boosted)
        };
        let corpus_by_id: HashMap<i64, &CorpusRow> = corpus
            .iter()
            .filter(|r| r.id > 0)
            .map(|r| (r.id, r))
            .collect();
        let adaptive_rr: Option<Box<dyn Reranker>> = match export_mode.as_str() {
            "v011" | "stopword_rrf" | "bm25_idf_rrf" => None,
            "lexical_rrf" | "bm25_idf_lexical" => Some(Box::new(LexicalSymbolReranker::default())),
            "adaptive_rerank" | "bm25_idf_adaptive" => {
                let rr_dir = reranker_dir
                    .as_ref()
                    .expect("--reranker-dir required for adaptive rerank export");
                let inner =
                    CandleCrossEncoderReranker::from_dir(rr_dir).expect("load cross-encoder");
                Some(Box::new(AdaptiveHybridReranker::new(inner)))
            }
            other => {
                eprintln!(
                    "invalid --export-mode: {other} (expected v011|stopword_rrf|lexical_rrf|adaptive_rerank|bm25_idf_rrf|bm25_idf_lexical|bm25_idf_adaptive)"
                );
                process::exit(2);
            }
        };
        if let Some(parent) = manifest_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).expect("create manifest parent dir");
            }
        }
        let mut out_bytes: Vec<u8> = Vec::new();
        let mut dom_stats: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
        let mut tot_n = 0usize;
        let mut tot_any = 0usize;
        let mut tot_all = 0usize;
        let stage1_limit = if adaptive_rr.is_some() || audit_misses {
            50.max(export_top_k)
        } else {
            export_top_k
        };

        // Audit accumulators: domain -> [n, d5,d8,d10,d20,d50, s5,s8,s10,s20,s50, h5,h8,h10,h20,h50,
        //                               raw2048_gold_in, raw2048_gold_truncated, raw2048_gold_beyond,
        //                               mc5_380_hits, mc8_240_hits]
        let mut audit_dom: BTreeMap<String, [usize; 21]> = BTreeMap::new();
        let mut miss_details: Vec<serde_json::Value> = Vec::new();

        for (q, qvec) in queries.iter().zip(query_vecs.iter()) {
            let t0 = Instant::now();
            let sparse_query = if let Some(bm25) = bm25_index.as_ref() {
                bm25.encode_query_boosted_at(&q.query_text, q.as_of_ts.unwrap_or(i64::MAX), 2.5)
            } else if export_mode == "v011" {
                encode_plain_sparse(&q.query_text)
            } else {
                encode_query_sparse_terms(&q.query_text, 2.5)
            };
            let req = MindfallSearch {
                tenant_id: q.tenant_id.unwrap_or(1),
                repo_id: q.repo_id,
                as_of_ts: q.as_of_ts,
                symbol_prefix: if export_use_symbol_prefix {
                    q.symbol_prefix.clone()
                } else {
                    None
                },
                use_fm_for_symbol_prefix: export_use_symbol_prefix,
                content_contains: None,
                dense_query: Some(qvec.clone()),
                sparse_query: Some(sparse_query.clone()),
                minhash_members: None,
                rerank_exact_vector: export_mode == "v011",
                rerank_metric: VectorMetric::Cosine,
                rerank_weight: if export_mode == "v011" { 1.0 } else { 0.0 },
                fusion_constant: 60,
                limit: stage1_limit,
                candidate_k: 100.max(stage1_limit),
            };
            let raw_hits = store_exp.search(&req).expect("export search");
            let pairs = extract_hit_ids(&raw_hits);
            let score_map: BTreeMap<i64, f64> = pairs.iter().copied().collect();
            let ranked_pairs: Vec<(i64, f64)> = if let Some(rr) = adaptive_rr.as_deref() {
                let cands: Vec<RerankCandidate> = pairs
                    .iter()
                    .filter_map(|(id, base)| {
                        let rec = corpus_by_id.get(id)?;
                        Some(RerankCandidate {
                            id: *id,
                            symbol_path: rec.symbol_path.clone(),
                            content: rec.content.clone(),
                            base_score: *base,
                        })
                    })
                    .collect();
                let scores = rr
                    .score(&q.query_text, &[], &cands)
                    .expect("adaptive rerank score");
                let mut scored: Vec<(i64, f64)> =
                    cands.iter().zip(scores).map(|(c, s)| (c.id, s)).collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                scored.into_iter().take(export_top_k).collect()
            } else {
                pairs.iter().copied().take(export_top_k).collect()
            };
            let retrieval_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut hit_ids = Vec::with_capacity(ranked_pairs.len());
            let mut hits = Vec::with_capacity(ranked_pairs.len());
            for (id, sc) in ranked_pairs {
                if let Some(rec) = corpus_by_id.get(&id) {
                    let content = match compact_hit_tokens {
                        Some(max_tok) => {
                            format_match_centered_excerpt(&rec.content, &q.query_text, &[], max_tok)
                        }
                        None => rec.content.clone(),
                    };
                    hit_ids.push(id);
                    hits.push(ExportedHit {
                        id: rec.id,
                        tenant_id: rec.tenant_id,
                        repo_id: rec.repo_id,
                        state: rec.state.clone(),
                        symbol_path: rec.symbol_path.clone(),
                        content,
                        valid_from_ts: rec.valid_from_ts,
                        valid_to_ts: rec.valid_to_ts,
                        score: score_map.get(&id).copied().unwrap_or(sc),
                    });
                }
            }
            let domain = q.domain.clone().unwrap_or_else(|| "unknown".into());
            let is_answerable = !q.abstain.unwrap_or(false) && !q.gold_ids.is_empty();
            if is_answerable {
                let gold: HashSet<i64> = q.gold_ids.iter().copied().collect();
                let got: HashSet<i64> = hit_ids.iter().copied().collect();
                let any_hit = usize::from(gold.iter().any(|g| got.contains(g)));
                let all_hit = usize::from(gold.iter().all(|g| got.contains(g)));
                let entry = dom_stats.entry(domain.clone()).or_insert((0, 0, 0));
                entry.0 += 1;
                entry.1 += any_hit;
                entry.2 += all_hit;
                tot_n += 1;
                tot_any += any_hit;
                tot_all += all_hit;

                if audit_misses {
                    let dense_req = MindfallSearch {
                        tenant_id: q.tenant_id.unwrap_or(1),
                        repo_id: q.repo_id,
                        as_of_ts: q.as_of_ts,
                        symbol_prefix: None,
                        use_fm_for_symbol_prefix: false,
                        content_contains: None,
                        dense_query: Some(qvec.clone()),
                        sparse_query: None,
                        minhash_members: None,
                        rerank_exact_vector: false,
                        rerank_metric: VectorMetric::Cosine,
                        rerank_weight: 0.0,
                        fusion_constant: 60,
                        limit: 50,
                        candidate_k: 100,
                    };
                    let sparse_req = MindfallSearch {
                        dense_query: None,
                        sparse_query: Some(sparse_query.clone()),
                        ..dense_req.clone()
                    };
                    let d_ids: Vec<i64> =
                        extract_hit_ids(&store_exp.search(&dense_req).expect("audit dense"))
                            .into_iter()
                            .map(|(id, _)| id)
                            .collect();
                    let s_ids: Vec<i64> =
                        extract_hit_ids(&store_exp.search(&sparse_req).expect("audit sparse"))
                            .into_iter()
                            .map(|(id, _)| id)
                            .collect();
                    let h_ids: Vec<i64> = pairs.iter().map(|(id, _)| *id).collect();
                    let best_rank = |lst: &[i64]| -> Option<usize> {
                        lst.iter().position(|id| gold.contains(id)).map(|p| p + 1)
                    };
                    let d_rank = best_rank(&d_ids);
                    let s_rank = best_rank(&s_ids);
                    let h_rank = best_rank(&h_ids);
                    let a = audit_dom.entry(domain.clone()).or_insert([0; 21]);
                    a[0] += 1;
                    for (ci, &k) in [5usize, 8, 10, 20, 50].iter().enumerate() {
                        if d_rank.is_some_and(|r| r <= k) {
                            a[1 + ci] += 1;
                        }
                        if s_rank.is_some_and(|r| r <= k) {
                            a[6 + ci] += 1;
                        }
                        if h_rank.is_some_and(|r| r <= k) {
                            a[11 + ci] += 1;
                        }
                    }
                    // Truncation / MatchCentered audit on final top-5 and Stage-1 top-8.
                    let q_terms: HashSet<String> = tokenize_code(&q.query_text)
                        .into_iter()
                        .filter(|t| !is_english_stopword(t) && t.len() >= 2)
                        .collect();
                    let mut cum_tok = 0usize;
                    let mut saw_gold_raw = false;
                    let mut saw_gold_trunc = false;
                    let mut saw_gold_beyond = false;
                    for &hid in &hit_ids {
                        if let Some(rec) = corpus_by_id.get(&hid) {
                            let htok = approx_tokens(&rec.content);
                            if gold.contains(&hid) {
                                if cum_tok >= 2048 {
                                    saw_gold_beyond = true;
                                } else {
                                    let win_tok =
                                        best_query_window_offset_tokens(&rec.content, &q_terms);
                                    if cum_tok + win_tok + 40 >= 2048 {
                                        saw_gold_trunc = true;
                                    } else {
                                        saw_gold_raw = true;
                                    }
                                }
                            }
                            cum_tok += htok;
                        }
                    }
                    if saw_gold_raw {
                        a[16] += 1;
                    } else if saw_gold_trunc {
                        a[17] += 1;
                    } else if saw_gold_beyond {
                        a[18] += 1;
                    }
                    let mc5_tot: usize = hit_ids
                        .iter()
                        .filter_map(|id| corpus_by_id.get(id))
                        .map(|r| {
                            approx_tokens(&format_match_centered_excerpt(
                                &r.content,
                                &q.query_text,
                                &[],
                                380,
                            ))
                        })
                        .sum();
                    if any_hit == 1 && mc5_tot <= 2048 {
                        a[19] += 1;
                    }
                    let h8_any = h_ids.iter().take(8).any(|id| gold.contains(id));
                    let mc8_tot: usize = h_ids
                        .iter()
                        .take(8)
                        .filter_map(|id| corpus_by_id.get(id))
                        .map(|r| {
                            approx_tokens(&format_match_centered_excerpt(
                                &r.content,
                                &q.query_text,
                                &[],
                                240,
                            ))
                        })
                        .sum();
                    if h8_any && mc8_tot <= 2048 {
                        a[20] += 1;
                    }
                    if any_hit == 0 {
                        miss_details.push(serde_json::json!({
                            "query_id": q.query_id,
                            "domain": domain,
                            "gold_ids": q.gold_ids,
                            "dense_rank": d_rank,
                            "bm25_idf_rank": s_rank,
                            "hybrid_rank": h_rank,
                        }));
                    }
                }
            }
            let row = ExportedManifestRow {
                query_id: q.query_id,
                domain,
                rust_retriever_mode: export_mode.clone(),
                retrieval_ms,
                hit_ids,
                hits,
            };
            serde_json::to_writer(&mut out_bytes, &row).expect("serialize manifest row");
            out_bytes.push(b'\n');
        }
        let mut f = File::create(&manifest_path).expect("create manifest file");
        f.write_all(&out_bytes).expect("write manifest file");
        let sha = sha256_bytes_hex(&out_bytes);
        let mut summary = serde_json::json!({
            "manifest_path": manifest_path.display().to_string(),
            "manifest_sha256": sha,
            "rust_retriever_mode": export_mode,
            "queries": queries.len(),
            "top_k": export_top_k,
            "compact_hit_tokens": compact_hit_tokens,
            "answerable_queries": tot_n,
            "gold_any_at_k": if tot_n > 0 { tot_any as f64 / tot_n as f64 } else { 0.0 },
            "gold_all_at_k": if tot_n > 0 { tot_all as f64 / tot_n as f64 } else { 0.0 },
            "per_domain": dom_stats.into_iter().map(|(d, (n, a, al))| {
                (d, serde_json::json!({
                    "n": n,
                    "gold_any": a,
                    "gold_all": al,
                }))
            }).collect::<BTreeMap<_, _>>(),
        });
        if audit_misses {
            let mut tot_a = [0usize; 21];
            let mut per_dom_audit = BTreeMap::new();
            for (d, a) in &audit_dom {
                for i in 0..21 {
                    tot_a[i] += a[i];
                }
                per_dom_audit.insert(
                    d.clone(),
                    serde_json::json!({
                        "n": a[0],
                        "dense_at_5_8_10_20_50": [a[1], a[2], a[3], a[4], a[5]],
                        "bm25_idf_at_5_8_10_20_50": [a[6], a[7], a[8], a[9], a[10]],
                        "hybrid_at_5_8_10_20_50": [a[11], a[12], a[13], a[14], a[15]],
                        "raw2048_gold_ok_trunc_beyond": [a[16], a[17], a[18]],
                        "mc5_380_gold_in_2048": a[19],
                        "mc8_240_gold_in_2048": a[20],
                    }),
                );
            }
            summary["audit_total"] = serde_json::json!({
                "n": tot_a[0],
                "dense_at_5_8_10_20_50": [tot_a[1], tot_a[2], tot_a[3], tot_a[4], tot_a[5]],
                "bm25_idf_at_5_8_10_20_50": [tot_a[6], tot_a[7], tot_a[8], tot_a[9], tot_a[10]],
                "hybrid_at_5_8_10_20_50": [tot_a[11], tot_a[12], tot_a[13], tot_a[14], tot_a[15]],
                "raw2048_gold_ok_trunc_beyond": [tot_a[16], tot_a[17], tot_a[18]],
                "mc5_380_gold_in_2048": tot_a[19],
                "mc8_240_gold_in_2048": tot_a[20],
            });
            summary["audit_per_domain"] = serde_json::json!(per_dom_audit);
            summary["misses_count"] = serde_json::json!(miss_details.len());
            let miss_path = manifest_path.with_extension("misses.json");
            std::fs::write(
                &miss_path,
                serde_json::to_string_pretty(&miss_details).unwrap(),
            )
            .expect("write miss audit json");
            summary["misses_path"] = serde_json::json!(miss_path.display().to_string());
        }
        println!("{}", serde_json::to_string_pretty(&summary).unwrap());
        return;
    }

    eprintln!("[bench] Ingesting v0.1.1 baseline store (plain sparse)...");
    let store_v1 = ingest_store(&work_dir.join("db_v011"), &corpus, &embs, dim, false);
    let m_v1 = eval_mode(
        "v0.1.1_hybrid_baseline",
        &store_v1,
        &queries,
        &query_vecs,
        false,
        None,
        10,
    );
    drop(store_v1);

    eprintln!("[bench] Ingesting v0.2.0 boosted store (2.5x exact-symbol sparse)...");
    let store_v2 = ingest_store(&work_dir.join("db_v020"), &corpus, &embs, dim, true);
    let lex_rr = LexicalSymbolReranker::default();
    let m_v2_lex = eval_mode(
        "v0.2.0_symbol_boost_plus_lexical_reranker",
        &store_v2,
        &queries,
        &query_vecs,
        true,
        Some(&lex_rr),
        30,
    );

    let mut results = vec![m_v1, m_v2_lex];
    let mut ce_rr_arc: Option<Arc<dyn Reranker>> = None;
    if let Some(rr_dir) = reranker_dir {
        eprintln!(
            "[bench] Loading CandleCrossEncoderReranker from {}...",
            rr_dir.display()
        );
        let ce_rr =
            Arc::new(CandleCrossEncoderReranker::from_dir(&rr_dir).expect("load cross-encoder"));
        let m_v2_ce = eval_mode(
            "v0.2.0_symbol_boost_plus_minilm_cross_encoder",
            &store_v2,
            &queries,
            &query_vecs,
            true,
            Some(ce_rr.as_ref()),
            30,
        );
        results.push(m_v2_ce);
        ce_rr_arc = Some(ce_rr);
    }

    if replay_protocol {
        let ev_fmt = match compact_tokens {
            Some(n) => EvidenceFormat::MatchCentered { max_tokens: n },
            None => EvidenceFormat::Full,
        };
        let replay_default = eval_protocol_replay(
            "protocol_replay_default_opt_in_off",
            &store_v2,
            Arc::clone(&embedder),
            None,
            &queries,
            parent_window,
            ev_fmt,
        );
        eprintln!(
            "[bench] protocol_replay default: {}",
            serde_json::to_string(&replay_default).unwrap()
        );
        if let Some(rr) = ce_rr_arc {
            let replay_rr = eval_protocol_replay(
                "protocol_replay_with_cross_encoder",
                &store_v2,
                Arc::clone(&embedder),
                Some(rr),
                &queries,
                parent_window,
                ev_fmt,
            );
            eprintln!(
                "[bench] protocol_replay reranked: {}",
                serde_json::to_string(&replay_rr).unwrap()
            );
        }
    }

    if bench_get_memories {
        drop(store_v2);
        let gm = bench_fresh_reads(&work_dir.join("db_v020"), &corpus);
        eprintln!(
            "[bench] get_memories micro-bench: {}",
            serde_json::to_string_pretty(&gm).unwrap()
        );
    }

    println!("{}", serde_json::to_string_pretty(&results).unwrap());
}

#[derive(Debug, Clone, Serialize)]
struct ProtocolReplayMetrics {
    mode: String,
    queries: usize,
    recall_at_3: f64,
    recall_at_5: f64,
    hit_at_10: f64,
    ndcg_at_10: f64,
    mrr_at_10: f64,
    stale_at_10: f64,
    stage2_invocations: usize,
    mean_embed_ms: f64,
    mean_search_ms: f64,
    mean_row_fetch_ms: f64,
    mean_rerank_ms: f64,
    mean_parent_window_ms: f64,
    mean_stats_ms: f64,
    mean_format_ms: f64,
    total_p50_ms: f64,
    total_p95_ms: f64,
}

fn eval_protocol_replay(
    mode: &str,
    store: &MindfallStore,
    embedder: Arc<CandleBertEmbeddingProvider>,
    reranker: Option<Arc<dyn Reranker>>,
    queries: &[EvalQuery],
    expand_parent_window: bool,
    evidence_format: EvidenceFormat,
) -> ProtocolReplayMetrics {
    let mut r3_sum = 0.0;
    let mut r5_sum = 0.0;
    let mut hit10_sum = 0.0;
    let mut ndcg10_sum = 0.0;
    let mut mrr10_sum = 0.0;
    let mut stale10_sum = 0.0;
    let mut stage2_invocations = 0usize;
    let mut embed_sum = 0.0;
    let mut search_sum = 0.0;
    let mut fetch_sum = 0.0;
    let mut rerank_sum = 0.0;
    let mut pw_sum = 0.0;
    let mut stats_sum = 0.0;
    let mut fmt_sum = 0.0;
    let mut totals = Vec::with_capacity(queries.len());

    let emb_dyn: Arc<dyn EmbeddingProvider> = embedder;
    for q in queries {
        let mut allowed = HashSet::new();
        allowed.insert(1);
        if let Some(r) = q.repo_id {
            allowed.insert(r);
        }
        let ctx = ProtocolContext {
            tenant_id: 1,
            default_repo_id: q.repo_id.unwrap_or(1),
            allowed_repos: Some(allowed),
            now_ns: q.as_of_ts.unwrap_or(1_000_000),
            default_limit: 10,
            candidate_k: 50,
            touch_stats_on_query: false,
            expand_parent_window,
            evidence_format,
            ..Default::default()
        };
        let exec = ProtocolExecutor::new(store, Some(Arc::clone(&emb_dyn)), ctx)
            .with_reranker(reranker.clone());
        let op = MemQueryOp {
            mode: if q.as_of_ts.is_some() {
                QueryMode::AsOf
            } else {
                QueryMode::Hybrid
            },
            repo: q.repo_id.map(|r| r.to_string()),
            as_of: q.as_of_ts,
            prefix: None,
            symbols: Vec::new(),
            limit: Some(10),
            query: q.query_text.clone(),
        };
        let t0 = Instant::now();
        let (outcome, trace) = exec
            .execute_query_with_prefetched_row_ids_traced(&op, &[])
            .expect("replay execute_query");
        totals.push(t0.elapsed().as_secs_f64() * 1000.0);
        if trace.stage2_used {
            stage2_invocations += 1;
        }
        embed_sum += trace.embed_ms;
        search_sum += trace.search_ms;
        fetch_sum += trace.row_fetch_ms;
        rerank_sum += trace.rerank_ms;
        pw_sum += trace.parent_window_ms;
        stats_sum += trace.stats_ms;
        let t_xml = Instant::now();
        let _xml = outcome.to_xml();
        fmt_sum += trace.format_ms + t_xml.elapsed().as_secs_f64() * 1000.0;

        let ids: Vec<i64> = match outcome {
            ProtocolOutcome::Query { hits, .. } => hits.into_iter().map(|h| h.id).collect(),
            _ => Vec::new(),
        };
        let gold: HashSet<i64> = q.gold_ids.iter().copied().collect();
        let stale: HashSet<i64> = q.stale_ids.iter().copied().collect();
        if !gold.is_empty() {
            let g_len = gold.len() as f64;
            let h3 = ids.iter().take(3).filter(|id| gold.contains(id)).count() as f64;
            let h5 = ids.iter().take(5).filter(|id| gold.contains(id)).count() as f64;
            r3_sum += h3 / g_len;
            r5_sum += h5 / g_len;
            if ids.iter().take(10).any(|id| gold.contains(id)) {
                hit10_sum += 1.0;
            }
            let mut dcg = 0.0;
            let mut mrr = 0.0;
            for (rank, id) in ids.iter().take(10).enumerate() {
                if gold.contains(id) {
                    dcg += 1.0 / ((rank as f64) + 2.0).log2();
                    if mrr == 0.0 {
                        mrr = 1.0 / ((rank as f64) + 1.0);
                    }
                }
            }
            let mut idcg = 0.0;
            for rank in 0..gold.len().min(10) {
                idcg += 1.0 / ((rank as f64) + 2.0).log2();
            }
            ndcg10_sum += if idcg > 0.0 { dcg / idcg } else { 0.0 };
            mrr10_sum += mrr;
        }
        if ids.iter().take(10).any(|id| stale.contains(id)) {
            stale10_sum += 1.0;
        }
    }

    totals.sort_by(|a, b| a.total_cmp(b));
    let n = queries.len().max(1) as f64;
    let p50 = totals[(totals.len() / 2).min(totals.len().saturating_sub(1))];
    let p95 = totals[((totals.len() * 95) / 100).min(totals.len().saturating_sub(1))];
    ProtocolReplayMetrics {
        mode: mode.to_string(),
        queries: queries.len(),
        recall_at_3: r3_sum / n,
        recall_at_5: r5_sum / n,
        hit_at_10: hit10_sum / n,
        ndcg_at_10: ndcg10_sum / n,
        mrr_at_10: mrr10_sum / n,
        stale_at_10: stale10_sum / n,
        stage2_invocations,
        mean_embed_ms: embed_sum / n,
        mean_search_ms: search_sum / n,
        mean_row_fetch_ms: fetch_sum / n,
        mean_rerank_ms: rerank_sum / n,
        mean_parent_window_ms: pw_sum / n,
        mean_stats_ms: stats_sum / n,
        mean_format_ms: fmt_sum / n,
        total_p50_ms: p50,
        total_p95_ms: p95,
    }
}

#[derive(Debug, Clone, Serialize)]
struct FreshReadBenchRow {
    pattern: String,
    batch_size: usize,
    get_memories_db_calls: usize,
    by_row_ids_db_calls: usize,
    get_memories_cold_ms: f64,
    get_memories_warm_p50_ms: f64,
    by_row_ids_cold_ms: f64,
    by_row_ids_warm_p50_ms: f64,
    bytes_materialized: usize,
    missing_ids: usize,
    parity_ok: bool,
}

fn bench_fresh_reads(db_path: &Path, corpus: &[CorpusRow]) -> Vec<FreshReadBenchRow> {
    let mut id_to_rid: std::collections::HashMap<i64, RowId> = std::collections::HashMap::new();
    {
        let store_map = MindfallStore::open(db_path).expect("open db for row_id map");
        if let Ok(rows) = store_map
            .db()
            .rows_for(mindfall::schema::MEMORIES_TABLE, None)
        {
            for r in rows {
                if let Some(Value::Int64(id)) = r.columns.get(&mem_col::ID) {
                    id_to_rid.insert(*id, r.row_id);
                }
            }
        }
    }
    let all_ids: Vec<i64> = corpus.iter().map(|c| c.id).collect();
    let mut out = Vec::new();
    for &k in &[1usize, 4, 10, 16, 30] {
        for pattern in ["contiguous", "scattered"] {
            let ids: Vec<i64> = if pattern == "contiguous" {
                all_ids.iter().copied().take(k).collect()
            } else {
                let step = (all_ids.len() / k.max(1)).max(1);
                (0..k)
                    .filter_map(|idx| all_ids.get(idx * step).copied())
                    .collect()
            };
            let rids: Vec<RowId> = ids
                .iter()
                .filter_map(|id| id_to_rid.get(id).copied())
                .collect();

            // Isolated cold get_memories on a fresh DB open
            let (cold_gm, gm_cold_ms, gm_warm_p50) = {
                let store_a = MindfallStore::open(db_path).expect("cold open get_memories");
                let t0 = Instant::now();
                let res = store_a.get_memories(&ids).expect("cold get_memories");
                let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mut warm = Vec::new();
                for _ in 0..5 {
                    let t = Instant::now();
                    let _ = store_a.get_memories(&ids).expect("warm get_memories");
                    warm.push(t.elapsed().as_secs_f64() * 1000.0);
                }
                warm.sort_by(|a, b| a.total_cmp(b));
                (res, cold_ms, warm[warm.len() / 2])
            };

            // Isolated cold get_memories_by_row_ids on a fresh DB open
            let (cold_rid, rid_cold_ms, rid_warm_p50) = {
                let store_b = MindfallStore::open(db_path).expect("cold open by_row_ids");
                let t1 = Instant::now();
                let res = store_b
                    .get_memories_by_row_ids(&rids)
                    .expect("cold get_memories_by_row_ids");
                let cold_ms = t1.elapsed().as_secs_f64() * 1000.0;
                let mut warm = Vec::new();
                for _ in 0..5 {
                    let t = Instant::now();
                    let _ = store_b
                        .get_memories_by_row_ids(&rids)
                        .expect("warm get_memories_by_row_ids");
                    warm.push(t.elapsed().as_secs_f64() * 1000.0);
                }
                warm.sort_by(|a, b| a.total_cmp(b));
                (res, cold_ms, warm[warm.len() / 2])
            };

            let gm_calls = if pattern == "scattered" && ids.len() > 1 {
                ids.len()
            } else {
                1
            };
            let bytes: usize = cold_rid
                .values()
                .map(|r| r.content.len() + r.symbol_path.len())
                .sum();
            let parity_ok = cold_gm == cold_rid;
            out.push(FreshReadBenchRow {
                pattern: pattern.to_string(),
                batch_size: ids.len(),
                get_memories_db_calls: gm_calls,
                by_row_ids_db_calls: rids.len(),
                get_memories_cold_ms: gm_cold_ms,
                get_memories_warm_p50_ms: gm_warm_p50,
                by_row_ids_cold_ms: rid_cold_ms,
                by_row_ids_warm_p50_ms: rid_warm_p50,
                bytes_materialized: bytes,
                missing_ids: ids.len().saturating_sub(cold_rid.len()),
                parity_ok,
            });
        }
    }
    out
}
