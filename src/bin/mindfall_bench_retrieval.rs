//! Pure-Rust locked-corpus retrieval & Stage-2 reranker benchmark comparing:
//!   (A) v0.1.1 hybrid baseline (plain tokenize_code sparse + dense + ExactVector rerank)
//!   (B) v0.2.0 exact-symbol 2.5x sparse boost + LexicalSymbolReranker (top-30 -> top-10)
//!   (C) v0.2.0 exact-symbol 2.5x sparse boost + CandleCrossEncoderReranker (top-30 -> top-10)

use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::time::Instant;

use mindfall::embedder::CandleBertEmbeddingProvider;
use mindfall::reranker::{
    CandleCrossEncoderReranker, LexicalSymbolReranker, RerankCandidate, Reranker,
};
use mindfall::schema::{mem_col, VALID_OPEN_END};
use mindfall::store::{MemoryInput, MindfallSearch, MindfallStore};
use mindfall::tokenizer::{encode_boosted_sparse_terms, term_id, tokenize_code};
use mongreldb_core::query::VectorMetric;
use mongreldb_core::{EmbeddingProvider, EmbeddingRequest, ExecutionControl, Value};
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
    repo_id: Option<i64>,
    #[serde(default)]
    as_of_ts: Option<i64>,
    query_text: String,
    #[serde(default)]
    gold_ids: Vec<i64>,
    #[serde(default)]
    stale_ids: Vec<i64>,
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
    for chunk_start in (0..corpus.len()).step_by(batch_size) {
        let chunk_end = (chunk_start + batch_size).min(corpus.len());
        let mut batch = Vec::with_capacity(chunk_end - chunk_start);
        for (offset, row) in corpus[chunk_start..chunk_end].iter().enumerate() {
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
        store.insert_memory_batch(&batch).expect("insert batch");
    }
    store.flush_all().expect("flush bench store");
    store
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

    let embedder = CandleBertEmbeddingProvider::from_dir(&embedder_dir).expect("load embedder");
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

    let _ = std::fs::remove_dir_all(&work_dir);
    std::fs::create_dir_all(&work_dir).expect("create work_dir");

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
    if let Some(rr_dir) = reranker_dir {
        eprintln!(
            "[bench] Loading CandleCrossEncoderReranker from {}...",
            rr_dir.display()
        );
        let ce_rr = CandleCrossEncoderReranker::from_dir(&rr_dir).expect("load cross-encoder");
        let m_v2_ce = eval_mode(
            "v0.2.0_symbol_boost_plus_minilm_cross_encoder",
            &store_v2,
            &queries,
            &query_vecs,
            true,
            Some(&ce_rr),
            30,
        );
        results.push(m_v2_ce);
    }

    println!("{}", serde_json::to_string_pretty(&results).unwrap());
}
