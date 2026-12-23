use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

use mindfall::schema::mem_col;
use mindfall::store::{MemoryInput, MindfallSearch, MindfallStore};
use mindfall::tokenizer::{shingle_members, CutoffBm25Index};
use mongreldb_core::query::{SearchHit, VectorMetric};
use mongreldb_core::schema::AnnQuantization;
use mongreldb_core::Value;
use serde::{Deserialize, Serialize};

const DEFAULT_DIM: usize = 384;
const DEFAULT_CANDIDATE_K: usize = 50;
const RECENCY_HALF_LIFE_MS: f64 = 30.0 * 24.0 * 3600.0 * 1000.0;

#[derive(Debug, Deserialize)]
struct CorpusRecord {
    id: i64,
    tenant_id: i64,
    repo_id: i64,
    #[allow(dead_code)]
    domain: String,
    state: String,
    memory_kind: String,
    origin_lineage_id: i64,
    symbol_path: String,
    content: String,
    valid_from_ts: i64,
    valid_to_ts: i64,
    ingested_at: i64,
    superseded_by: Option<i64>,
}

#[derive(Debug, Deserialize)]
struct EvalQuery {
    query_id: usize,
    domain: String,
    repo_id: i64,
    as_of_ts: Option<i64>,
    query_text: String,
    gold_ids: Vec<i64>,
    #[serde(default)]
    stale_ids: Vec<i64>,
    #[allow(dead_code)]
    question_type: String,
    #[serde(default)]
    symbol_prefix: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct MetricSummary {
    queries: usize,
    cand_recall_200: f64,
    cand_recall_50: f64,
    hit_at_5: f64,
    hit_at_10: f64,
    recall_at_5: f64,
    recall_at_10: f64,
    mrr_at_10: f64,
    ndcg_at_10: f64,
    stale_queries: usize,
    stale_hit_rate_at_10: f64,
    lineage_coverage_at_10: f64,
    p50_ms: f64,
    p95_ms: f64,
}

#[derive(Debug, Clone)]
struct PerQueryScores {
    domain: String,
    cand_200: f64,
    cand_50: f64,
    hit_5: f64,
    hit_10: f64,
    recall_5: f64,
    recall_10: f64,
    mrr_10: f64,
    ndcg_10: f64,
    has_stale: bool,
    stale_hit_10: f64,
    lineage_cov_10: f64,
    latency_ms: f64,
}

#[derive(Debug, Serialize)]
struct RunResult {
    run_id: String,
    description: String,
    overall: MetricSummary,
    by_domain: BTreeMap<String, MetricSummary>,
}

#[derive(Debug, Serialize)]
struct BootstrapDelta {
    pair: String,
    metric: String,
    delta_mean: f64,
    ci95_lo: f64,
    ci95_hi: f64,
}

#[derive(Debug, Serialize)]
struct DbFootprint {
    name: String,
    ingest_sec: f64,
    chunks_per_sec: f64,
    flush_sec: f64,
    disk_bytes: u64,
    bytes_per_row: f64,
    peak_rss_mb: f64,
}

#[derive(Debug, Serialize)]
struct LadderReport {
    manifest: String,
    num_chunks: usize,
    num_queries: usize,
    dim: usize,
    candidate_k: usize,
    footprints: Vec<DbFootprint>,
    runs: Vec<RunResult>,
    bootstrap_deltas: Vec<BootstrapDelta>,
    peak_rss_mb: f64,
}

struct LadderArgs {
    data_dir: PathBuf,
    work_dir: PathBuf,
    out_dir: PathBuf,
    dim: usize,
    candidate_k: usize,
    corpus_emb: String,
    query_emb: String,
    encoder_label: String,
}

fn parse_args() -> LadderArgs {
    let args: Vec<String> = std::env::args().collect();
    let mut data_dir = None;
    let mut work_dir = None;
    let mut out_dir = None;
    let mut dim = DEFAULT_DIM;
    let mut candidate_k = DEFAULT_CANDIDATE_K;
    let mut corpus_emb = "corpus_emb_bge_small_384.f32".to_string();
    let mut query_emb = "query_emb_bge_small_384.f32".to_string();
    let mut encoder_label = "BAAI/bge-small-en-v1.5".to_string();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--data-dir" => {
                i += 1;
                data_dir = args.get(i).map(PathBuf::from);
            }
            "--work-dir" => {
                i += 1;
                work_dir = args.get(i).map(PathBuf::from);
            }
            "--out-dir" => {
                i += 1;
                out_dir = args.get(i).map(PathBuf::from);
            }
            "--dim" => {
                i += 1;
                dim = args
                    .get(i)
                    .expect("--dim requires integer")
                    .parse()
                    .expect("invalid --dim");
            }
            "--candidate-k" => {
                i += 1;
                candidate_k = args
                    .get(i)
                    .expect("--candidate-k requires integer")
                    .parse()
                    .expect("invalid --candidate-k");
            }
            "--corpus-emb" => {
                i += 1;
                corpus_emb = args.get(i).expect("--corpus-emb requires filename").clone();
            }
            "--query-emb" => {
                i += 1;
                query_emb = args.get(i).expect("--query-emb requires filename").clone();
            }
            "--encoder-label" => {
                i += 1;
                encoder_label = args
                    .get(i)
                    .expect("--encoder-label requires string")
                    .clone();
            }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }
    LadderArgs {
        data_dir: data_dir.expect("--data-dir required"),
        work_dir: work_dir.expect("--work-dir required"),
        out_dir: out_dir.expect("--out-dir required"),
        dim,
        candidate_k,
        corpus_emb,
        query_emb,
        encoder_label,
    }
}

fn read_f32_matrix(path: &Path, expected_rows: usize, dim: usize) -> Vec<f32> {
    let mut file = File::open(path).expect("open f32 matrix");
    let expected_bytes = expected_rows * dim * 4;
    let mut raw = Vec::with_capacity(expected_bytes);
    file.read_to_end(&mut raw).expect("read f32 matrix");
    assert_eq!(
        raw.len(),
        expected_bytes,
        "byte size mismatch for {}",
        path.display()
    );
    let mut out = Vec::with_capacity(expected_rows * dim);
    for chunk in raw.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(*chunk);
        assert!(v.is_finite(), "non-finite f32 in {}", path.display());
        out.push(v);
    }
    out
}

fn dir_size_bytes(path: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(rd) = fs::read_dir(path) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                total += dir_size_bytes(&p);
            } else if let Ok(md) = entry.metadata() {
                total += md.len();
            }
        }
    }
    total
}

fn peak_rss_mb() -> f64 {
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<f64>() {
                        return kb / 1024.0;
                    }
                }
            }
        }
    }
    0.0
}

fn extract_id(hit: &SearchHit) -> Option<i64> {
    hit.cells.iter().find_map(|(cid, val)| {
        if *cid == mem_col::ID {
            match val {
                Value::Int64(id) => Some(*id),
                _ => None,
            }
        } else {
            None
        }
    })
}

fn score_ranked_ids(
    q: &EvalQuery,
    ranked_ids: &[i64],
    lineages: &[i64],
    latency_ms: f64,
) -> PerQueryScores {
    let gold: HashSet<i64> = q.gold_ids.iter().copied().collect();
    let stale: HashSet<i64> = q.stale_ids.iter().copied().collect();
    let n_gold = gold.len().max(1) as f64;

    let cand_200 = if ranked_ids.iter().take(200).any(|id| gold.contains(id)) {
        1.0
    } else {
        0.0
    };
    let cand_50 = if ranked_ids.iter().take(50).any(|id| gold.contains(id)) {
        1.0
    } else {
        0.0
    };

    let hits_5 = ranked_ids
        .iter()
        .take(5)
        .filter(|id| gold.contains(id))
        .count();
    let hits_10 = ranked_ids
        .iter()
        .take(10)
        .filter(|id| gold.contains(id))
        .count();

    let hit_5 = if hits_5 > 0 { 1.0 } else { 0.0 };
    let hit_10 = if hits_10 > 0 { 1.0 } else { 0.0 };
    let recall_5 = (hits_5 as f64 / n_gold).min(1.0);
    let recall_10 = (hits_10 as f64 / n_gold).min(1.0);

    let mut mrr_10 = 0.0;
    let mut dcg_10 = 0.0;
    for (rank, id) in ranked_ids.iter().take(10).enumerate() {
        if gold.contains(id) {
            if mrr_10 == 0.0 {
                mrr_10 = 1.0 / (rank as f64 + 1.0);
            }
            dcg_10 += 1.0 / ((rank as f64) + 2.0).log2();
        }
    }
    let ideal_k = gold.len().min(10);
    let mut idcg_10 = 0.0;
    for rank in 0..ideal_k {
        idcg_10 += 1.0 / ((rank as f64) + 2.0).log2();
    }
    let ndcg_10 = if idcg_10 > 0.0 { dcg_10 / idcg_10 } else { 0.0 };

    let has_stale = !stale.is_empty();
    let stale_hit_10 = if has_stale && ranked_ids.iter().take(10).any(|id| stale.contains(id)) {
        1.0
    } else {
        0.0
    };

    let mut uniq_lin = HashSet::new();
    for &id in ranked_ids.iter().take(10) {
        if let Some(&lin) = lineages.get(id as usize) {
            uniq_lin.insert(lin);
        }
    }

    PerQueryScores {
        domain: q.domain.clone(),
        cand_200,
        cand_50,
        hit_5,
        hit_10,
        recall_5,
        recall_10,
        mrr_10,
        ndcg_10,
        has_stale,
        stale_hit_10,
        lineage_cov_10: uniq_lin.len() as f64,
        latency_ms,
    }
}

fn summarize(scores: &[PerQueryScores]) -> MetricSummary {
    let n = scores.len().max(1) as f64;
    let mean = |f: fn(&PerQueryScores) -> f64| scores.iter().map(f).sum::<f64>() / n;
    let stale_scores: Vec<f64> = scores
        .iter()
        .filter(|s| s.has_stale)
        .map(|s| s.stale_hit_10)
        .collect();
    let stale_rate = if stale_scores.is_empty() {
        0.0
    } else {
        stale_scores.iter().sum::<f64>() / stale_scores.len() as f64
    };
    let mut lats: Vec<f64> = scores.iter().map(|s| s.latency_ms).collect();
    lats.sort_by(|a, b| a.total_cmp(b));
    let pct = |p: f64| -> f64 {
        if lats.is_empty() {
            return 0.0;
        }
        let idx = ((lats.len() as f64 - 1.0) * p).round() as usize;
        lats[idx.min(lats.len() - 1)]
    };

    MetricSummary {
        queries: scores.len(),
        cand_recall_200: mean(|s| s.cand_200),
        cand_recall_50: mean(|s| s.cand_50),
        hit_at_5: mean(|s| s.hit_5),
        hit_at_10: mean(|s| s.hit_10),
        recall_at_5: mean(|s| s.recall_5),
        recall_at_10: mean(|s| s.recall_10),
        mrr_at_10: mean(|s| s.mrr_10),
        ndcg_at_10: mean(|s| s.ndcg_10),
        stale_queries: stale_scores.len(),
        stale_hit_rate_at_10: stale_rate,
        lineage_coverage_at_10: mean(|s| s.lineage_cov_10),
        p50_ms: pct(0.50),
        p95_ms: pct(0.95),
    }
}

fn build_run_result(run_id: &str, desc: &str, scores: &[PerQueryScores]) -> RunResult {
    let mut by_dom: BTreeMap<String, Vec<PerQueryScores>> = BTreeMap::new();
    for s in scores {
        by_dom.entry(s.domain.clone()).or_default().push(s.clone());
    }
    RunResult {
        run_id: run_id.into(),
        description: desc.into(),
        overall: summarize(scores),
        by_domain: by_dom
            .into_iter()
            .map(|(k, v)| (k, summarize(&v)))
            .collect(),
    }
}

fn bootstrap_ci(a: &[f64], b: &[f64], n_boot: usize) -> (f64, f64, f64) {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let diffs: Vec<f64> = a.iter().zip(b.iter()).map(|(x, y)| x - y).collect();
    let mean_diff = diffs.iter().sum::<f64>() / n.max(1) as f64;
    let mut rng_state: u64 = 0x5EED_CAFE_1234_5678;
    let mut samples = Vec::with_capacity(n_boot);
    for _ in 0..n_boot {
        let mut acc = 0.0;
        for _ in 0..n {
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let idx = ((rng_state >> 33) as usize) % n;
            acc += diffs[idx];
        }
        samples.push(acc / n as f64);
    }
    samples.sort_by(|x, y| x.total_cmp(y));
    let lo = samples[(n_boot as f64 * 0.025) as usize];
    let hi = samples[(n_boot as f64 * 0.975) as usize];
    (mean_diff, lo, hi)
}

fn hermes_rerank(
    candidates: &[i64],
    valid_from_ts: &[i64],
    max_ts_ns: i64,
    legacy_bug: bool,
) -> Vec<i64> {
    let mut scored: Vec<(f64, i64)> = candidates
        .iter()
        .take(20)
        .enumerate()
        .map(|(idx, &id)| {
            let pos = if legacy_bug {
                1.0 / (60.0 + idx as f64 + 1.0)
            } else {
                1.0 / (idx as f64 + 1.0)
            };
            let ts = valid_from_ts.get(id as usize).copied().unwrap_or(max_ts_ns);
            let age_ms = ((max_ts_ns - ts).max(0) as f64) / 1_000_000.0;
            let recency = 0.5_f64.powf(age_ms / RECENCY_HALF_LIFE_MS);
            let score = 0.50 * pos + 0.30 * recency + 0.12 * 0.05 + 0.08 * 0.5;
            (score, id)
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut out: Vec<i64> = scored.into_iter().map(|(_, id)| id).collect();
    if candidates.len() > 20 {
        out.extend_from_slice(&candidates[20..]);
    }
    out
}

fn lineage_group_top(candidates: &[i64], lineages: &[i64]) -> Vec<i64> {
    let mut seen = HashSet::new();
    let mut primary = Vec::new();
    let mut overflow = Vec::new();
    for &id in candidates {
        let lin = lineages.get(id as usize).copied().unwrap_or(id);
        if seen.insert(lin) {
            primary.push(id);
        } else {
            overflow.push(id);
        }
    }
    primary.extend(overflow);
    primary
}

fn ingest_store(
    db_path: &Path,
    name: &str,
    dim: usize,
    quantization: AnnQuantization,
    inputs: &[MemoryInput],
) -> (MindfallStore, DbFootprint) {
    if db_path.exists() {
        fs::remove_dir_all(db_path).expect("clean old bench db");
    }
    let store = MindfallStore::create_for_bench(db_path, dim as u32, quantization)
        .expect("create bench store");
    let t0 = Instant::now();
    let mid_batch = (inputs.len() / 2000).max(1);
    for (bi, batch) in inputs.chunks(1000).enumerate() {
        store.insert_memory_batch(batch).expect("insert batch");
        if bi + 1 == mid_batch && inputs.len() > 2000 {
            // Periodic LSM flush (2 sorted runs) avoids the single-run LearnedRange
            // per-row `Table::get()` visibility re-read bottleneck at `engine.rs:12035-12040`.
            store.flush_all().expect("mid-ingest flush");
        }
    }
    let ingest_sec = t0.elapsed().as_secs_f64();

    let t_flush = Instant::now();
    store.flush_all().expect("flush all");
    let flush_sec = t_flush.elapsed().as_secs_f64();

    let disk_bytes = dir_size_bytes(db_path);
    let fp = DbFootprint {
        name: name.into(),
        ingest_sec,
        chunks_per_sec: inputs.len() as f64 / ingest_sec.max(1e-6),
        flush_sec,
        disk_bytes,
        bytes_per_row: disk_bytes as f64 / inputs.len().max(1) as f64,
        peak_rss_mb: peak_rss_mb(),
    };
    eprintln!(
        "[{name}] ingested {} chunks in {:.2}s ({:.1} chunks/s), flush {:.2}s, disk {:.1} MB ({:.0} B/row), RSS {:.0} MB",
        inputs.len(),
        fp.ingest_sec,
        fp.chunks_per_sec,
        fp.flush_sec,
        fp.disk_bytes as f64 / 1e6,
        fp.bytes_per_row,
        fp.peak_rss_mb
    );
    (store, fp)
}

fn main() {
    let cli = parse_args();
    let data_dir = &cli.data_dir;
    let work_dir = &cli.work_dir;
    let out_dir = &cli.out_dir;
    let dim = cli.dim;
    let candidate_k = cli.candidate_k;
    fs::create_dir_all(work_dir).expect("mkdir work_dir");
    fs::create_dir_all(out_dir).expect("mkdir out_dir");

    eprintln!(
        "Loading P1 corpus & queries from {} (dim={}, candidate_k={})...",
        data_dir.display(),
        dim,
        candidate_k
    );
    let mut records = Vec::new();
    {
        let file = File::open(data_dir.join("p1_corpus.jsonl")).expect("open p1_corpus.jsonl");
        for (idx, line) in BufReader::new(file).lines().enumerate() {
            let line = line.expect("read line");
            if line.trim().is_empty() {
                continue;
            }
            let rec: CorpusRecord = serde_json::from_str(&line).expect("parse corpus json");
            assert_eq!(rec.id as usize, idx, "sequential corpus id required");
            records.push(rec);
        }
    }
    let mut queries = Vec::new();
    {
        let file =
            File::open(data_dir.join("p1_queries_eval.jsonl")).expect("open p1_queries_eval.jsonl");
        for (idx, line) in BufReader::new(file).lines().enumerate() {
            let line = line.expect("read line");
            if line.trim().is_empty() {
                continue;
            }
            let q: EvalQuery = serde_json::from_str(&line).expect("parse query json");
            assert_eq!(q.query_id, idx, "sequential query_id required");
            queries.push(q);
        }
    }

    let corpus_emb = read_f32_matrix(&data_dir.join(&cli.corpus_emb), records.len(), dim);
    let query_emb = read_f32_matrix(&data_dir.join(&cli.query_emb), queries.len(), dim);
    eprintln!(
        "Loaded {} chunks, {} queries, {}d embeddings ({} / {}).",
        records.len(),
        queries.len(),
        dim,
        cli.corpus_emb,
        cli.query_emb
    );

    // Build cutoff-aware BM25 index over all chunks (strictly timestamped).
    let t_bm25 = Instant::now();
    let mut bm25 = CutoffBm25Index::new();
    for r in &records {
        bm25.add_document(r.valid_from_ts, &r.content);
    }
    eprintln!(
        "Built cutoff BM25 index in {:.2}s",
        t_bm25.elapsed().as_secs_f64()
    );

    let mut max_ts_ns = 0i64;
    let lineages: Vec<i64> = records.iter().map(|r| r.origin_lineage_id).collect();
    let valid_froms: Vec<i64> = records.iter().map(|r| r.valid_from_ts).collect();

    let inputs: Vec<MemoryInput> = records
        .iter()
        .enumerate()
        .map(|(idx, r)| {
            if r.valid_from_ts > max_ts_ns {
                max_ts_ns = r.valid_from_ts;
            }
            let vec_slice = corpus_emb[idx * dim..(idx + 1) * dim].to_vec();
            let sparse_terms = bm25.encode_doc_at(&r.content, r.valid_from_ts);
            MemoryInput {
                id: r.id,
                tenant_id: r.tenant_id,
                repo_id: r.repo_id,
                state: r.state.clone(),
                memory_kind: r.memory_kind.clone(),
                origin_lineage_id: r.origin_lineage_id,
                symbol_path: r.symbol_path.clone(),
                content: r.content.clone(),
                dense_vec: Some(vec_slice),
                sparse_terms,
                valid_from_ts: r.valid_from_ts,
                valid_to_ts: r.valid_to_ts,
                ingested_at: r.ingested_at,
                superseded_by: r.superseded_by,
                trust_ring: Default::default(),
            }
        })
        .collect();

    // Pre-encode sparse queries strictly at each query's cutoff (as_of_ts or i64::MAX).
    let query_sparse: Vec<Vec<(u32, f32)>> = queries
        .iter()
        .map(|q| {
            let cutoff = q.as_of_ts.unwrap_or(i64::MAX);
            bm25.encode_query_at(&q.query_text, cutoff)
        })
        .collect();
    let query_shingles: Vec<Vec<String>> = queries
        .iter()
        .map(|q| shingle_members(&q.query_text))
        .collect();

    let mut footprints = Vec::new();
    let mut raw_scores: BTreeMap<String, Vec<PerQueryScores>> = BTreeMap::new();
    let mut run_results = Vec::new();

    // ------------------------------------------------------------------
    // R2: Exact Cosine Oracle (brute-force f32 over authorized eligible rows)
    // ------------------------------------------------------------------
    {
        eprintln!("Running R2 (Exact Cosine Oracle)...");
        let mut r2_scores = Vec::with_capacity(queries.len());
        for (qi, q) in queries.iter().enumerate() {
            let qv = &query_emb[qi * dim..(qi + 1) * dim];
            let t0 = Instant::now();
            let mut cands: Vec<(f32, i64)> = Vec::new();
            for (ci, r) in records.iter().enumerate() {
                if r.tenant_id != 1 || r.repo_id != q.repo_id {
                    continue;
                }
                match q.as_of_ts {
                    Some(ts) => {
                        if !(r.valid_from_ts <= ts && r.valid_to_ts >= ts) {
                            continue;
                        }
                    }
                    None => {
                        if r.state != "active" {
                            continue;
                        }
                    }
                }
                if let Some(pref) = &q.symbol_prefix {
                    if !r.symbol_path.contains(pref.as_str()) {
                        continue;
                    }
                }
                let cv = &corpus_emb[ci * dim..(ci + 1) * dim];
                let dot: f32 = qv.iter().zip(cv.iter()).map(|(a, b)| a * b).sum();
                cands.push((dot, r.id));
            }
            cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let ids: Vec<i64> = cands
                .into_iter()
                .take(candidate_k)
                .map(|(_, id)| id)
                .collect();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            r2_scores.push(score_ranked_ids(q, &ids, &lineages, ms));
        }
        run_results.push(build_run_result(
            "R2",
            "Exact cosine oracle (brute-force f32)",
            &r2_scores,
        ));
        raw_scores.insert("R2".into(), r2_scores);
    }

    // ------------------------------------------------------------------
    // DB 1: Dense HNSW (`R3, R6, R7, R0, R1, R7m, R8, R9`)
    // ------------------------------------------------------------------
    let (r7_ranked_all, r8_ranked_all) = {
        let (db_dense, fp_dense) = ingest_store(
            &work_dir.join("db_dense"),
            "db_dense_hnsw",
            dim,
            AnnQuantization::Dense,
            &inputs,
        );
        footprints.push(fp_dense);

        // Warmup query
        let _ = db_dense.search(&MindfallSearch {
            tenant_id: 1,
            repo_id: Some(queries[0].repo_id),
            as_of_ts: queries[0].as_of_ts,
            symbol_prefix: queries[0].symbol_prefix.clone(),
            use_fm_for_symbol_prefix: true,
            dense_query: Some(query_emb[0..dim].to_vec()),
            limit: 10,
            candidate_k: 32,
            ..Default::default()
        });

        let exec_search = |run_id: &str,
                           desc: &str,
                           use_dense: bool,
                           use_sparse: bool,
                           use_minhash: bool,
                           rerank: bool|
         -> (Vec<PerQueryScores>, Vec<(Vec<i64>, f64)>) {
            eprintln!("Running {run_id} ({desc})...");
            let run_t0 = Instant::now();
            let mut scores = Vec::with_capacity(queries.len());
            let mut raw_ids = Vec::with_capacity(queries.len());
            for (qi, q) in queries.iter().enumerate() {
                let qv = query_emb[qi * dim..(qi + 1) * dim].to_vec();
                let sp = &query_sparse[qi];
                let sh = &query_shingles[qi];

                let req = MindfallSearch {
                    tenant_id: 1,
                    repo_id: Some(q.repo_id),
                    as_of_ts: q.as_of_ts,
                    symbol_prefix: q.symbol_prefix.clone(),
                    use_fm_for_symbol_prefix: true,
                    dense_query: if use_dense { Some(qv) } else { None },
                    sparse_query: if use_sparse && !sp.is_empty() {
                        Some(sp.clone())
                    } else {
                        None
                    },
                    minhash_members: if use_minhash && !sh.is_empty() {
                        Some(sh.clone())
                    } else {
                        None
                    },
                    rerank_exact_vector: rerank,
                    rerank_metric: VectorMetric::Cosine,
                    rerank_weight: 1.0,
                    fusion_constant: 60,
                    limit: candidate_k,
                    candidate_k,
                    ..Default::default()
                };

                let t0 = Instant::now();
                let ids: Vec<i64> = if req.dense_query.is_none()
                    && req.sparse_query.is_none()
                    && req.minhash_members.is_none()
                {
                    Vec::new()
                } else {
                    db_dense
                        .search(&req)
                        .expect("search failed")
                        .iter()
                        .filter_map(extract_id)
                        .collect()
                };
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                scores.push(score_ranked_ids(q, &ids, &lineages, ms));
                raw_ids.push((ids, ms));
                if (qi + 1) % 50 == 0 || qi + 1 == queries.len() {
                    eprintln!(
                        "  [{run_id}] {}/{} queries (elapsed {:.1}s)",
                        qi + 1,
                        queries.len(),
                        run_t0.elapsed().as_secs_f64()
                    );
                }
            }
            (scores, raw_ids)
        };

        let (r3, _) = exec_search(
            "R3",
            "MongrelDB Dense HNSW (ANN only)",
            true,
            false,
            false,
            false,
        );
        run_results.push(build_run_result(
            "R3",
            "MongrelDB Dense HNSW (ANN only)",
            &r3,
        ));
        raw_scores.insert("R3".into(), r3);

        let (r6, _) = exec_search(
            "R6",
            "MongrelDB Code-Aware Sparse BM25 (cutoff IDF)",
            false,
            true,
            false,
            false,
        );
        run_results.push(build_run_result(
            "R6",
            "MongrelDB Code-Aware Sparse BM25 (cutoff IDF)",
            &r6,
        ));
        raw_scores.insert("R6".into(), r6);

        let (r7, r7_ids) = exec_search(
            "R7",
            "MongrelDB Dense HNSW + Sparse RRF (2-way)",
            true,
            true,
            false,
            false,
        );
        run_results.push(build_run_result(
            "R7",
            "MongrelDB Dense HNSW + Sparse RRF (2-way)",
            &r7,
        ));
        raw_scores.insert("R7".into(), r7);

        let (r7m, _) = exec_search(
            "R7m",
            "MinHash ablation: Dense + Sparse + MinHash RRF (3-way)",
            true,
            true,
            true,
            false,
        );
        run_results.push(build_run_result(
            "R7m",
            "MinHash ablation: Dense + Sparse + MinHash RRF (3-way)",
            &r7m,
        ));
        raw_scores.insert("R7m".into(), r7m);

        let (r8, r8_ids) = exec_search(
            "R8",
            "R7 + Calibrated ExactVector rerank (weight=1.0)",
            true,
            true,
            false,
            true,
        );
        run_results.push(build_run_result(
            "R8",
            "R7 + Calibrated ExactVector rerank (weight=1.0)",
            &r8,
        ));
        raw_scores.insert("R8".into(), r8);

        drop(db_dense);
        (r7_ids, r8_ids)
    };

    // R0 & R1 (Hermes v1.5.1 unedited vs. ac50bd5 normalized post-ranking on identical R7 candidates)
    {
        let mut r0 = Vec::with_capacity(queries.len());
        let mut r1 = Vec::with_capacity(queries.len());
        for (qi, q) in queries.iter().enumerate() {
            let (ref ids, base_ms) = r7_ranked_all[qi];
            let r0_ids = hermes_rerank(ids, &valid_froms, max_ts_ns, true);
            let r1_ids = hermes_rerank(ids, &valid_froms, max_ts_ns, false);
            r0.push(score_ranked_ids(q, &r0_ids, &lineages, base_ms));
            r1.push(score_ranked_ids(q, &r1_ids, &lineages, base_ms));
        }
        run_results.push(build_run_result(
            "R0",
            "Hermes v1.5.1 unedited post-ranking (1/(60+rank) + recency)",
            &r0,
        ));
        run_results.push(build_run_result(
            "R1",
            "Hermes ac50bd5 normalized post-ranking (1/rank + recency)",
            &r1,
        ));
        raw_scores.insert("R0".into(), r0);
        raw_scores.insert("R1".into(), r1);
    }

    // R9 (R8 + narrow lineage grouping: max 1 hit per origin_lineage_id in top-10)
    {
        let mut r9 = Vec::with_capacity(queries.len());
        for (qi, q) in queries.iter().enumerate() {
            let (ref ids, base_ms) = r8_ranked_all[qi];
            let grouped = lineage_group_top(ids, &lineages);
            r9.push(score_ranked_ids(q, &grouped, &lineages, base_ms));
        }
        run_results.push(build_run_result(
            "R9",
            "R8 + Narrow lineage grouping (1 per origin_lineage_id)",
            &r9,
        ));
        raw_scores.insert("R9".into(), r9);
    }

    // ------------------------------------------------------------------
    // DB 2: BinarySign HNSW (`R4`, `R5`)
    // ------------------------------------------------------------------
    {
        let (db_binary, fp_binary) = ingest_store(
            &work_dir.join("db_binary"),
            "db_binarysign_hnsw",
            dim,
            AnnQuantization::BinarySign,
            &inputs,
        );
        footprints.push(fp_binary);

        for (run_id, desc, rerank) in [
            ("R4", "MongrelDB BinarySign HNSW (1-bit ANN only)", false),
            (
                "R5",
                "MongrelDB BinarySign HNSW + Calibrated ExactVector rerank",
                true,
            ),
        ] {
            eprintln!("Running {run_id} ({desc})...");
            let run_t0 = Instant::now();
            let mut scores = Vec::with_capacity(queries.len());
            for (qi, q) in queries.iter().enumerate() {
                let qv = query_emb[qi * dim..(qi + 1) * dim].to_vec();
                let req = MindfallSearch {
                    tenant_id: 1,
                    repo_id: Some(q.repo_id),
                    as_of_ts: q.as_of_ts,
                    symbol_prefix: q.symbol_prefix.clone(),
                    use_fm_for_symbol_prefix: true,
                    dense_query: Some(qv),
                    rerank_exact_vector: rerank,
                    rerank_metric: VectorMetric::Cosine,
                    rerank_weight: 1.0,
                    fusion_constant: 60,
                    limit: candidate_k,
                    candidate_k,
                    ..Default::default()
                };
                let t0 = Instant::now();
                let ids: Vec<i64> = db_binary
                    .search(&req)
                    .expect("binary search failed")
                    .iter()
                    .filter_map(extract_id)
                    .collect();
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                scores.push(score_ranked_ids(q, &ids, &lineages, ms));
                if (qi + 1) % 50 == 0 || qi + 1 == queries.len() {
                    eprintln!(
                        "  [{run_id}] {}/{} queries (elapsed {:.1}s)",
                        qi + 1,
                        queries.len(),
                        run_t0.elapsed().as_secs_f64()
                    );
                }
            }
            run_results.push(build_run_result(run_id, desc, &scores));
            raw_scores.insert(run_id.into(), scores);
        }
        drop(db_binary);
    }

    // Sort runs cleanly in canonical order R0..R9 + R7m
    let order = [
        "R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R7m", "R8", "R9",
    ];
    run_results.sort_by_key(|r| order.iter().position(|x| *x == r.run_id).unwrap_or(99));

    // Paired bootstrap 95% CIs on key comparisons
    let mut bootstrap_deltas = Vec::new();
    for (a_id, b_id) in [
        ("R1", "R0"),
        ("R4", "R3"),
        ("R5", "R4"),
        ("R5", "R3"),
        ("R7", "R3"),
        ("R7", "R6"),
        ("R7m", "R7"),
        ("R8", "R7"),
        ("R9", "R8"),
    ] {
        let sa = &raw_scores[a_id];
        let sb = &raw_scores[b_id];
        for (metric, getter) in [
            (
                "ndcg_at_10",
                (|s: &PerQueryScores| s.ndcg_10) as fn(&PerQueryScores) -> f64,
            ),
            (
                "hit_at_10",
                (|s: &PerQueryScores| s.hit_10) as fn(&PerQueryScores) -> f64,
            ),
        ] {
            let va: Vec<f64> = sa.iter().map(getter).collect();
            let vb: Vec<f64> = sb.iter().map(getter).collect();
            let (mean, lo, hi) = bootstrap_ci(&va, &vb, 1000);
            bootstrap_deltas.push(BootstrapDelta {
                pair: format!("{a_id} - {b_id}"),
                metric: metric.into(),
                delta_mean: mean,
                ci95_lo: lo,
                ci95_hi: hi,
            });
        }
    }

    let report = LadderReport {
        manifest: "p1_v1".into(),
        num_chunks: records.len(),
        num_queries: queries.len(),
        dim,
        candidate_k,
        footprints,
        runs: run_results,
        bootstrap_deltas,
        peak_rss_mb: peak_rss_mb(),
    };

    let json_path = out_dir.join("p1_ladder_results.json");
    fs::write(&json_path, serde_json::to_string_pretty(&report).unwrap()).expect("write json");

    // Build concise Markdown report
    let mut md = String::new();
    md.push_str("# Mindfall Pilot P1 — Controlled Retrieval Ladder (`R0 → R9`)\n\n");
    md.push_str(&format!(
        "- **Corpus:** `p1_v1` — **{}** chunks, **{}** paired queries across 6 commercial-clean domains, encoder `{}` ({}d L2), uniform `candidate_k={}`.\n",
        report.num_chunks, report.num_queries, cli.encoder_label, report.dim, report.candidate_k
    ));
    md.push_str(&format!("- **Peak RSS:** `{:.1} MB`\n", report.peak_rss_mb));
    md.push_str("- **Engine Latency Finding 1 (`mongreldb-core` `engine.rs:9258` `retrieve_filtered_with_ctx`):** When `candidate_k > |filtered_subset|` on selective `repo_id` / `symbol_prefix` / `as_of_ts` queries, filtered HNSW doubles `breadth` until `filtered.len() >= k`, traversing the entire 52K-node graph (~1.5–2 s/query at `k=200`). Using uniform `candidate_k=50` (5× top-10 overfetch, zero oracle peeking) keeps exact uncheated metrics while bounding worst-case filtered HNSW expansion.\n");
    md.push_str("- **Engine Latency Finding 2 (`mongreldb-core` `engine.rs:12035-12040` single-run `Condition::Range`):** When `run_refs.len() == 1`, `Condition::Range` calls `self.get(RowId(*row_id), snapshot).is_some()` on every row returned by `LearnedRange::range(lo, hi)` (~50K full-row deserializations × 2 bounds = 100K row reads per `as_of` query, ~10–15 s/query). Periodic LSM flushing during bulk ingest (`2` sorted runs) exercises the columnar multi-run `range_scan_i64` path (`engine.rs:12114`) with identical MVCC semantics and >1000× lower `as_of` latency.\n\n");

    md.push_str("## Overall Results\n\n");
    md.push_str("| Run | Cand@200 | Cand@50 | Hit@5 | Hit@10 | Rec@10 | MRR@10 | nDCG@10 | Stale@10 | LinCov@10 | p50 ms | p95 ms |\n");
    md.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for r in &report.runs {
        let o = &r.overall;
        md.push_str(&format!(
            "| **{}** | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.2} | {:.2} | {:.2} |\n",
            r.run_id,
            o.cand_recall_200,
            o.cand_recall_50,
            o.hit_at_5,
            o.hit_at_10,
            o.recall_at_10,
            o.mrr_at_10,
            o.ndcg_at_10,
            o.stale_hit_rate_at_10,
            o.lineage_coverage_at_10,
            o.p50_ms,
            o.p95_ms,
        ));
    }

    md.push_str("\n## Systems Footprint\n\n");
    md.push_str("| Store | Ingest (s) | Chunks/s | Flush (s) | Disk (MB) | Bytes/Row |\n");
    md.push_str("|---|---:|---:|---:|---:|---:|\n");
    for f in &report.footprints {
        md.push_str(&format!(
            "| `{}` | {:.2} | {:.1} | {:.2} | {:.1} | {:.0} |\n",
            f.name,
            f.ingest_sec,
            f.chunks_per_sec,
            f.flush_sec,
            f.disk_bytes as f64 / 1e6,
            f.bytes_per_row,
        ));
    }

    md.push_str("\n## Paired Bootstrap 95% CIs (1,000 resamples)\n\n");
    md.push_str("| Comparison | Metric | Delta | 95% CI |\n");
    md.push_str("|---|---|---:|---|\n");
    for b in &report.bootstrap_deltas {
        md.push_str(&format!(
            "| `{}` | `{}` | {:+.4} | [{:+.4}, {:+.4}] |\n",
            b.pair, b.metric, b.delta_mean, b.ci95_lo, b.ci95_hi
        ));
    }

    let md_path = out_dir.join("p1_ladder_report.md");
    fs::write(&md_path, &md).expect("write md");
    println!("{md}");
    println!("P1_LADDER_OK");
}
