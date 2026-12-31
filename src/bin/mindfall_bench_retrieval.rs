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
use mindfall::evidence_compress::{merge_window_byte_ranges, plan_candidate_windows};
use mindfall::protocol::{
    extract_exact_atoms, format_match_centered_excerpt, EvidenceFormat, ExactQueryKind, MemQueryOp,
    ProtocolContext, ProtocolExecutor, ProtocolOutcome, QueryMode,
};
use mindfall::reranker::{
    AdaptiveHybridReranker, CandleCrossEncoderReranker, LexicalSymbolReranker, RerankCandidate,
    Reranker,
};
use mindfall::schema::{mem_col, VALID_OPEN_END};
use mindfall::sha256_bytes_hex;
use mindfall::store::{MemoryInput, MindfallSearch, MindfallStore, RetrieverWeights};
use mindfall::tokenizer::{
    encode_boosted_sparse_terms, encode_query_sparse_terms, extract_exact_symbols,
    is_english_stopword, term_id, tokenize_code, CutoffBm25Index,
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
    #[serde(default)]
    expected_answer: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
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
                trust_ring: Default::default(),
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
                trust_ring: Default::default(),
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
            bm25_query: None,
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

fn is_valid_export_mode(mode: &str) -> bool {
    matches!(
        mode,
        "v011"
            | "stopword_rrf"
            | "lexical_rrf"
            | "adaptive_rerank"
            | "bm25_idf_rrf"
            | "bm25_idf_lexical"
            | "bm25_idf_adaptive"
            | "bm25_idf_asym_rrf"
            | "bm25_idf_asym_ce"
    )
}

/// Domain-agnostic query-time RRF weight routing (no domain labels).
///
/// Shifts weight toward sparse BM25-IDF when lexical specificity is high (digits,
/// dates, exact code symbols, flags, quoted literals) and toward dense retrieval
/// on conversational / paraphrase queries.
fn compute_adaptive_rrf_weights(query: &str, base: RetrieverWeights) -> RetrieverWeights {
    let toks: Vec<&str> = query.split_whitespace().collect();
    if toks.is_empty() {
        return base;
    }
    let non_stop = toks
        .iter()
        .filter(|t| {
            let clean = t.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
            !clean.is_empty() && !is_english_stopword(&clean.to_ascii_lowercase())
        })
        .count()
        .max(1);
    let exact_syms = extract_exact_symbols(query);
    let specific_toks = toks
        .iter()
        .filter(|t| {
            t.contains('_')
                || t.contains("::")
                || t.contains('/')
                || t.starts_with("--")
                || t.bytes().any(|b| b.is_ascii_digit())
                || (t.len() >= 3
                    && t.bytes().skip(1).any(|b| b.is_ascii_uppercase())
                    && t.bytes().any(|b| b.is_ascii_lowercase()))
        })
        .count()
        .max(
            exact_syms
                .iter()
                .filter(|s| {
                    s.contains('_')
                        || s.contains("::")
                        || s.contains('/')
                        || s.bytes().any(|b| b.is_ascii_digit())
                })
                .count(),
        );
    let rho = (specific_toks as f64) / (non_stop as f64);
    if rho >= 0.35 {
        RetrieverWeights {
            dense: base.dense * 0.70,
            sparse: base.sparse * 1.35,
            bm25: base.bm25,
            minhash: base.minhash,
        }
    } else if rho < 0.15 {
        RetrieverWeights {
            dense: base.dense * 1.45,
            sparse: base.sparse * 0.70,
            bm25: base.bm25,
            minhash: base.minhash,
        }
    } else {
        base
    }
}

fn doc_group_key(symbol_path: &str, id: i64) -> String {
    if symbol_path.is_empty() {
        return format!("id:{id}");
    }
    if let Some((prefix, _)) = symbol_path.split_once('#') {
        if !prefix.is_empty() {
            return prefix.to_string();
        }
    }
    symbol_path.to_string()
}

fn apply_doc_diversity_cap(
    ranked: &[(i64, f64)],
    corpus_by_id: &HashMap<i64, &CorpusRow>,
    max_per_doc: usize,
    top_k: usize,
) -> Vec<(i64, f64)> {
    if max_per_doc == 0 {
        return ranked.iter().copied().take(top_k).collect();
    }
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut chosen = Vec::with_capacity(top_k.min(ranked.len()));
    let mut deferred = Vec::new();
    for &(id, sc) in ranked {
        let key = corpus_by_id
            .get(&id)
            .map(|r| doc_group_key(&r.symbol_path, id))
            .unwrap_or_else(|| format!("id:{id}"));
        let cnt = counts.entry(key).or_insert(0);
        if *cnt < max_per_doc && chosen.len() < top_k {
            *cnt += 1;
            chosen.push((id, sc));
        } else {
            deferred.push((id, sc));
        }
    }
    for pair in deferred {
        if chosen.len() >= top_k {
            break;
        }
        chosen.push(pair);
    }
    chosen
}

fn is_advice_query_syntax(query: &str) -> bool {
    let lower = query.to_ascii_lowercase();
    lower.contains("any tips")
        || lower.contains("what are some")
        || lower.contains("can you suggest")
        || lower.contains("recommend")
}

fn count_persona_preference_markers(content: &str) -> usize {
    const SUBJECTS: &[&str] = &["i", "my"];
    const VERBS: &[&str] = &[
        "prefer", "like", "love", "hate", "always", "never", "usually", "am", "have", "live",
        "work", "favorite", "allergic", "enjoy", "avoid",
    ];
    let words: Vec<String> = content
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|w| !w.is_empty())
        .map(|w| w.to_ascii_lowercase())
        .collect();
    let mut count = 0usize;
    for win in words.windows(2) {
        if SUBJECTS.contains(&win[0].as_str()) && VERBS.contains(&win[1].as_str()) {
            count += 1;
        }
    }
    count
}

fn apply_advice_persona_prior(
    query: &str,
    fused_ranked: &[(i64, f64)],
    dense_ranks: &HashMap<i64, usize>,
    corpus_by_id: &HashMap<i64, &CorpusRow>,
    alpha: f64,
    fusion_k: u32,
) -> Vec<(i64, f64)> {
    if alpha <= 0.0 || !is_advice_query_syntax(query) {
        return fused_ranked.to_vec();
    }
    let k = (fusion_k as f64).max(1.0);
    let mut out: Vec<(i64, f64)> = fused_ranked
        .iter()
        .map(|&(id, base)| {
            let bonus = match (dense_ranks.get(&id), corpus_by_id.get(&id)) {
                (Some(&dr), Some(rec)) if dr <= 30 => {
                    let markers = count_persona_preference_markers(&rec.content).min(2) as f64;
                    if markers > 0.0 {
                        alpha * (markers / 2.0) / (k + dr as f64)
                    } else {
                        0.0
                    }
                }
                _ => 0.0,
            };
            (id, base + bonus)
        })
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

fn pack_tiered_excerpt(
    content: &str,
    query: &str,
    rank_idx: usize,
    n_hits: usize,
    total_budget: usize,
    budget_left: &mut usize,
    use_sharp_caps: bool,
) -> String {
    const TIER_CAPS: &[usize] = &[520, 460, 220, 180, 140, 120, 100, 100];
    const SHARP_TIER_CAPS: &[usize] = &[640, 560, 480, 360, 280];
    let caps = if use_sharp_caps && n_hits <= 5 {
        SHARP_TIER_CAPS
    } else {
        TIER_CAPS
    };
    let tier_cap = caps.get(rank_idx).copied().unwrap_or(100);
    let remaining_after = n_hits.saturating_sub(rank_idx + 1);
    let reserve_tail = remaining_after.saturating_mul(72);
    let max_allowed = budget_left.saturating_sub(reserve_tail).max(64);
    let cap = tier_cap.min(max_allowed).min(total_budget);
    let excerpt = if approx_tokens(content) <= cap {
        content.to_string()
    } else {
        format_match_centered_excerpt(content, query, &[], cap)
    };
    let used = approx_tokens(&excerpt);
    *budget_left = budget_left.saturating_sub(used);
    excerpt
}

fn is_code_or_identifier_symbol(sym: &str) -> bool {
    sym.len() >= 4
        && (sym.contains('_')
            || sym.contains("::")
            || sym.contains('/')
            || sym.contains('.')
            || sym.contains('-')
            || sym.chars().any(|c| c.is_ascii_digit())
            || (sym.chars().any(|c| c.is_ascii_lowercase())
                && sym.chars().skip(1).any(|c| c.is_ascii_uppercase())))
}

fn should_prune_sharp_top_k(
    query: &str,
    ranked: &[(i64, f64)],
    corpus_by_id: &HashMap<i64, &CorpusRow>,
    sharp_top_k: usize,
) -> bool {
    if sharp_top_k == 0 || ranked.len() <= sharp_top_k || query.len() >= 600 {
        return false;
    }
    let syms: HashSet<String> = extract_exact_symbols(query)
        .into_iter()
        .filter(|s| is_code_or_identifier_symbol(s))
        .collect();
    if syms.is_empty() {
        return false;
    }
    let top3: Vec<&CorpusRow> = ranked
        .iter()
        .take(3)
        .filter_map(|(id, _)| corpus_by_id.get(id).copied())
        .collect();
    let exact_syms_in_top3 = syms
        .iter()
        .filter(|sym| {
            top3.iter().any(|rec| {
                rec.content.contains(sym.as_str()) || rec.symbol_path.contains(sym.as_str())
            })
        })
        .count();
    if exact_syms_in_top3 == 0 {
        return false;
    }
    let margin_ok = if ranked.len() >= 4 {
        let s0 = ranked[0].1;
        let s3 = ranked[3].1;
        (s0 - s3) / s0.max(1e-9) >= 0.08
    } else {
        false
    };
    exact_syms_in_top3 >= 2 || margin_ok
}

fn alnum_tokens_set(s: &str) -> HashSet<String> {
    s.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|t| !t.is_empty())
        .map(|t| t.to_ascii_lowercase())
        .collect()
}

fn compute_answer_and_sym_vis(
    expected_answer: &str,
    packed_text: &str,
) -> (Option<f64>, usize, usize) {
    let ans_toks = alnum_tokens_set(expected_answer);
    let ans_rec = if ans_toks.is_empty() {
        None
    } else {
        let pack_toks = alnum_tokens_set(packed_text);
        let hits = ans_toks.iter().filter(|t| pack_toks.contains(*t)).count();
        Some(hits as f64 / ans_toks.len() as f64)
    };
    let syms: HashSet<String> = extract_exact_symbols(expected_answer)
        .into_iter()
        .filter(|s| s.len() >= 2)
        .collect();
    let sym_hits = syms
        .iter()
        .filter(|s| packed_text.contains(s.as_str()))
        .count();
    (ans_rec, sym_hits, syms.len())
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
struct GoldStageCounts {
    candidate_miss: usize,
    fusion_miss: usize,
    selection_miss: usize,
    packing_miss: usize,
    visible: usize,
}

fn classify_gold_stage(
    gold_id: i64,
    dense_ids: &HashSet<i64>,
    sparse_ids: &HashSet<i64>,
    hybrid_ids: &HashSet<i64>,
    selected_ids: &HashSet<i64>,
    packed_and_full_lens: Option<(usize, usize)>,
    within_budget: bool,
) -> &'static str {
    if !dense_ids.contains(&gold_id)
        && !sparse_ids.contains(&gold_id)
        && !hybrid_ids.contains(&gold_id)
    {
        "candidate_miss"
    } else if !hybrid_ids.contains(&gold_id) {
        "fusion_miss"
    } else if !selected_ids.contains(&gold_id) {
        "selection_miss"
    } else {
        let (packed_len, full_len) = packed_and_full_lens.unwrap_or((0, 0));
        if within_budget && packed_len > 0 && packed_len >= full_len.min(1) {
            "visible"
        } else {
            "packing_miss"
        }
    }
}

fn extract_typed_exact_atoms(query: &str) -> Vec<String> {
    let syms = extract_exact_symbols(query);
    extract_exact_atoms(query, &syms)
        .into_iter()
        .filter(|a| a.kind != ExactQueryKind::RawPhrase && !a.text.is_empty())
        .map(|a| a.text)
        .collect()
}

fn bm25_idf_weight(bm25: Option<&CutoffBm25Index>, token: &str, cutoff_ts: i64) -> f64 {
    match bm25 {
        Some(idx) => {
            let df = idx.doc_freq_at(token, cutoff_ts) as f64;
            (1.0 + (10_000.0 / (1.0 + df)).ln()).max(0.5)
        }
        None => (token.len() as f64 * 0.25).max(0.5),
    }
}

fn extract_query_facets(
    query: &str,
    bm25: Option<&CutoffBm25Index>,
    max_facets: usize,
) -> Vec<String> {
    if max_facets == 0 || query.trim().is_empty() {
        return Vec::new();
    }
    let mut scored: Vec<(String, f64)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for clause in query.split([',', ';', '?', '!', '.', '\n']) {
        let toks: Vec<String> = tokenize_code(clause)
            .into_iter()
            .filter(|t| !is_english_stopword(t) && t.len() >= 2)
            .collect();
        for win_sz in [3usize, 2usize] {
            for win in toks.windows(win_sz) {
                let phrase = win.join(" ");
                if !seen.insert(phrase.clone()) {
                    continue;
                }
                let score: f64 = win.iter().map(|t| bm25_idf_weight(bm25, t, i64::MAX)).sum();
                scored.push((phrase, score));
            }
        }
        if toks.len() >= 2 && toks.len() <= 5 {
            let clause_phrase = toks.join(" ");
            if seen.insert(clause_phrase.clone()) {
                let score: f64 = toks
                    .iter()
                    .map(|t| bm25_idf_weight(bm25, t, i64::MAX))
                    .sum();
                scored.push((clause_phrase, score));
            }
        }
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored
        .into_iter()
        .take(max_facets)
        .map(|(p, _)| p)
        .collect()
}

fn fuse_tail_preserving_top1(
    base_ranked: &[(i64, f64)],
    extra_bonuses: &HashMap<i64, f64>,
) -> Vec<(i64, f64)> {
    if base_ranked.is_empty() || extra_bonuses.is_empty() {
        return base_ranked.to_vec();
    }
    let mut out = Vec::with_capacity(base_ranked.len() + extra_bonuses.len());
    let top1_id = base_ranked[0].0;
    out.push(base_ranked[0]);
    let mut seen: HashSet<i64> = HashSet::from([top1_id]);
    let mut tail: Vec<(i64, f64)> = Vec::new();
    for &(id, sc) in &base_ranked[1..] {
        seen.insert(id);
        tail.push((id, sc + extra_bonuses.get(&id).copied().unwrap_or(0.0)));
    }
    for (&id, &bonus) in extra_bonuses {
        if seen.insert(id) {
            tail.push((id, bonus));
        }
    }
    tail.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out.extend(tail);
    out
}

fn pack_multi_window_excerpt(
    content: &str,
    query: &str,
    idf_terms: &[(String, f64)],
    exact_atoms: &[String],
    facets: &[String],
    cap_tokens: usize,
    max_windows: usize,
) -> (String, bool) {
    if max_windows <= 1 || approx_tokens(content) <= cap_tokens {
        let ex = if approx_tokens(content) <= cap_tokens {
            content.to_string()
        } else {
            format_match_centered_excerpt(content, query, &[], cap_tokens)
        };
        let anchored = exact_atoms.iter().any(|a| ex.contains(a.as_str()))
            || facets
                .iter()
                .any(|f| ex.to_ascii_lowercase().contains(&f.to_ascii_lowercase()));
        return (ex, anchored);
    }
    let plans = plan_candidate_windows(content, idf_terms, exact_atoms, facets);
    if plans.is_empty() {
        return (
            format_match_centered_excerpt(content, query, &[], cap_tokens),
            false,
        );
    }
    let primary = &plans[0];
    let p_slice = &content[primary.byte_range.0..primary.byte_range.1];
    let uncovered_atom = exact_atoms.iter().any(|a| !p_slice.contains(a.as_str()));
    let uncovered_facet = facets.iter().any(|f| {
        !p_slice
            .to_ascii_lowercase()
            .contains(&f.to_ascii_lowercase())
    });

    let mut chosen_ranges = vec![primary.byte_range];
    let mut anchored = primary.has_exact_atom || primary.has_facet;
    if (uncovered_atom || uncovered_facet) && plans.len() > 1 {
        if let Some(comp) = plans[1..].iter().find(|w| {
            let ws = &content[w.byte_range.0..w.byte_range.1];
            (uncovered_atom
                && exact_atoms
                    .iter()
                    .any(|a| !p_slice.contains(a.as_str()) && ws.contains(a.as_str())))
                || (uncovered_facet
                    && facets.iter().any(|f| {
                        let fl = f.to_ascii_lowercase();
                        !p_slice.to_ascii_lowercase().contains(&fl)
                            && ws.to_ascii_lowercase().contains(&fl)
                    }))
        }) {
            // Allocate ~65% to primary and ~35% to complementary window.
            let max_chars = cap_tokens.saturating_mul(4);
            let p_budget = (max_chars * 65) / 100;
            let c_budget = max_chars.saturating_sub(p_budget).max(64);
            let p_end = primary
                .byte_range
                .1
                .min(primary.byte_range.0.saturating_add(p_budget));
            let c_end = comp
                .byte_range
                .1
                .min(comp.byte_range.0.saturating_add(c_budget));
            let mut p_adj = p_end;
            while p_adj > primary.byte_range.0 && !content.is_char_boundary(p_adj) {
                p_adj -= 1;
            }
            let mut c_adj = c_end;
            while c_adj > comp.byte_range.0 && !content.is_char_boundary(c_adj) {
                c_adj -= 1;
            }
            chosen_ranges = vec![(primary.byte_range.0, p_adj), (comp.byte_range.0, c_adj)];
            anchored = anchored || comp.has_exact_atom || comp.has_facet;
        }
    }
    let merged = merge_window_byte_ranges(&chosen_ranges);
    let mut joined = String::new();
    for (idx, (s, e)) in merged.iter().enumerate() {
        if idx > 0 {
            joined.push_str("\n...\n");
        }
        joined.push_str(&content[*s..*e]);
    }
    if approx_tokens(&joined) > cap_tokens {
        let mut end = cap_tokens.saturating_mul(4).min(joined.len());
        while end > 0 && !joined.is_char_boundary(end) {
            end -= 1;
        }
        joined.truncate(end);
    }
    (joined, anchored)
}

#[derive(Default)]
struct DomainExportStats {
    n: usize,
    gold_any: usize,
    gold_all: usize,
    gold_in_2048: usize,
    hit_1: usize,
    hits_2_to_8: usize,
    miss: usize,
    ans_rec_sum: f64,
    ans_rec_n: usize,
    sym_hits: usize,
    sym_total: usize,
}

fn validate_reuse_db_args(
    reuse_db: bool,
    has_export_manifest: bool,
    db_export_dir_exists: bool,
) -> std::result::Result<bool, String> {
    if !reuse_db {
        return Ok(false);
    }
    if !has_export_manifest {
        return Err(
            "--reuse-db requires --export-manifest (refusing to wipe work_dir)".to_string(),
        );
    }
    if !db_export_dir_exists {
        return Err(
            "--reuse-db requested but expected export DB directory does not exist".to_string(),
        );
    }
    Ok(true)
}

fn classify_gold_hit_rank(hit_ids: &[i64], gold: &HashSet<i64>) -> &'static str {
    match hit_ids.iter().position(|id| gold.contains(id)) {
        Some(0) => "hit_1",
        Some(idx) if idx < 8 => "hits_2_to_8",
        _ => "miss",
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
    let mut dense_weight: f64 = 1.0;
    let mut sparse_weight: f64 = 1.0;
    let mut fusion_k: u32 = 60;
    let mut adaptive_rrf = false;
    let mut ce_weight: f64 = 0.30;
    let mut ce_head_trunc = false;
    let mut ce_multi_window = true;
    let mut max_chunks_per_doc: Option<usize> = None;
    let mut persona_prior_weight: f64 = 0.0;
    let mut tiered_budget: Option<usize> = None;
    let mut sharp_top_k: usize = 0;
    let mut exact_fm_union = false;
    let mut query_facets: usize = 0;
    let mut passage_rrf = false;
    let mut max_excerpt_windows: usize = 1;
    let mut adaptive_excerpt_budget = false;
    let mut lineage_hop: usize = 0;
    let mut pack_order: String = "forward".to_string();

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
            "--dense-weight" => {
                i += 1;
                dense_weight = args[i].parse().expect("invalid --dense-weight");
            }
            "--sparse-weight" => {
                i += 1;
                sparse_weight = args[i].parse().expect("invalid --sparse-weight");
            }
            "--fusion-k" => {
                i += 1;
                fusion_k = args[i].parse().expect("invalid --fusion-k");
            }
            "--adaptive-rrf" => {
                adaptive_rrf = true;
            }
            "--ce-weight" => {
                i += 1;
                ce_weight = args[i].parse().expect("invalid --ce-weight");
            }
            "--ce-head-trunc" => {
                ce_head_trunc = true;
            }
            "--ce-no-multi-window" => {
                ce_multi_window = false;
            }
            "--max-chunks-per-doc" => {
                i += 1;
                max_chunks_per_doc = Some(args[i].parse().expect("invalid --max-chunks-per-doc"));
            }
            "--persona-prior-weight" => {
                i += 1;
                persona_prior_weight = args[i].parse().expect("invalid --persona-prior-weight");
            }
            "--tiered-budget" => {
                i += 1;
                tiered_budget = Some(args[i].parse().expect("invalid --tiered-budget"));
            }
            "--sharp-top-k" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("missing value for --sharp-top-k");
                    process::exit(2);
                }
                sharp_top_k = args[i].parse().expect("invalid --sharp-top-k");
            }
            "--exact-fm-union" => {
                exact_fm_union = true;
            }
            "--query-facets" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("missing value for --query-facets");
                    process::exit(2);
                }
                query_facets = args[i].parse().expect("invalid --query-facets");
                assert!(query_facets <= 16, "--query-facets must be <= 16");
            }
            "--passage-rrf" => {
                passage_rrf = true;
            }
            "--max-excerpt-windows" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("missing value for --max-excerpt-windows");
                    process::exit(2);
                }
                max_excerpt_windows = args[i].parse().expect("invalid --max-excerpt-windows");
                assert!(
                    (1..=8).contains(&max_excerpt_windows),
                    "--max-excerpt-windows must be in 1..=8"
                );
            }
            "--adaptive-excerpt-budget" => {
                adaptive_excerpt_budget = true;
            }
            "--lineage-hop" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("missing value for --lineage-hop");
                    process::exit(2);
                }
                lineage_hop = args[i].parse().expect("invalid --lineage-hop");
                assert!(lineage_hop <= 2, "--lineage-hop must be in 0..=2");
            }
            "--pack-order" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("missing value for --pack-order");
                    process::exit(2);
                }
                pack_order = args[i].clone();
                assert!(
                    matches!(pack_order.as_str(), "forward" | "boundary_last" | "u_shape"),
                    "--pack-order must be forward|boundary_last|u_shape"
                );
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
    let can_reuse =
        match validate_reuse_db_args(reuse_db, export_manifest.is_some(), db_export_dir.exists()) {
            Ok(v) => v,
            Err(msg) => {
                eprintln!("[bench] ERROR: {msg} ({})", db_export_dir.display());
                std::process::exit(2);
            }
        };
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
        let (lineage_seqs, id_to_lineage) = if lineage_hop > 0 {
            build_lineage_index(&corpus)
        } else {
            (HashMap::new(), HashMap::new())
        };
        let base_weights = RetrieverWeights {
            dense: dense_weight,
            sparse: sparse_weight,
            bm25: 1.0,
            minhash: 1.0,
        }
        .validate()
        .expect("invalid retriever weights");
        if !is_valid_export_mode(&export_mode) {
            eprintln!(
                "invalid --export-mode: {export_mode} (expected v011|stopword_rrf|lexical_rrf|adaptive_rerank|bm25_idf_rrf|bm25_idf_lexical|bm25_idf_adaptive|bm25_idf_asym_rrf|bm25_idf_asym_ce)"
            );
            process::exit(2);
        }
        let adaptive_rr: Option<Box<dyn Reranker>> = match export_mode.as_str() {
            "v011" | "stopword_rrf" | "bm25_idf_rrf" | "bm25_idf_asym_rrf" => None,
            "lexical_rrf" | "bm25_idf_lexical" => Some(Box::new(LexicalSymbolReranker::default())),
            "adaptive_rerank" | "bm25_idf_adaptive" | "bm25_idf_asym_ce" => {
                let rr_dir = reranker_dir
                    .as_ref()
                    .expect("--reranker-dir required for adaptive rerank export");
                let mut inner =
                    CandleCrossEncoderReranker::from_dir(rr_dir).expect("load cross-encoder");
                inner = inner
                    .with_cross_weight(ce_weight)
                    .with_multi_window(ce_multi_window);
                if ce_head_trunc {
                    inner = inner.with_match_centered_max_tokens(None);
                }
                Some(Box::new(AdaptiveHybridReranker::new(inner)))
            }
            _ => unreachable!("validated above"),
        };
        if let Some(parent) = manifest_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).expect("create manifest parent dir");
            }
        }
        let mut out_bytes: Vec<u8> = Vec::new();
        let mut dom_stats: BTreeMap<String, DomainExportStats> = BTreeMap::new();
        let mut tot_n = 0usize;
        let mut tot_any = 0usize;
        let mut tot_all = 0usize;
        let mut tot_in_2048 = 0usize;
        let mut tot_over_2048 = 0usize;
        let mut tot_hit_1 = 0usize;
        let mut tot_hits_2_to_8 = 0usize;
        let mut tot_miss = 0usize;
        let mut tot_ans_rec_sum = 0.0f64;
        let mut tot_ans_rec_n = 0usize;
        let mut tot_sym_hits = 0usize;
        let mut tot_sym_total = 0usize;
        let use_asym_weights = matches!(
            export_mode.as_str(),
            "bm25_idf_asym_rrf" | "bm25_idf_asym_ce"
        ) || adaptive_rrf
            || (dense_weight - 1.0).abs() > 1e-12
            || (sparse_weight - 1.0).abs() > 1e-12;
        let stage1_limit = if adaptive_rr.is_some() || audit_misses || max_chunks_per_doc.is_some()
        {
            50.max(export_top_k)
        } else {
            export_top_k
        };

        // Audit accumulators: domain -> [n, d5,d8,d10,d20,d50, s5,s8,s10,s20,s50, h5,h8,h10,h20,h50,
        //                               raw2048_gold_in, raw2048_gold_truncated, raw2048_gold_beyond,
        //                               mc5_380_hits, mc8_240_hits]
        let mut audit_dom: BTreeMap<String, [usize; 21]> = BTreeMap::new();
        let mut audit_gold_stages: BTreeMap<String, GoldStageCounts> = BTreeMap::new();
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
                bm25_query: None,
                minhash_members: None,
                rerank_exact_vector: export_mode == "v011",
                rerank_metric: VectorMetric::Cosine,
                rerank_weight: if export_mode == "v011" { 1.0 } else { 0.0 },
                fusion_constant: fusion_k,
                limit: stage1_limit,
                candidate_k: 100.max(stage1_limit),
            };
            let q_weights = if use_asym_weights && adaptive_rrf {
                compute_adaptive_rrf_weights(&q.query_text, base_weights)
            } else if use_asym_weights {
                base_weights
            } else {
                RetrieverWeights::default()
            };
            let raw_hits = store_exp
                .search_weighted(&req, q_weights)
                .expect("export search");
            let pairs = extract_hit_ids(&raw_hits);
            let typed_atoms = if exact_fm_union
                || passage_rrf
                || max_excerpt_windows > 1
                || adaptive_excerpt_budget
            {
                extract_typed_exact_atoms(&q.query_text)
            } else {
                Vec::new()
            };
            let facets = if query_facets > 0 {
                extract_query_facets(&q.query_text, bm25_index.as_ref(), query_facets)
            } else {
                Vec::new()
            };
            let idf_terms: Vec<(String, f64)> =
                if passage_rrf || max_excerpt_windows > 1 || adaptive_excerpt_budget {
                    tokenize_code(&q.query_text)
                        .into_iter()
                        .filter(|t| !is_english_stopword(t) && t.len() >= 2)
                        .map(|t| {
                            let w = bm25_idf_weight(
                                bm25_index.as_ref(),
                                &t,
                                q.as_of_ts.unwrap_or(i64::MAX),
                            );
                            (t, w)
                        })
                        .collect()
                } else {
                    Vec::new()
                };
            let pairs = if exact_fm_union && !typed_atoms.is_empty() && !pairs.is_empty() {
                let mut atom_cov: HashMap<i64, usize> = HashMap::new();
                for atom in &typed_atoms {
                    if let Ok(recs) = store_exp.find_exact_fm_candidates(
                        q.tenant_id.unwrap_or(1),
                        q.repo_id,
                        q.as_of_ts,
                        req.symbol_prefix.as_deref(),
                        atom,
                    ) {
                        for r in recs {
                            *atom_cov.entry(r.id).or_insert(0) += 1;
                        }
                    }
                }
                let bonuses: HashMap<i64, f64> = atom_cov
                    .into_iter()
                    .map(|(id, cov)| (id, (cov as f64) / (typed_atoms.len() as f64) * 0.25))
                    .collect();
                fuse_tail_preserving_top1(&pairs, &bonuses)
            } else {
                pairs
            };
            let pairs = if passage_rrf && !pairs.is_empty() {
                let mut win_scores: Vec<(i64, f64)> = pairs
                    .iter()
                    .take(32)
                    .filter_map(|(id, _)| {
                        let rec = corpus_by_id.get(id)?;
                        let plans =
                            plan_candidate_windows(&rec.content, &idf_terms, &typed_atoms, &facets);
                        Some((*id, plans.first().map_or(0.0, |p| p.score)))
                    })
                    .collect();
                win_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let bonuses: HashMap<i64, f64> = win_scores
                    .into_iter()
                    .enumerate()
                    .filter(|(_, (_, sc))| *sc > 0.0)
                    .map(|(rank, (id, _))| (id, 0.50 / (10.0 + rank as f64)))
                    .collect();
                fuse_tail_preserving_top1(&pairs, &bonuses)
            } else {
                pairs
            };
            let score_map: BTreeMap<i64, f64> = pairs.iter().copied().collect();
            let full_ranked: Vec<(i64, f64)> = if let Some(rr) = adaptive_rr.as_deref() {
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
                scored
            } else {
                pairs.clone()
            };
            let reranked_with_persona =
                if persona_prior_weight > 0.0 && is_advice_query_syntax(&q.query_text) {
                    let dense_only_req = MindfallSearch {
                        sparse_query: None,
                        limit: 30,
                        candidate_k: 100,
                        ..req.clone()
                    };
                    let dense_hits = store_exp
                        .search_weighted(
                            &dense_only_req,
                            RetrieverWeights {
                                dense: 1.0,
                                sparse: 0.0,
                                bm25: 0.0,
                                minhash: 0.0,
                            },
                        )
                        .expect("persona dense search");
                    let dense_rank_map: HashMap<i64, usize> = extract_hit_ids(&dense_hits)
                        .into_iter()
                        .enumerate()
                        .map(|(idx, (id, _))| (id, idx + 1))
                        .collect();
                    apply_advice_persona_prior(
                        &q.query_text,
                        &full_ranked,
                        &dense_rank_map,
                        &corpus_by_id,
                        persona_prior_weight,
                        fusion_k,
                    )
                } else {
                    full_ranked
                };
            let ranked_pairs: Vec<(i64, f64)> = match max_chunks_per_doc {
                Some(cap) => apply_doc_diversity_cap(
                    &reranked_with_persona,
                    &corpus_by_id,
                    cap,
                    export_top_k,
                ),
                None => reranked_with_persona
                    .into_iter()
                    .take(export_top_k)
                    .collect(),
            };
            let ranked_pairs: Vec<(i64, f64)> = if lineage_hop > 0 {
                expand_ranked_with_lineage_hops(
                    ranked_pairs,
                    &lineage_seqs,
                    &id_to_lineage,
                    &corpus_by_id,
                    q.tenant_id.unwrap_or(1),
                    q.repo_id,
                    q.as_of_ts,
                    lineage_hop,
                    export_top_k,
                )
            } else {
                ranked_pairs
            };
            let sharp_pruned =
                should_prune_sharp_top_k(&q.query_text, &ranked_pairs, &corpus_by_id, sharp_top_k);
            let ranked_pairs: Vec<(i64, f64)> = if sharp_pruned {
                ranked_pairs.into_iter().take(sharp_top_k).collect()
            } else {
                ranked_pairs
            };
            let retrieval_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut hit_ids = Vec::with_capacity(ranked_pairs.len());
            let mut hits = Vec::with_capacity(ranked_pairs.len());
            let n_ranked = ranked_pairs.len();
            let mut tier_budget_left = tiered_budget
                .map(|b| b.saturating_sub(16 + 24 * n_ranked))
                .unwrap_or(0);
            let mut packed_items: Vec<(i64, f64, String, bool)> = Vec::with_capacity(n_ranked);
            for (rank_idx, (id, sc)) in ranked_pairs.into_iter().enumerate() {
                if let Some(rec) = corpus_by_id.get(&id) {
                    let (content, anchored) = if let Some(total_b) = tiered_budget {
                        if max_excerpt_windows > 1 {
                            const TIER_CAPS: &[usize] = &[520, 460, 220, 180, 140, 120, 100, 100];
                            const SHARP_TIER_CAPS: &[usize] = &[640, 560, 480, 360, 280];
                            let caps = if sharp_pruned {
                                SHARP_TIER_CAPS
                            } else {
                                TIER_CAPS
                            };
                            let tier_cap = caps.get(rank_idx).copied().unwrap_or(100);
                            let remaining_after = n_ranked.saturating_sub(rank_idx + 1);
                            let reserve_tail = remaining_after.saturating_mul(72);
                            let max_allowed = tier_budget_left.saturating_sub(reserve_tail).max(64);
                            let cap = tier_cap.min(max_allowed).min(total_b);
                            let (ex, anc) = pack_multi_window_excerpt(
                                &rec.content,
                                &q.query_text,
                                &idf_terms,
                                &typed_atoms,
                                &facets,
                                cap,
                                max_excerpt_windows,
                            );
                            tier_budget_left = tier_budget_left.saturating_sub(approx_tokens(&ex));
                            (ex, anc)
                        } else {
                            let ex = pack_tiered_excerpt(
                                &rec.content,
                                &q.query_text,
                                rank_idx,
                                n_ranked,
                                total_b,
                                &mut tier_budget_left,
                                sharp_pruned,
                            );
                            let anc = typed_atoms.iter().any(|a| ex.contains(a.as_str()));
                            (ex, anc)
                        }
                    } else {
                        let ex = match compact_hit_tokens {
                            Some(max_tok) => format_match_centered_excerpt(
                                &rec.content,
                                &q.query_text,
                                &[],
                                max_tok,
                            ),
                            None => rec.content.clone(),
                        };
                        (ex, true)
                    };
                    packed_items.push((id, sc, content, anchored));
                }
            }
            if adaptive_excerpt_budget && tiered_budget.is_some() && !sharp_pruned {
                let mut reclaimed = 0usize;
                for item in &mut packed_items {
                    if !item.3 && approx_tokens(&item.2) > 64 {
                        let mut cut = 64 * 4;
                        while cut > 0 && !item.2.is_char_boundary(cut) {
                            cut -= 1;
                        }
                        let old_tok = approx_tokens(&item.2);
                        item.2.truncate(cut);
                        reclaimed += old_tok.saturating_sub(approx_tokens(&item.2));
                    }
                }
                let spare = tier_budget_left + reclaimed;
                if spare > 0 {
                    let mut left = spare;
                    for item in &mut packed_items {
                        if item.3 && left > 0 {
                            if let Some(rec) = corpus_by_id.get(&item.0) {
                                let cur_tok = approx_tokens(&item.2);
                                let full_tok = approx_tokens(&rec.content);
                                if full_tok > cur_tok && full_tok - cur_tok <= left {
                                    left -= full_tok - cur_tok;
                                    item.2 = rec.content.clone();
                                }
                            }
                        }
                    }
                }
            }
            for (id, sc, content, _) in packed_items {
                if let Some(rec) = corpus_by_id.get(&id) {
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
            if pack_order != "forward" {
                reorder_packed_hits(&mut hits, &mut hit_ids, &pack_order);
            }
            let domain = q.domain.clone().unwrap_or_else(|| "unknown".into());
            let is_answerable = !q.abstain.unwrap_or(false) && !q.gold_ids.is_empty();
            if is_answerable {
                let gold: HashSet<i64> = q.gold_ids.iter().copied().collect();
                let got: HashSet<i64> = hit_ids.iter().copied().collect();
                let any_hit = usize::from(gold.iter().any(|g| got.contains(g)));
                let all_hit = usize::from(gold.iter().all(|g| got.contains(g)));
                let packed_toks: usize = hits
                    .iter()
                    .map(|h| approx_tokens(&h.content))
                    .sum::<usize>()
                    + 16
                    + 24 * hits.len();
                let in_2048 = usize::from(any_hit == 1 && packed_toks <= 2048);
                if packed_toks > 2048 {
                    tot_over_2048 += 1;
                }
                let packed_joined = hits
                    .iter()
                    .map(|h| h.content.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                let (ans_rec_opt, sym_h, sym_t) = match q.expected_answer.as_deref() {
                    Some(ea) if !ea.is_empty() => compute_answer_and_sym_vis(ea, &packed_joined),
                    _ => (None, 0, 0),
                };
                let entry = dom_stats.entry(domain.clone()).or_default();
                entry.n += 1;
                entry.gold_any += any_hit;
                entry.gold_all += all_hit;
                entry.gold_in_2048 += in_2048;
                match classify_gold_hit_rank(&hit_ids, &gold) {
                    "hit_1" => {
                        entry.hit_1 += 1;
                        tot_hit_1 += 1;
                    }
                    "hits_2_to_8" => {
                        entry.hits_2_to_8 += 1;
                        tot_hits_2_to_8 += 1;
                    }
                    _ => {
                        entry.miss += 1;
                        tot_miss += 1;
                    }
                }
                if let Some(ar) = ans_rec_opt {
                    entry.ans_rec_sum += ar;
                    entry.ans_rec_n += 1;
                    tot_ans_rec_sum += ar;
                    tot_ans_rec_n += 1;
                }
                entry.sym_hits += sym_h;
                entry.sym_total += sym_t;
                tot_n += 1;
                tot_any += any_hit;
                tot_all += all_hit;
                tot_in_2048 += in_2048;
                tot_sym_hits += sym_h;
                tot_sym_total += sym_t;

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
                        bm25_query: None,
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
                    let d_set: HashSet<i64> = d_ids.iter().copied().collect();
                    let s_set: HashSet<i64> = s_ids.iter().copied().collect();
                    let h_set: HashSet<i64> = h_ids.iter().copied().collect();
                    let packed_len_by_id: HashMap<i64, usize> =
                        hits.iter().map(|h| (h.id, h.content.len())).collect();
                    let gs = audit_gold_stages.entry(domain.clone()).or_default();
                    for &gid in &q.gold_ids {
                        let lens = packed_len_by_id
                            .get(&gid)
                            .copied()
                            .map(|pl| (pl, corpus_by_id.get(&gid).map_or(0, |r| r.content.len())));
                        match classify_gold_stage(
                            gid,
                            &d_set,
                            &s_set,
                            &h_set,
                            &got,
                            lens,
                            packed_toks <= 2048,
                        ) {
                            "candidate_miss" => gs.candidate_miss += 1,
                            "fusion_miss" => gs.fusion_miss += 1,
                            "selection_miss" => gs.selection_miss += 1,
                            "packing_miss" => gs.packing_miss += 1,
                            _ => gs.visible += 1,
                        }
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
        let per_dom_export: BTreeMap<String, serde_json::Value> = dom_stats
            .into_iter()
            .map(|(d, st)| {
                let rank_counts = serde_json::json!({
                    "hit_1": st.hit_1,
                    "hits_2_to_8": st.hits_2_to_8,
                    "miss": st.miss,
                });
                (
                    d,
                    serde_json::json!({
                        "n": st.n,
                        "gold_any": st.gold_any,
                        "gold_all": st.gold_all,
                        "gold_in_2048": st.gold_in_2048,
                        "gold_hit_rank_counts": rank_counts,
                        "expected_answer_token_recall": if st.ans_rec_n > 0 { st.ans_rec_sum / st.ans_rec_n as f64 } else { 0.0 },
                        "expected_answer_token_recall_n": st.ans_rec_n,
                        "sym_vis": if st.sym_total > 0 { st.sym_hits as f64 / st.sym_total as f64 } else { 0.0 },
                        "sym_vis_counts": [st.sym_hits, st.sym_total],
                    }),
                )
            })
            .collect();
        let mut summary = serde_json::json!({
            "manifest_path": manifest_path.display().to_string(),
            "manifest_sha256": sha,
            "rust_retriever_mode": export_mode,
            "dense_weight": dense_weight,
            "sparse_weight": sparse_weight,
            "fusion_k": fusion_k,
            "adaptive_rrf": adaptive_rrf,
            "ce_weight": ce_weight,
            "ce_head_trunc": ce_head_trunc,
            "ce_multi_window": ce_multi_window,
            "max_chunks_per_doc": max_chunks_per_doc,
            "persona_prior_weight": persona_prior_weight,
            "tiered_budget": tiered_budget,
            "sharp_top_k": sharp_top_k,
            "exact_fm_union": exact_fm_union,
            "query_facets": query_facets,
            "passage_rrf": passage_rrf,
            "max_excerpt_windows": max_excerpt_windows,
            "adaptive_excerpt_budget": adaptive_excerpt_budget,
            "lineage_hop": lineage_hop,
            "pack_order": pack_order,
            "queries": queries.len(),
            "top_k": export_top_k,
            "compact_hit_tokens": compact_hit_tokens,
            "answerable_queries": tot_n,
            "gold_any_at_k": if tot_n > 0 { tot_any as f64 / tot_n as f64 } else { 0.0 },
            "gold_all_at_k": if tot_n > 0 { tot_all as f64 / tot_n as f64 } else { 0.0 },
            "gold_in_2048_count": tot_in_2048,
            "over_2048_count": tot_over_2048,
            "gold_hit_rank_counts": {
                "hit_1": tot_hit_1,
                "hits_2_to_8": tot_hits_2_to_8,
                "miss": tot_miss,
            },
            "expected_answer_token_recall": if tot_ans_rec_n > 0 { tot_ans_rec_sum / tot_ans_rec_n as f64 } else { 0.0 },
            "expected_answer_token_recall_n": tot_ans_rec_n,
            "sym_vis": if tot_sym_total > 0 { tot_sym_hits as f64 / tot_sym_total as f64 } else { 0.0 },
            "sym_vis_counts": [tot_sym_hits, tot_sym_total],
            "per_domain": per_dom_export,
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
            let mut tot_gs = GoldStageCounts::default();
            for gs in audit_gold_stages.values() {
                tot_gs.candidate_miss += gs.candidate_miss;
                tot_gs.fusion_miss += gs.fusion_miss;
                tot_gs.selection_miss += gs.selection_miss;
                tot_gs.packing_miss += gs.packing_miss;
                tot_gs.visible += gs.visible;
            }
            let gold_doc_stage_den = tot_gs.candidate_miss
                + tot_gs.fusion_miss
                + tot_gs.selection_miss
                + tot_gs.packing_miss
                + tot_gs.visible;
            summary["gold_doc_stage_denominator_total"] = serde_json::json!(gold_doc_stage_den);
            summary["audit_gold_stages"] = serde_json::json!({
                "total": tot_gs,
                "denominator_total": gold_doc_stage_den,
                "per_domain": audit_gold_stages,
            });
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
    mean_graph_load_ms: f64,
    mean_graph_traverse_ms: f64,
    mean_graph_attach_ms: f64,
    mean_graph_summary_ms: f64,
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
    let mut graph_load_sum = 0.0;
    let mut graph_traverse_sum = 0.0;
    let mut graph_attach_sum = 0.0;
    let mut graph_summary_sum = 0.0;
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
        graph_load_sum += trace.graph_load_ms;
        graph_traverse_sum += trace.graph_traverse_ms;
        graph_attach_sum += trace.graph_attach_ms;
        graph_summary_sum += trace.graph_summary_ms;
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
        mean_graph_load_ms: graph_load_sum / n,
        mean_graph_traverse_ms: graph_traverse_sum / n,
        mean_graph_attach_ms: graph_attach_sum / n,
        mean_graph_summary_ms: graph_summary_sum / n,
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

fn lineage_prefix_key(symbol_path: &str) -> &str {
    symbol_path
        .split_once(":L")
        .map_or(symbol_path, |(prefix, _)| prefix)
}

type LineageKey = (i64, i64, String);
type LineageIndex = (HashMap<LineageKey, Vec<i64>>, HashMap<i64, LineageKey>);

fn build_lineage_index(corpus: &[CorpusRow]) -> LineageIndex {
    let mut seqs: HashMap<(i64, i64, String), Vec<i64>> = HashMap::new();
    let mut rev: HashMap<i64, (i64, i64, String)> = HashMap::new();
    for r in corpus {
        if r.id <= 0 {
            continue;
        }
        let lin = lineage_prefix_key(&r.symbol_path);
        if lin.is_empty() {
            continue;
        }
        let key = (r.tenant_id, r.repo_id, lin.to_string());
        seqs.entry(key.clone()).or_default().push(r.id);
        rev.insert(r.id, key);
    }
    for ids in seqs.values_mut() {
        ids.sort_unstable();
        ids.dedup();
    }
    (seqs, rev)
}

#[allow(clippy::too_many_arguments)]
fn expand_ranked_with_lineage_hops(
    ranked: Vec<(i64, f64)>,
    seqs: &HashMap<LineageKey, Vec<i64>>,
    id_to_lineage: &HashMap<i64, LineageKey>,
    corpus_by_id: &HashMap<i64, &CorpusRow>,
    tenant_id: i64,
    repo_id: Option<i64>,
    as_of_ts: Option<i64>,
    hop: usize,
    top_k: usize,
) -> Vec<(i64, f64)> {
    if hop == 0 || ranked.is_empty() || top_k <= 2 {
        return ranked;
    }
    let keep_head = ranked.len().min(4).min(top_k);
    let mut seen: HashSet<i64> = ranked.iter().take(keep_head).map(|(id, _)| *id).collect();
    let mut out: Vec<(i64, f64)> = ranked.iter().take(keep_head).copied().collect();
    let mut neighbors: Vec<(i64, f64)> = Vec::new();
    for (seed_idx, &(seed_id, seed_sc)) in ranked.iter().take(keep_head).enumerate() {
        let Some(key) = id_to_lineage.get(&seed_id) else {
            continue;
        };
        if key.0 != tenant_id || repo_id.is_some_and(|rid| key.1 != rid) {
            continue;
        }
        let Some(seq) = seqs.get(key) else {
            continue;
        };
        if seq.len() <= 1 {
            continue;
        }
        let Ok(pos) = seq.binary_search(&seed_id) else {
            continue;
        };
        for dist in 1..=hop {
            for cand_pos in [pos.checked_sub(dist), pos.checked_add(dist)]
                .into_iter()
                .flatten()
            {
                if cand_pos >= seq.len() {
                    continue;
                }
                let nid = seq[cand_pos];
                if seen.contains(&nid) {
                    continue;
                }
                let Some(rec) = corpus_by_id.get(&nid) else {
                    continue;
                };
                if rec.tenant_id != tenant_id
                    || repo_id.is_some_and(|rid| rec.repo_id != rid)
                    || rec.state != "active"
                {
                    continue;
                }
                if let Some(ts) = as_of_ts {
                    if rec.valid_from_ts > ts || rec.valid_to_ts <= ts {
                        continue;
                    }
                }
                seen.insert(nid);
                let dec = seed_sc * (0.95 - 0.05 * ((dist + seed_idx).min(6) as f64));
                neighbors.push((nid, dec));
            }
        }
    }
    // Insert up to (top_k - keep_head) lineage neighbors first, then backfill from remaining originals.
    for (nid, sc) in neighbors {
        if out.len() >= top_k {
            break;
        }
        out.push((nid, sc));
    }
    for (id, sc) in ranked.into_iter().skip(keep_head) {
        if out.len() >= top_k {
            break;
        }
        if seen.insert(id) {
            out.push((id, sc));
        }
    }
    out
}

fn reorder_packed_hits(hits: &mut Vec<ExportedHit>, hit_ids: &mut Vec<i64>, pack_order: &str) {
    match pack_order {
        "boundary_last" => {
            hits.reverse();
            hit_ids.reverse();
        }
        "u_shape" => {
            let mut ordered_hits = Vec::with_capacity(hits.len());
            let mut ordered_ids = Vec::with_capacity(hit_ids.len());
            let mut idx = 1usize;
            while idx < hits.len() {
                ordered_hits.push(hits[idx].clone());
                ordered_ids.push(hit_ids[idx]);
                idx += 2;
            }
            let mut odd_idx = if hits.len().is_multiple_of(2) {
                hits.len().saturating_sub(2)
            } else {
                hits.len().saturating_sub(1)
            };
            if !hits.is_empty() {
                loop {
                    ordered_hits.push(hits[odd_idx].clone());
                    ordered_ids.push(hit_ids[odd_idx]);
                    if odd_idx < 2 {
                        break;
                    }
                    odd_idx -= 2;
                }
            }
            *hits = ordered_hits;
            *hit_ids = ordered_ids;
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_row(id: i64, symbol_path: &str) -> CorpusRow {
        CorpusRow {
            id,
            tenant_id: 1,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "note".into(),
            origin_lineage_id: Some(id),
            symbol_path: symbol_path.into(),
            content: "body".into(),
            valid_from_ts: 1,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 1,
            superseded_by: None,
        }
    }

    #[test]
    fn export_mode_validation_accepts_asym_modes() {
        assert!(is_valid_export_mode("bm25_idf_asym_rrf"));
        assert!(is_valid_export_mode("bm25_idf_asym_ce"));
        assert!(is_valid_export_mode("bm25_idf_rrf"));
        assert!(!is_valid_export_mode("nonexistent_mode"));
    }

    #[test]
    fn adaptive_rrf_weights_route_sparse_vs_dense() {
        let base = RetrieverWeights::default();
        let sym =
            compute_adaptive_rrf_weights("fix err_conn_reset in src/net/io.rs --retry 3", base);
        assert!(sym.sparse > sym.dense);

        let nl = compute_adaptive_rrf_weights(
            "why did the user decide to switch careers last spring?",
            base,
        );
        assert!(nl.dense > nl.sparse);
    }

    #[test]
    fn doc_diversity_cap_promotes_distinct_doc_and_backfills() {
        let rows = [
            mk_row(1, "doc_a#0"),
            mk_row(2, "doc_a#1"),
            mk_row(3, "doc_a#2"),
            mk_row(4, "doc_b#0"),
        ];
        let by_id: HashMap<i64, &CorpusRow> = rows.iter().map(|r| (r.id, r)).collect();
        let ranked = vec![(1, 0.9), (2, 0.8), (3, 0.7), (4, 0.6)];
        let capped = apply_doc_diversity_cap(&ranked, &by_id, 2, 3);
        let ids: Vec<i64> = capped.into_iter().map(|(id, _)| id).collect();
        assert_eq!(ids, vec![1, 2, 4]);

        // Backfills from deferred if distinct docs do not fill top_k.
        let backfill = apply_doc_diversity_cap(&ranked, &by_id, 1, 3);
        let bids: Vec<i64> = backfill.into_iter().map(|(id, _)| id).collect();
        assert_eq!(bids, vec![1, 4, 2]);
    }

    #[test]
    fn advice_persona_prior_promotes_first_person_preference() {
        let rows = [
            mk_row(1, "doc_a"),
            CorpusRow {
                content: "I prefer aisle seats near the back when I am at movies.".into(),
                ..mk_row(2, "doc_b")
            },
        ];
        let by_id: HashMap<i64, &CorpusRow> = rows.iter().map(|r| (r.id, r)).collect();
        let fused = vec![(1, 0.090), (2, 0.070)];
        let dense_ranks = HashMap::from([(1, 1), (2, 8)]);
        let boosted = apply_advice_persona_prior(
            "Any tips for choosing the best seat in a movie theater?",
            &fused,
            &dense_ranks,
            &by_id,
            1.5,
            10,
        );
        assert_eq!(boosted[0].0, 2);
    }

    #[test]
    fn tiered_packer_respects_2048_budget_and_keeps_top_rank_full() {
        let top_doc = "theorem foo_bar := by\n".repeat(40); // ~160 tokens < 520 cap
        let mut left = 2048 - (16 + 24 * 8);
        let out0 = pack_tiered_excerpt(&top_doc, "theorem foo_bar", 0, 8, 2048, &mut left, false);
        assert_eq!(out0, top_doc);
        for idx in 1..8 {
            let long_doc = "filler line with words and tokens here.\n".repeat(100);
            let _ = pack_tiered_excerpt(&long_doc, "words", idx, 8, 2048, &mut left, false);
        }
        assert!(left <= 2048);
    }

    #[test]
    fn answer_and_sym_vis_compute_expected_fractions() {
        let (ans_rec, sym_h, sym_t) =
            compute_answer_and_sym_vis("call foo_bar_baz and qux_123", "we call foo_bar_baz here");
        assert!(ans_rec.unwrap() >= 0.5);
        assert_eq!(sym_h, 1);
        assert_eq!(sym_t, 2);
    }

    #[test]
    fn sharp_top_k_triggers_for_short_symbol_query_and_skips_long_or_nl_query() {
        let rows = [
            CorpusRow {
                content: "fn alpha_beta_gamma() { delta_eps(); }".into(),
                ..mk_row(1, "src/lib.rs")
            },
            mk_row(2, "src/a.rs"),
            mk_row(3, "src/b.rs"),
            mk_row(4, "src/c.rs"),
            mk_row(5, "src/d.rs"),
            mk_row(6, "src/e.rs"),
        ];
        let by_id: HashMap<i64, &CorpusRow> = rows.iter().map(|r| (r.id, r)).collect();
        let ranked = vec![
            (1, 0.20),
            (2, 0.18),
            (3, 0.17),
            (4, 0.16),
            (5, 0.15),
            (6, 0.14),
        ];
        // 2 exact symbols in top-3 -> triggers even with close RRF margin.
        assert!(should_prune_sharp_top_k(
            "where is alpha_beta_gamma calling delta_eps?",
            &ranked,
            &by_id,
            5,
        ));
        // Long query (>= 600 chars) -> does not trigger.
        let long_q = format!("alpha_beta_gamma delta_eps {}", "x ".repeat(320));
        assert!(!should_prune_sharp_top_k(&long_q, &ranked, &by_id, 5));
        // Natural-language query with no exact symbol match -> does not trigger.
        assert!(!should_prune_sharp_top_k(
            "what did the user say about dinner plans?",
            &ranked,
            &by_id,
            5,
        ));
        // Single exact symbol + >= 0.08 top-to-4th RRF margin -> triggers.
        let sharp_margin = vec![
            (1, 0.20),
            (2, 0.18),
            (3, 0.17),
            (4, 0.15),
            (5, 0.14),
            (6, 0.13),
        ];
        assert!(should_prune_sharp_top_k(
            "explain alpha_beta_gamma",
            &sharp_margin,
            &by_id,
            5,
        ));
    }

    #[test]
    fn tiered_packer_flows_freed_budget_into_top_ranks_when_sharp_pruned() {
        let doc = "theorem foo_bar_baz := by simp\n".repeat(45); // ~349 tokens (> 220, <= 480)
        let mut left_sharp = 2048 - (16 + 24 * 5);
        let out_r2_sharp =
            pack_tiered_excerpt(&doc, "foo_bar_baz", 2, 5, 2048, &mut left_sharp, true);
        assert_eq!(out_r2_sharp, doc);

        let mut left_unpruned_5 = 2048 - (16 + 24 * 5);
        let out_r2_unpruned_5 =
            pack_tiered_excerpt(&doc, "foo_bar_baz", 2, 5, 2048, &mut left_unpruned_5, false);
        assert!(out_r2_unpruned_5.len() < doc.len());

        let mut left_full = 2048 - (16 + 24 * 8);
        let out_r2_full =
            pack_tiered_excerpt(&doc, "foo_bar_baz", 2, 8, 2048, &mut left_full, false);
        assert!(out_r2_full.len() < doc.len());
    }

    #[test]
    fn sharp_v2_facets_fusion_and_multi_window_excerpt() {
        let facets = extract_query_facets(
            "Where is retry_backoff configured, and what about timeout_ms?",
            None,
            4,
        );
        assert!(!facets.is_empty() && facets.len() <= 4);

        let base = vec![(10, 0.9), (20, 0.5), (30, 0.4)];
        let bonuses = HashMap::from([(20, 0.0), (30, 0.25), (99, 0.85)]);
        let fused = fuse_tail_preserving_top1(&base, &bonuses);
        assert_eq!(fused[0].0, 10);
        assert_eq!(fused[1].0, 99);

        let mut doc = String::new();
        for i in 0..80 {
            if i == 5 {
                doc.push_str("alpha_sym_target initialized here\n");
            } else if i == 65 {
                doc.push_str("beta_facet_anchor handled down here\n");
            } else {
                doc.push_str(&format!("filler line {i:02} padding tokens\n"));
            }
        }
        let (ex, anchored) = pack_multi_window_excerpt(
            &doc,
            "alpha_sym_target beta_facet_anchor",
            &[("beta_facet_anchor".into(), 3.0)],
            &["alpha_sym_target".into()],
            &["beta_facet_anchor".into()],
            240,
            2,
        );
        assert!(anchored);
        assert!(ex.contains("alpha_sym_target"));
        assert!(ex.contains("beta_facet_anchor"));
    }

    #[test]
    fn audit_gold_stages_classifies_all_five_buckets() {
        let rows = [mk_row(1, "s1"), mk_row(2, "s2")];
        let d = HashSet::from([2, 3]);
        let s = HashSet::from([4]);
        let h = HashSet::from([2, 4, 5]);
        let sel = HashSet::from([2, 5]);
        let full2 = rows[1].content.len();

        assert_eq!(
            classify_gold_stage(99, &d, &s, &h, &sel, None, true),
            "candidate_miss"
        );
        assert_eq!(
            classify_gold_stage(3, &d, &s, &h, &sel, None, true),
            "fusion_miss"
        );
        assert_eq!(
            classify_gold_stage(4, &d, &s, &h, &sel, None, true),
            "selection_miss"
        );
        assert_eq!(
            classify_gold_stage(5, &d, &s, &h, &sel, Some((1, 100)), false),
            "packing_miss"
        );
        assert_eq!(
            classify_gold_stage(2, &d, &s, &h, &sel, Some((full2, full2)), true),
            "visible"
        );
    }

    #[test]
    fn validate_reuse_db_args_fails_closed_without_manifest_or_db() {
        assert_eq!(validate_reuse_db_args(false, false, false), Ok(false));
        assert!(validate_reuse_db_args(true, false, true).is_err());
        assert!(validate_reuse_db_args(true, true, false).is_err());
        assert_eq!(validate_reuse_db_args(true, true, true), Ok(true));
    }

    #[test]
    fn classify_gold_hit_rank_buckets_rank1_rank2to8_and_miss() {
        let gold = HashSet::from([42, 99]);
        assert_eq!(classify_gold_hit_rank(&[42, 1, 2], &gold), "hit_1");
        assert_eq!(classify_gold_hit_rank(&[1, 99, 2], &gold), "hits_2_to_8");
        assert_eq!(
            classify_gold_hit_rank(&[1, 2, 3, 4, 5, 6, 7, 42], &gold),
            "hits_2_to_8"
        );
        assert_eq!(
            classify_gold_hit_rank(&[1, 2, 3, 4, 5, 6, 7, 8, 42], &gold),
            "miss"
        );
        assert_eq!(classify_gold_hit_rank(&[1, 2, 3], &gold), "miss");
    }

    #[test]
    fn lineage_hop_and_pack_order_preserve_top_hits_and_auth() {
        let mk = |id: i64, tenant_id: i64, repo_id: i64, sp: &str| CorpusRow {
            id,
            tenant_id,
            repo_id,
            state: "active".into(),
            memory_kind: "note".into(),
            origin_lineage_id: Some(id),
            symbol_path: sp.into(),
            content: format!("body {id}"),
            valid_from_ts: 100,
            valid_to_ts: i64::MAX,
            ingested_at: 100,
            superseded_by: None,
        };
        let corpus = vec![
            mk(10, 1, 1, "docA:L1-40"),
            mk(11, 1, 1, "docA:L35-75"),
            mk(12, 1, 1, "docA:L70-110"),
            mk(13, 2, 1, "docA:L110-150"), // wrong tenant must never expand
            mk(20, 1, 1, "docB:L1-40"),
            mk(21, 1, 1, "docC:L1-40"),
            mk(22, 1, 1, "docD:L1-40"),
            mk(23, 1, 1, "docE:L1-40"),
        ];
        let by_id: HashMap<i64, &CorpusRow> = corpus.iter().map(|r| (r.id, r)).collect();
        let (seqs, rev) = build_lineage_index(&corpus);
        let ranked = vec![(10, 1.0), (20, 0.9), (21, 0.8), (22, 0.7), (23, 0.6)];
        let exp1 = expand_ranked_with_lineage_hops(
            ranked.clone(),
            &seqs,
            &rev,
            &by_id,
            1,
            Some(1),
            Some(200),
            1,
            6,
        );
        let ids1: Vec<i64> = exp1.iter().map(|(id, _)| *id).collect();
        assert_eq!(&ids1[..4], &[10, 20, 21, 22]);
        assert!(
            ids1.contains(&11),
            "hop=1 must include docA sibling 11: {ids1:?}"
        );
        assert!(
            !ids1.contains(&12),
            "hop=1 must not jump 2 hops to 12: {ids1:?}"
        );
        assert!(
            !ids1.contains(&13),
            "cross-tenant 13 must never leak: {ids1:?}"
        );

        let exp2 = expand_ranked_with_lineage_hops(
            ranked,
            &seqs,
            &rev,
            &by_id,
            1,
            Some(1),
            Some(200),
            2,
            6,
        );
        let ids2: Vec<i64> = exp2.iter().map(|(id, _)| *id).collect();
        assert!(ids2.contains(&11) && ids2.contains(&12));
        assert!(!ids2.contains(&13));

        let mut hit_ids = vec![1, 2, 3, 4, 5];
        let mut hits: Vec<ExportedHit> = hit_ids
            .iter()
            .map(|&id| ExportedHit {
                id,
                tenant_id: 1,
                repo_id: 1,
                state: "active".into(),
                symbol_path: format!("s{id}"),
                content: format!("c{id}"),
                valid_from_ts: 1,
                valid_to_ts: i64::MAX,
                score: 1.0,
            })
            .collect();
        reorder_packed_hits(&mut hits, &mut hit_ids, "boundary_last");
        assert_eq!(hit_ids, vec![5, 4, 3, 2, 1]);
        reorder_packed_hits(&mut hits, &mut hit_ids, "boundary_last");
        reorder_packed_hits(&mut hits, &mut hit_ids, "u_shape");
        assert_eq!(hit_ids, vec![2, 4, 5, 3, 1]);
    }
}
