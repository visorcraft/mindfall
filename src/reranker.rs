use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{linear, Linear, VarBuilder};
use candle_transformers::models::bert::{BertModel, Config as BertConfig, HiddenAct};
use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

use crate::error::{MindfallError, Result};
use crate::protocol::format_match_centered_excerpt;
use crate::tokenizer::{extract_exact_symbols, is_english_stopword, tokenize_code};

/// Candidate record passed from Stage-1 MongrelDB hybrid retrieval into a Stage-2 reranker.
#[derive(Debug, Clone)]
pub struct RerankCandidate {
    pub id: i64,
    pub symbol_path: String,
    pub content: String,
    pub base_score: f64,
}

/// Pluggable pure-Rust Stage-2 reranker operating over Stage-1 candidates.
pub trait Reranker: Send + Sync {
    /// Score each candidate for `(query, query_symbols)`, returning one finite score per candidate.
    fn score(
        &self,
        query: &str,
        query_symbols: &[String],
        candidates: &[RerankCandidate],
    ) -> Result<Vec<f64>>;

    fn name(&self) -> &str;
}

/// Zero-dependency pure-Rust Stage-2 exact-symbol and lexical reranker (<1 ms).
///
/// Extracts exact code identifiers, file paths, CLI flags, error codes, and numeric
/// literals from the query and explicit `<mem_query symbols="...">` hints, then fuses
/// exact-symbol match fidelity with normalized Stage-1 hybrid score.
#[derive(Debug, Clone)]
pub struct LexicalSymbolReranker {
    pub symbol_weight: f64,
    pub lexical_weight: f64,
    pub base_weight: f64,
}

impl Default for LexicalSymbolReranker {
    fn default() -> Self {
        Self {
            symbol_weight: 0.55,
            lexical_weight: 0.15,
            base_weight: 0.30,
        }
    }
}

pub(crate) fn extract_boundary_tokens(text: &str) -> (HashSet<String>, HashSet<String>) {
    let mut exact: HashSet<String> = extract_exact_symbols(text).into_iter().collect();
    for raw in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '"' | '\'' | '<' | '>' | '`' | '='
            )
    }) {
        let tok = raw
            .trim_matches(|c: char| {
                !c.is_alphanumeric() && c != '_' && c != ':' && c != '.' && c != '/' && c != '-'
            })
            .trim_end_matches(['.', '?', '!']);
        if tok.len() >= 2 {
            exact.insert(tok.to_string());
            for part in tok.split(['/', '#', ':']) {
                if part.len() >= 2 {
                    exact.insert(part.to_string());
                }
            }
        }
    }
    let lower: HashSet<String> = exact.iter().map(|s| s.to_ascii_lowercase()).collect();
    (exact, lower)
}

impl LexicalSymbolReranker {
    pub fn score_candidate(
        &self,
        query_syms_exact: &HashSet<String>,
        query_syms_lower: &HashSet<String>,
        query_toks: &HashSet<String>,
        cand: &RerankCandidate,
        norm_base: f64,
    ) -> f64 {
        let sym_score = if query_syms_exact.is_empty() {
            0.0
        } else {
            let mut exact_hits = 0usize;
            let mut ci_hits = 0usize;
            let combined = format!("{} {}", cand.symbol_path, cand.content);
            let (cand_exact, cand_lower) = extract_boundary_tokens(&combined);
            for sym in query_syms_exact {
                if cand_exact.contains(sym.as_str()) {
                    exact_hits += 1;
                } else if cand_lower.contains(&sym.to_ascii_lowercase()) {
                    ci_hits += 1;
                }
            }
            let total = query_syms_exact.len() as f64;
            let exact_ratio = (exact_hits as f64) / total;
            let ci_ratio = (ci_hits as f64) / total;
            // Bonus when candidate's symbol_path itself boundary-matches a queried symbol
            let (_, path_lower) = extract_boundary_tokens(&cand.symbol_path);
            let path_bonus = if !cand.symbol_path.is_empty()
                && query_syms_lower
                    .iter()
                    .any(|s| path_lower.contains(s.as_str()))
            {
                0.15
            } else {
                0.0
            };
            (exact_ratio + 0.65 * ci_ratio + path_bonus).min(1.0)
        };

        let lex_score = if query_toks.is_empty() {
            0.0
        } else {
            let cand_toks: HashSet<String> =
                tokenize_code(&format!("{} {}", cand.symbol_path, cand.content))
                    .into_iter()
                    .collect();
            let hits = query_toks.iter().filter(|t| cand_toks.contains(*t)).count();
            (hits as f64) / (query_toks.len() as f64)
        };

        if query_syms_exact.is_empty() {
            // Preserve Stage-1 neural+BM25 ranking when the query has no code symbols/flags/paths.
            return norm_base;
        }

        self.symbol_weight * sym_score
            + self.lexical_weight * lex_score
            + self.base_weight * norm_base
    }
}

impl Reranker for LexicalSymbolReranker {
    fn score(
        &self,
        query: &str,
        query_symbols: &[String],
        candidates: &[RerankCandidate],
    ) -> Result<Vec<f64>> {
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let mut syms_exact: HashSet<String> = extract_exact_symbols(query).into_iter().collect();
        for s in query_symbols {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                syms_exact.insert(trimmed.to_string());
            }
        }
        let syms_lower: HashSet<String> =
            syms_exact.iter().map(|s| s.to_ascii_lowercase()).collect();
        let query_toks: HashSet<String> = tokenize_code(query).into_iter().collect();

        let max_base = candidates
            .iter()
            .map(|c| c.base_score)
            .fold(f64::NEG_INFINITY, f64::max);
        let min_base = candidates
            .iter()
            .map(|c| c.base_score)
            .fold(f64::INFINITY, f64::min);
        let span = (max_base - min_base).max(1e-9);

        Ok(candidates
            .iter()
            .map(|c| {
                let norm_base = if (max_base - min_base).abs() < 1e-12 {
                    1.0
                } else {
                    ((c.base_score - min_base) / span).clamp(0.0, 1.0)
                };
                self.score_candidate(&syms_exact, &syms_lower, &query_toks, c, norm_base)
            })
            .collect())
    }

    fn name(&self) -> &str {
        "mindfall-lexical-symbol"
    }
}

/// Detect safetensors key prefix (`bert`, `backbone`, `encoder`, or none) for cross-encoder weights.
fn detect_cross_encoder_prefix(safetensors_path: &Path) -> Result<(Option<String>, bool)> {
    let bytes = fs::read(safetensors_path)
        .map_err(|e| MindfallError::Runtime(format!("read {}: {e}", safetensors_path.display())))?;
    if bytes.len() < 8 {
        return Err(MindfallError::Runtime(format!(
            "safetensors file too short: {}",
            safetensors_path.display()
        )));
    }
    let header_len_u64 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let header_len = usize::try_from(header_len_u64).map_err(|_| {
        MindfallError::Runtime(format!(
            "corrupt safetensors header length in {}",
            safetensors_path.display()
        ))
    })?;
    let header_end = header_len.checked_add(8).ok_or_else(|| {
        MindfallError::Runtime(format!(
            "overflowing safetensors header length in {}",
            safetensors_path.display()
        ))
    })?;
    let header_slice = bytes.get(8..header_end).ok_or_else(|| {
        MindfallError::Runtime(format!(
            "corrupt safetensors header in {}",
            safetensors_path.display()
        ))
    })?;
    let header: HashMap<String, serde_json::Value> = serde_json::from_slice(header_slice)
        .map_err(|e| MindfallError::Runtime(format!("invalid safetensors JSON header: {e}")))?;

    let mut prefix = None;
    for cand in ["bert", "backbone", "encoder"] {
        let probe = format!("{cand}.embeddings.word_embeddings.weight");
        if header.contains_key(&probe) {
            prefix = Some(cand.to_string());
            break;
        }
    }
    let pooler_probe = match prefix.as_deref() {
        Some(p) => format!("{p}.pooler.dense.weight"),
        None => "pooler.dense.weight".to_string(),
    };
    let has_pooler = header.contains_key(&pooler_probe);
    Ok((prefix, has_pooler))
}

fn floor_char_boundary_idx(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary_idx(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn truncate_header_bytes(symbol_path: &str, max_bytes: usize) -> &str {
    if symbol_path.len() <= max_bytes {
        return symbol_path;
    }
    let end = floor_char_boundary_idx(symbol_path, max_bytes);
    &symbol_path[..end]
}

fn truncate_query_for_ce(query: &str, max_bytes: usize) -> String {
    if query.len() <= max_bytes {
        return query.to_string();
    }
    let head_budget = (max_bytes * 35) / 100;
    let tail_budget = max_bytes.saturating_sub(head_budget + 5);
    let mut head_end = floor_char_boundary_idx(query, head_budget);
    if let Some(ws) = query[..head_end].rfind(char::is_whitespace) {
        if ws >= head_budget / 2 {
            head_end = ws;
        }
    }
    let mut tail_start = ceil_char_boundary_idx(query, query.len().saturating_sub(tail_budget));
    if let Some(ws) = query[tail_start..].find(char::is_whitespace) {
        let ch_len = query[tail_start + ws..]
            .chars()
            .next()
            .map_or(1, char::len_utf8);
        if tail_start + ws + ch_len < query.len() {
            tail_start += ws + ch_len;
        }
    }
    if tail_start <= head_end {
        return query[..floor_char_boundary_idx(query, max_bytes)].to_string();
    }
    format!(
        "{} ... {}",
        query[..head_end].trim_end(),
        query[tail_start..].trim_start()
    )
}

fn collect_anchor_terms(query: &str, query_symbols: &[String]) -> HashSet<String> {
    let mut terms: HashSet<String> = tokenize_code(query)
        .into_iter()
        .filter(|t| !is_english_stopword(t) && t.len() >= 2)
        .collect();
    for s in extract_exact_symbols(query) {
        let lower = s.to_ascii_lowercase();
        if lower.len() >= 2 {
            terms.insert(lower);
        }
    }
    for s in query_symbols {
        let lower = s.trim().to_ascii_lowercase();
        if lower.len() >= 2 {
            terms.insert(lower);
        }
    }
    terms
}

fn score_window_bytes(slice: &str, anchor_terms: &HashSet<String>) -> usize {
    if anchor_terms.is_empty() {
        return 0;
    }
    let toks: HashSet<String> = tokenize_code(slice).into_iter().collect();
    let mut score = 0usize;
    for t in anchor_terms {
        if toks.contains(t) {
            // Favor longer / more specific identifiers and numeric literals.
            score += if t.bytes().any(|b| b.is_ascii_digit()) || t.contains('_') {
                3
            } else {
                1
            };
        }
    }
    score
}

fn slice_centered_byte_window(content: &str, center_byte: usize, win_bytes: usize) -> String {
    let half = win_bytes / 2;
    let mut start = center_byte.saturating_sub(half);
    let mut end = start.saturating_add(win_bytes).min(content.len());
    if end == content.len() {
        start = content.len().saturating_sub(win_bytes);
    }
    start = floor_char_boundary_idx(content, start);
    end = ceil_char_boundary_idx(content, end);
    if start > 0 {
        if let Some(rel_ws) = content[start..end].find(char::is_whitespace) {
            if rel_ws < 48 {
                start = ceil_char_boundary_idx(content, start + rel_ws + 1);
            }
        }
    }
    if end < content.len() {
        if let Some(rel_ws) = content[start..end].rfind(char::is_whitespace) {
            if end.saturating_sub(start + rel_ws) < 48 {
                end = floor_char_boundary_idx(content, start + rel_ws);
            }
        }
    }
    content[start..end].trim().to_string()
}

/// Build 1 (or 2 when `multi_window` is enabled on long chunks) MatchCentered
/// passage strings safe for a 512-token BERT cross-encoder (MiniLM-L-6-v2).
///
/// Prevents head-truncation from dropping deep exact matches while keeping
/// `symbol_path` headers bounded and preserving valid UTF-8 boundaries.
pub fn build_match_centered_ce_passages(
    symbol_path: &str,
    content: &str,
    query: &str,
    query_symbols: &[String],
    body_max_tokens: usize,
    multi_window: bool,
) -> Vec<String> {
    let header = truncate_header_bytes(symbol_path, 128);
    let wrap = |body: &str| -> String {
        if header.is_empty() {
            body.to_string()
        } else {
            format!("{header} | {body}")
        }
    };
    let primary_body =
        format_match_centered_excerpt(content, query, query_symbols, body_max_tokens);
    let primary_body = if primary_body.is_empty() && !content.is_empty() {
        let cap = body_max_tokens.saturating_mul(4).max(64);
        content[..floor_char_boundary_idx(content, cap)].to_string()
    } else {
        primary_body
    };
    let mut passages = vec![wrap(&primary_body)];

    let win_bytes = body_max_tokens.saturating_mul(4).max(256);
    if !multi_window || content.len() <= win_bytes {
        return passages;
    }

    let anchor_terms = collect_anchor_terms(query, query_symbols);
    if anchor_terms.is_empty() {
        return passages;
    }

    let primary_toks: HashSet<String> = tokenize_code(&primary_body).into_iter().collect();
    let uncovered_terms: HashSet<String> = anchor_terms
        .iter()
        .filter(|t| !primary_toks.contains(*t))
        .cloned()
        .collect();

    // Locate the best complementary window on a fixed byte stride: strongly prefer
    // windows that cover query terms absent from Window 1.
    let stride = (win_bytes / 2).max(128);
    let mut best_win: Option<(usize, String)> = None;
    let mut pos = 0usize;
    while pos < content.len() {
        let start = floor_char_boundary_idx(content, pos);
        let end = ceil_char_boundary_idx(content, pos.saturating_add(win_bytes));
        if end > start {
            let slice = &content[start..end];
            let new_sc = if uncovered_terms.is_empty() {
                0
            } else {
                score_window_bytes(slice, &uncovered_terms)
            };
            let sc = if new_sc > 0 {
                new_sc * 10 + score_window_bytes(slice, &anchor_terms)
            } else {
                0
            };
            if sc > 0 {
                let center = start + (end - start) / 2;
                let cand = slice_centered_byte_window(content, center, win_bytes);
                if !cand.is_empty()
                    && cand != primary_body
                    && score_window_bytes(&cand, &uncovered_terms) > 0
                    && best_win.as_ref().is_none_or(|(b, _)| sc > *b)
                {
                    best_win = Some((sc, cand));
                }
            }
        }
        if end >= content.len() {
            break;
        }
        pos = pos.saturating_add(stride);
    }
    if let Some((_, sec_body)) = best_win {
        let wrapped = wrap(&sec_body);
        if wrapped != passages[0] {
            passages.push(wrapped);
        }
    }
    passages
}

/// Pure-Rust `candle-transformers` BERT Cross-Encoder Stage-2 Reranker.
///
/// Supports standard HuggingFace BERT sequence-classification rerankers such as
/// `cross-encoder/ms-marco-MiniLM-L-6-v2` (22M) and `BAAI/bge-reranker-base` (110M)
/// using `model.safetensors` + `config.json` + `tokenizer.json`, blended with
/// `LexicalSymbolReranker` exact-symbol overlap.
pub struct CandleCrossEncoderReranker {
    model: BertModel,
    pooler: Option<Linear>,
    classifier: Linear,
    tokenizer: Tokenizer,
    device: Device,
    lexical: LexicalSymbolReranker,
    cross_weight: f64,
    match_centered_max_tokens: Option<usize>,
    multi_window: bool,
    model_dir: PathBuf,
}

impl std::fmt::Debug for CandleCrossEncoderReranker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CandleCrossEncoderReranker")
            .field("cross_weight", &self.cross_weight)
            .field("match_centered_max_tokens", &self.match_centered_max_tokens)
            .field("multi_window", &self.multi_window)
            .field("model_dir", &self.model_dir)
            .finish()
    }
}

impl CandleCrossEncoderReranker {
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let weights_path = dir.join("model.safetensors");
        let tokenizer_path = dir.join("tokenizer.json");
        let cfg_path = dir.join("config.json");
        if !weights_path.exists() {
            return Err(MindfallError::Runtime(format!(
                "missing reranker weights: {}",
                weights_path.display()
            )));
        }
        if !tokenizer_path.exists() {
            return Err(MindfallError::Runtime(format!(
                "missing reranker tokenizer: {}",
                tokenizer_path.display()
            )));
        }

        let bert_cfg: BertConfig = if cfg_path.exists() {
            let raw = fs::read_to_string(&cfg_path)
                .map_err(|e| MindfallError::Runtime(format!("read {}: {e}", cfg_path.display())))?;
            serde_json::from_str(&raw)
                .map_err(|e| MindfallError::Runtime(format!("parse {}: {e}", cfg_path.display())))?
        } else {
            BertConfig {
                vocab_size: 30522,
                hidden_size: 384,
                num_hidden_layers: 6,
                num_attention_heads: 12,
                intermediate_size: 1536,
                hidden_act: HiddenAct::Gelu,
                hidden_dropout_prob: 0.1,
                max_position_embeddings: 512,
                type_vocab_size: 2,
                initializer_range: 0.02,
                layer_norm_eps: 1e-12,
                pad_token_id: 0,
                position_embedding_type: Default::default(),
                use_cache: false,
                classifier_dropout: None,
                model_type: Some("bert".to_string()),
            }
        };

        let max_len = bert_cfg.max_position_embeddings.min(512);
        let mut tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|e| {
            MindfallError::Runtime(format!("load tokenizer {}: {e}", tokenizer_path.display()))
        })?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: max_len,
                ..Default::default()
            }))
            .map_err(|e| MindfallError::Runtime(format!("reranker truncation: {e}")))?;
        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            ..Default::default()
        }));

        let device = Device::Cpu;
        let (prefix, has_pooler) = detect_cross_encoder_prefix(&weights_path)?;
        // SAFETY: weights_path is a read-only immutable safetensors checkpoint.
        let vb_root = unsafe {
            VarBuilder::from_mmaped_safetensors(
                std::slice::from_ref(&weights_path),
                DType::F32,
                &device,
            )
            .map_err(|e| {
                MindfallError::Runtime(format!("load safetensors {}: {e}", weights_path.display()))
            })?
        };
        let vb_bert = match prefix.as_deref() {
            Some(p) => vb_root.pp(p),
            None => vb_root.clone(),
        };
        let model = BertModel::load(vb_bert.clone(), &bert_cfg)
            .map_err(|e| MindfallError::Runtime(format!("load cross-encoder BertModel: {e}")))?;
        let pooler = if has_pooler {
            Some(
                linear(
                    bert_cfg.hidden_size,
                    bert_cfg.hidden_size,
                    vb_bert.pp("pooler.dense"),
                )
                .map_err(|e| MindfallError::Runtime(format!("load cross-encoder pooler: {e}")))?,
            )
        } else {
            None
        };
        let classifier = linear(bert_cfg.hidden_size, 1, vb_root.pp("classifier"))
            .map_err(|e| MindfallError::Runtime(format!("load cross-encoder classifier: {e}")))?;

        Ok(Self {
            model,
            pooler,
            classifier,
            tokenizer,
            device,
            lexical: LexicalSymbolReranker::default(),
            cross_weight: 0.30,
            match_centered_max_tokens: Some(380),
            multi_window: true,
            model_dir: dir,
        })
    }

    /// Override the cross-encoder blend weight against `LexicalSymbolReranker`.
    pub fn with_cross_weight(mut self, cross_weight: f64) -> Self {
        self.cross_weight = cross_weight.clamp(0.0, 1.0);
        self
    }

    /// Enable or disable MatchCentered passage windowing (`None` = legacy head-truncation).
    pub fn with_match_centered_max_tokens(mut self, max_tokens: Option<usize>) -> Self {
        self.match_centered_max_tokens = max_tokens;
        self
    }

    /// Enable or disable 2-window max-pooling for long chunks under MatchCentered CE.
    pub fn with_multi_window(mut self, enabled: bool) -> Self {
        self.multi_window = enabled;
        self
    }

    fn score_pairs_batch(&self, query: &str, passages: &[String]) -> Result<Vec<f64>> {
        if passages.is_empty() {
            return Ok(Vec::new());
        }
        let pairs: Vec<(&str, &str)> = passages.iter().map(|p| (query, p.as_str())).collect();
        let encodings = self
            .tokenizer
            .encode_batch(pairs, true)
            .map_err(|e| MindfallError::Runtime(format!("reranker tokenize failed: {e}")))?;
        let batch_size = encodings.len();
        let seq_len = encodings
            .iter()
            .map(|e| e.get_ids().len())
            .max()
            .unwrap_or(0);
        if seq_len == 0 {
            return Ok(vec![0.0; batch_size]);
        }

        let mut input_ids_flat = Vec::with_capacity(batch_size * seq_len);
        let mut type_ids_flat = Vec::with_capacity(batch_size * seq_len);
        let mut mask_flat = Vec::with_capacity(batch_size * seq_len);
        for enc in &encodings {
            let ids = enc.get_ids();
            let tids = enc.get_type_ids();
            let mask = enc.get_attention_mask();
            for i in 0..seq_len {
                input_ids_flat.push(*ids.get(i).unwrap_or(&0));
                type_ids_flat.push(*tids.get(i).unwrap_or(&0));
                mask_flat.push(*mask.get(i).unwrap_or(&0));
            }
        }

        let input_ids = Tensor::from_vec(input_ids_flat, (batch_size, seq_len), &self.device)
            .map_err(|e| MindfallError::Runtime(format!("reranker input_ids tensor: {e}")))?;
        let token_type_ids = Tensor::from_vec(type_ids_flat, (batch_size, seq_len), &self.device)
            .map_err(|e| {
            MindfallError::Runtime(format!("reranker token_type_ids tensor: {e}"))
        })?;
        let attention_mask = Tensor::from_vec(mask_flat, (batch_size, seq_len), &self.device)
            .map_err(|e| MindfallError::Runtime(format!("reranker mask tensor: {e}")))?;

        let hidden = self
            .model
            .forward(&input_ids, &token_type_ids, Some(&attention_mask))
            .map_err(|e| MindfallError::Runtime(format!("reranker forward failed: {e}")))?;
        let cls = hidden
            .narrow(1, 0, 1)
            .and_then(|t| t.squeeze(1))
            .map_err(|e| MindfallError::Runtime(format!("reranker CLS slice: {e}")))?;
        let pooled = if let Some(ref pooler) = self.pooler {
            pooler
                .forward(&cls)
                .and_then(|t| t.tanh())
                .map_err(|e| MindfallError::Runtime(format!("reranker pooler forward: {e}")))?
        } else {
            cls
        };
        let logits = self
            .classifier
            .forward(&pooled)
            .and_then(|t| t.squeeze(1))
            .map_err(|e| MindfallError::Runtime(format!("reranker classifier forward: {e}")))?;
        let raw_logits: Vec<f32> = logits
            .to_vec1()
            .map_err(|e| MindfallError::Runtime(format!("reranker logits to_vec1: {e}")))?;

        Ok(raw_logits
            .into_iter()
            .map(|l| {
                let x = (l as f64).clamp(-30.0, 30.0);
                1.0 / (1.0 + (-x).exp())
            })
            .collect())
    }
}

impl Reranker for CandleCrossEncoderReranker {
    fn score(
        &self,
        query: &str,
        query_symbols: &[String],
        candidates: &[RerankCandidate],
    ) -> Result<Vec<f64>> {
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let cross_scores = if let Some(max_tok) = self.match_centered_max_tokens {
            let ce_query = truncate_query_for_ce(query, 360);
            let mut flat_passages: Vec<String> = Vec::with_capacity(candidates.len());
            let mut spans: Vec<(usize, usize)> = Vec::with_capacity(candidates.len());
            for c in candidates {
                let start = flat_passages.len();
                let wins = build_match_centered_ce_passages(
                    &c.symbol_path,
                    &c.content,
                    query,
                    query_symbols,
                    max_tok,
                    self.multi_window,
                );
                flat_passages.extend(wins);
                spans.push((start, flat_passages.len()));
            }
            let flat_scores = self.score_pairs_batch(&ce_query, &flat_passages)?;
            spans
                .into_iter()
                .map(|(s, e)| {
                    flat_scores[s..e]
                        .iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max)
                })
                .collect()
        } else {
            let passages: Vec<String> = candidates
                .iter()
                .map(|c| {
                    if c.symbol_path.is_empty() {
                        c.content.clone()
                    } else {
                        format!("{} | {}", c.symbol_path, c.content)
                    }
                })
                .collect();
            self.score_pairs_batch(query, &passages)?
        };
        if (self.cross_weight - 1.0).abs() < 1e-12 {
            return Ok(cross_scores);
        }
        let lex_scores = self.lexical.score(query, query_symbols, candidates)?;
        // Fuse neural Stage-1 + exact-symbol lexical score with calibrated cross-encoder probability
        Ok(cross_scores
            .into_iter()
            .zip(lex_scores)
            .map(|(cs, ls)| self.cross_weight * cs + (1.0 - self.cross_weight) * ls)
            .collect())
    }

    fn name(&self) -> &str {
        "mindfall-candle-cross-encoder"
    }
}

/// Deterministic query domain class used to gate Stage-2 reranking (P2.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QueryDomain {
    CodeSymbol,
    Prose,
    Temporal,
    Mixed,
}

/// Configuration for domain-safe, margin-adaptive Stage-2 reranking (P2.5).
#[derive(Debug, Clone, PartialEq)]
pub struct DomainSafeRerankerConfig {
    pub max_candidates: usize,
    pub min_candidates: usize,
    pub margin_skip_threshold: f64,
    pub enable_symbol_coverage_gate: bool,
    pub min_symbol_coverage_ratio: f64,
}

impl Default for DomainSafeRerankerConfig {
    fn default() -> Self {
        Self {
            max_candidates: 32,
            min_candidates: 4,
            margin_skip_threshold: 0.35,
            enable_symbol_coverage_gate: true,
            min_symbol_coverage_ratio: 0.5,
        }
    }
}

fn has_iso_date(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() < 10 {
        return false;
    }
    for i in 0..=bytes.len() - 10 {
        let s = &bytes[i..i + 10];
        if s[0..4].iter().all(u8::is_ascii_digit)
            && s[4] == b'-'
            && s[5..7].iter().all(u8::is_ascii_digit)
            && s[7] == b'-'
            && s[8..10].iter().all(u8::is_ascii_digit)
        {
            return true;
        }
    }
    false
}

fn is_iso_date_str(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 10
        && b[0..4].iter().all(u8::is_ascii_digit)
        && b[4] == b'-'
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[7] == b'-'
        && b[8..10].iter().all(u8::is_ascii_digit)
}

fn is_title_case_word(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(first) if first.is_ascii_uppercase() => {
            let rest: Vec<char> = chars.collect();
            !rest.is_empty() && rest.iter().all(|c| c.is_ascii_lowercase())
        }
        _ => false,
    }
}

/// Deterministically route a query into `CodeSymbol`, `Temporal`, `Mixed`, or `Prose` (P2.5).
pub fn classify_query_domain(query: &str, query_symbols: &[String]) -> QueryDomain {
    let lower = query.to_ascii_lowercase();
    let has_symbol = !query_symbols.is_empty()
        || extract_exact_symbols(query)
            .into_iter()
            .any(|s| !is_iso_date_str(&s) && !is_title_case_word(&s));
    let non_ident_lower = lower
        .split_whitespace()
        .filter(|tok| !tok.contains('_') && !tok.contains("::") && !tok.contains('/'))
        .collect::<Vec<_>>()
        .join(" ");
    let has_temporal = non_ident_lower.contains("as of")
        || non_ident_lower.contains("before ")
        || non_ident_lower.contains("after ")
        || non_ident_lower.contains("supersede")
        || non_ident_lower.contains("previous version")
        || non_ident_lower.contains("history")
        || non_ident_lower.contains("when did")
        || has_iso_date(&lower);

    match (has_symbol, has_temporal) {
        (true, true) => QueryDomain::Mixed,
        (true, false) => QueryDomain::CodeSymbol,
        (false, true) => QueryDomain::Temporal,
        (false, false) => QueryDomain::Prose,
    }
}

/// Choose a dynamic Stage-2 candidate pool size based on Stage-1 top-1/top-2 margin (P2.5).
///
/// Returns `0` (skip rerank) when the top-1 lead over top-2 strictly exceeds
/// `cfg.margin_skip_threshold`.
pub fn select_dynamic_rerank_pool(
    candidates: &[RerankCandidate],
    cfg: &DomainSafeRerankerConfig,
) -> usize {
    if candidates.len() <= 1 || cfg.max_candidates == 0 {
        return 0;
    }
    let s0 = candidates[0].base_score;
    let s1 = candidates[1].base_score;
    if s0.is_finite()
        && s1.is_finite()
        && cfg.margin_skip_threshold.is_finite()
        && (s0 - s1) > cfg.margin_skip_threshold
    {
        return 0;
    }
    let min_c = cfg.min_candidates.min(cfg.max_candidates);
    let desired = if s0.is_finite() && s1.is_finite() && (s0 - s1).abs() < 0.05 {
        cfg.max_candidates
    } else {
        min_c.max(cfg.max_candidates / 2)
    };
    desired.min(candidates.len())
}

fn symbol_coverage_ratio(cand: &RerankCandidate, query_syms: &[String]) -> f64 {
    if query_syms.is_empty() {
        return 1.0;
    }
    let combined = format!("{} {}", cand.symbol_path, cand.content);
    let (exact, lower) = extract_boundary_tokens(&combined);
    let mut hits = 0usize;
    for sym in query_syms {
        if exact.contains(sym.as_str()) || lower.contains(&sym.to_ascii_lowercase()) {
            hits += 1;
        }
    }
    hits as f64 / query_syms.len() as f64
}

/// Run Stage-2 reranking only on domains where it has validated value (`CodeSymbol`/`Mixed`),
/// preserving exact Stage-1 baseline ordering on `Prose` and `Temporal` queries (P2.5).
pub fn rerank_domain_safe(
    query: &str,
    query_symbols: &[String],
    candidates: &[RerankCandidate],
    reranker: &dyn Reranker,
    cfg: &DomainSafeRerankerConfig,
) -> Result<(QueryDomain, Vec<RerankCandidate>)> {
    let domain = classify_query_domain(query, query_symbols);
    if matches!(domain, QueryDomain::Prose | QueryDomain::Temporal) {
        return Ok((domain, candidates.to_vec()));
    }
    let pool_len = select_dynamic_rerank_pool(candidates, cfg);
    if pool_len == 0 {
        return Ok((domain, candidates.to_vec()));
    }

    let prefix = &candidates[..pool_len];
    let scores = reranker.score(query, query_symbols, prefix)?;
    if scores.len() != prefix.len() {
        return Err(MindfallError::Runtime(format!(
            "reranker '{}' returned {} scores for {} candidates",
            reranker.name(),
            scores.len(),
            prefix.len()
        )));
    }

    let mut effective_syms: Vec<String> = query_symbols.to_vec();
    if effective_syms.is_empty() {
        effective_syms = extract_exact_symbols(query);
    }

    let mut entries: Vec<(usize, bool, f64, RerankCandidate)> = prefix
        .iter()
        .cloned()
        .zip(scores)
        .enumerate()
        .map(|(orig_idx, (cand, raw_score))| {
            let finite_score = if raw_score.is_finite() {
                raw_score
            } else {
                0.0
            };
            let eligible = if cfg.enable_symbol_coverage_gate && !effective_syms.is_empty() {
                symbol_coverage_ratio(&cand, &effective_syms) >= cfg.min_symbol_coverage_ratio
            } else {
                true
            };
            (orig_idx, eligible, finite_score, cand)
        })
        .collect();

    // Eligible candidates meeting symbol-coverage gate always rank ahead of ineligible ones.
    entries.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut out: Vec<RerankCandidate> = entries.into_iter().map(|(_, _, _, c)| c).collect();
    out.extend_from_slice(&candidates[pool_len..]);
    Ok((domain, out))
}

/// Returns `true` when an extracted token looks like a genuine code/math
/// symbol rather than a capitalized English proper noun (e.g. `Alice`, `Paris`, `What`).
fn is_real_code_or_math_symbol(s: &str) -> bool {
    if s.starts_with("--")
        || s.contains("::")
        || s.contains('/')
        || s.contains('_')
        || (s.len() >= 4 && s.contains('.') && !s.starts_with('.') && !s.ends_with('.'))
    {
        return true;
    }
    let has_internal_upper = s.bytes().skip(1).any(|b| b.is_ascii_uppercase());
    let has_alpha = s.bytes().any(|b| b.is_ascii_alphabetic());
    let has_digit = s.bytes().any(|b| b.is_ascii_digit());
    has_internal_upper || (has_alpha && has_digit)
}

/// Returns `true` when a query is symbol-dense code, Lean, or formal math where
/// `LexicalSymbolReranker` should be used instead of a conversational cross-encoder.
pub fn is_symbol_dense_code_or_math_query(query: &str, query_symbols: &[String]) -> bool {
    if query_symbols.len() >= 2
        || query_symbols.iter().any(|s| is_real_code_or_math_symbol(s))
        || extract_exact_symbols(query)
            .iter()
            .any(|s| is_real_code_or_math_symbol(s))
    {
        return true;
    }
    const MARKERS: &[&str] = &[
        "::", "->", ":=", "∀", "∃", "↦", "ℝ", "ℕ", "≤", "≥", "theorem ", "lemma ", "def ", "fn ",
        "struct ", "impl ",
    ];
    MARKERS.iter().any(|m| query.contains(m))
}

/// Domain-adaptive Stage-2 reranker: delegates symbol-dense code/Lean/math queries
/// to `LexicalSymbolReranker` (zero cross-encoder latency or formal-paper regression,
/// exact symbol promotion) and applies Reciprocal Rank Fusion between Stage-1
/// `base_score` and the inner reranker on conversational / NL queries.
#[derive(Debug, Clone)]
pub struct AdaptiveHybridReranker<R: Reranker> {
    pub inner: R,
    pub rrf_k: f64,
    pub base_rrf_weight: f64,
    pub inner_rrf_weight: f64,
    name: String,
}

impl<R: Reranker> AdaptiveHybridReranker<R> {
    pub fn new(inner: R) -> Self {
        let name = format!("adaptive_hybrid({})", inner.name());
        Self {
            inner,
            rrf_k: 20.0,
            base_rrf_weight: 1.0,
            inner_rrf_weight: 1.0,
            name,
        }
    }
}

impl<R: Reranker> Reranker for AdaptiveHybridReranker<R> {
    fn score(
        &self,
        query: &str,
        query_symbols: &[String],
        candidates: &[RerankCandidate],
    ) -> Result<Vec<f64>> {
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        if is_symbol_dense_code_or_math_query(query, query_symbols) {
            return LexicalSymbolReranker::default().score(query, query_symbols, candidates);
        }
        let inner_scores = self.inner.score(query, query_symbols, candidates)?;
        if inner_scores.len() != candidates.len() {
            return Err(MindfallError::Runtime(format!(
                "adaptive_hybrid inner reranker '{}' returned {} scores for {} candidates",
                self.inner.name(),
                inner_scores.len(),
                candidates.len()
            )));
        }
        let n = candidates.len();
        let mut base_order: Vec<usize> = (0..n).collect();
        base_order.sort_by(|&a, &b| {
            candidates[b]
                .base_score
                .total_cmp(&candidates[a].base_score)
                .then_with(|| a.cmp(&b))
        });
        let mut inner_order: Vec<usize> = (0..n).collect();
        inner_order.sort_by(|&a, &b| {
            let sa = if inner_scores[a].is_finite() {
                inner_scores[a]
            } else {
                f64::NEG_INFINITY
            };
            let sb = if inner_scores[b].is_finite() {
                inner_scores[b]
            } else {
                f64::NEG_INFINITY
            };
            sb.total_cmp(&sa).then_with(|| a.cmp(&b))
        });
        let mut base_rank = vec![0usize; n];
        let mut inner_rank = vec![0usize; n];
        for (pos, &idx) in base_order.iter().enumerate() {
            base_rank[idx] = pos + 1;
        }
        for (pos, &idx) in inner_order.iter().enumerate() {
            inner_rank[idx] = pos + 1;
        }
        let k = self.rrf_k.max(1.0);
        let mut out = vec![0.0f64; n];
        for i in 0..n {
            out[i] = self.base_rrf_weight / (k + base_rank[i] as f64)
                + self.inner_rrf_weight / (k + inner_rank[i] as f64);
        }
        Ok(out)
    }

    fn name(&self) -> &str {
        &self.name
    }
}

#[cfg(test)]
mod adaptive_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct MockReranker {
        calls: Arc<AtomicUsize>,
        scores: Vec<f64>,
    }

    impl Reranker for MockReranker {
        fn score(
            &self,
            _query: &str,
            _query_symbols: &[String],
            _candidates: &[RerankCandidate],
        ) -> Result<Vec<f64>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(self.scores.clone())
        }

        fn name(&self) -> &str {
            "mock"
        }
    }

    #[test]
    fn adaptive_hybrid_bypasses_symbol_dense_and_fuses_nl_via_rrf() {
        let calls = Arc::new(AtomicUsize::new(0));
        let reranker = AdaptiveHybridReranker::new(MockReranker {
            calls: Arc::clone(&calls),
            scores: vec![0.1, 0.9, 0.2],
        });
        let cands = vec![
            RerankCandidate {
                id: 1,
                symbol_path: "a".into(),
                content: "first".into(),
                base_score: 0.9,
            },
            RerankCandidate {
                id: 2,
                symbol_path: "b".into(),
                content: "second".into(),
                base_score: 0.85,
            },
            RerankCandidate {
                id: 3,
                symbol_path: "c".into(),
                content: "third".into(),
                base_score: 0.1,
            },
        ];

        // Lean / formal math query bypasses inner reranker and boosts exact symbol match.
        let math_q = "theorem abs_posteriorExpectedLoss_le {x : ℝ} : True";
        assert!(is_symbol_dense_code_or_math_query(math_q, &[]));
        let math_cands = vec![
            RerankCandidate {
                id: 1,
                symbol_path: "a".into(),
                content: "unrelated lemma".into(),
                base_score: 0.9,
            },
            RerankCandidate {
                id: 2,
                symbol_path: "b".into(),
                content: "theorem abs_posteriorExpectedLoss_le := by rfl".into(),
                base_score: 0.5,
            },
        ];
        let math_scores = reranker.score(math_q, &[], &math_cands).unwrap();
        assert!(math_scores[1] > math_scores[0]);
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        // Two explicit symbols bypass inner reranker completely.
        let sym_scores = reranker
            .score(
                "compare these",
                &["Foo::bar".into(), "baz_qux".into()],
                &cands,
            )
            .unwrap();
        assert_eq!(sym_scores.len(), cands.len());
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        // Natural-language query with TitleCase proper nouns still invokes inner reranker via RRF:
        // idx 0: base=1, inner=3 -> 1/21 + 1/23 = 0.0911
        // idx 1: base=2, inner=1 -> 1/22 + 1/21 = 0.0931  (#1!)
        // idx 2: base=3, inner=2 -> 1/23 + 1/22 = 0.0889
        let nl_q = "What did Alice tell Bob in Paris last weekend?";
        assert!(!is_symbol_dense_code_or_math_query(nl_q, &[]));
        let nl_scores = reranker.score(nl_q, &[], &cands).unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(nl_scores[1] > nl_scores[0] && nl_scores[0] > nl_scores[2]);
    }

    #[test]
    fn match_centered_ce_passages_recovers_deep_match_and_is_utf8_safe() {
        let filler = "background boilerplate sentence with α→β and 日本語 padding tokens.\n";
        let mut content = String::new();
        for _ in 0..80 {
            content.push_str(filler);
        }
        content.push_str("critical finding: ERR_CONNECTION_RESET_4291 occurs during replay\n");
        for _ in 0..20 {
            content.push_str(filler);
        }
        let long_sym = format!("{}::{}", "mod_alpha_日本語".repeat(12), "handler");
        let passages = build_match_centered_ce_passages(
            &long_sym,
            &content,
            "why does ERR_CONNECTION_RESET_4291 happen?",
            &[],
            380,
            true,
        );
        assert!(!passages.is_empty());
        assert!(passages[0].contains("ERR_CONNECTION_RESET_4291"));
        assert!(passages[0].len() < content.len());
        // Header stays bounded and valid UTF-8.
        let header_part = passages[0].split(" | ").next().unwrap();
        assert!(header_part.len() <= 128);
    }

    #[test]
    fn match_centered_ce_passages_multi_window_captures_second_anchor() {
        let mut content = String::new();
        content.push_str("primary_anchor_token appears right at the start of the document.\n");
        for _ in 0..90 {
            content.push_str("unrelated filler text padding line for distance separation.\n");
        }
        content.push_str("secondary_anchor_9876 appears deep past the 512 token boundary.\n");
        let single = build_match_centered_ce_passages(
            "doc.md",
            &content,
            "explain primary_anchor_token and secondary_anchor_9876",
            &[],
            240,
            false,
        );
        assert_eq!(single.len(), 1);
        let multi = build_match_centered_ce_passages(
            "doc.md",
            &content,
            "explain primary_anchor_token and secondary_anchor_9876",
            &[],
            240,
            true,
        );
        assert_eq!(multi.len(), 2);
        let joined = multi.join("\n");
        assert!(joined.contains("primary_anchor_token"));
        assert!(joined.contains("secondary_anchor_9876"));
    }

    #[test]
    fn truncate_query_for_ce_preserves_head_and_tail_safely() {
        let q = format!(
            "What date did {} mention the contract renewal code ZX-9042?",
            "conversational context αβγ ".repeat(30)
        );
        let t = truncate_query_for_ce(&q, 180);
        assert!(t.len() <= 185);
        assert!(t.starts_with("What date"));
        assert!(t.contains("ZX-9042"));

        // Regression for multi-byte Unicode whitespace (U+00A0, U+3000) near tail_start.
        let nbsp_q = format!(
            "Head question prefix {}\u{00A0}\u{3000}tail constraint ZX-7788?",
            "padding ".repeat(40)
        );
        let t2 = truncate_query_for_ce(&nbsp_q, 120);
        assert!(t2.starts_with("Head question"));
        assert!(t2.contains("ZX-7788"));
    }
}
