use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config as BertConfig, HiddenAct};
use mongreldb_core::{
    EmbeddingError, EmbeddingNormalization, EmbeddingProvider, EmbeddingRequest, EmbeddingResponse,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

use crate::contracts::EmbedderFingerprint;
use crate::error::{MindfallError, Result};
use crate::gguf_contract::SidecarDigestCache;

const SHA256_STREAM_CHUNK_BYTES: usize = 4 * 1024 * 1024;
const MAX_SAFETENSORS_HEADER_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_QUERY_EMBED_CACHE_CAP: usize = 1024;
const MAX_QUERY_EMBED_CACHE_KEY_BYTES: usize = 8 * 1024;
const MAX_QUERY_EMBED_CACHE_TOTAL_BYTES: usize = 8 * 1024 * 1024;

/// Snapshot of `CandleBertEmbeddingProvider`'s bounded in-memory query embedding cache.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbedCacheStats {
    pub capacity: usize,
    pub max_bytes: usize,
    pub entries: usize,
    pub resident_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

#[derive(Default)]
struct QueryEmbedCache {
    map: HashMap<Arc<str>, Vec<f32>>,
    order: VecDeque<Arc<str>>,
    cap: usize,
    total_bytes: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl QueryEmbedCache {
    fn new(cap: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            cap,
            total_bytes: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    fn get(&mut self, key: &str) -> Option<Vec<f32>> {
        if self.cap == 0 || key.len() > MAX_QUERY_EMBED_CACHE_KEY_BYTES {
            self.misses = self.misses.saturating_add(1);
            return None;
        }
        if let Some(val) = self.map.get(key) {
            self.hits = self.hits.saturating_add(1);
            return Some(val.clone());
        }
        self.misses = self.misses.saturating_add(1);
        None
    }

    fn insert(&mut self, key: String, val: Vec<f32>) {
        if self.cap == 0 || key.len() > MAX_QUERY_EMBED_CACHE_KEY_BYTES {
            return;
        }
        if self.map.contains_key(key.as_str()) {
            return;
        }
        let entry_bytes = key.len().saturating_add(val.len().saturating_mul(4));
        if entry_bytes > MAX_QUERY_EMBED_CACHE_TOTAL_BYTES {
            return;
        }
        while self.order.len() >= self.cap
            || self.total_bytes.saturating_add(entry_bytes) > MAX_QUERY_EMBED_CACHE_TOTAL_BYTES
        {
            if let Some(evicted) = self.order.pop_front() {
                if let Some(old_val) = self.map.remove(&evicted) {
                    let old_bytes = evicted
                        .len()
                        .saturating_add(old_val.len().saturating_mul(4));
                    self.total_bytes = self.total_bytes.saturating_sub(old_bytes);
                    self.evictions = self.evictions.saturating_add(1);
                }
            } else {
                break;
            }
        }
        let shared_key: Arc<str> = Arc::from(key);
        self.order.push_back(Arc::clone(&shared_key));
        self.map.insert(shared_key, val);
        self.total_bytes = self.total_bytes.saturating_add(entry_bytes);
    }

    fn stats(&self) -> EmbedCacheStats {
        EmbedCacheStats {
            capacity: self.cap,
            max_bytes: if self.cap == 0 {
                0
            } else {
                MAX_QUERY_EMBED_CACHE_TOTAL_BYTES
            },
            entries: self.map.len(),
            resident_bytes: self.total_bytes,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }
}

fn query_embed_cache_cap_from_env() -> usize {
    match std::env::var("MINDFALL_EMBED_CACHE").ok().as_deref() {
        Some("0") | Some("false") | Some("FALSE") | Some("off") | Some("OFF") => 0,
        Some("1") | Some("true") | Some("TRUE") | Some("on") | Some("ON") => {
            DEFAULT_QUERY_EMBED_CACHE_CAP
        }
        Some(v) => v
            .parse::<usize>()
            .unwrap_or(DEFAULT_QUERY_EMBED_CACHE_CAP)
            .min(16_384),
        None => DEFAULT_QUERY_EMBED_CACHE_CAP,
    }
}

/// Summary produced by auditing formatted chunks against an embedder's `max_seq_len`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChunkTruncationReport {
    pub max_seq_len: usize,
    pub total_chunks: usize,
    pub truncated_chunks: usize,
    pub truncation_rate: f64,
    pub max_observed_tokens: usize,
    pub truncated_symbols: Vec<String>,
}

fn sha256_file_hex(path: &Path) -> Result<String> {
    let mut fh = File::open(path)
        .map_err(|e| MindfallError::Runtime(format!("open {}: {e}", path.display())))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; SHA256_STREAM_CHUNK_BYTES];
    loop {
        let n = fh
            .read(&mut buf)
            .map_err(|e| MindfallError::Runtime(format!("read {}: {e}", path.display())))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    Ok(out)
}

/// Count true tokens (with truncation disabled) and report chunks exceeding `max_seq_len`.
pub fn audit_chunk_truncation_with_tokenizer(
    tokenizer: &Tokenizer,
    max_seq_len: usize,
    chunks: &[(&str, &str)],
) -> Result<ChunkTruncationReport> {
    let mut raw_tok = tokenizer.clone();
    raw_tok
        .with_truncation(None)
        .map_err(|e| MindfallError::Runtime(format!("disable tokenizer truncation: {e}")))?;
    raw_tok.with_padding(None);

    let mut truncated_chunks = 0usize;
    let mut max_observed_tokens = 0usize;
    let mut truncated_symbols = Vec::new();
    for (symbol, text) in chunks {
        let enc = raw_tok
            .encode(*text, true)
            .map_err(|e| MindfallError::Runtime(format!("tokenize chunk '{symbol}': {e}")))?;
        let n_toks = enc.get_ids().len();
        if n_toks > max_observed_tokens {
            max_observed_tokens = n_toks;
        }
        if n_toks > max_seq_len {
            truncated_chunks += 1;
            truncated_symbols.push((*symbol).to_string());
        }
    }
    let total_chunks = chunks.len();
    let truncation_rate = if total_chunks == 0 {
        0.0
    } else {
        (truncated_chunks as f64) / (total_chunks as f64)
    };
    Ok(ChunkTruncationReport {
        max_seq_len,
        total_chunks,
        truncated_chunks,
        truncation_rate,
        max_observed_tokens,
        truncated_symbols,
    })
}

#[derive(Debug, Deserialize)]
struct RetrieverConfigFile {
    #[serde(default = "default_embed_dim")]
    embed_dim: u32,
    #[serde(default = "default_pooling")]
    pooling: String,
    #[serde(default)]
    config: Option<RetrieverInnerConfig>,
}

#[derive(Debug, Deserialize)]
struct RetrieverInnerConfig {
    #[serde(default = "default_max_seq_len")]
    max_seq_len: usize,
    #[serde(default = "default_model_name")]
    model_name: String,
}

fn default_embed_dim() -> u32 {
    768
}
fn default_pooling() -> String {
    "cls".to_string()
}
fn default_max_seq_len() -> usize {
    384
}
fn default_model_name() -> String {
    "mindfall-p2c-768d".to_string()
}

/// Detect optional top-level prefix (`backbone`, `bert`, `encoder`, or none)
/// by reading only the safetensors JSON header without loading weights into RAM.
fn detect_safetensors_prefix(safetensors_path: &Path) -> Result<Option<String>> {
    let mut fh = File::open(safetensors_path)
        .map_err(|e| MindfallError::Runtime(format!("open {}: {e}", safetensors_path.display())))?;
    let file_len = fh
        .metadata()
        .map_err(|e| MindfallError::Runtime(format!("stat {}: {e}", safetensors_path.display())))?
        .len();
    if file_len < 8 {
        return Err(MindfallError::Runtime(format!(
            "safetensors file too short: {}",
            safetensors_path.display()
        )));
    }
    let mut len_buf = [0u8; 8];
    fh.read_exact(&mut len_buf)
        .map_err(|e| MindfallError::Runtime(format!("read {}: {e}", safetensors_path.display())))?;
    let header_len_u64 = u64::from_le_bytes(len_buf);
    if header_len_u64 > MAX_SAFETENSORS_HEADER_BYTES as u64
        || header_len_u64.saturating_add(8) > file_len
    {
        return Err(MindfallError::Runtime(format!(
            "corrupt or oversized safetensors header ({header_len_u64} bytes) in {}",
            safetensors_path.display()
        )));
    }
    let header_len = header_len_u64 as usize;
    let mut header_bytes = vec![0u8; header_len];
    fh.read_exact(&mut header_bytes)
        .map_err(|e| MindfallError::Runtime(format!("read {}: {e}", safetensors_path.display())))?;
    let header: HashMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)
        .map_err(|e| MindfallError::Runtime(format!("invalid safetensors JSON header: {e}")))?;
    for candidate in ["backbone", "bert", "encoder"] {
        let probe = format!("{candidate}.embeddings.word_embeddings.weight");
        if header.contains_key(&probe) {
            return Ok(Some(candidate.to_string()));
        }
    }
    Ok(None)
}

/// Pure-Rust `EmbeddingProvider` backed by `candle-transformers` BERT loading
/// `Mindfall-P2c-768d` (`model.safetensors` + `tokenizer.json`) with zero Python
/// and zero external shared-library dependencies.
pub struct CandleBertEmbeddingProvider {
    model: BertModel,
    tokenizer: Tokenizer,
    device: Device,
    dim: u32,
    max_seq_len: usize,
    pooling: String,
    preprocessing_version: String,
    model_id: String,
    model_dir: PathBuf,
    query_cache: Mutex<QueryEmbedCache>,
}

impl std::fmt::Debug for CandleBertEmbeddingProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CandleBertEmbeddingProvider")
            .field("dim", &self.dim)
            .field("max_seq_len", &self.max_seq_len)
            .field("pooling", &self.pooling)
            .field("preprocessing_version", &self.preprocessing_version)
            .field("model_id", &self.model_id)
            .field("model_dir", &self.model_dir)
            .finish()
    }
}

impl CandleBertEmbeddingProvider {
    /// Load `model.safetensors` and `tokenizer.json` (+ optional `config.json` /
    /// `mindfall_retriever_config.json`) from `dir`.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let weights_path = dir.join("model.safetensors");
        let tokenizer_path = dir.join("tokenizer.json");
        if !weights_path.exists() {
            return Err(MindfallError::Runtime(format!(
                "missing weights file: {}",
                weights_path.display()
            )));
        }
        if !tokenizer_path.exists() {
            return Err(MindfallError::Runtime(format!(
                "missing tokenizer file: {}",
                tokenizer_path.display()
            )));
        }

        let mut dim = default_embed_dim();
        let mut pooling = default_pooling();
        let mut max_seq_len = default_max_seq_len();
        let mut model_id = default_model_name();

        let retriever_cfg_path = dir.join("mindfall_retriever_config.json");
        if retriever_cfg_path.exists() {
            let raw = fs::read_to_string(&retriever_cfg_path).map_err(|e| {
                MindfallError::Runtime(format!("read {}: {e}", retriever_cfg_path.display()))
            })?;
            if let Ok(parsed) = serde_json::from_str::<RetrieverConfigFile>(&raw) {
                dim = parsed.embed_dim;
                pooling = parsed.pooling;
                if let Some(inner) = parsed.config {
                    max_seq_len = inner.max_seq_len;
                    model_id = format!("mindfall-p2c-{}d ({})", dim, inner.model_name);
                }
            }
        }

        let bert_cfg: BertConfig = {
            let cfg_json = dir.join("config.json");
            if cfg_json.exists() {
                let raw = fs::read_to_string(&cfg_json).map_err(|e| {
                    MindfallError::Runtime(format!("read {}: {e}", cfg_json.display()))
                })?;
                serde_json::from_str(&raw).map_err(|e| {
                    MindfallError::Runtime(format!("parse {}: {e}", cfg_json.display()))
                })?
            } else {
                // Standard BAAI/bge-base-en-v1.5 / BERT-base-uncased architecture
                BertConfig {
                    vocab_size: 30522,
                    hidden_size: dim as usize,
                    num_hidden_layers: 12,
                    num_attention_heads: 12,
                    intermediate_size: (dim as usize) * 4,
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
            }
        };

        let mut tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|e| {
            MindfallError::Runtime(format!("load tokenizer {}: {e}", tokenizer_path.display()))
        })?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: max_seq_len,
                ..Default::default()
            }))
            .map_err(|e| MindfallError::Runtime(format!("tokenizer truncation: {e}")))?;
        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            ..Default::default()
        }));

        let device = Device::Cpu;
        let prefix = detect_safetensors_prefix(&weights_path)?;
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
        let vb = match prefix.as_deref() {
            Some(pfx) => vb_root.pp(pfx),
            None => vb_root,
        };
        let model = BertModel::load(vb, &bert_cfg)
            .map_err(|e| MindfallError::Runtime(format!("load BertModel weights: {e}")))?;

        let preprocessing_version = format!("bert-{pooling}-{max_seq_len}");
        Ok(Self {
            model,
            tokenizer,
            device,
            dim: bert_cfg.hidden_size as u32,
            max_seq_len,
            pooling,
            preprocessing_version,
            model_id,
            model_dir: dir,
            query_cache: Mutex::new(QueryEmbedCache::new(query_embed_cache_cap_from_env())),
        })
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Count true tokens for `text` with truncation disabled so callers can detect
    /// silent embedder truncation accurately.
    pub fn count_tokens(&self, text: &str) -> Result<usize> {
        let mut raw_tok = self.tokenizer.clone();
        raw_tok
            .with_truncation(None)
            .map_err(|e| MindfallError::Runtime(format!("disable tokenizer truncation: {e}")))?;
        raw_tok.with_padding(None);
        let enc = raw_tok
            .encode(text, true)
            .map_err(|e| MindfallError::Runtime(format!("tokenize text: {e}")))?;
        Ok(enc.get_ids().len())
    }

    /// Audit formatted `(symbol_path, text)` chunks against `self.max_seq_len`.
    pub fn audit_chunk_truncation(&self, chunks: &[(&str, &str)]) -> Result<ChunkTruncationReport> {
        audit_chunk_truncation_with_tokenizer(&self.tokenizer, self.max_seq_len, chunks)
    }

    /// Compute a representation-compatibility fingerprint hashing weights and tokenizer files.
    pub fn fingerprint(&self) -> Result<EmbedderFingerprint> {
        let weights_sha256 = Some(sha256_file_hex(&self.model_dir.join("model.safetensors"))?);
        let tokenizer_sha256 = Some(sha256_file_hex(&self.model_dir.join("tokenizer.json"))?);
        Ok(EmbedderFingerprint {
            provider_id: self.provider_id().to_string(),
            model_id: self.model_id.clone(),
            model_version: self.model_version().to_string(),
            weights_sha256,
            tokenizer_sha256,
            preprocessing_version: self.preprocessing_version.clone(),
            pooling: self.pooling.clone(),
            dimension: self.dim,
            normalization: "l2".to_string(),
            max_seq_len: self.max_seq_len,
            sparse_scheme: "mindfall-boosted-sparse-v1".to_string(),
        })
    }

    /// Compute a representation-compatibility fingerprint using a `(size, mtime_ns, inode)`
    /// sidecar digest cache to avoid re-hashing unchanged multi-hundred-MB weight files.
    pub fn fingerprint_with_cache(
        &self,
        cache: &mut SidecarDigestCache,
    ) -> Result<EmbedderFingerprint> {
        let weights_path = self.model_dir.join("model.safetensors");
        let tokenizer_path = self.model_dir.join("tokenizer.json");
        let weights_sha256 = Some(cache.hash_or_cached_following_symlinks(&weights_path)?.1);
        let tokenizer_sha256 = Some(cache.hash_or_cached_following_symlinks(&tokenizer_path)?.1);
        Ok(EmbedderFingerprint {
            provider_id: self.provider_id().to_string(),
            model_id: self.model_id.clone(),
            model_version: self.model_version().to_string(),
            weights_sha256,
            tokenizer_sha256,
            preprocessing_version: self.preprocessing_version.clone(),
            pooling: self.pooling.clone(),
            dimension: self.dim,
            normalization: "l2".to_string(),
            max_seq_len: self.max_seq_len,
            sparse_scheme: "mindfall-boosted-sparse-v1".to_string(),
        })
    }

    fn embed_encodings_batch(&self, encodings: &[&tokenizers::Encoding]) -> Result<Vec<Vec<f32>>> {
        if encodings.is_empty() {
            return Ok(Vec::new());
        }
        let batch_size = encodings.len();
        let seq_len = encodings
            .iter()
            .map(|e| e.get_ids().len())
            .max()
            .unwrap_or(1);

        let mut flat_ids = Vec::with_capacity(batch_size * seq_len);
        let mut flat_types = Vec::with_capacity(batch_size * seq_len);
        let mut flat_mask = Vec::with_capacity(batch_size * seq_len);
        for enc in encodings {
            let ids = enc.get_ids();
            let types = enc.get_type_ids();
            let mask = enc.get_attention_mask();
            flat_ids.extend_from_slice(ids);
            flat_types.extend_from_slice(types);
            flat_mask.extend_from_slice(mask);
            for _ in ids.len()..seq_len {
                flat_ids.push(0);
                flat_types.push(0);
                flat_mask.push(0);
            }
        }

        let input_ids = Tensor::from_vec(flat_ids, (batch_size, seq_len), &self.device)
            .map_err(|e| MindfallError::Runtime(format!("input_ids tensor: {e}")))?;
        let token_type_ids = Tensor::from_vec(flat_types, (batch_size, seq_len), &self.device)
            .map_err(|e| MindfallError::Runtime(format!("token_type_ids tensor: {e}")))?;
        let attention_mask = Tensor::from_vec(flat_mask, (batch_size, seq_len), &self.device)
            .map_err(|e| MindfallError::Runtime(format!("attention_mask tensor: {e}")))?;

        let hidden = self
            .model
            .forward(&input_ids, &token_type_ids, Some(&attention_mask))
            .map_err(|e| MindfallError::Runtime(format!("bert forward: {e}")))?;

        let pooled = if self.pooling == "mean" {
            let mask_f = attention_mask
                .to_dtype(DType::F32)
                .and_then(|m| m.unsqueeze(2))
                .map_err(|e| MindfallError::Runtime(format!("mask unsqueeze: {e}")))?;
            let sum_emb = hidden
                .broadcast_mul(&mask_f)
                .and_then(|x| x.sum(1))
                .map_err(|e| MindfallError::Runtime(format!("mean pool sum: {e}")))?;
            let denom = mask_f
                .sum(1)
                .and_then(|d| d.clamp(1e-6f64, f64::MAX))
                .map_err(|e| MindfallError::Runtime(format!("mean pool denom: {e}")))?;
            sum_emb
                .broadcast_div(&denom)
                .map_err(|e| MindfallError::Runtime(format!("mean pool div: {e}")))?
        } else {
            // CLS pooling (BGE-base-en-v1.5 / Mindfall-P2c-768d)
            hidden
                .narrow(1, 0, 1)
                .and_then(|t| t.squeeze(1))
                .map_err(|e| MindfallError::Runtime(format!("cls pool: {e}")))?
        };

        let raw_vecs: Vec<Vec<f32>> = pooled
            .to_vec2()
            .map_err(|e| MindfallError::Runtime(format!("tensor to_vec2: {e}")))?;

        let mut out = Vec::with_capacity(raw_vecs.len());
        for mut v in raw_vecs {
            let norm = v
                .iter()
                .map(|x| (*x as f64) * (*x as f64))
                .sum::<f64>()
                .sqrt();
            if norm > 1e-12 {
                let inv = (1.0 / norm) as f32;
                for x in &mut v {
                    *x *= inv;
                }
            }
            out.push(v);
        }
        Ok(out)
    }

    pub fn embed_texts(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        const GPU_BATCH_SIZE: usize = 16;
        const CPU_MICRO_BATCH: usize = 4;

        if !self.device.is_cpu() {
            let mut out = Vec::with_capacity(texts.len());
            for chunk in texts.chunks(GPU_BATCH_SIZE) {
                let encodings = self
                    .tokenizer
                    .encode_batch(chunk.to_vec(), true)
                    .map_err(|e| MindfallError::Runtime(format!("tokenize batch: {e}")))?;
                let refs: Vec<&tokenizers::Encoding> = encodings.iter().collect();
                out.extend(self.embed_encodings_batch(&refs)?);
            }
            return Ok(out);
        }

        // Tokenize individually so BatchLongest padding never pads short texts
        // to the longest outlier before length-sorted micro-batching.
        let mut indexed: Vec<(usize, tokenizers::Encoding)> = Vec::with_capacity(texts.len());
        for (orig_idx, text) in texts.iter().enumerate() {
            let enc = self
                .tokenizer
                .encode(*text, true)
                .map_err(|e| MindfallError::Runtime(format!("tokenize text: {e}")))?;
            indexed.push((orig_idx, enc));
        }

        if indexed.len() < CPU_MICRO_BATCH {
            let refs: Vec<&tokenizers::Encoding> = indexed.iter().map(|(_, e)| e).collect();
            return self.embed_encodings_batch(&refs);
        }

        // Sort ascending by true token length so each micro-batch minimizes wasted padding.
        indexed.sort_by_key(|(orig_idx, enc)| (enc.get_ids().len(), *orig_idx));
        let batches: Vec<&[(usize, tokenizers::Encoding)]> =
            indexed.chunks(CPU_MICRO_BATCH).collect();

        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let inner_threads = candle_core::utils::get_num_threads().max(1);
        let workers = match std::env::var("MINDFALL_EMBED_WORKERS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
        {
            Some(w) if w > 0 => w,
            _ if inner_threads <= 2 => (cpus / inner_threads).clamp(1, 32),
            _ => (cpus / 2).clamp(2, 16),
        }
        .min(batches.len())
        .max(1);

        let mut out: Vec<Vec<f32>> = vec![Vec::new(); texts.len()];
        if workers == 1 {
            for batch in &batches {
                let refs: Vec<&tokenizers::Encoding> = batch.iter().map(|(_, e)| e).collect();
                let vecs = self.embed_encodings_batch(&refs)?;
                for ((orig_idx, _), vec) in batch.iter().zip(vecs) {
                    out[*orig_idx] = vec;
                }
            }
            return Ok(out);
        }

        type IndexedEmbedding = (usize, Vec<f32>);
        let next_batch = AtomicUsize::new(0);
        let worker_results: Vec<Result<Vec<IndexedEmbedding>>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                handles.push(s.spawn(|| -> Result<Vec<IndexedEmbedding>> {
                    let mut local = Vec::new();
                    loop {
                        let bidx = next_batch.fetch_add(1, Ordering::Relaxed);
                        if bidx >= batches.len() {
                            break;
                        }
                        let batch = batches[bidx];
                        let refs: Vec<&tokenizers::Encoding> =
                            batch.iter().map(|(_, e)| e).collect();
                        let vecs = self.embed_encodings_batch(&refs)?;
                        for ((orig_idx, _), vec) in batch.iter().zip(vecs) {
                            local.push((*orig_idx, vec));
                        }
                    }
                    Ok(local)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(MindfallError::Runtime("embedder worker panicked".into()))
                    })
                })
                .collect()
        });

        for res in worker_results {
            for (orig_idx, vec) in res? {
                out[orig_idx] = vec;
            }
        }
        Ok(out)
    }

    pub fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        if let Ok(mut cache) = self.query_cache.lock() {
            if let Some(hit) = cache.get(text) {
                return Ok(hit);
            }
        }
        let mut batch = self.embed_texts(&[text])?;
        let vec = batch
            .pop()
            .ok_or_else(|| MindfallError::Runtime("empty embedding output".into()))?;
        if let Ok(mut cache) = self.query_cache.lock() {
            cache.insert(text.to_string(), vec.clone());
        }
        Ok(vec)
    }

    pub fn embed_cache_stats(&self) -> EmbedCacheStats {
        self.query_cache
            .lock()
            .map(|c| c.stats())
            .unwrap_or_default()
    }
}

impl EmbeddingProvider for CandleBertEmbeddingProvider {
    fn provider_id(&self) -> &str {
        "mindfall-candle-bert"
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn model_version(&self) -> &str {
        "p2c-768d-v1"
    }

    fn dimension(&self) -> u32 {
        self.dim
    }

    fn normalization(&self) -> EmbeddingNormalization {
        EmbeddingNormalization::L2
    }

    fn preprocessing_version(&self) -> &str {
        &self.preprocessing_version
    }

    fn embed(
        &self,
        request: EmbeddingRequest<'_>,
    ) -> std::result::Result<EmbeddingResponse, EmbeddingError> {
        let vectors = if request.texts.len() == 1 {
            vec![self
                .embed_one(request.texts[0])
                .map_err(|e| EmbeddingError::ProviderFailed {
                    provider: self.provider_id().to_string(),
                    message: e.to_string(),
                })?]
        } else {
            self.embed_texts(request.texts)
                .map_err(|e| EmbeddingError::ProviderFailed {
                    provider: self.provider_id().to_string(),
                    message: e.to_string(),
                })?
        };
        Ok(EmbeddingResponse { vectors })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    fn write_fake_safetensors(path: &Path, header_json: &str, payload: &[u8]) {
        let mut fh = File::create(path).unwrap();
        fh.write_all(&(header_json.len() as u64).to_le_bytes())
            .unwrap();
        fh.write_all(header_json.as_bytes()).unwrap();
        fh.write_all(payload).unwrap();
    }

    #[test]
    fn streaming_sha256_and_header_only_safetensors_prefix_detection() {
        let tmp = TempDir::new().unwrap();
        let data = b"mindfall streaming sha256 test payload";
        let fp = tmp.path().join("sample.bin");
        fs::write(&fp, data).unwrap();
        let got = sha256_file_hex(&fp).unwrap();
        let expected: String = Sha256::digest(data)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(got, expected);

        let st_backbone = tmp.path().join("backbone.safetensors");
        write_fake_safetensors(
            &st_backbone,
            r#"{"backbone.embeddings.word_embeddings.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            &[0u8; 4],
        );
        assert_eq!(
            detect_safetensors_prefix(&st_backbone).unwrap().as_deref(),
            Some("backbone")
        );

        let st_plain = tmp.path().join("plain.safetensors");
        write_fake_safetensors(
            &st_plain,
            r#"{"embeddings.word_embeddings.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            &[0u8; 4],
        );
        assert_eq!(detect_safetensors_prefix(&st_plain).unwrap(), None);

        // Oversized/corrupt header length fails closed without reading beyond bounds
        let st_bad = tmp.path().join("bad.safetensors");
        let mut fh = File::create(&st_bad).unwrap();
        fh.write_all(&(u64::MAX - 4).to_le_bytes()).unwrap();
        fh.write_all(b"{}").unwrap();
        assert!(detect_safetensors_prefix(&st_bad).is_err());
    }

    #[test]
    fn query_embed_cache_stats_track_hits_misses_evictions_and_disabled_mode() {
        let mut cache = QueryEmbedCache::new(2);
        assert!(cache.get("q1").is_none());
        cache.insert("q1".to_string(), vec![1.0, 2.0, 3.0, 4.0]);
        assert!(cache.get("q1").is_some());
        assert!(cache.get("q2").is_none());
        cache.insert("q2".to_string(), vec![5.0, 6.0, 7.0, 8.0]);
        assert!(cache.get("q3").is_none());
        cache.insert("q3".to_string(), vec![9.0, 10.0, 11.0, 12.0]);

        let st = cache.stats();
        assert_eq!(st.capacity, 2);
        assert_eq!(st.entries, 2);
        assert_eq!(st.hits, 1);
        assert_eq!(st.misses, 3);
        assert_eq!(st.evictions, 1);
        assert_eq!(st.resident_bytes, ("q2".len() + 16) + ("q3".len() + 16));
        assert!(cache.get("q1").is_none());
        assert!(cache.get("q2").is_some());
        let st2 = cache.stats();
        assert_eq!(st2.hits, 2);
        assert_eq!(st2.misses, 4);

        let mut disabled = QueryEmbedCache::new(0);
        assert!(disabled.get("q1").is_none());
        disabled.insert("q1".to_string(), vec![1.0; 4]);
        assert!(disabled.get("q1").is_none());
        let dst = disabled.stats();
        assert_eq!(dst.capacity, 0);
        assert_eq!(dst.max_bytes, 0);
        assert_eq!(dst.entries, 0);
        assert_eq!(dst.resident_bytes, 0);
        assert_eq!(dst.hits, 0);
        assert_eq!(dst.misses, 2);
        assert_eq!(dst.evictions, 0);
    }
}
