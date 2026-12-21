use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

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
    let bytes = fs::read(path)
        .map_err(|e| MindfallError::Runtime(format!("read {}: {e}", path.display())))?;
    let digest = Sha256::digest(&bytes);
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
/// by reading the safetensors JSON header without loading weights twice.
fn detect_safetensors_prefix(safetensors_path: &Path) -> Result<Option<String>> {
    let bytes = fs::read(safetensors_path)
        .map_err(|e| MindfallError::Runtime(format!("read {}: {e}", safetensors_path.display())))?;
    if bytes.len() < 8 {
        return Err(MindfallError::Runtime(format!(
            "safetensors file too short: {}",
            safetensors_path.display()
        )));
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    if bytes.len() < 8 + header_len {
        return Err(MindfallError::Runtime(format!(
            "corrupt safetensors header in {}",
            safetensors_path.display()
        )));
    }
    let header: HashMap<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..8 + header_len])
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

    pub fn embed_texts(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let encodings = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(|e| MindfallError::Runtime(format!("tokenize batch: {e}")))?;

        let batch_size = encodings.len();
        let seq_len = encodings
            .iter()
            .map(|e| e.get_ids().len())
            .max()
            .unwrap_or(1);

        let mut flat_ids = Vec::with_capacity(batch_size * seq_len);
        let mut flat_types = Vec::with_capacity(batch_size * seq_len);
        let mut flat_mask = Vec::with_capacity(batch_size * seq_len);
        for enc in &encodings {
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

    pub fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        let mut batch = self.embed_texts(&[text])?;
        batch
            .pop()
            .ok_or_else(|| MindfallError::Runtime("empty embedding output".into()))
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
        let vectors =
            self.embed_texts(request.texts)
                .map_err(|e| EmbeddingError::ProviderFailed {
                    provider: self.provider_id().to_string(),
                    message: e.to_string(),
                })?;
        Ok(EmbeddingResponse { vectors })
    }
}
