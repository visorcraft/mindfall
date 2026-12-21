use serde::{Deserialize, Serialize};

use crate::error::{MindfallError, Result};

/// Verified pinned repository revisions for the Phase 0 contract manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepoRevisions {
    pub mindfall: String,
    pub tripi: String,
    pub mongreldb: String,
    pub mongreldb_kit: String,
    pub mongreldb_core_crate: String,
}

impl Default for RepoRevisions {
    fn default() -> Self {
        Self {
            mindfall: "fc5065d".to_string(),
            tripi: "996ed13".to_string(),
            mongreldb: "a214c4c".to_string(),
            mongreldb_kit: "d9701b7".to_string(),
            mongreldb_core_crate: "0.70.4".to_string(),
        }
    }
}

/// Verified Bolt E4B / `TNPU0004` model and bounded-ring topology contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoltTopologyContract {
    pub arch: String,
    pub tnpu_magic: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub ff_size: usize,
    pub ple_dim: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub local_head_dim: usize,
    pub global_head_dim: usize,
    pub local_attention_window: usize,
    pub global_layer_stride: usize,
    pub vocab_size: usize,
    pub final_logit_softcap: f32,
    pub vsame_glob: u8,
    pub local_kv_owners: usize,
    pub global_kv_owners: usize,
    pub kv_owner_layer_limit: usize,
    pub local_shared_donor: usize,
    pub global_shared_donor: usize,
    pub local_rope_pairs: usize,
    pub global_rope_pairs: usize,
    pub local_ring_rows: usize,
    pub global_ring_rows: usize,
    pub global_sink_rows: usize,
    pub global_nonsink_rows: usize,
    pub max_verify_batch: usize,
    pub max_draft_k: usize,
    pub greedy_only_speculation: bool,
    pub runtime_lora_supported: bool,
}

impl BoltTopologyContract {
    /// Canonical contract for Gemma-4 / Bolt E4B (`TNPU0004`) verified against `tripi@996ed13`.
    pub fn bolt_e4b_tnpu0004() -> Self {
        Self {
            arch: "gemma4".to_string(),
            tnpu_magic: "TNPU0004".to_string(),
            num_layers: 42,
            hidden_size: 2560,
            ff_size: 10240,
            ple_dim: 256,
            num_q_heads: 8,
            num_kv_heads: 2,
            local_head_dim: 256,
            global_head_dim: 512,
            local_attention_window: 512,
            global_layer_stride: 6,
            vocab_size: 262_144,
            final_logit_softcap: 30.0,
            vsame_glob: 0,
            local_kv_owners: 20,
            global_kv_owners: 4,
            kv_owner_layer_limit: 24,
            local_shared_donor: 22,
            global_shared_donor: 23,
            local_rope_pairs: 128,
            global_rope_pairs: 64,
            local_ring_rows: 576,
            global_ring_rows: 2112,
            global_sink_rows: 64,
            global_nonsink_rows: 2048,
            max_verify_batch: 12,
            max_draft_k: 11,
            greedy_only_speculation: true,
            runtime_lora_supported: false,
        }
    }

    /// Returns `true` iff `layer` is in range and uses global attention (`5,11,17,23,29,35,41`).
    pub fn is_global_layer(&self, layer: usize) -> bool {
        self.global_layer_stride > 0
            && layer < self.num_layers
            && (layer + 1).is_multiple_of(self.global_layer_stride)
    }

    /// Returns the KV-owning layer index supplying KV tensors for `layer`.
    pub fn kv_source_layer(&self, layer: usize) -> Option<usize> {
        if layer >= self.num_layers {
            return None;
        }
        if layer < self.kv_owner_layer_limit {
            Some(layer)
        } else if self.is_global_layer(layer) {
            Some(self.global_shared_donor)
        } else {
            Some(self.local_shared_donor)
        }
    }

    /// Maps absolute position `pos` into the bounded global ring slot preserving 64 sinks.
    pub fn global_nonsink_ring_slot(&self, pos: u64) -> u64 {
        let sinks = self.global_sink_rows as u64;
        let nonsinks = self.global_nonsink_rows as u64;
        if pos < sinks || nonsinks == 0 {
            pos
        } else {
            sinks + ((pos - sinks) % nonsinks)
        }
    }

    /// Maps absolute position `pos` into the bounded local ring slot.
    pub fn local_ring_slot(&self, pos: u64) -> u64 {
        let rows = self.local_ring_rows as u64;
        if rows == 0 {
            0
        } else {
            pos % rows
        }
    }
}

/// Representation compatibility fingerprint persisted alongside a `MindfallStore`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbedderFingerprint {
    pub provider_id: String,
    pub model_id: String,
    pub model_version: String,
    pub weights_sha256: Option<String>,
    pub tokenizer_sha256: Option<String>,
    pub preprocessing_version: String,
    pub pooling: String,
    pub dimension: u32,
    pub normalization: String,
    pub max_seq_len: usize,
    pub sparse_scheme: String,
}

impl EmbedderFingerprint {
    /// Fail closed if any representation-defining field differs from `other`.
    pub fn validate_compatible(&self, other: &Self) -> Result<()> {
        let mut mismatches: Vec<String> = Vec::new();
        if self.provider_id != other.provider_id {
            mismatches.push(format!(
                "provider_id ({} != {})",
                self.provider_id, other.provider_id
            ));
        }
        if self.model_id != other.model_id {
            mismatches.push(format!(
                "model_id ({} != {})",
                self.model_id, other.model_id
            ));
        }
        if self.model_version != other.model_version {
            mismatches.push(format!(
                "model_version ({} != {})",
                self.model_version, other.model_version
            ));
        }
        // Codex R11 P1-04: non-hash (neural) embedders must supply weights & tokenizer SHA-256 hashes.
        let requires_hashes =
            self.provider_id != "mindfall-hash" || other.provider_id != "mindfall-hash";
        if requires_hashes
            && (self.weights_sha256.is_none()
                || other.weights_sha256.is_none()
                || self.tokenizer_sha256.is_none()
                || other.tokenizer_sha256.is_none())
        {
            mismatches.push(
                "missing required weights_sha256/tokenizer_sha256 for neural embedder".to_string(),
            );
        }
        if let (Some(a), Some(b)) = (&self.weights_sha256, &other.weights_sha256) {
            if a != b {
                mismatches.push(format!("weights_sha256 ({a} != {b})"));
            }
        } else if self.weights_sha256 != other.weights_sha256 {
            mismatches.push("weights_sha256 presence mismatch".to_string());
        }
        if let (Some(a), Some(b)) = (&self.tokenizer_sha256, &other.tokenizer_sha256) {
            if a != b {
                mismatches.push(format!("tokenizer_sha256 ({a} != {b})"));
            }
        } else if self.tokenizer_sha256 != other.tokenizer_sha256 {
            mismatches.push("tokenizer_sha256 presence mismatch".to_string());
        }
        if self.preprocessing_version != other.preprocessing_version {
            mismatches.push(format!(
                "preprocessing_version ({} != {})",
                self.preprocessing_version, other.preprocessing_version
            ));
        }
        if self.pooling != other.pooling {
            mismatches.push(format!("pooling ({} != {})", self.pooling, other.pooling));
        }
        if self.dimension != other.dimension {
            mismatches.push(format!(
                "dimension ({} != {})",
                self.dimension, other.dimension
            ));
        }
        if self.normalization != other.normalization {
            mismatches.push(format!(
                "normalization ({} != {})",
                self.normalization, other.normalization
            ));
        }
        if self.max_seq_len != other.max_seq_len {
            mismatches.push(format!(
                "max_seq_len ({} != {})",
                self.max_seq_len, other.max_seq_len
            ));
        }
        if self.sparse_scheme != other.sparse_scheme {
            mismatches.push(format!(
                "sparse_scheme ({} != {})",
                self.sparse_scheme, other.sparse_scheme
            ));
        }
        if mismatches.is_empty() {
            Ok(())
        } else {
            Err(MindfallError::Validation(format!(
                "embedder fingerprint mismatch: {}",
                mismatches.join(", ")
            )))
        }
    }
}

/// Runtime parameters observed from a target inference binary, graph, or adapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservedRuntimeSpec {
    pub arch: String,
    pub tnpu_magic: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub local_head_dim: usize,
    pub global_head_dim: usize,
    pub local_rope_pairs: usize,
    pub global_rope_pairs: usize,
    pub local_ring_rows: usize,
    pub global_ring_rows: usize,
    pub global_sink_rows: usize,
    pub global_nonsink_rows: usize,
    pub tokenizer_sha256: Option<String>,
    pub quantization_format: String,
    pub graph_format: String,
    pub verify_batch: usize,
    pub draft_k: usize,
    pub greedy_only: bool,
    pub runtime_lora_on_fused_tnpu: bool,
}

impl ObservedRuntimeSpec {
    /// Helper returning a spec that matches `BoltTopologyContract::bolt_e4b_tnpu0004()`.
    pub fn matching_bolt_e4b() -> Self {
        let t = BoltTopologyContract::bolt_e4b_tnpu0004();
        Self {
            arch: t.arch,
            tnpu_magic: t.tnpu_magic,
            num_layers: t.num_layers,
            hidden_size: t.hidden_size,
            vocab_size: t.vocab_size,
            local_head_dim: t.local_head_dim,
            global_head_dim: t.global_head_dim,
            local_rope_pairs: t.local_rope_pairs,
            global_rope_pairs: t.global_rope_pairs,
            local_ring_rows: t.local_ring_rows,
            global_ring_rows: t.global_ring_rows,
            global_sink_rows: t.global_sink_rows,
            global_nonsink_rows: t.global_nonsink_rows,
            tokenizer_sha256: None,
            quantization_format: "q4_0".to_string(),
            graph_format: "TNPU0004".to_string(),
            verify_batch: 1,
            draft_k: 0,
            greedy_only: true,
            runtime_lora_on_fused_tnpu: false,
        }
    }
}

/// Versioned machine-readable capability manifest freezing Phase 0 contracts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapabilityManifest {
    pub manifest_version: u32,
    pub contract_revision: String,
    pub repo_revisions: RepoRevisions,
    pub topology: BoltTopologyContract,
    pub expected_tokenizer_sha256: Option<String>,
    pub allowed_quantizations: Vec<String>,
    pub allowed_graph_formats: Vec<String>,
    pub embedder: Option<EmbedderFingerprint>,
}

impl CapabilityManifest {
    pub fn default_v1() -> Self {
        Self {
            manifest_version: 1,
            contract_revision: "phase0-sprint1".to_string(),
            repo_revisions: RepoRevisions::default(),
            topology: BoltTopologyContract::bolt_e4b_tnpu0004(),
            expected_tokenizer_sha256: None,
            allowed_quantizations: vec![
                "q4_0".to_string(),
                "q4_k_m".to_string(),
                "q8_0".to_string(),
                "bf16".to_string(),
                "fp16".to_string(),
            ],
            allowed_graph_formats: vec!["TNPU0004".to_string(), "GGUF".to_string()],
            embedder: None,
        }
    }

    /// Fail closed on any topology, tokenizer, quantization, graph, RoPE, adapter,
    /// or speculative-verification geometry mismatch.
    pub fn validate_compatibility(&self, obs: &ObservedRuntimeSpec) -> Result<()> {
        let t = &self.topology;
        if obs.arch != t.arch {
            return Err(MindfallError::Validation(format!(
                "incompatible arch '{}': expected '{}'",
                obs.arch, t.arch
            )));
        }
        if obs.tnpu_magic != t.tnpu_magic {
            return Err(MindfallError::Validation(format!(
                "incompatible tnpu_magic '{}': expected '{}'",
                obs.tnpu_magic, t.tnpu_magic
            )));
        }
        if obs.num_layers != t.num_layers || obs.hidden_size != t.hidden_size {
            return Err(MindfallError::Validation(format!(
                "incompatible dimensions layers={} hidden={}: expected layers={} hidden={}",
                obs.num_layers, obs.hidden_size, t.num_layers, t.hidden_size
            )));
        }
        if obs.vocab_size != t.vocab_size {
            return Err(MindfallError::Validation(format!(
                "incompatible vocab_size {}: expected {}",
                obs.vocab_size, t.vocab_size
            )));
        }
        if obs.local_head_dim != t.local_head_dim || obs.global_head_dim != t.global_head_dim {
            return Err(MindfallError::Validation(format!(
                "incompatible head dims ({}, {}): expected ({}, {})",
                obs.local_head_dim, obs.global_head_dim, t.local_head_dim, t.global_head_dim
            )));
        }
        if obs.local_rope_pairs != t.local_rope_pairs
            || obs.global_rope_pairs != t.global_rope_pairs
        {
            return Err(MindfallError::Validation(format!(
                "incompatible RoPE pairs ({}, {}): expected ({}, {})",
                obs.local_rope_pairs,
                obs.global_rope_pairs,
                t.local_rope_pairs,
                t.global_rope_pairs
            )));
        }
        if obs.local_ring_rows != t.local_ring_rows
            || obs.global_ring_rows != t.global_ring_rows
            || obs.global_sink_rows != t.global_sink_rows
            || obs.global_nonsink_rows != t.global_nonsink_rows
            || obs.global_sink_rows.saturating_add(obs.global_nonsink_rows) != obs.global_ring_rows
        {
            return Err(MindfallError::Validation(format!(
                "incompatible ring geometry local={} global={} (sinks={}, nonsinks={})",
                obs.local_ring_rows,
                obs.global_ring_rows,
                obs.global_sink_rows,
                obs.global_nonsink_rows
            )));
        }
        if let Some(expected_tok) = &self.expected_tokenizer_sha256 {
            match &obs.tokenizer_sha256 {
                Some(got) if got == expected_tok => {}
                Some(got) => {
                    return Err(MindfallError::Validation(format!(
                        "incompatible tokenizer_sha256 '{got}': expected '{expected_tok}'"
                    )));
                }
                None => {
                    return Err(MindfallError::Validation(
                        "missing tokenizer_sha256 when manifest requires pinned tokenizer"
                            .to_string(),
                    ));
                }
            }
        }
        if !self
            .allowed_quantizations
            .iter()
            .any(|q| q.eq_ignore_ascii_case(&obs.quantization_format))
        {
            return Err(MindfallError::Validation(format!(
                "disallowed quantization_format '{}'",
                obs.quantization_format
            )));
        }
        if !self
            .allowed_graph_formats
            .iter()
            .any(|g| g.eq_ignore_ascii_case(&obs.graph_format))
        {
            return Err(MindfallError::Validation(format!(
                "disallowed graph_format '{}'",
                obs.graph_format
            )));
        }
        if obs.runtime_lora_on_fused_tnpu && !t.runtime_lora_supported {
            return Err(MindfallError::Validation(
                "runtime_lora_on_fused_tnpu is rejected by TNPU0003/TNPU0004 contract".to_string(),
            ));
        }
        if obs.verify_batch == 0 || obs.verify_batch > t.max_verify_batch {
            return Err(MindfallError::Validation(format!(
                "invalid verify_batch {}: must be in 1..={}",
                obs.verify_batch, t.max_verify_batch
            )));
        }
        if obs.draft_k > t.max_draft_k {
            return Err(MindfallError::Validation(format!(
                "invalid draft_k {}: must be <= {}",
                obs.draft_k, t.max_draft_k
            )));
        }
        if obs.draft_k > 0 && t.greedy_only_speculation && !obs.greedy_only {
            return Err(MindfallError::Validation(
                "speculative drafting requires greedy-compatible decoding".to_string(),
            ));
        }
        Ok(())
    }

    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}
