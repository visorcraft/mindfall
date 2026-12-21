use serde::{Deserialize, Serialize};

use crate::error::{MindfallError, Result};

/// Verified Nemotron-3.5-Bolt-E4B sliding-window length in tokens for local layers.
pub const BOLT_SLIDING_WINDOW_TOKENS: usize = 512;

/// Canonical MongrelKV layer-scope presets matching `train/approach2_p58_mongrel_kv.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MongrelKvScope {
    #[serde(rename = "full_0_23")]
    Full0To23,
    #[serde(rename = "top_11_23")]
    Top11To23,
    #[serde(rename = "fa_plus_22")]
    FaPlus22,
    #[serde(rename = "fa_5_11_17_23")]
    Fa5To23GlobalOnly,
    #[serde(rename = "top_17_23")]
    Top17To23,
    #[serde(rename = "fa_plus_top17")]
    FaPlusTop17,
    #[serde(rename = "donor_22_23")]
    Donor22To23,
    #[serde(rename = "donor_23_only")]
    Donor23Only,
}

impl MongrelKvScope {
    /// Owning decoder layer indices included in this scope, sorted ascending.
    pub const fn layer_ids(self) -> &'static [u16] {
        match self {
            Self::Full0To23 => &[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23,
            ],
            Self::Top11To23 => &[11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23],
            Self::FaPlus22 => &[5, 11, 17, 22, 23],
            Self::Fa5To23GlobalOnly => &[5, 11, 17, 23],
            Self::Top17To23 => &[17, 18, 19, 20, 21, 22, 23],
            Self::FaPlusTop17 => &[5, 11, 17, 18, 19, 20, 21, 22, 23],
            Self::Donor22To23 => &[22, 23],
            Self::Donor23Only => &[23],
        }
    }

    /// Returns `true` for global full-attention layers on Nemotron-3.5-Bolt-E4B (42L).
    pub const fn is_global_layer(layer: u16) -> bool {
        matches!(layer, 5 | 11 | 17 | 23 | 29 | 35 | 41)
    }

    /// Stable wire/report name matching Python `SCOPE_LAYERS`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full0To23 => "full_0_23",
            Self::Top11To23 => "top_11_23",
            Self::FaPlus22 => "fa_plus_22",
            Self::Fa5To23GlobalOnly => "fa_5_11_17_23",
            Self::Top17To23 => "top_17_23",
            Self::FaPlusTop17 => "fa_plus_top17",
            Self::Donor22To23 => "donor_22_23",
            Self::Donor23Only => "donor_23_only",
        }
    }
}

/// Theoretical K+V bytes per token for `(bf16, q8_g32, q4_g32)` with group size 32.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeBytesPerToken {
    pub bf16: usize,
    pub q8_g32: usize,
    pub q4_g32: usize,
}

/// KV-cache geometry describing owning local/global attention layers (P4.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoltKvGeometry {
    pub local_owning_layers: usize,
    pub global_owning_layers: usize,
    pub local_nkv: usize,
    pub local_head_dim: usize,
    pub global_nkv: usize,
    pub global_head_dim: usize,
    pub sliding_window_tokens: usize,
}

impl BoltKvGeometry {
    /// Verified Nemotron-3.5-Bolt-E4B KV geometry:
    /// 20 local owning layers (`2 * 2 * 256 = 1,024` scalars/tok/layer, window 512) and
    /// 4 global owning layers (`2 * 2 * 512 = 2,048` scalars/tok/layer).
    pub const fn nemotron_bolt_e4b() -> Self {
        Self {
            local_owning_layers: 20,
            global_owning_layers: 4,
            local_nkv: 2,
            local_head_dim: 256,
            global_nkv: 2,
            global_head_dim: 512,
            sliding_window_tokens: BOLT_SLIDING_WINDOW_TOKENS,
        }
    }

    pub const fn local_scalars_per_layer_tok(&self) -> usize {
        2 * self.local_nkv * self.local_head_dim
    }

    pub const fn global_scalars_per_layer_tok(&self) -> usize {
        2 * self.global_nkv * self.global_head_dim
    }

    pub const fn full_owner_scalars_per_tok(&self) -> usize {
        self.local_owning_layers * self.local_scalars_per_layer_tok()
            + self.global_owning_layers * self.global_scalars_per_layer_tok()
    }

    /// Donor-only KV (layers 22 local + 23 global) scalars per token.
    pub const fn donor_22_23_scalars_per_tok(&self) -> usize {
        self.local_scalars_per_layer_tok() + self.global_scalars_per_layer_tok()
    }

    /// Exact theoretical K+V bytes per token `(bf16, q8_g32, q4_g32)` matching
    /// `compute_kv_bytes_per_token(..., group_size=32)` (FP16 scale = 2 B per group).
    pub const fn scope_bytes_per_tok(&self, scope: MongrelKvScope) -> ScopeBytesPerToken {
        let layers = scope.layer_ids();
        let mut bf16 = 0usize;
        let mut q8_g32 = 0usize;
        let mut q4_g32 = 0usize;
        let mut i = 0usize;
        while i < layers.len() {
            let n_el = if MongrelKvScope::is_global_layer(layers[i]) {
                self.global_scalars_per_layer_tok()
            } else {
                self.local_scalars_per_layer_tok()
            };
            let n_groups = n_el.div_ceil(32);
            bf16 += n_el * 2;
            q8_g32 += n_el + n_groups * 2;
            q4_g32 += n_el / 2 + n_groups * 2;
            i += 1;
        }
        ScopeBytesPerToken {
            bf16,
            q8_g32,
            q4_g32,
        }
    }
}

/// Raw storage footprint estimate comparing full-owner vs donor-only KV caches (P4.5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvStorageEstimate {
    pub full_owner_scalars_per_tok: usize,
    pub donor_22_23_scalars_per_tok: usize,
    pub reduction_ratio: f64,
    pub full_fp16_bytes: u128,
    pub donor_fp16_bytes: u128,
    pub donor_q4_bytes: u128,
}

/// Estimate ideal raw KV bytes (excluding quantization metadata/index overhead) (P4.5).
pub fn estimate_kv_storage(
    geom: &BoltKvGeometry,
    num_chunks: u64,
    tokens_per_chunk: u64,
) -> KvStorageEstimate {
    let full_s = geom.full_owner_scalars_per_tok();
    let donor_s = geom.donor_22_23_scalars_per_tok();
    let reduction_ratio = if donor_s == 0 {
        0.0
    } else {
        full_s as f64 / donor_s as f64
    };
    let total_tokens = (num_chunks as u128) * (tokens_per_chunk as u128);
    let full_fp16_bytes = total_tokens * (full_s as u128) * 2;
    let donor_fp16_bytes = total_tokens * (donor_s as u128) * 2;
    let donor_q4_bytes = (total_tokens * (donor_s as u128)) / 2;
    KvStorageEstimate {
        full_owner_scalars_per_tok: full_s,
        donor_22_23_scalars_per_tok: donor_s,
        reduction_ratio,
        full_fp16_bytes,
        donor_fp16_bytes,
        donor_q4_bytes,
    }
}

/// Precomputed `(cos, sin)` rotation table for a fixed `(delta_pos, rope_dim, rope_base)`
/// reused across all KV heads and layers sharing that position delta.
#[derive(Debug, Clone, PartialEq)]
pub struct PartialRopeDeltaTable {
    pub delta_pos: i128,
    pub rope_dim: usize,
    pub cos: Vec<f64>,
    pub sin: Vec<f64>,
}

impl PartialRopeDeltaTable {
    /// Precompute `(cos, sin)` tables once for `(delta_pos, rope_dim, rope_base)`.
    pub fn new(delta_pos: i128, rope_dim: usize, rope_base: f64) -> Result<Self> {
        if !rope_dim.is_multiple_of(2) {
            return Err(MindfallError::Validation(format!(
                "invalid partial rope_dim={rope_dim}: must be even"
            )));
        }
        if !rope_base.is_finite() || rope_base <= 1.0 {
            return Err(MindfallError::Validation(format!(
                "invalid rope_base={rope_base}: must be finite and > 1.0"
            )));
        }
        let pairs = rope_dim / 2;
        let mut cos = Vec::with_capacity(pairs);
        let mut sin = Vec::with_capacity(pairs);
        let dp = delta_pos as f64;
        for i in 0..pairs {
            let exponent = -(2.0 * (i as f64)) / (rope_dim as f64);
            let theta = dp * rope_base.powf(exponent);
            let (sin_t, cos_t) = theta.sin_cos();
            cos.push(cos_t);
            sin.push(sin_t);
        }
        Ok(Self {
            delta_pos,
            rope_dim,
            cos,
            sin,
        })
    }

    /// Apply rotation in-place to `key[..rope_dim]`, leaving `key[rope_dim..]` untouched.
    pub fn apply_in_place(&self, key: &mut [f32]) -> Result<()> {
        if self.rope_dim > key.len() {
            return Err(MindfallError::Validation(format!(
                "invalid partial rope_dim={} for key len {}",
                self.rope_dim,
                key.len()
            )));
        }
        if self.delta_pos == 0 {
            return Ok(());
        }
        for i in 0..self.cos.len() {
            let x0 = key[2 * i] as f64;
            let x1 = key[2 * i + 1] as f64;
            let cos_t = self.cos[i];
            let sin_t = self.sin[i];
            key[2 * i] = (x0 * cos_t - x1 * sin_t) as f32;
            key[2 * i + 1] = (x0 * sin_t + x1 * cos_t) as f32;
        }
        Ok(())
    }

    /// Apply the rotation in-place across every `head_dim`-wide key vector in a contiguous
    /// `[n_tokens, n_kv_heads, head_dim]` buffer. Zero-cost no-op when `delta_pos == 0`.
    pub fn apply_batch_in_place(&self, keys: &mut [f32], head_dim: usize) -> Result<()> {
        if head_dim == 0 || !keys.len().is_multiple_of(head_dim) {
            return Err(MindfallError::Validation(format!(
                "keys len {} not divisible by head_dim {head_dim}",
                keys.len()
            )));
        }
        if self.rope_dim > head_dim {
            return Err(MindfallError::Validation(format!(
                "invalid partial rope_dim={} for head_dim {head_dim}",
                self.rope_dim
            )));
        }
        if self.delta_pos == 0 {
            return Ok(());
        }
        let pairs = self.cos.len();
        for chunk in keys.chunks_exact_mut(head_dim) {
            for i in 0..pairs {
                let x0 = chunk[2 * i] as f64;
                let x1 = chunk[2 * i + 1] as f64;
                let cos_t = self.cos[i];
                let sin_t = self.sin[i];
                chunk[2 * i] = (x0 * cos_t - x1 * sin_t) as f32;
                chunk[2 * i + 1] = (x0 * sin_t + x1 * cos_t) as f32;
            }
        }
        Ok(())
    }
}

/// Rebase a cached key vector from `old_pos` to `new_pos` using exact partial RoPE
/// rotation `R(new_pos) R(old_pos)^{-1}` on `key[..rope_dim]` only (P4.5).
///
/// Unrotated dimensions `key[rope_dim..]` are preserved bit-for-bit.
pub fn rebase_partial_rope_key(
    key: &[f32],
    old_pos: usize,
    new_pos: usize,
    rope_dim: usize,
    rope_base: f64,
) -> Result<Vec<f32>> {
    if !rope_dim.is_multiple_of(2) || rope_dim > key.len() {
        return Err(MindfallError::Validation(format!(
            "invalid partial rope_dim={rope_dim} for key len {}",
            key.len()
        )));
    }
    if !rope_base.is_finite() || rope_base <= 1.0 {
        return Err(MindfallError::Validation(format!(
            "invalid rope_base={rope_base}: must be finite and > 1.0"
        )));
    }
    let mut out = key.to_vec();
    let delta_pos = (new_pos as i128) - (old_pos as i128);
    if delta_pos == 0 {
        return Ok(out);
    }
    let table = PartialRopeDeltaTable::new(delta_pos, rope_dim, rope_base)?;
    table.apply_in_place(&mut out)?;
    Ok(out)
}

/// Measured numerical/behavioral parity summary for one KV transport experiment (P4.5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvParitySummary {
    pub mode: String,
    pub max_abs_diff: f32,
    pub greedy_agreement: f64,
    pub nll_delta: f64,
}
