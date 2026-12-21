use serde::{Deserialize, Serialize};

use crate::error::{MindfallError, Result};

/// KV-cache geometry describing owning local/global attention layers (P4.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoltKvGeometry {
    pub local_owning_layers: usize,
    pub global_owning_layers: usize,
    pub local_nkv: usize,
    pub local_head_dim: usize,
    pub global_nkv: usize,
    pub global_head_dim: usize,
}

impl BoltKvGeometry {
    /// Verified Nemotron-3.5-Bolt-E4B KV geometry:
    /// 20 local owning layers (`2 * 2 * 256 = 1,024` scalars/tok/layer) and
    /// 4 global owning layers (`2 * 2 * 512 = 2,048` scalars/tok/layer).
    pub const fn nemotron_bolt_e4b() -> Self {
        Self {
            local_owning_layers: 20,
            global_owning_layers: 4,
            local_nkv: 2,
            local_head_dim: 256,
            global_nkv: 2,
            global_head_dim: 512,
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
    let pairs = rope_dim / 2;
    for i in 0..pairs {
        let exponent = -(2.0 * (i as f64)) / (rope_dim as f64);
        let theta = (delta_pos as f64) * rope_base.powf(exponent);
        let (sin_t, cos_t) = theta.sin_cos();
        let x0 = key[2 * i] as f64;
        let x1 = key[2 * i + 1] as f64;
        out[2 * i] = (x0 * cos_t - x1 * sin_t) as f32;
        out[2 * i + 1] = (x0 * sin_t + x1 * cos_t) as f32;
    }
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
