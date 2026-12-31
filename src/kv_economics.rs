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
    #[serde(rename = "generic_global")]
    GenericGlobal,
    #[serde(rename = "generic_mla")]
    GenericMla,
}

impl MongrelKvScope {
    /// Owning decoder layer indices included in this scope, sorted ascending.
    ///
    /// Returns `&[]` for [`Self::GenericGlobal`] (`scope_id = 8`) and [`Self::GenericMla`]
    /// (`scope_id = 9`) because their `1..=64` strictly ascending global layer IDs are
    /// carried dynamically in page descriptors.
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
            Self::GenericGlobal | Self::GenericMla => &[],
        }
    }

    /// Returns `true` for dynamic global scopes (`generic_global` `scope_id = 8`,
    /// `generic_mla` `scope_id = 9`).
    pub const fn is_dynamic_layer_set(self) -> bool {
        matches!(self, Self::GenericGlobal | Self::GenericMla)
    }

    /// Returns `true` for K-only 1-plane compressed-latent MLA scopes (`generic_mla`,
    /// `scope_id = 9`), where each layer stores a single K/latent plane (`v_data` and
    /// `v_scales_f16` are empty).
    pub const fn is_k_only_mla(self) -> bool {
        matches!(self, Self::GenericMla)
    }

    /// Returns `true` if this scope includes any local sliding-window attention layer.
    pub const fn has_local_layers(self) -> bool {
        match self {
            Self::Donor23Only
            | Self::Fa5To23GlobalOnly
            | Self::GenericGlobal
            | Self::GenericMla => false,
            Self::Full0To23
            | Self::Top11To23
            | Self::FaPlus22
            | Self::Top17To23
            | Self::FaPlusTop17
            | Self::Donor22To23 => true,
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
            Self::GenericGlobal => "generic_global",
            Self::GenericMla => "generic_mla",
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

/// Precomputed `(cos, sin)` rotation table for a fixed `(delta_pos, head_dim, rope_dim, rope_base)`
/// using Gemma4 proportional split-half RoPE, reused across all KV heads and layers sharing that
/// position delta.
#[derive(Debug, Clone, PartialEq)]
pub struct PartialRopeDeltaTable {
    pub delta_pos: i128,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub cos: Vec<f64>,
    pub sin: Vec<f64>,
}

impl PartialRopeDeltaTable {
    /// Precompute `(cos, sin)` tables once for `(delta_pos, head_dim, rope_dim, rope_base)`.
    ///
    /// Matches Gemma4 proportional RoPE (HuggingFace `Gemma4TextRotaryEmbedding` and TriPi
    /// `tripi_gemma4.c` / `tripi_cix.c`):
    /// - pairs `(j, j + head_dim / 2)` for `j in 0..(rope_dim / 2)`
    /// - frequency `rope_base ** (-(2 * j) / head_dim)` (uses full `head_dim` denominator).
    pub fn new(delta_pos: i128, head_dim: usize, rope_dim: usize, rope_base: f64) -> Result<Self> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(MindfallError::Validation(format!(
                "invalid head_dim={head_dim}: must be non-zero and even"
            )));
        }
        if !rope_dim.is_multiple_of(2) || rope_dim > head_dim {
            return Err(MindfallError::Validation(format!(
                "invalid partial rope_dim={rope_dim} for head_dim={head_dim}: must be even and <= head_dim"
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
        for j in 0..pairs {
            let exponent = -(2.0 * (j as f64)) / (head_dim as f64);
            let theta = dp * rope_base.powf(exponent);
            let (sin_t, cos_t) = theta.sin_cos();
            cos.push(cos_t);
            sin.push(sin_t);
        }
        Ok(Self {
            delta_pos,
            head_dim,
            rope_dim,
            cos,
            sin,
        })
    }

    /// Apply Gemma4 proportional split-half rotation in-place to a single `head_dim`-wide key.
    ///
    /// Pairs `(j, j + head_dim / 2)` for `j in 0..(rope_dim / 2)`; all remaining coordinates
    /// (`rope_dim/2 .. head_dim/2` and `head_dim/2 + rope_dim/2 .. head_dim`) are preserved
    /// bit-for-bit.
    pub fn apply_in_place(&self, key: &mut [f32]) -> Result<()> {
        if key.len() != self.head_dim {
            return Err(MindfallError::Validation(format!(
                "key len {} does not match table head_dim {}",
                key.len(),
                self.head_dim
            )));
        }
        if self.delta_pos == 0 {
            return Ok(());
        }
        let half = self.head_dim / 2;
        let pairs = self.cos.len();
        for j in 0..pairs {
            let x0 = key[j] as f64;
            let x1 = key[j + half] as f64;
            let cos_t = self.cos[j];
            let sin_t = self.sin[j];
            key[j] = (x0 * cos_t - x1 * sin_t) as f32;
            key[j + half] = (x0 * sin_t + x1 * cos_t) as f32;
        }
        Ok(())
    }

    /// Apply Gemma4 proportional split-half rotation in-place across every `head_dim`-wide key
    /// vector in a contiguous `[n_tokens, n_kv_heads, head_dim]` buffer. Zero-cost no-op when
    /// `delta_pos == 0`.
    pub fn apply_batch_in_place(&self, keys: &mut [f32], head_dim: usize) -> Result<()> {
        if head_dim == 0 || !keys.len().is_multiple_of(head_dim) {
            return Err(MindfallError::Validation(format!(
                "keys len {} not divisible by head_dim {head_dim}",
                keys.len()
            )));
        }
        if head_dim != self.head_dim {
            return Err(MindfallError::Validation(format!(
                "head_dim {head_dim} does not match table head_dim {}",
                self.head_dim
            )));
        }
        if self.delta_pos == 0 {
            return Ok(());
        }
        let cos = &self.cos;
        let sin = &self.sin;
        let half = self.head_dim / 2;
        let pairs = cos.len();
        for chunk in keys.chunks_exact_mut(head_dim) {
            let (lo, hi) = chunk.split_at_mut(half);
            for ((x0_ref, x1_ref), (&cos_t, &sin_t)) in lo[..pairs]
                .iter_mut()
                .zip(hi[..pairs].iter_mut())
                .zip(cos.iter().zip(sin.iter()))
            {
                let x0 = *x0_ref as f64;
                let x1 = *x1_ref as f64;
                *x0_ref = (x0 * cos_t - x1 * sin_t) as f32;
                *x1_ref = (x0 * sin_t + x1 * cos_t) as f32;
            }
        }
        Ok(())
    }

    /// Apply partial RoPE rotation across multiple distinct global layers in parallel
    /// when `global_specs.len() > 1` and total elements `>= 65_536`.
    pub fn apply_layers_in_place(
        &self,
        layers_k: &mut [Vec<f32>],
        global_specs: &[(usize, usize)],
    ) -> Result<()> {
        if global_specs.is_empty() {
            return Ok(());
        }
        // Validate bounds and uniqueness upfront before mutating any layer.
        let mut seen = vec![false; layers_k.len()];
        let mut total_elements = 0usize;
        for &(idx, head_dim) in global_specs {
            if idx >= layers_k.len() {
                return Err(MindfallError::Validation(format!(
                    "global layer index {idx} out of bounds for len {}",
                    layers_k.len()
                )));
            }
            if seen[idx] {
                return Err(MindfallError::Validation(format!(
                    "duplicate global layer index {idx} in apply_layers_in_place"
                )));
            }
            seen[idx] = true;
            if head_dim == 0 || !layers_k[idx].len().is_multiple_of(head_dim) {
                return Err(MindfallError::Validation(format!(
                    "layer {idx} keys len {} not divisible by head_dim {head_dim}",
                    layers_k[idx].len()
                )));
            }
            if head_dim != self.head_dim {
                return Err(MindfallError::Validation(format!(
                    "layer {idx} head_dim {head_dim} does not match table head_dim {}",
                    self.head_dim
                )));
            }
            total_elements = total_elements.saturating_add(layers_k[idx].len());
        }
        if self.delta_pos == 0 {
            return Ok(());
        }
        if global_specs.len() <= 1 || total_elements < 65_536 {
            for &(idx, head_dim) in global_specs {
                self.apply_batch_in_place(&mut layers_k[idx], head_dim)?;
            }
            return Ok(());
        }
        let mut head_dims = vec![None; layers_k.len()];
        for &(idx, hd) in global_specs {
            head_dims[idx] = Some(hd);
        }
        let max_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8)
            .min(global_specs.len());
        let mut work_buckets: Vec<Vec<(usize, &mut Vec<f32>)>> =
            (0..max_workers).map(|_| Vec::new()).collect();
        let mut assigned = 0usize;
        for (idx, layer_buf) in layers_k.iter_mut().enumerate() {
            if let Some(hd) = head_dims[idx] {
                work_buckets[assigned % max_workers].push((hd, layer_buf));
                assigned += 1;
            }
        }
        let mut first_err: Option<MindfallError> = None;
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(work_buckets.len());
            for bucket in work_buckets {
                match std::thread::Builder::new().spawn_scoped(s, move || {
                    for (hd, buf) in bucket {
                        self.apply_batch_in_place(buf, hd)?;
                    }
                    Ok::<_, MindfallError>(())
                }) {
                    Ok(h) => handles.push(h),
                    Err(e) => {
                        if first_err.is_none() {
                            first_err = Some(MindfallError::Runtime(format!(
                                "failed to spawn RoPE rebase worker: {e}"
                            )));
                        }
                    }
                }
            }
            // Always join EVERY started worker before returning any error.
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                    Err(_) => {
                        if first_err.is_none() {
                            first_err =
                                Some(MindfallError::Runtime("RoPE rebase worker panicked".into()));
                        }
                    }
                }
            }
        });
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }
}

/// Rebase a cached key vector from `old_pos` to `new_pos` using exact Gemma4 proportional
/// partial RoPE rotation `R(new_pos) R(old_pos)^{-1}` on pairs `(j, j + head_dim / 2)` for
/// `j in 0..(rope_dim / 2)` with `head_dim = key.len()` denominator.
///
/// Unrotated dimensions are preserved bit-for-bit.
pub fn rebase_partial_rope_key(
    key: &[f32],
    old_pos: usize,
    new_pos: usize,
    rope_dim: usize,
    rope_base: f64,
) -> Result<Vec<f32>> {
    let head_dim = key.len();
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(MindfallError::Validation(format!(
            "invalid key head_dim={head_dim}: must be non-zero and even"
        )));
    }
    if !rope_dim.is_multiple_of(2) || rope_dim > head_dim {
        return Err(MindfallError::Validation(format!(
            "invalid partial rope_dim={rope_dim} for key len {head_dim}"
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
    let table = PartialRopeDeltaTable::new(delta_pos, head_dim, rope_dim, rope_base)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_layers_in_place_parallel_matches_sequential_exact() {
        let head_dim = 512usize;
        let n_tokens = 128usize; // 128 * 2 * 512 = 131_072 elements per global layer -> parallel path
        let n_el = n_tokens * 2 * head_dim;
        let make_layers = || -> Vec<Vec<f32>> {
            (0..4)
                .map(|l| {
                    (0..n_el)
                        .map(|i| (((i + l * 31) as f32) * 0.0073).sin() * 0.9)
                        .collect()
                })
                .collect()
        };
        let table = PartialRopeDeltaTable::new(64, head_dim, 128, 1_000_000.0).unwrap();
        let mut seq = make_layers();
        let mut par = make_layers();
        let specs = [(0usize, head_dim), (2usize, head_dim), (3usize, head_dim)];
        for &(idx, hd) in &specs {
            table.apply_batch_in_place(&mut seq[idx], hd).unwrap();
        }
        table.apply_layers_in_place(&mut par, &specs).unwrap();
        assert_eq!(seq.len(), par.len());
        for (l_idx, (a, b)) in seq.iter().zip(par.iter()).enumerate() {
            for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "mismatch at layer {l_idx} elem {i}: {x} vs {y}"
                );
            }
        }
        // Unspecified layer 1 untouched.
        let orig = make_layers();
        assert_eq!(par[1], orig[1]);
        // Duplicate and out-of-bounds indices fail closed.
        assert!(table
            .apply_layers_in_place(&mut par, &[(0, head_dim), (0, head_dim)])
            .is_err());
        assert!(table
            .apply_layers_in_place(&mut par, &[(4, head_dim)])
            .is_err());
    }

    #[test]
    fn partial_rope_uses_gemma4_split_half_layout() {
        // Exact Gemma4 global geometry: head_dim=512, partial_rotary_factor=0.25 => rope_dim=128.
        let head_dim = 512usize;
        let rope_dim = 128usize;
        let half = head_dim / 2; // 256
        let pairs = rope_dim / 2; // 64
        let rope_base = 1_000_000.0f64;
        let delta = 17i128;
        let key: Vec<f32> = (0..head_dim)
            .map(|i| ((i as f32) * 0.137).sin() * 2.0 + (i as f32) * 0.01)
            .collect();
        let rebased =
            rebase_partial_rope_key(&key, 0, delta as usize, rope_dim, rope_base).unwrap();

        // Non-rotary slices [64..256) and [320..512) are untouched bit-for-bit.
        for j in pairs..half {
            assert_eq!(rebased[j].to_bits(), key[j].to_bits(), "untouched lo[{j}]");
            assert_eq!(
                rebased[j + half].to_bits(),
                key[j + half].to_bits(),
                "untouched hi[{}]",
                j + half
            );
        }

        // Verify coordinate j pairs with j + head_dim/2 (256), with head_dim=512 denominator.
        for j in 0..pairs {
            let theta = (delta as f64) * rope_base.powf(-(2.0 * (j as f64)) / (head_dim as f64));
            let (s, c) = theta.sin_cos();
            let exp0 = (key[j] as f64 * c - key[j + half] as f64 * s) as f32;
            let exp1 = (key[j] as f64 * s + key[j + half] as f64 * c) as f32;
            assert!(
                (rebased[j] - exp0).abs() < 1e-5,
                "proportional split-half coord {j}: got {} expected {exp0}",
                rebased[j]
            );
            assert!(
                (rebased[j + half] - exp1).abs() < 1e-5,
                "proportional split-half coord {}: got {} expected {exp1}",
                j + half,
                rebased[j + half]
            );
        }
        // Round-trip back to position 0.
        let rt = rebase_partial_rope_key(&rebased, delta as usize, 0, rope_dim, rope_base).unwrap();
        for (a, b) in key.iter().zip(rt.iter()) {
            assert!((a - b).abs() < 1e-4, "roundtrip mismatch: {a} vs {b}");
        }
        // Mismatched head_dim rejected fail closed.
        let table = PartialRopeDeltaTable::new(delta, head_dim, rope_dim, rope_base).unwrap();
        let mut short_key = key[..256].to_vec();
        assert!(table.apply_in_place(&mut short_key).is_err());
        assert!(table.apply_batch_in_place(&mut short_key, 256).is_err());
    }
}
