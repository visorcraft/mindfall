use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use xxhash_rust::xxh3::xxh3_64;

use crate::cascade_state_page::CascadeStatePage;
use crate::error::{MindfallError, Result};
use crate::hybrid_state_page::{
    detect_hybrid_family, HybridEnvelope, HybridFamily, HybridRecurrentQuant,
    HYBRID_STATE_PAGE_VERSION_V3,
};
use crate::kv_economics::{BoltKvGeometry, MongrelKvScope, PartialRopeDeltaTable};
use crate::ledger::{constant_time_eq, hmac_sha256_hex};
use crate::page_lifecycle::{validate_header_before_map, PageSecurityHeader};
use crate::qwen4_state_page::{
    MhspMultimodalExt, Qwen4StatePage, MHSP_FIXED_HEADER_BYTES, MHSP_MAX_NEXT_IMAGE_IDX,
    MHSP_MM_EXT_BYTES,
};
use crate::segmented_kv::{validate_segmented_layout, KvSegmentKind, KvSegmentSpan};
use crate::working_set::{WorkingSetBudget, WorkingSetController};

/// Canonical magic header for binary `MongrelKV` page payloads (`MongrelKV` v1/v2).
// TriPi v1.16.2 wire-protocol literal (4-byte binary header magic).
pub const MONGREL_KV_MAGIC: &[u8; 4] = b"MKKV";
/// Canonical wire version for uniform-quant `MongrelKV` v1 binary payloads.
pub const MONGREL_KV_VERSION: u16 = 1;
/// Canonical wire version for mixed per-layer quant `MongrelKV` v2 binary payloads.
pub const MONGREL_KV_VERSION_V2: u16 = 2;
/// Header `quant_id` sentinel indicating mixed per-layer quantization in `MongrelKV` v2.
pub const MONGREL_KV_QUANT_MIXED_V2: u8 = 0xFF;
/// Upper bound on encoded/decoded `MongrelKV` wire blob size (1 GiB default, v1 and v2;
/// override via `MONGRELKV_MAX_BLOB_BYTES` up to `MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES`).
pub const MAX_MONGREL_KV_BLOB_BYTES: usize = 1024 * 1024 * 1024;
/// Upper bound on explicitly-opted-in long-context `MongrelKV` blobs (3 GiB, matching llama.cpp).
pub const MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES: usize = 3 * 1024 * 1024 * 1024;
/// Default upper bound on expanded FP32 K+V decoded payload size (4 GiB on 64-bit;
/// override via `MONGRELKV_MAX_DECODED_BYTES` up to `MAX_MONGREL_KV_LONG_CONTEXT_DECODED_BYTES`).
#[cfg(target_pointer_width = "64")]
pub const MAX_MONGREL_KV_DECODED_BYTES: usize = 4 * 1024 * 1024 * 1024;
#[cfg(not(target_pointer_width = "64"))]
pub const MAX_MONGREL_KV_DECODED_BYTES: usize = usize::MAX;
/// Hard ceiling on expanded FP32 K+V decoded payload size (8 GiB on 64-bit, matching llama.cpp/vLLM).
#[cfg(target_pointer_width = "64")]
pub const MAX_MONGREL_KV_LONG_CONTEXT_DECODED_BYTES: usize = 8 * 1024 * 1024 * 1024;
#[cfg(not(target_pointer_width = "64"))]
pub const MAX_MONGREL_KV_LONG_CONTEXT_DECODED_BYTES: usize = usize::MAX;

fn parse_mkkv_limit_str(var_name: &str, raw: &str, hard_max: usize) -> Result<usize> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(MindfallError::Validation(format!(
            "{var_name} must be a positive base-10 integer byte count"
        )));
    }
    let parsed = raw.parse::<usize>().map_err(|_| {
        MindfallError::Validation(format!(
            "{var_name} value '{raw}' exceeds supported integer range"
        ))
    })?;
    if parsed == 0 || parsed > hard_max {
        return Err(MindfallError::Validation(format!(
            "{var_name} ({parsed}) must be in 1..={hard_max}"
        )));
    }
    Ok(parsed)
}

/// Resolve the active `MongrelKV` wire-blob ceiling (default `MAX_MONGREL_KV_BLOB_BYTES`,
/// overridable fail-closed via `MONGRELKV_MAX_BLOB_BYTES` up to `MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES`).
pub fn resolve_max_mongrel_kv_blob_bytes() -> Result<usize> {
    match std::env::var("MONGRELKV_MAX_BLOB_BYTES") {
        Ok(raw) => parse_mkkv_limit_str(
            "MONGRELKV_MAX_BLOB_BYTES",
            &raw,
            MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES,
        ),
        Err(std::env::VarError::NotPresent) => Ok(MAX_MONGREL_KV_BLOB_BYTES),
        Err(std::env::VarError::NotUnicode(_)) => Err(MindfallError::Validation(
            "MONGRELKV_MAX_BLOB_BYTES must be valid UTF-8 ASCII digits".into(),
        )),
    }
}

/// Resolve the active `MongrelKV` expanded FP32 decoded ceiling (default `MAX_MONGREL_KV_DECODED_BYTES`,
/// overridable fail-closed via `MONGRELKV_MAX_DECODED_BYTES` up to `MAX_MONGREL_KV_LONG_CONTEXT_DECODED_BYTES`).
pub fn resolve_max_mongrel_kv_decoded_bytes() -> Result<usize> {
    match std::env::var("MONGRELKV_MAX_DECODED_BYTES") {
        Ok(raw) => parse_mkkv_limit_str(
            "MONGRELKV_MAX_DECODED_BYTES",
            &raw,
            MAX_MONGREL_KV_LONG_CONTEXT_DECODED_BYTES,
        ),
        Err(std::env::VarError::NotPresent) => Ok(MAX_MONGREL_KV_DECODED_BYTES),
        Err(std::env::VarError::NotUnicode(_)) => Err(MindfallError::Validation(
            "MONGRELKV_MAX_DECODED_BYTES must be valid UTF-8 ASCII digits".into(),
        )),
    }
}
/// Canonical production quantization default for K-only 1-plane MLA (`scope_id = 9`).
///
/// MLA compressed latent vectors pack both K and V information into a single 576-dim tensor;
/// 4-bit group quantization collapses perplexity on MLA, so production extraction/serving defaults
/// to `Int8Group32` (with explicit `Bf16` permitted and historical 4-bit decoding preserved).
pub const DEFAULT_MLA_QUANT: KvQuantKind = KvQuantKind::Int8Group32;
/// Fixed `MongrelKV` v1/v2 file header size in bytes (`<4sHBBHHIHH`).
pub const MONGREL_KV_HEADER_BYTES: usize = 20;
/// Fixed `MongrelKV` v1 per-layer descriptor size in bytes (`<HHBBIIII`).
pub const MONGREL_KV_LAYER_DESC_BYTES: usize = 22;
/// Fixed `MongrelKV` v2 per-layer descriptor size in bytes (`<HHBBBBIIII`).
pub const MONGREL_KV_V2_LAYER_DESC_BYTES: usize = 24;
/// Maximum number of dynamic global layers in `scope_id = 8` (`generic_global`) and `scope_id = 9` (`generic_mla`).
pub const MKKV_MAX_GENERIC_LAYERS: usize = 64;

/// Quantization layout stored inside an `MongrelKV` v1/v2 binary page payload.
///
/// NOTE: Wire IDs differ between v1 header and v2 per-layer descriptors:
/// - v1 header `quant_id` (`from_u8` / `as_u8`): `0=bf16, 1=int8_g32, 2=int4_g32`.
/// - v2 layer `layer_quant_id` (`from_v2_u8` / `as_v2_u8`): `1=bf16, 2=int8_g32, 3=int4_g32`
///   (`0` fails closed in v2).
///
/// For `Int4Group32`, signed two's-complement 4-bit integers in `[-8, 7]` are
/// packed as `(q & 0x0F)` two per byte (low nibble = even element index,
/// high nibble = odd element index), with IEEE-754 FP16 per-group scales
/// (`group_size = 32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvQuantKind {
    Bf16 = 0,
    Int8Group32 = 1,
    Int4Group32 = 2,
}

impl KvQuantKind {
    /// Decode a v1 header `quant_id` (`0=bf16, 1=int8_g32, 2=int4_g32`).
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Bf16),
            1 => Some(Self::Int8Group32),
            2 => Some(Self::Int4Group32),
            _ => None,
        }
    }

    /// Encode a v1 header `quant_id` (`0=bf16, 1=int8_g32, 2=int4_g32`).
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Decode a v2 per-layer `layer_quant_id` (`1=bf16, 2=int8_g32, 3=int4_g32`; `0` fails closed).
    pub const fn from_v2_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Bf16),
            2 => Some(Self::Int8Group32),
            3 => Some(Self::Int4Group32),
            _ => None,
        }
    }

    /// Encode a v2 per-layer `layer_quant_id` (`1=bf16, 2=int8_g32, 3=int4_g32`).
    pub const fn as_v2_u8(self) -> u8 {
        match self {
            Self::Bf16 => 1,
            Self::Int8Group32 => 2,
            Self::Int4Group32 => 3,
        }
    }

    pub const fn group_size(self) -> u16 {
        match self {
            Self::Bf16 => 0,
            Self::Int8Group32 | Self::Int4Group32 => 32,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Int8Group32 => "int8_g32",
            Self::Int4Group32 => "int4_g32",
        }
    }
}

pub fn scope_to_wire_id(scope: MongrelKvScope) -> u8 {
    match scope {
        MongrelKvScope::Full0To23 => 0,
        MongrelKvScope::Top17To23 => 1,
        MongrelKvScope::Donor22To23 => 2,
        MongrelKvScope::Donor23Only => 3,
        MongrelKvScope::Fa5To23GlobalOnly => 4,
        MongrelKvScope::FaPlus22 => 5,
        MongrelKvScope::FaPlusTop17 => 6,
        MongrelKvScope::Top11To23 => 7,
        MongrelKvScope::GenericGlobal => 8,
        MongrelKvScope::GenericMla => 9,
    }
}

pub fn scope_from_wire_id(id: u8) -> Result<MongrelKvScope> {
    match id {
        0 => Ok(MongrelKvScope::Full0To23),
        1 => Ok(MongrelKvScope::Top17To23),
        2 => Ok(MongrelKvScope::Donor22To23),
        3 => Ok(MongrelKvScope::Donor23Only),
        4 => Ok(MongrelKvScope::Fa5To23GlobalOnly),
        5 => Ok(MongrelKvScope::FaPlus22),
        6 => Ok(MongrelKvScope::FaPlusTop17),
        7 => Ok(MongrelKvScope::Top11To23),
        8 => Ok(MongrelKvScope::GenericGlobal),
        9 => Ok(MongrelKvScope::GenericMla),
        other => Err(MindfallError::Validation(format!(
            "unknown MongrelKV scope_id {other}"
        ))),
    }
}

/// Enforce production quantization policy for K-only MLA (`scope_id = 9`).
///
/// MLA allows `Int8Group32` (canonical default) and explicit `Bf16`, rejecting `Int4Group32`
/// for production extraction/serving while preserving backward decoding of historical 4-bit pages.
pub fn validate_mla_production_quant(scope: MongrelKvScope, quant: KvQuantKind) -> Result<()> {
    if scope.is_k_only_mla() && quant == KvQuantKind::Int4Group32 {
        return Err(MindfallError::Validation(
            "MongrelKV generic_mla (scope_id=9) rejects int4_g32 in production; use int8_g32 (canonical default) or bf16"
                .into(),
        ));
    }
    Ok(())
}

/// Enforce production quantization policy across all layers of a decoded `MongrelKvPageBlob`.
pub fn validate_mla_production_page(blob: &MongrelKvPageBlob) -> Result<()> {
    if !blob.scope.is_k_only_mla() {
        return Ok(());
    }
    for layer in &blob.layers {
        let eff = layer.effective_quant(blob.quant);
        validate_mla_production_quant(blob.scope, eff).map_err(|_| {
            MindfallError::Validation(format!(
                "MongrelKV generic_mla layer {} uses int4_g32, which is rejected in production (use int8_g32 or bf16)",
                layer.layer_id
            ))
        })?;
    }
    Ok(())
}

/// Enforce production quantization policy across all layers of parsed `MongrelKvMetadata`.
pub fn validate_mla_production_metadata(meta: &MongrelKvMetadata) -> Result<()> {
    if !meta.scope.is_k_only_mla() {
        return Ok(());
    }
    for &(lid, lq) in &meta.layer_quants {
        validate_mla_production_quant(meta.scope, lq).map_err(|_| {
            MindfallError::Validation(format!(
                "MongrelKV generic_mla layer {lid} uses int4_g32, which is rejected in production (use int8_g32 or bf16)"
            ))
        })?;
    }
    Ok(())
}

/// One owning decoder layer's packed K/V tensors inside an `MongrelKV` v1/v2 blob.
///
/// For `MongrelKV` v1 pages, `quant` is `None` and the page-level `MongrelKvPageBlob::quant`
/// applies uniformly. For `MongrelKV` v2 mixed-precision pages, `quant` is `Some(layer_quant)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MongrelKvLayerBlob {
    pub layer_id: u16,
    pub head_dim: u16,
    pub is_global: bool,
    pub quant: Option<KvQuantKind>,
    pub k_data: Vec<u8>,
    pub v_data: Vec<u8>,
    pub k_scales_f16: Vec<u8>,
    pub v_scales_f16: Vec<u8>,
}

impl MongrelKvLayerBlob {
    /// Return the effective quantization kind for this layer given the page-level default.
    pub const fn effective_quant(&self, page_quant: KvQuantKind) -> KvQuantKind {
        match self.quant {
            Some(q) => q,
            None => page_quant,
        }
    }
}

/// Canonical `MongrelKV` v1/v2 binary page payload matching Bolt E4B KV geometry.
///
/// For v1 uniform pages, `is_mixed_v2` is `false` and `quant`/`group_size` apply to all
/// layers. For v2 mixed-precision pages, `is_mixed_v2` is `true`, `group_size` is `0`,
/// and each `MongrelKvLayerBlob` carries its own `quant: Some(layer_quant)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MongrelKvPageBlob {
    pub scope: MongrelKvScope,
    pub quant: KvQuantKind,
    pub group_size: u16,
    pub n_tokens: u32,
    pub n_kv_heads: u16,
    pub is_mixed_v2: bool,
    pub layers: Vec<MongrelKvLayerBlob>,
}

impl MongrelKvPageBlob {
    /// Return the canonical manifest/report quantization label (`"mixed_v2"` for v2 pages).
    pub const fn effective_quant_str(&self) -> &'static str {
        if self.is_mixed_v2 {
            "mixed_v2"
        } else {
            self.quant.as_str()
        }
    }
}

fn expected_layer_lengths(
    quant: KvQuantKind,
    n_tokens: u32,
    n_kv_heads: u16,
    head_dim: u16,
) -> Result<(usize, usize)> {
    if n_tokens == 0 {
        return Err(MindfallError::Validation(
            "MongrelKV n_tokens must be >= 1".into(),
        ));
    }
    if n_kv_heads == 0 || head_dim == 0 {
        return Err(MindfallError::Validation(
            "MongrelKV n_kv_heads and head_dim must be >= 1".into(),
        ));
    }
    let n_el = (n_tokens as usize)
        .checked_mul(n_kv_heads as usize)
        .and_then(|v| v.checked_mul(head_dim as usize))
        .ok_or_else(|| MindfallError::Validation("MongrelKV element count overflow".into()))?;
    match quant {
        KvQuantKind::Bf16 => {
            let data_len = n_el.checked_mul(2).ok_or_else(|| {
                MindfallError::Validation("MongrelKV BF16 byte size overflow".into())
            })?;
            Ok((data_len, 0))
        }
        KvQuantKind::Int8Group32 => {
            if !head_dim.is_multiple_of(32) {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV int8_g32 head_dim ({head_dim}) must be a multiple of 32"
                )));
            }
            let scales_len = (n_el / 32).checked_mul(2).ok_or_else(|| {
                MindfallError::Validation("MongrelKV int8_g32 scales size overflow".into())
            })?;
            Ok((n_el, scales_len))
        }
        KvQuantKind::Int4Group32 => {
            if !head_dim.is_multiple_of(32) {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV int4_g32 head_dim ({head_dim}) must be a multiple of 32"
                )));
            }
            if !n_el.is_multiple_of(2) {
                return Err(MindfallError::Validation(
                    "MongrelKV int4_g32 element count must be even".into(),
                ));
            }
            let scales_len = (n_el / 32).checked_mul(2).ok_or_else(|| {
                MindfallError::Validation("MongrelKV int4_g32 scales size overflow".into())
            })?;
            Ok((n_el / 2, scales_len))
        }
    }
}

fn validate_mongrel_kv_page(blob: &MongrelKvPageBlob) -> Result<()> {
    if blob.is_mixed_v2 {
        return validate_mongrel_kv_v2_page(blob);
    }
    let geom = BoltKvGeometry::nemotron_bolt_e4b();
    let is_generic_global = blob.scope.is_dynamic_layer_set();
    if blob.n_tokens == 0 {
        return Err(MindfallError::Validation(
            "MongrelKV n_tokens must be >= 1".into(),
        ));
    }
    if is_generic_global {
        if blob.n_kv_heads == 0 {
            return Err(MindfallError::Validation(
                "MongrelKV generic_global n_kv_heads must be >= 1".into(),
            ));
        }
    } else if blob.n_kv_heads as usize != geom.local_nkv
        || blob.n_kv_heads as usize != geom.global_nkv
    {
        return Err(MindfallError::Validation(format!(
            "MongrelKV n_kv_heads ({}) does not match Bolt E4B ({})",
            blob.n_kv_heads, geom.local_nkv
        )));
    }
    let expected_gs = blob.quant.group_size();
    if blob.group_size != expected_gs {
        return Err(MindfallError::Validation(format!(
            "MongrelKV group_size ({}) does not match {} (expected {expected_gs})",
            blob.group_size,
            blob.quant.as_str()
        )));
    }
    let expected_layers = blob.scope.layer_ids();
    if is_generic_global {
        if blob.layers.is_empty() || blob.layers.len() > MKKV_MAX_GENERIC_LAYERS {
            return Err(MindfallError::Validation(format!(
                "MongrelKV generic_global layer count ({}) must be in 1..={MKKV_MAX_GENERIC_LAYERS}",
                blob.layers.len()
            )));
        }
    } else if blob.layers.len() != expected_layers.len() {
        return Err(MindfallError::Validation(format!(
            "MongrelKV layer count ({}) does not match scope {} ({})",
            blob.layers.len(),
            blob.scope.as_str(),
            expected_layers.len()
        )));
    }
    let mut prev_lid: Option<u16> = None;
    for (idx, layer) in blob.layers.iter().enumerate() {
        let lid = layer.layer_id;
        if is_generic_global {
            if let Some(prev) = prev_lid {
                if lid <= prev {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV generic_global layer[{idx}] id ({lid}) must be strictly greater than previous ({prev})"
                    )));
                }
            }
            prev_lid = Some(lid);
        } else {
            let exp_id = expected_layers[idx];
            if lid != exp_id {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV layer[{idx}] id ({lid}) does not match expected {exp_id} for scope {}",
                    blob.scope.as_str()
                )));
            }
        }
        if let Some(lq) = layer.quant {
            if lq != blob.quant {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV v1 layer {lid} quant {} conflicts with page quant {} (use MongrelKV v2)",
                    lq.as_str(),
                    blob.quant.as_str()
                )));
            }
        }
        let exp_global = if is_generic_global {
            true
        } else {
            MongrelKvScope::is_global_layer(lid)
        };
        if layer.is_global != exp_global {
            return Err(MindfallError::Validation(format!(
                "MongrelKV layer {lid} is_global={} does not match expected {exp_global}",
                layer.is_global
            )));
        }
        if !is_generic_global {
            let exp_head_dim = if exp_global {
                geom.global_head_dim
            } else {
                geom.local_head_dim
            } as u16;
            if layer.head_dim != exp_head_dim {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV layer {lid} head_dim ({}) does not match expected {exp_head_dim}",
                    layer.head_dim
                )));
            }
        } else if layer.head_dim == 0 {
            return Err(MindfallError::Validation(format!(
                "MongrelKV generic_global layer {lid} head_dim must be >= 1"
            )));
        }
        let (exp_data_len, exp_scales_len) =
            expected_layer_lengths(blob.quant, blob.n_tokens, blob.n_kv_heads, layer.head_dim)?;
        let is_mla = blob.scope.is_k_only_mla();
        let exp_v_data_len = if is_mla { 0 } else { exp_data_len };
        let exp_v_scales_len = if is_mla { 0 } else { exp_scales_len };
        if layer.k_data.len() != exp_data_len || layer.v_data.len() != exp_v_data_len {
            return Err(MindfallError::Validation(format!(
                "MongrelKV layer {lid} k/v byte length ({}/{}) != expected {exp_data_len}/{exp_v_data_len}",
                layer.k_data.len(),
                layer.v_data.len()
            )));
        }
        if layer.k_scales_f16.len() != exp_scales_len
            || layer.v_scales_f16.len() != exp_v_scales_len
        {
            return Err(MindfallError::Validation(format!(
                "MongrelKV layer {lid} k/v scale byte length ({}/{}) != expected {exp_scales_len}/{exp_v_scales_len}",
                layer.k_scales_f16.len(),
                layer.v_scales_f16.len()
            )));
        }
    }
    Ok(())
}

fn validate_mongrel_kv_v2_page(blob: &MongrelKvPageBlob) -> Result<()> {
    let geom = BoltKvGeometry::nemotron_bolt_e4b();
    let is_generic_global = blob.scope.is_dynamic_layer_set();
    if blob.n_tokens == 0 {
        return Err(MindfallError::Validation(
            "MongrelKV v2 n_tokens must be >= 1".into(),
        ));
    }
    if is_generic_global {
        if blob.n_kv_heads == 0 {
            return Err(MindfallError::Validation(
                "MongrelKV v2 generic_global n_kv_heads must be >= 1".into(),
            ));
        }
    } else if blob.n_kv_heads as usize != geom.local_nkv
        || blob.n_kv_heads as usize != geom.global_nkv
    {
        return Err(MindfallError::Validation(format!(
            "MongrelKV v2 n_kv_heads ({}) does not match Bolt E4B ({})",
            blob.n_kv_heads, geom.local_nkv
        )));
    }
    if blob.group_size != 0 {
        return Err(MindfallError::Validation(format!(
            "MongrelKV v2 header group_size ({}) must be 0",
            blob.group_size
        )));
    }
    let expected_layers = blob.scope.layer_ids();
    if is_generic_global {
        if blob.layers.is_empty() || blob.layers.len() > MKKV_MAX_GENERIC_LAYERS {
            return Err(MindfallError::Validation(format!(
                "MongrelKV v2 generic_global layer count ({}) must be in 1..={MKKV_MAX_GENERIC_LAYERS}",
                blob.layers.len()
            )));
        }
    } else if blob.layers.len() != expected_layers.len() {
        return Err(MindfallError::Validation(format!(
            "MongrelKV v2 layer count ({}) does not match scope {} ({})",
            blob.layers.len(),
            blob.scope.as_str(),
            expected_layers.len()
        )));
    }
    let mut prev_lid: Option<u16> = None;
    for (idx, layer) in blob.layers.iter().enumerate() {
        let lid = layer.layer_id;
        if is_generic_global {
            if let Some(prev) = prev_lid {
                if lid <= prev {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV v2 generic_global layer[{idx}] id ({lid}) must be strictly greater than previous ({prev})"
                    )));
                }
            }
            prev_lid = Some(lid);
        } else {
            let exp_id = expected_layers[idx];
            if lid != exp_id {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV v2 layer[{idx}] id ({lid}) does not match expected {exp_id} for scope {}",
                    blob.scope.as_str()
                )));
            }
        }
        let lq = layer.quant.ok_or_else(|| {
            MindfallError::Validation(format!(
                "MongrelKV v2 layer {lid} missing explicit per-layer quant"
            ))
        })?;
        let exp_global = if is_generic_global {
            true
        } else {
            MongrelKvScope::is_global_layer(lid)
        };
        if layer.is_global != exp_global {
            return Err(MindfallError::Validation(format!(
                "MongrelKV v2 layer {lid} is_global={} does not match expected {exp_global}",
                layer.is_global
            )));
        }
        if !is_generic_global {
            let exp_head_dim = if exp_global {
                geom.global_head_dim
            } else {
                geom.local_head_dim
            } as u16;
            if layer.head_dim != exp_head_dim {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV v2 layer {lid} head_dim ({}) does not match expected {exp_head_dim}",
                    layer.head_dim
                )));
            }
        } else if layer.head_dim == 0 {
            return Err(MindfallError::Validation(format!(
                "MongrelKV v2 generic_global layer {lid} head_dim must be >= 1"
            )));
        }
        let (exp_data_len, exp_scales_len) =
            expected_layer_lengths(lq, blob.n_tokens, blob.n_kv_heads, layer.head_dim)?;
        let is_mla = blob.scope.is_k_only_mla();
        let exp_v_data_len = if is_mla { 0 } else { exp_data_len };
        let exp_v_scales_len = if is_mla { 0 } else { exp_scales_len };
        if layer.k_data.len() != exp_data_len || layer.v_data.len() != exp_v_data_len {
            return Err(MindfallError::Validation(format!(
                "MongrelKV v2 layer {lid} ({}) k/v byte length ({}/{}) != expected {exp_data_len}/{exp_v_data_len}",
                lq.as_str(),
                layer.k_data.len(),
                layer.v_data.len()
            )));
        }
        if layer.k_scales_f16.len() != exp_scales_len
            || layer.v_scales_f16.len() != exp_v_scales_len
        {
            return Err(MindfallError::Validation(format!(
                "MongrelKV v2 layer {lid} ({}) k/v scale byte length ({}/{}) != expected {exp_scales_len}/{exp_v_scales_len}",
                lq.as_str(),
                layer.k_scales_f16.len(),
                layer.v_scales_f16.len()
            )));
        }
    }
    Ok(())
}

/// Encode a `MongrelKvPageBlob` into canonical little-endian `MongrelKV` v1 bytes.
pub fn encode_mongrel_kv_blob(blob: &MongrelKvPageBlob) -> Result<Vec<u8>> {
    encode_mongrel_kv_blob_with_max_bytes(blob, resolve_max_mongrel_kv_blob_bytes()?)
}

/// Encode a `MongrelKvPageBlob` into canonical `MongrelKV` v1 bytes with an explicit bounded
/// wire-size cap (clamped fail-closed to `MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES`).
pub fn encode_mongrel_kv_blob_with_max_bytes(
    blob: &MongrelKvPageBlob,
    max_blob_bytes: usize,
) -> Result<Vec<u8>> {
    if max_blob_bytes == 0 || max_blob_bytes > MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES {
        return Err(MindfallError::Validation(format!(
            "MongrelKV max_blob_bytes ({max_blob_bytes}) must be in 1..={MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES}"
        )));
    }
    if blob.is_mixed_v2 {
        return Err(MindfallError::Validation(
            "use encode_mongrel_kv_blob_v2 for MongrelKV v2 mixed-precision pages".into(),
        ));
    }
    validate_mongrel_kv_page(blob)?;
    let mut total = MONGREL_KV_HEADER_BYTES;
    for l in &blob.layers {
        total = total
            .checked_add(MONGREL_KV_LAYER_DESC_BYTES)
            .and_then(|v| v.checked_add(l.k_data.len()))
            .and_then(|v| v.checked_add(l.v_data.len()))
            .and_then(|v| v.checked_add(l.k_scales_f16.len()))
            .and_then(|v| v.checked_add(l.v_scales_f16.len()))
            .ok_or_else(|| MindfallError::Validation("MongrelKV encoded size overflow".into()))?;
    }
    if total > max_blob_bytes {
        return Err(MindfallError::Validation(format!(
            "MongrelKV blob size {total} exceeds limit {max_blob_bytes}"
        )));
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(MONGREL_KV_MAGIC);
    out.extend_from_slice(&MONGREL_KV_VERSION.to_le_bytes());
    out.push(scope_to_wire_id(blob.scope));
    out.push(blob.quant.as_u8());
    out.extend_from_slice(&blob.group_size.to_le_bytes());
    out.extend_from_slice(&blob.n_kv_heads.to_le_bytes());
    out.extend_from_slice(&blob.n_tokens.to_le_bytes());
    out.extend_from_slice(&(blob.layers.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // flags

    for l in &blob.layers {
        let k_len = u32::try_from(l.k_data.len())
            .map_err(|_| MindfallError::Validation("MongrelKV k_data length exceeds u32".into()))?;
        let v_len = u32::try_from(l.v_data.len())
            .map_err(|_| MindfallError::Validation("MongrelKV v_data length exceeds u32".into()))?;
        let ks_len = u32::try_from(l.k_scales_f16.len()).map_err(|_| {
            MindfallError::Validation("MongrelKV k_scales length exceeds u32".into())
        })?;
        let vs_len = u32::try_from(l.v_scales_f16.len()).map_err(|_| {
            MindfallError::Validation("MongrelKV v_scales length exceeds u32".into())
        })?;
        out.extend_from_slice(&l.layer_id.to_le_bytes());
        out.extend_from_slice(&l.head_dim.to_le_bytes());
        out.push(u8::from(l.is_global));
        out.push(0u8); // reserved
        out.extend_from_slice(&k_len.to_le_bytes());
        out.extend_from_slice(&v_len.to_le_bytes());
        out.extend_from_slice(&ks_len.to_le_bytes());
        out.extend_from_slice(&vs_len.to_le_bytes());
        out.extend_from_slice(&l.k_data);
        out.extend_from_slice(&l.v_data);
        out.extend_from_slice(&l.k_scales_f16);
        out.extend_from_slice(&l.v_scales_f16);
    }
    Ok(out)
}

/// Encode a mixed-precision `MongrelKvPageBlob` into canonical little-endian `MongrelKV` v2 bytes.
///
/// Header (20 B, `<4sHBBHHIHH`): `magic=b"MongrelKV"`, `version=2`, `scope_id`, `quant_id=0xFF`,
/// `group_size=0`, `n_kv_heads=2`, `n_tokens:u32`, `n_layers:u16`, `flags=0`.
/// Per-layer descriptor (24 B, `<HHBBBBIIII`): `layer_idx:u16`, `head_dim:u16`,
/// `layer_quant_id:u8` (`1=bf16, 2=int8_g32, 3=int4_g32`), `layer_group_size:u8`
/// (`0` for `bf16`, `32` for `int8_g32`/`int4_g32`), `reserved0:u8=0`, `reserved1:u8=0`,
/// `k_data_len:u32`, `v_data_len:u32`, `k_scales_len:u32`, `v_scales_len:u32`.
pub fn encode_mongrel_kv_blob_v2(blob: &MongrelKvPageBlob) -> Result<Vec<u8>> {
    encode_mongrel_kv_blob_v2_with_max_bytes(blob, resolve_max_mongrel_kv_blob_bytes()?)
}

/// Encode a mixed-precision `MongrelKvPageBlob` into canonical `MongrelKV` v2 bytes with an
/// explicit bounded wire-size cap (clamped fail-closed to `MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES`).
pub fn encode_mongrel_kv_blob_v2_with_max_bytes(
    blob: &MongrelKvPageBlob,
    max_blob_bytes: usize,
) -> Result<Vec<u8>> {
    if max_blob_bytes == 0 || max_blob_bytes > MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES {
        return Err(MindfallError::Validation(format!(
            "MongrelKV v2 max_blob_bytes ({max_blob_bytes}) must be in 1..={MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES}"
        )));
    }
    validate_mongrel_kv_v2_page(blob)?;
    let mut total = MONGREL_KV_HEADER_BYTES;
    for l in &blob.layers {
        total = total
            .checked_add(MONGREL_KV_V2_LAYER_DESC_BYTES)
            .and_then(|v| v.checked_add(l.k_data.len()))
            .and_then(|v| v.checked_add(l.v_data.len()))
            .and_then(|v| v.checked_add(l.k_scales_f16.len()))
            .and_then(|v| v.checked_add(l.v_scales_f16.len()))
            .ok_or_else(|| {
                MindfallError::Validation("MongrelKV v2 encoded size overflow".into())
            })?;
    }
    if total > max_blob_bytes {
        return Err(MindfallError::Validation(format!(
            "MongrelKV v2 blob size {total} exceeds limit {max_blob_bytes}"
        )));
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(MONGREL_KV_MAGIC);
    out.extend_from_slice(&MONGREL_KV_VERSION_V2.to_le_bytes());
    out.push(scope_to_wire_id(blob.scope));
    out.push(MONGREL_KV_QUANT_MIXED_V2);
    out.extend_from_slice(&0u16.to_le_bytes()); // group_size = 0
    out.extend_from_slice(&blob.n_kv_heads.to_le_bytes());
    out.extend_from_slice(&blob.n_tokens.to_le_bytes());
    out.extend_from_slice(&(blob.layers.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // flags = 0

    for l in &blob.layers {
        let lq = l.quant.ok_or_else(|| {
            MindfallError::Validation(format!("MongrelKV v2 layer {} missing quant", l.layer_id))
        })?;
        let k_len = u32::try_from(l.k_data.len()).map_err(|_| {
            MindfallError::Validation("MongrelKV v2 k_data length exceeds u32".into())
        })?;
        let v_len = u32::try_from(l.v_data.len()).map_err(|_| {
            MindfallError::Validation("MongrelKV v2 v_data length exceeds u32".into())
        })?;
        let ks_len = u32::try_from(l.k_scales_f16.len()).map_err(|_| {
            MindfallError::Validation("MongrelKV v2 k_scales length exceeds u32".into())
        })?;
        let vs_len = u32::try_from(l.v_scales_f16.len()).map_err(|_| {
            MindfallError::Validation("MongrelKV v2 v_scales length exceeds u32".into())
        })?;
        out.extend_from_slice(&l.layer_id.to_le_bytes());
        out.extend_from_slice(&l.head_dim.to_le_bytes());
        out.push(lq.as_v2_u8());
        out.push(lq.group_size() as u8);
        out.push(0u8); // reserved0
        out.push(0u8); // reserved1
        out.extend_from_slice(&k_len.to_le_bytes());
        out.extend_from_slice(&v_len.to_le_bytes());
        out.extend_from_slice(&ks_len.to_le_bytes());
        out.extend_from_slice(&vs_len.to_le_bytes());
        out.extend_from_slice(&l.k_data);
        out.extend_from_slice(&l.v_data);
        out.extend_from_slice(&l.k_scales_f16);
        out.extend_from_slice(&l.v_scales_f16);
    }
    Ok(out)
}

/// Decode and strictly validate a canonical little-endian `MongrelKV` v1 or v2 binary payload.
pub fn decode_mongrel_kv_blob(bytes: &[u8]) -> Result<MongrelKvPageBlob> {
    decode_mongrel_kv_blob_with_max_bytes(bytes, resolve_max_mongrel_kv_blob_bytes()?)
}

/// Decode and strictly validate a canonical `MongrelKV` v1 or v2 payload under an explicit
/// bounded wire-size cap (clamped fail-closed to `MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES`).
pub fn decode_mongrel_kv_blob_with_max_bytes(
    bytes: &[u8],
    max_blob_bytes: usize,
) -> Result<MongrelKvPageBlob> {
    if max_blob_bytes == 0 || max_blob_bytes > MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES {
        return Err(MindfallError::Validation(format!(
            "MongrelKV max_blob_bytes ({max_blob_bytes}) must be in 1..={MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES}"
        )));
    }
    if bytes.len() > max_blob_bytes {
        return Err(MindfallError::Validation(format!(
            "MongrelKV blob length {} exceeds limit {max_blob_bytes} (set MONGRELKV_MAX_BLOB_BYTES or pass max_blob_bytes to override)",
            bytes.len()
        )));
    }
    if bytes.len() < MONGREL_KV_HEADER_BYTES {
        return Err(MindfallError::Validation(format!(
            "MongrelKV blob truncated: {} bytes < {MONGREL_KV_HEADER_BYTES}-byte header",
            bytes.len()
        )));
    }
    if &bytes[0..4] != MONGREL_KV_MAGIC {
        return Err(MindfallError::Validation(
            "MongrelKV magic mismatch (expected 'MongrelKV')".into(),
        ));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    let scope = scope_from_wire_id(bytes[6])?;
    let quant_byte = bytes[7];
    let group_size = u16::from_le_bytes([bytes[8], bytes[9]]);
    let n_kv_heads = u16::from_le_bytes([bytes[10], bytes[11]]);
    let n_tokens = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let n_layers = u16::from_le_bytes([bytes[16], bytes[17]]) as usize;
    let flags = u16::from_le_bytes([bytes[18], bytes[19]]);
    if flags != 0 {
        return Err(MindfallError::Validation(format!(
            "unsupported non-zero MongrelKV flags 0x{flags:04x}"
        )));
    }

    let is_generic_global = scope.is_dynamic_layer_set();
    let expected_layers = scope.layer_ids();
    if is_generic_global {
        if n_layers == 0 || n_layers > MKKV_MAX_GENERIC_LAYERS {
            return Err(MindfallError::Validation(format!(
                "MongrelKV generic_global header n_layers ({n_layers}) must be in 1..={MKKV_MAX_GENERIC_LAYERS}"
            )));
        }
    } else if n_layers != expected_layers.len() {
        return Err(MindfallError::Validation(format!(
            "MongrelKV header n_layers ({n_layers}) != expected {} for scope {}",
            expected_layers.len(),
            scope.as_str()
        )));
    }

    let take_slice = |cursor: &mut usize, len: usize, label: &str| -> Result<Vec<u8>> {
        let end = cursor
            .checked_add(len)
            .ok_or_else(|| MindfallError::Validation("MongrelKV slice offset overflow".into()))?;
        if end > bytes.len() {
            return Err(MindfallError::Validation(format!(
                "MongrelKV truncated {label}: need {len} bytes at offset {}",
                *cursor
            )));
        }
        let out = bytes[*cursor..end].to_vec();
        *cursor = end;
        Ok(out)
    };

    match version {
        MONGREL_KV_VERSION => {
            let quant = KvQuantKind::from_u8(quant_byte).ok_or_else(|| {
                MindfallError::Validation(format!("unknown MongrelKV quant_id {quant_byte}"))
            })?;
            let mut pos = MONGREL_KV_HEADER_BYTES;
            let mut layers = Vec::with_capacity(n_layers);
            for _ in 0..n_layers {
                let desc_end = pos
                    .checked_add(MONGREL_KV_LAYER_DESC_BYTES)
                    .ok_or_else(|| MindfallError::Validation("MongrelKV offset overflow".into()))?;
                if desc_end > bytes.len() {
                    return Err(MindfallError::Validation(
                        "MongrelKV truncated layer descriptor".into(),
                    ));
                }
                let d = &bytes[pos..desc_end];
                let layer_id = u16::from_le_bytes([d[0], d[1]]);
                let head_dim = u16::from_le_bytes([d[2], d[3]]);
                let is_global_byte = d[4];
                if is_global_byte > 1 {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV invalid is_global byte {is_global_byte}"
                    )));
                }
                if d[5] != 0 {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV non-zero reserved descriptor byte 0x{:02x}",
                        d[5]
                    )));
                }
                let k_len = u32::from_le_bytes([d[6], d[7], d[8], d[9]]) as usize;
                let v_len = u32::from_le_bytes([d[10], d[11], d[12], d[13]]) as usize;
                let ks_len = u32::from_le_bytes([d[14], d[15], d[16], d[17]]) as usize;
                let vs_len = u32::from_le_bytes([d[18], d[19], d[20], d[21]]) as usize;
                pos = desc_end;

                let k_data = take_slice(&mut pos, k_len, "k_data")?;
                let v_data = take_slice(&mut pos, v_len, "v_data")?;
                let k_scales_f16 = take_slice(&mut pos, ks_len, "k_scales_f16")?;
                let v_scales_f16 = take_slice(&mut pos, vs_len, "v_scales_f16")?;

                layers.push(MongrelKvLayerBlob {
                    layer_id,
                    head_dim,
                    is_global: is_global_byte == 1,
                    quant: None,
                    k_data,
                    v_data,
                    k_scales_f16,
                    v_scales_f16,
                });
            }

            if pos != bytes.len() {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV trailing bytes after payload: {} unexpected byte(s)",
                    bytes.len() - pos
                )));
            }

            let blob = MongrelKvPageBlob {
                scope,
                quant,
                group_size,
                n_tokens,
                n_kv_heads,
                is_mixed_v2: false,
                layers,
            };
            validate_mongrel_kv_page(&blob)?;
            Ok(blob)
        }
        MONGREL_KV_VERSION_V2 => {
            if quant_byte != MONGREL_KV_QUANT_MIXED_V2 {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV v2 header quant_id (0x{quant_byte:02x}) must be 0x{MONGREL_KV_QUANT_MIXED_V2:02x}"
                )));
            }
            if group_size != 0 {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV v2 header group_size ({group_size}) must be 0"
                )));
            }
            let mut pos = MONGREL_KV_HEADER_BYTES;
            let mut layers = Vec::with_capacity(n_layers);
            for _ in 0..n_layers {
                let desc_end = pos
                    .checked_add(MONGREL_KV_V2_LAYER_DESC_BYTES)
                    .ok_or_else(|| MindfallError::Validation("MongrelKV v2 offset overflow".into()))?;
                if desc_end > bytes.len() {
                    return Err(MindfallError::Validation(
                        "MongrelKV v2 truncated layer descriptor".into(),
                    ));
                }
                let d = &bytes[pos..desc_end];
                let layer_id = u16::from_le_bytes([d[0], d[1]]);
                let head_dim = u16::from_le_bytes([d[2], d[3]]);
                let lq = KvQuantKind::from_v2_u8(d[4]).ok_or_else(|| {
                    MindfallError::Validation(format!(
                        "MongrelKV v2 layer {layer_id} invalid layer_quant_id {} (expected 1=bf16, 2=int8_g32, 3=int4_g32)",
                        d[4]
                    ))
                })?;
                let layer_gs = d[5];
                let exp_gs = lq.group_size() as u8;
                if layer_gs != exp_gs {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV v2 layer {layer_id} layer_group_size ({layer_gs}) != expected {exp_gs} for {}",
                        lq.as_str()
                    )));
                }
                if d[6] != 0 || d[7] != 0 {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV v2 layer {layer_id} non-zero reserved bytes (0x{:02x}, 0x{:02x})",
                        d[6], d[7]
                    )));
                }
                let k_len = u32::from_le_bytes([d[8], d[9], d[10], d[11]]) as usize;
                let v_len = u32::from_le_bytes([d[12], d[13], d[14], d[15]]) as usize;
                let ks_len = u32::from_le_bytes([d[16], d[17], d[18], d[19]]) as usize;
                let vs_len = u32::from_le_bytes([d[20], d[21], d[22], d[23]]) as usize;
                pos = desc_end;

                let k_data = take_slice(&mut pos, k_len, "k_data")?;
                let v_data = take_slice(&mut pos, v_len, "v_data")?;
                let k_scales_f16 = take_slice(&mut pos, ks_len, "k_scales_f16")?;
                let v_scales_f16 = take_slice(&mut pos, vs_len, "v_scales_f16")?;

                layers.push(MongrelKvLayerBlob {
                    layer_id,
                    head_dim,
                    is_global: if is_generic_global {
                        true
                    } else {
                        MongrelKvScope::is_global_layer(layer_id)
                    },
                    quant: Some(lq),
                    k_data,
                    v_data,
                    k_scales_f16,
                    v_scales_f16,
                });
            }

            if pos != bytes.len() {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV v2 trailing bytes after payload: {} unexpected byte(s)",
                    bytes.len() - pos
                )));
            }

            let blob = MongrelKvPageBlob {
                scope,
                quant: KvQuantKind::Bf16,
                group_size: 0,
                n_tokens,
                n_kv_heads,
                is_mixed_v2: true,
                layers,
            };
            validate_mongrel_kv_v2_page(&blob)?;
            Ok(blob)
        }
        other => Err(MindfallError::Validation(format!(
            "unsupported MongrelKV version {other} (expected {MONGREL_KV_VERSION} or {MONGREL_KV_VERSION_V2})"
        ))),
    }
}

/// Zero-copy validated metadata parsed from an `MongrelKV` v1 or v2 header and layer descriptors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MongrelKvMetadata {
    pub version: u16,
    pub is_mixed_v2: bool,
    pub scope: MongrelKvScope,
    pub quant: KvQuantKind,
    pub group_size: u16,
    pub n_tokens: u32,
    pub n_kv_heads: u16,
    pub n_layers: usize,
    pub layer_quants: Vec<(u16, KvQuantKind)>,
    pub layer_head_dims: Vec<u16>,
}

impl MongrelKvMetadata {
    pub fn effective_quant_str(&self) -> &'static str {
        if self.is_mixed_v2 {
            "mixed_v2"
        } else {
            self.quant.as_str()
        }
    }

    /// Returns `true` if any layer described by this page metadata is a local SWA layer.
    pub fn has_local_layers(&self) -> bool {
        if self.scope.is_dynamic_layer_set() {
            return false;
        }
        self.layer_quants
            .iter()
            .any(|&(lid, _)| !MongrelKvScope::is_global_layer(lid))
    }

    /// Estimate exact `MongrelKvPageSession::decoded_cache` footprint (FP32 K[/V] + serialized blob).
    pub fn estimate_decoded_cache_bytes(&self, raw_blob_len: usize) -> usize {
        let geom = BoltKvGeometry::nemotron_bolt_e4b();
        let planes = if self.scope.is_k_only_mla() {
            1usize
        } else {
            2usize
        };
        let mut total_elems = 0usize;
        for (idx, &(lid, _)) in self.layer_quants.iter().enumerate() {
            let head_dim = self
                .layer_head_dims
                .get(idx)
                .copied()
                .map(usize::from)
                .unwrap_or_else(|| {
                    if self.scope.is_dynamic_layer_set() || MongrelKvScope::is_global_layer(lid) {
                        geom.global_head_dim
                    } else {
                        geom.local_head_dim
                    }
                });
            let per_tensor = (self.n_tokens as usize)
                .saturating_mul(self.n_kv_heads as usize)
                .saturating_mul(head_dim);
            total_elems = total_elems.saturating_add(per_tensor.saturating_mul(planes));
        }
        total_elems
            .saturating_mul(std::mem::size_of::<f32>())
            .saturating_add(raw_blob_len)
    }
}

/// Validate an `MongrelKV` v1 or v2 binary payload header and all layer descriptors WITHOUT
/// allocating or copying layer `k_data`/`v_data` payloads.
pub fn inspect_mongrel_kv_metadata(bytes: &[u8]) -> Result<MongrelKvMetadata> {
    validate_mongrel_kv_layout(bytes, false)
}

/// Zero-allocation wire validation for `MongrelKV` v1/v2 blobs: validates header,
/// layer descriptors, exact byte boundaries, AND finiteness of every BF16 value
/// (`KvQuantKind::Bf16`) or FP16 group scale (`Int8Group32`/`Int4Group32`) without
/// allocating FP32 tensor buffers.
pub fn validate_mongrel_kv_wire_finite(bytes: &[u8]) -> Result<MongrelKvMetadata> {
    validate_mongrel_kv_layout(bytes, true)
}

fn validate_bf16_slice_finite(slice: &[u8], label: &str) -> Result<()> {
    for chunk in slice.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        if (bits & 0x7F80) == 0x7F80 {
            return Err(MindfallError::Validation(format!(
                "MongrelKV {label} contains non-finite BF16 value (0x{bits:04x})"
            )));
        }
    }
    Ok(())
}

fn validate_f16_scales_finite(slice: &[u8], label: &str) -> Result<()> {
    for chunk in slice.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        if (bits & 0x7C00) == 0x7C00 {
            return Err(MindfallError::Validation(format!(
                "MongrelKV {label} contains non-finite FP16 scale (0x{bits:04x})"
            )));
        }
    }
    Ok(())
}

fn validate_mongrel_kv_layout(bytes: &[u8], check_finite: bool) -> Result<MongrelKvMetadata> {
    let max_blob = resolve_max_mongrel_kv_blob_bytes()?;
    if bytes.len() > max_blob {
        return Err(MindfallError::Validation(format!(
            "MongrelKV blob length {} exceeds limit {max_blob} (set MONGRELKV_MAX_BLOB_BYTES to override)",
            bytes.len()
        )));
    }
    if bytes.len() < MONGREL_KV_HEADER_BYTES {
        return Err(MindfallError::Validation(format!(
            "MongrelKV blob truncated: {} bytes < {MONGREL_KV_HEADER_BYTES}-byte header",
            bytes.len()
        )));
    }
    if &bytes[0..4] != MONGREL_KV_MAGIC {
        return Err(MindfallError::Validation(
            "MongrelKV magic mismatch (expected 'MongrelKV')".into(),
        ));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    let scope = scope_from_wire_id(bytes[6])?;
    let quant_byte = bytes[7];
    let group_size = u16::from_le_bytes([bytes[8], bytes[9]]);
    let n_kv_heads = u16::from_le_bytes([bytes[10], bytes[11]]);
    let n_tokens = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let n_layers = u16::from_le_bytes([bytes[16], bytes[17]]) as usize;
    let flags = u16::from_le_bytes([bytes[18], bytes[19]]);
    if flags != 0 {
        return Err(MindfallError::Validation(format!(
            "unsupported non-zero MongrelKV flags 0x{flags:04x}"
        )));
    }
    if n_tokens == 0 {
        return Err(MindfallError::Validation(
            "MongrelKV n_tokens must be >= 1".into(),
        ));
    }
    let is_generic_global = scope.is_dynamic_layer_set();
    let geom = BoltKvGeometry::nemotron_bolt_e4b();
    if is_generic_global {
        if n_kv_heads == 0 {
            return Err(MindfallError::Validation(
                "MongrelKV generic_global n_kv_heads must be >= 1".into(),
            ));
        }
    } else if n_kv_heads as usize != geom.local_nkv || n_kv_heads as usize != geom.global_nkv {
        return Err(MindfallError::Validation(format!(
            "MongrelKV n_kv_heads ({n_kv_heads}) does not match Bolt E4B ({})",
            geom.local_nkv
        )));
    }
    let expected_layers = scope.layer_ids();
    if is_generic_global {
        if n_layers == 0 || n_layers > MKKV_MAX_GENERIC_LAYERS {
            return Err(MindfallError::Validation(format!(
                "MongrelKV generic_global header n_layers ({n_layers}) must be in 1..={MKKV_MAX_GENERIC_LAYERS}"
            )));
        }
    } else if n_layers != expected_layers.len() {
        return Err(MindfallError::Validation(format!(
            "MongrelKV header n_layers ({n_layers}) != expected {} for scope {}",
            expected_layers.len(),
            scope.as_str()
        )));
    }

    let take_slice = |cursor: &mut usize, len: usize, label: &str| -> Result<&[u8]> {
        let start = *cursor;
        let end = start
            .checked_add(len)
            .ok_or_else(|| MindfallError::Validation("MongrelKV slice offset overflow".into()))?;
        if end > bytes.len() {
            return Err(MindfallError::Validation(format!(
                "MongrelKV truncated {label}: need {len} bytes at offset {start}"
            )));
        }
        *cursor = end;
        Ok(&bytes[start..end])
    };

    match version {
        MONGREL_KV_VERSION => {
            let quant = KvQuantKind::from_u8(quant_byte).ok_or_else(|| {
                MindfallError::Validation(format!("unknown MongrelKV quant_id {quant_byte}"))
            })?;
            if group_size != quant.group_size() {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV group_size ({group_size}) != expected {} for {}",
                    quant.group_size(),
                    quant.as_str()
                )));
            }
            let mut pos = MONGREL_KV_HEADER_BYTES;
            let mut layer_quants = Vec::with_capacity(n_layers);
            let mut layer_head_dims = Vec::with_capacity(n_layers);
            let mut prev_lid: Option<u16> = None;
            for idx in 0..n_layers {
                let desc_end = pos
                    .checked_add(MONGREL_KV_LAYER_DESC_BYTES)
                    .ok_or_else(|| MindfallError::Validation("MongrelKV offset overflow".into()))?;
                if desc_end > bytes.len() {
                    return Err(MindfallError::Validation(
                        "MongrelKV truncated layer descriptor".into(),
                    ));
                }
                let d = &bytes[pos..desc_end];
                let layer_id = u16::from_le_bytes([d[0], d[1]]);
                if is_generic_global {
                    if let Some(prev) = prev_lid {
                        if layer_id <= prev {
                            return Err(MindfallError::Validation(format!(
                                "MongrelKV generic_global layer[{idx}] id ({layer_id}) must be strictly greater than previous ({prev})"
                            )));
                        }
                    }
                    prev_lid = Some(layer_id);
                } else {
                    let exp_id = *expected_layers.get(idx).ok_or_else(|| {
                        MindfallError::Validation(format!(
                            "MongrelKV layer index {idx} out of bounds for scope {}",
                            scope.as_str()
                        ))
                    })?;
                    if layer_id != exp_id {
                        return Err(MindfallError::Validation(format!(
                            "MongrelKV layer[{idx}] id ({layer_id}) does not match expected {exp_id} for scope {}",
                            scope.as_str()
                        )));
                    }
                }
                let exp_global = if is_generic_global {
                    true
                } else {
                    MongrelKvScope::is_global_layer(layer_id)
                };
                let head_dim = u16::from_le_bytes([d[2], d[3]]);
                if !is_generic_global {
                    let exp_head_dim = if exp_global {
                        geom.global_head_dim
                    } else {
                        geom.local_head_dim
                    } as u16;
                    if head_dim != exp_head_dim {
                        return Err(MindfallError::Validation(format!(
                            "MongrelKV layer {layer_id} head_dim ({head_dim}) does not match expected {exp_head_dim}"
                        )));
                    }
                } else if head_dim == 0 {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV generic_global layer {layer_id} head_dim must be >= 1"
                    )));
                }
                let is_global_byte = d[4];
                if is_global_byte > 1 {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV invalid is_global byte {is_global_byte}"
                    )));
                }
                if (is_global_byte == 1) != exp_global {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV layer {layer_id} is_global={} does not match expected {exp_global}",
                        is_global_byte == 1
                    )));
                }
                if d[5] != 0 {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV non-zero reserved descriptor byte 0x{:02x}",
                        d[5]
                    )));
                }
                let k_len = u32::from_le_bytes([d[6], d[7], d[8], d[9]]) as usize;
                let v_len = u32::from_le_bytes([d[10], d[11], d[12], d[13]]) as usize;
                let ks_len = u32::from_le_bytes([d[14], d[15], d[16], d[17]]) as usize;
                let vs_len = u32::from_le_bytes([d[18], d[19], d[20], d[21]]) as usize;
                let (exp_data_len, exp_scales_len) =
                    expected_layer_lengths(quant, n_tokens, n_kv_heads, head_dim)?;
                let is_mla = scope.is_k_only_mla();
                let exp_v_data_len = if is_mla { 0 } else { exp_data_len };
                let exp_v_scales_len = if is_mla { 0 } else { exp_scales_len };
                if k_len != exp_data_len || v_len != exp_v_data_len {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV layer {layer_id} k/v byte length ({k_len}/{v_len}) != expected {exp_data_len}/{exp_v_data_len}"
                    )));
                }
                if ks_len != exp_scales_len || vs_len != exp_v_scales_len {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV layer {layer_id} k/v scale byte length ({ks_len}/{vs_len}) != expected {exp_scales_len}/{exp_v_scales_len}"
                    )));
                }
                pos = desc_end;
                let k_slice = take_slice(&mut pos, k_len, "k_data")?;
                let v_slice = take_slice(&mut pos, v_len, "v_data")?;
                let ks_slice = take_slice(&mut pos, ks_len, "k_scales_f16")?;
                let vs_slice = take_slice(&mut pos, vs_len, "v_scales_f16")?;
                if check_finite {
                    match quant {
                        KvQuantKind::Bf16 => {
                            validate_bf16_slice_finite(k_slice, "k_data")?;
                            if !is_mla {
                                validate_bf16_slice_finite(v_slice, "v_data")?;
                            }
                        }
                        KvQuantKind::Int8Group32 | KvQuantKind::Int4Group32 => {
                            validate_f16_scales_finite(ks_slice, "k_scales_f16")?;
                            if !is_mla {
                                validate_f16_scales_finite(vs_slice, "v_scales_f16")?;
                            }
                        }
                    }
                }
                layer_quants.push((layer_id, quant));
                layer_head_dims.push(head_dim);
            }
            if pos != bytes.len() {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV trailing bytes after payload: {} unexpected byte(s)",
                    bytes.len() - pos
                )));
            }
            Ok(MongrelKvMetadata {
                version,
                is_mixed_v2: false,
                scope,
                quant,
                group_size,
                n_tokens,
                n_kv_heads,
                n_layers,
                layer_quants,
                layer_head_dims,
            })
        }
        MONGREL_KV_VERSION_V2 => {
            if quant_byte != MONGREL_KV_QUANT_MIXED_V2 {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV v2 header quant_id (0x{quant_byte:02x}) must be 0x{MONGREL_KV_QUANT_MIXED_V2:02x}"
                )));
            }
            if group_size != 0 {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV v2 header group_size ({group_size}) must be 0"
                )));
            }
            let mut pos = MONGREL_KV_HEADER_BYTES;
            let mut layer_quants = Vec::with_capacity(n_layers);
            let mut layer_head_dims = Vec::with_capacity(n_layers);
            let mut prev_lid: Option<u16> = None;
            for idx in 0..n_layers {
                let desc_end = pos
                    .checked_add(MONGREL_KV_V2_LAYER_DESC_BYTES)
                    .ok_or_else(|| MindfallError::Validation("MongrelKV v2 offset overflow".into()))?;
                if desc_end > bytes.len() {
                    return Err(MindfallError::Validation(
                        "MongrelKV v2 truncated layer descriptor".into(),
                    ));
                }
                let d = &bytes[pos..desc_end];
                let layer_id = u16::from_le_bytes([d[0], d[1]]);
                if is_generic_global {
                    if let Some(prev) = prev_lid {
                        if layer_id <= prev {
                            return Err(MindfallError::Validation(format!(
                                "MongrelKV v2 generic_global layer[{idx}] id ({layer_id}) must be strictly greater than previous ({prev})"
                            )));
                        }
                    }
                    prev_lid = Some(layer_id);
                } else {
                    let exp_id = *expected_layers.get(idx).ok_or_else(|| {
                        MindfallError::Validation(format!(
                            "MongrelKV v2 layer index {idx} out of bounds for scope {}",
                            scope.as_str()
                        ))
                    })?;
                    if layer_id != exp_id {
                        return Err(MindfallError::Validation(format!(
                            "MongrelKV v2 layer[{idx}] id ({layer_id}) does not match expected {exp_id} for scope {}",
                            scope.as_str()
                        )));
                    }
                }
                let exp_global = if is_generic_global {
                    true
                } else {
                    MongrelKvScope::is_global_layer(layer_id)
                };
                let head_dim = u16::from_le_bytes([d[2], d[3]]);
                if !is_generic_global {
                    let exp_head_dim = if exp_global {
                        geom.global_head_dim
                    } else {
                        geom.local_head_dim
                    } as u16;
                    if head_dim != exp_head_dim {
                        return Err(MindfallError::Validation(format!(
                            "MongrelKV v2 layer {layer_id} head_dim ({head_dim}) does not match expected {exp_head_dim}"
                        )));
                    }
                } else if head_dim == 0 {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV v2 generic_global layer {layer_id} head_dim must be >= 1"
                    )));
                }
                let lq = KvQuantKind::from_v2_u8(d[4]).ok_or_else(|| {
                    MindfallError::Validation(format!(
                        "MongrelKV v2 layer {layer_id} invalid layer_quant_id {} (expected 1=bf16, 2=int8_g32, 3=int4_g32)",
                        d[4]
                    ))
                })?;
                let layer_gs = d[5];
                let exp_gs = lq.group_size() as u8;
                if layer_gs != exp_gs {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV v2 layer {layer_id} layer_group_size ({layer_gs}) != expected {exp_gs} for {}",
                        lq.as_str()
                    )));
                }
                if d[6] != 0 || d[7] != 0 {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV v2 layer {layer_id} non-zero reserved bytes (0x{:02x}, 0x{:02x})",
                        d[6], d[7]
                    )));
                }
                let k_len = u32::from_le_bytes([d[8], d[9], d[10], d[11]]) as usize;
                let v_len = u32::from_le_bytes([d[12], d[13], d[14], d[15]]) as usize;
                let ks_len = u32::from_le_bytes([d[16], d[17], d[18], d[19]]) as usize;
                let vs_len = u32::from_le_bytes([d[20], d[21], d[22], d[23]]) as usize;
                let (exp_data_len, exp_scales_len) =
                    expected_layer_lengths(lq, n_tokens, n_kv_heads, head_dim)?;
                let is_mla = scope.is_k_only_mla();
                let exp_v_data_len = if is_mla { 0 } else { exp_data_len };
                let exp_v_scales_len = if is_mla { 0 } else { exp_scales_len };
                if k_len != exp_data_len || v_len != exp_v_data_len {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV v2 layer {layer_id} ({}) k/v byte length ({k_len}/{v_len}) != expected {exp_data_len}/{exp_v_data_len}",
                        lq.as_str()
                    )));
                }
                if ks_len != exp_scales_len || vs_len != exp_v_scales_len {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV v2 layer {layer_id} ({}) k/v scale byte length ({ks_len}/{vs_len}) != expected {exp_scales_len}/{exp_v_scales_len}",
                        lq.as_str()
                    )));
                }
                pos = desc_end;
                let k_slice = take_slice(&mut pos, k_len, "k_data")?;
                let v_slice = take_slice(&mut pos, v_len, "v_data")?;
                let ks_slice = take_slice(&mut pos, ks_len, "k_scales_f16")?;
                let vs_slice = take_slice(&mut pos, vs_len, "v_scales_f16")?;
                if check_finite {
                    match lq {
                        KvQuantKind::Bf16 => {
                            validate_bf16_slice_finite(k_slice, "v2 k_data")?;
                            if !is_mla {
                                validate_bf16_slice_finite(v_slice, "v2 v_data")?;
                            }
                        }
                        KvQuantKind::Int8Group32 | KvQuantKind::Int4Group32 => {
                            validate_f16_scales_finite(ks_slice, "v2 k_scales_f16")?;
                            if !is_mla {
                                validate_f16_scales_finite(vs_slice, "v2 v_scales_f16")?;
                            }
                        }
                    }
                }
                layer_quants.push((layer_id, lq));
                layer_head_dims.push(head_dim);
            }
            if pos != bytes.len() {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV v2 trailing bytes after payload: {} unexpected byte(s)",
                    bytes.len() - pos
                )));
            }
            Ok(MongrelKvMetadata {
                version,
                is_mixed_v2: true,
                scope,
                quant: KvQuantKind::Bf16,
                group_size: 0,
                n_tokens,
                n_kv_heads,
                n_layers,
                layer_quants,
                layer_head_dims,
            })
        }
        other => Err(MindfallError::Validation(format!(
            "unsupported MongrelKV version {other} (expected {MONGREL_KV_VERSION} or {MONGREL_KV_VERSION_V2})"
        ))),
    }
}

/// Zero-copy borrowed view of one layer inside a validated `MongrelKV` v2 binary payload.
struct MongrelKvV2LayerView<'a> {
    layer_id: u16,
    head_dim: u16,
    quant: KvQuantKind,
    k_data: &'a [u8],
    v_data: &'a [u8],
    k_scales_f16: &'a [u8],
    v_scales_f16: &'a [u8],
}

/// Zero-copy borrowed view of a validated `MongrelKV` v2 binary payload.
struct MongrelKvV2WireView<'a> {
    scope: MongrelKvScope,
    n_kv_heads: u16,
    n_tokens: u32,
    layers: Vec<MongrelKvV2LayerView<'a>>,
}

/// Per-token `(data_bytes, scale_bytes)` stride for one K or V tensor in wire format.
fn expected_tok_wire_strides(
    quant: KvQuantKind,
    n_kv_heads: u16,
    head_dim: u16,
) -> Result<(usize, usize)> {
    let heads = n_kv_heads as usize;
    let hd = head_dim as usize;
    if heads == 0 || hd == 0 {
        return Err(MindfallError::Validation(
            "MongrelKV per-token stride requires positive n_kv_heads and head_dim".into(),
        ));
    }
    let elems = heads.checked_mul(hd).ok_or_else(|| {
        MindfallError::Validation("MongrelKV per-token element count overflow".into())
    })?;
    match quant {
        KvQuantKind::Bf16 => {
            let data = elems.checked_mul(2).ok_or_else(|| {
                MindfallError::Validation("MongrelKV bf16 per-token stride overflow".into())
            })?;
            Ok((data, 0))
        }
        KvQuantKind::Int8Group32 | KvQuantKind::Int4Group32 => {
            if !hd.is_multiple_of(32) {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV {} head_dim ({hd}) must be divisible by group_size=32",
                    quant.as_str()
                )));
            }
            let groups = elems / 32;
            let scales = groups.checked_mul(2).ok_or_else(|| {
                MindfallError::Validation("MongrelKV scale per-token stride overflow".into())
            })?;
            let data = if quant == KvQuantKind::Int8Group32 {
                elems
            } else {
                elems / 2
            };
            Ok((data, scales))
        }
    }
}

/// Parse and strictly validate a `MongrelKV` v2 payload into zero-copy borrowed layer slices.
fn parse_mongrel_kv_v2_wire_view(bytes: &[u8]) -> Result<MongrelKvV2WireView<'_>> {
    let max_blob = resolve_max_mongrel_kv_blob_bytes()?;
    if bytes.len() > max_blob {
        return Err(MindfallError::Validation(format!(
            "MongrelKV blob length {} exceeds limit {max_blob} (set MONGRELKV_MAX_BLOB_BYTES to override)",
            bytes.len()
        )));
    }
    if bytes.len() < MONGREL_KV_HEADER_BYTES {
        return Err(MindfallError::Validation(format!(
            "MongrelKV blob truncated: {} bytes < {MONGREL_KV_HEADER_BYTES}-byte header",
            bytes.len()
        )));
    }
    if &bytes[0..4] != MONGREL_KV_MAGIC {
        return Err(MindfallError::Validation(
            "MongrelKV magic mismatch (expected 'MongrelKV')".into(),
        ));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != MONGREL_KV_VERSION_V2 {
        return Err(MindfallError::Validation(format!(
            "expected MongrelKV v2 payload, got version {version}"
        )));
    }
    let scope = scope_from_wire_id(bytes[6])?;
    let quant_byte = bytes[7];
    if quant_byte != MONGREL_KV_QUANT_MIXED_V2 {
        return Err(MindfallError::Validation(format!(
            "MongrelKV v2 header quant_id (0x{quant_byte:02x}) must be 0x{MONGREL_KV_QUANT_MIXED_V2:02x}"
        )));
    }
    let group_size = u16::from_le_bytes([bytes[8], bytes[9]]);
    if group_size != 0 {
        return Err(MindfallError::Validation(format!(
            "MongrelKV v2 header group_size ({group_size}) must be 0"
        )));
    }
    let n_kv_heads = u16::from_le_bytes([bytes[10], bytes[11]]);
    let n_tokens = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let n_layers = u16::from_le_bytes([bytes[16], bytes[17]]) as usize;
    let flags = u16::from_le_bytes([bytes[18], bytes[19]]);
    if flags != 0 {
        return Err(MindfallError::Validation(format!(
            "unsupported non-zero MongrelKV flags 0x{flags:04x}"
        )));
    }
    if n_tokens == 0 {
        return Err(MindfallError::Validation(
            "MongrelKV n_tokens must be >= 1".into(),
        ));
    }
    let is_generic_global = scope.is_dynamic_layer_set();
    let geom = BoltKvGeometry::nemotron_bolt_e4b();
    if is_generic_global {
        if n_kv_heads == 0 {
            return Err(MindfallError::Validation(
                "MongrelKV v2 generic_global n_kv_heads must be >= 1".into(),
            ));
        }
    } else if n_kv_heads as usize != geom.local_nkv || n_kv_heads as usize != geom.global_nkv {
        return Err(MindfallError::Validation(format!(
            "MongrelKV n_kv_heads ({n_kv_heads}) does not match Bolt E4B ({})",
            geom.local_nkv
        )));
    }
    let expected_layers = scope.layer_ids();
    if is_generic_global {
        if n_layers == 0 || n_layers > MKKV_MAX_GENERIC_LAYERS {
            return Err(MindfallError::Validation(format!(
                "MongrelKV v2 generic_global header n_layers ({n_layers}) must be in 1..={MKKV_MAX_GENERIC_LAYERS}"
            )));
        }
    } else if n_layers != expected_layers.len() {
        return Err(MindfallError::Validation(format!(
            "MongrelKV header n_layers ({n_layers}) != expected {} for scope {}",
            expected_layers.len(),
            scope.as_str()
        )));
    }

    let take_slice = |cursor: &mut usize, len: usize, label: &str| -> Result<&[u8]> {
        let start = *cursor;
        let end = start.checked_add(len).ok_or_else(|| {
            MindfallError::Validation("MongrelKV v2 slice offset overflow".into())
        })?;
        if end > bytes.len() {
            return Err(MindfallError::Validation(format!(
                "MongrelKV v2 truncated {label}: need {len} bytes at offset {start}"
            )));
        }
        *cursor = end;
        Ok(&bytes[start..end])
    };

    let mut pos = MONGREL_KV_HEADER_BYTES;
    let mut layers = Vec::with_capacity(n_layers);
    let mut prev_lid: Option<u16> = None;
    for idx in 0..n_layers {
        let desc_end = pos
            .checked_add(MONGREL_KV_V2_LAYER_DESC_BYTES)
            .ok_or_else(|| MindfallError::Validation("MongrelKV v2 offset overflow".into()))?;
        if desc_end > bytes.len() {
            return Err(MindfallError::Validation(
                "MongrelKV v2 truncated layer descriptor".into(),
            ));
        }
        let d = &bytes[pos..desc_end];
        let layer_id = u16::from_le_bytes([d[0], d[1]]);
        if is_generic_global {
            if let Some(prev) = prev_lid {
                if layer_id <= prev {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV v2 generic_global layer[{idx}] id ({layer_id}) must be strictly greater than previous ({prev})"
                    )));
                }
            }
            prev_lid = Some(layer_id);
        } else {
            let exp_id = *expected_layers.get(idx).ok_or_else(|| {
                MindfallError::Validation(format!(
                    "MongrelKV v2 layer index {idx} out of bounds for scope {}",
                    scope.as_str()
                ))
            })?;
            if layer_id != exp_id {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV v2 layer[{idx}] id ({layer_id}) does not match expected {exp_id} for scope {}",
                    scope.as_str()
                )));
            }
        }
        let exp_global = if is_generic_global {
            true
        } else {
            MongrelKvScope::is_global_layer(layer_id)
        };
        let head_dim = u16::from_le_bytes([d[2], d[3]]);
        if !is_generic_global {
            let exp_head_dim = if exp_global {
                geom.global_head_dim
            } else {
                geom.local_head_dim
            } as u16;
            if head_dim != exp_head_dim {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV v2 layer {layer_id} head_dim ({head_dim}) does not match expected {exp_head_dim}"
                )));
            }
        } else if head_dim == 0 {
            return Err(MindfallError::Validation(format!(
                "MongrelKV v2 generic_global layer {layer_id} head_dim must be >= 1"
            )));
        }
        let lq = KvQuantKind::from_v2_u8(d[4]).ok_or_else(|| {
            MindfallError::Validation(format!(
                "MongrelKV v2 layer {layer_id} invalid layer_quant_id {}",
                d[4]
            ))
        })?;
        if d[5] != lq.group_size() as u8 || d[6] != 0 || d[7] != 0 {
            return Err(MindfallError::Validation(format!(
                "MongrelKV v2 layer {layer_id} invalid descriptor metadata"
            )));
        }
        let k_len = u32::from_le_bytes([d[8], d[9], d[10], d[11]]) as usize;
        let v_len = u32::from_le_bytes([d[12], d[13], d[14], d[15]]) as usize;
        let ks_len = u32::from_le_bytes([d[16], d[17], d[18], d[19]]) as usize;
        let vs_len = u32::from_le_bytes([d[20], d[21], d[22], d[23]]) as usize;
        let (exp_data_len, exp_scales_len) =
            expected_layer_lengths(lq, n_tokens, n_kv_heads, head_dim)?;
        let is_mla = scope.is_k_only_mla();
        let exp_v_data_len = if is_mla { 0 } else { exp_data_len };
        let exp_v_scales_len = if is_mla { 0 } else { exp_scales_len };
        if k_len != exp_data_len
            || v_len != exp_v_data_len
            || ks_len != exp_scales_len
            || vs_len != exp_v_scales_len
        {
            return Err(MindfallError::Validation(format!(
                "MongrelKV v2 layer {layer_id} byte length mismatch against expected ({exp_data_len}/{exp_v_data_len}/{exp_scales_len}/{exp_v_scales_len})"
            )));
        }
        pos = desc_end;
        let k_data = take_slice(&mut pos, k_len, "k_data")?;
        let v_data = take_slice(&mut pos, v_len, "v_data")?;
        let k_scales_f16 = take_slice(&mut pos, ks_len, "k_scales_f16")?;
        let v_scales_f16 = take_slice(&mut pos, vs_len, "v_scales_f16")?;
        layers.push(MongrelKvV2LayerView {
            layer_id,
            head_dim,
            quant: lq,
            k_data,
            v_data,
            k_scales_f16,
            v_scales_f16,
        });
    }
    if pos != bytes.len() {
        return Err(MindfallError::Validation(format!(
            "MongrelKV v2 trailing bytes after payload: {} unexpected byte(s)",
            bytes.len() - pos
        )));
    }
    Ok(MongrelKvV2WireView {
        scope,
        n_kv_heads,
        n_tokens,
        layers,
    })
}

/// Stream one page's retained `[strip_tokens..n_tokens)` K wire payload into pre-sized
/// `(dst_k_data, dst_k_scales)` output slices, copying non-rotary K groups verbatim
/// (75% of K on Bolt) and dequantizing/rotating/requantizing ONLY rotary groups when
/// `delta_pos != 0 && rope_dim > 0`.
#[allow(clippy::too_many_arguments)]
fn write_rebased_k_wire_into(
    src_k_data: &[u8],
    src_k_scales: &[u8],
    strip_tokens: u32,
    n_tokens: u32,
    n_kv_heads: u16,
    head_dim: u16,
    quant: KvQuantKind,
    delta_pos: i128,
    rope_dim: usize,
    rope_base: f64,
    dst_k_data: &mut [u8],
    dst_k_scales: &mut [u8],
    head_buf: &mut [f32],
    rope_rebase_ms: &mut f64,
) -> Result<()> {
    let (tok_d, tok_s) = expected_tok_wire_strides(quant, n_kv_heads, head_dim)?;
    let strip = strip_tokens as usize;
    let total = n_tokens as usize;
    let retained_tokens = total.checked_sub(strip).ok_or_else(|| {
        MindfallError::Validation("compose_superpage strip_prefix_tokens exceeds n_tokens".into())
    })?;
    let d_start = strip * tok_d;
    let d_end = total * tok_d;
    let s_start = strip * tok_s;
    let s_end = total * tok_s;
    let src_d = &src_k_data[d_start..d_end];
    let src_s = &src_k_scales[s_start..s_end];
    if dst_k_data.len() != src_d.len() || dst_k_scales.len() != src_s.len() {
        return Err(MindfallError::Validation(
            "compose_superpage internal K wire slice length mismatch".into(),
        ));
    }

    // Copy 100% of retained K bytes verbatim first; non-rotary dimensions remain byte-identical!
    dst_k_data.copy_from_slice(src_d);
    dst_k_scales.copy_from_slice(src_s);

    match quant {
        KvQuantKind::Bf16 => validate_bf16_slice_finite(dst_k_data, "k_data")?,
        KvQuantKind::Int8Group32 | KvQuantKind::Int4Group32 => {
            validate_f16_scales_finite(dst_k_scales, "k_scales_f16")?;
        }
    }

    if delta_pos == 0 || rope_dim == 0 {
        return Ok(());
    }

    let t0 = std::time::Instant::now();
    let hd = head_dim as usize;
    let table = PartialRopeDeltaTable::new(delta_pos, hd, rope_dim, rope_base)?;
    let half = hd / 2;
    let pairs = table.cos.len();
    let total_heads = retained_tokens
        .checked_mul(n_kv_heads as usize)
        .ok_or_else(|| MindfallError::Validation("compose_superpage head count overflow".into()))?;

    match quant {
        KvQuantKind::Bf16 => {
            let head_bytes = hd * 2;
            for head_slice in dst_k_data.chunks_exact_mut(head_bytes) {
                for j in 0..pairs {
                    let i0 = j * 2;
                    let i1 = (j + half) * 2;
                    let x0 = bf16_to_f32(u16::from_le_bytes([head_slice[i0], head_slice[i0 + 1]]))
                        as f64;
                    let x1 = bf16_to_f32(u16::from_le_bytes([head_slice[i1], head_slice[i1 + 1]]))
                        as f64;
                    let y0 = (x0 * table.cos[j] - x1 * table.sin[j]) as f32;
                    let y1 = (x0 * table.sin[j] + x1 * table.cos[j]) as f32;
                    if !y0.is_finite() || !y1.is_finite() {
                        return Err(MindfallError::Validation(
                            "compose_superpage non-finite BF16 K after RoPE rebase".into(),
                        ));
                    }
                    let b0 = f32_to_bf16(y0).to_le_bytes();
                    let b1 = f32_to_bf16(y1).to_le_bytes();
                    head_slice[i0] = b0[0];
                    head_slice[i0 + 1] = b0[1];
                    head_slice[i1] = b1[0];
                    head_slice[i1 + 1] = b1[1];
                }
            }
        }
        KvQuantKind::Int8Group32 | KvQuantKind::Int4Group32 => {
            let groups_per_head = hd / 32;
            let bpg = if quant == KvQuantKind::Int8Group32 {
                32usize
            } else {
                16usize
            };
            let qmax = if quant == KvQuantKind::Int8Group32 {
                127.0f32
            } else {
                7.0f32
            };
            // Only groups intersecting [0..pairs) or [half..half+pairs) are touched.
            // On Bolt (hd=512, half=256, rope_dim=128 -> pairs=64), this is strictly
            // groups [0, 1, 8, 9] (25% of K); groups [2..7, 10..15] stay byte-identical.
            let mut rotary_groups = Vec::with_capacity(groups_per_head);
            for g in 0..groups_per_head {
                let g_lo = g * 32;
                let g_hi = g_lo + 32;
                let hits_lo = g_lo < pairs;
                let hits_hi = g_hi > half && g_lo < half + pairs;
                if hits_lo || hits_hi {
                    rotary_groups.push(g);
                }
            }
            if head_buf.len() < hd {
                return Err(MindfallError::Validation(
                    "compose_superpage internal head_buf too small".into(),
                ));
            }
            let head_d_stride = groups_per_head * bpg;
            let head_s_stride = groups_per_head * 2;
            for hi in 0..total_heads {
                let hd_data = &mut dst_k_data[hi * head_d_stride..(hi + 1) * head_d_stride];
                let hd_scales = &mut dst_k_scales[hi * head_s_stride..(hi + 1) * head_s_stride];

                // 1. Dequantize ONLY rotary groups into reusable 2 KiB head_buf.
                for &g in &rotary_groups {
                    let s_bits = u16::from_le_bytes([hd_scales[g * 2], hd_scales[g * 2 + 1]]);
                    let s = f16_to_f32(s_bits);
                    if !s.is_finite() {
                        return Err(MindfallError::Validation(
                            "compose_superpage non-finite FP16 scale in rotary K group".into(),
                        ));
                    }
                    let base = g * 32;
                    let g_data = &hd_data[g * bpg..(g + 1) * bpg];
                    if quant == KvQuantKind::Int8Group32 {
                        for k in 0..32 {
                            head_buf[base + k] = (g_data[k] as i8 as f32) * s;
                        }
                    } else {
                        for k in 0..16 {
                            let byte = g_data[k];
                            let lo = (((byte & 0x0F) << 4) as i8) >> 4;
                            let hi_nib = (byte as i8) >> 4;
                            head_buf[base + k * 2] = (lo as f32) * s;
                            head_buf[base + k * 2 + 1] = (hi_nib as f32) * s;
                        }
                    }
                }

                // 2. Apply exact FP64 split-half delta rotation to [0..pairs) <-> [half..half+pairs).
                for j in 0..pairs {
                    let x0 = head_buf[j] as f64;
                    let x1 = head_buf[j + half] as f64;
                    let y0 = (x0 * table.cos[j] - x1 * table.sin[j]) as f32;
                    let y1 = (x0 * table.sin[j] + x1 * table.cos[j]) as f32;
                    if !y0.is_finite() || !y1.is_finite() {
                        return Err(MindfallError::Validation(
                            "compose_superpage non-finite K after RoPE rebase".into(),
                        ));
                    }
                    head_buf[j] = y0;
                    head_buf[j + half] = y1;
                }

                // 3. Re-quantize ONLY rotary groups back into wire slice (bit-exact with quantize_tensor_to_mongrel_kv).
                for &g in &rotary_groups {
                    let grp = &head_buf[g * 32..(g + 1) * 32];
                    let mut amax = 0.0f32;
                    for &x in grp {
                        if !x.is_finite() {
                            return Err(MindfallError::Validation(
                                "compose_superpage non-finite K in rotary group".into(),
                            ));
                        }
                        amax = amax.max(x.abs());
                    }
                    let raw_scale = if amax > 0.0 { amax / qmax } else { 1.0 };
                    let s_bits = f32_to_f16(raw_scale);
                    let s_eff_raw = f16_to_f32(s_bits);
                    if !s_eff_raw.is_finite() {
                        return Err(MindfallError::Validation(format!(
                            "compose_superpage rotary K scale overflowed FP16 (amax={amax})"
                        )));
                    }
                    let s_le = s_bits.to_le_bytes();
                    hd_scales[g * 2] = s_le[0];
                    hd_scales[g * 2 + 1] = s_le[1];
                    let s_eff = if s_eff_raw > 0.0 { s_eff_raw } else { 1.0 };
                    let g_data = &mut hd_data[g * bpg..(g + 1) * bpg];
                    if quant == KvQuantKind::Int8Group32 {
                        for k in 0..32 {
                            let q = (grp[k] / s_eff).round_ties_even().clamp(-127.0, 127.0) as i8;
                            g_data[k] = q as u8;
                        }
                    } else {
                        for k in 0..16 {
                            let q0 = (grp[k * 2] / s_eff).round_ties_even().clamp(-8.0, 7.0) as i8;
                            let q1 =
                                (grp[k * 2 + 1] / s_eff).round_ties_even().clamp(-8.0, 7.0) as i8;
                            g_data[k] = ((q0 as u8) & 0x0F) | (((q1 as u8) & 0x0F) << 4);
                        }
                    }
                }
            }
        }
    }
    *rope_rebase_ms += t0.elapsed().as_secs_f64() * 1000.0;
    Ok(())
}

/// Per-page summary returned by `MemoryPageStore::inspect_all_pages`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageInspectionEntry {
    pub page_ref: String,
    pub ok: bool,
    pub error: Option<String>,
    pub raw_bytes: u64,
    pub latent_bytes: u64,
    #[serde(alias = "mkkv_scope")]
    pub mongrel_kv_scope: Option<String>,
    #[serde(alias = "mkkv_quant")]
    pub mongrel_kv_quant: Option<String>,
    #[serde(alias = "mkkv_tokens")]
    pub mongrel_kv_tokens: Option<u32>,
    pub layer_count: Option<usize>,
}

/// Directory-wide integrity report produced by `MemoryPageStore::inspect_all_pages`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageStoreInspectionReport {
    pub root: String,
    pub total_manifests: usize,
    pub valid_pages: usize,
    pub invalid_pages: usize,
    pub orphan_files: Vec<String>,
    pub total_raw_bytes: u64,
    pub total_latent_bytes: u64,
    pub pages: Vec<PageInspectionEntry>,
}

/// Execution transport view over one versioned logical memory page (P4.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PageTransport {
    Text,
    Literal,
    Latent,
}

/// Hard cap on `[mem:<id>]` chunk spans in a `mongrel_kv_attn_sculpt` request
/// (byte-exact match with `tripi-server` HTTP 400 validation).
pub const MAX_MONGREL_KV_ATTN_SCULPT_CHUNKS: usize = 64;
/// Maximum absolute magnitude permitted on any `mongrel_kv_attn_sculpt` float knob.
pub const MAX_MONGREL_KV_ATTN_SCULPT_BIAS_ABS: f32 = 64.0;
/// Bounds and default for `head_ramp_tokens`.
pub const MIN_MONGREL_KV_HEAD_RAMP_TOKENS: u32 = 1;
pub const MAX_MONGREL_KV_HEAD_RAMP_TOKENS: u32 = 4096;
pub const DEFAULT_MONGREL_KV_HEAD_RAMP_TOKENS: u32 = 128;
/// Bounds and default for `cite_lock_max_tokens`.
pub const MIN_MONGREL_KV_CITE_LOCK_MAX_TOKENS: u32 = 1;
pub const MAX_MONGREL_KV_CITE_LOCK_MAX_TOKENS: u32 = 512;
pub const DEFAULT_MONGREL_KV_CITE_LOCK_MAX_TOKENS: u32 = 48;
/// Maximum ASCII digit length for a `chunk_spans[*].id` or `rank0_id`.
pub const MAX_MONGREL_KV_CHUNK_ID_LEN: usize = 32;

/// Token-offset span `[start, end)` for one `[mem:<id>]` chunk inside a packed `MongrelKV` page.
/// Offsets are 0-based page-local token indices in `[0, n_doc_tokens]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MongrelKvChunkSpan {
    pub id: String,
    pub start: u32,
    pub end: u32,
}

/// Validate that a chunk or rank-0 identifier is `1..=32` ASCII digits (`[0-9]+`).
pub fn validate_mongrel_kv_chunk_id(id: &str) -> Result<()> {
    if id.is_empty()
        || id.len() > MAX_MONGREL_KV_CHUNK_ID_LEN
        || !id.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(MindfallError::Validation(format!(
            "invalid MongrelKV chunk id '{id}': must be 1..={MAX_MONGREL_KV_CHUNK_ID_LEN} ASCII digits"
        )));
    }
    Ok(())
}

/// Validate chunk spans fail-closed against `n_doc_tokens`:
/// - `len <= MAX_MONGREL_KV_ATTN_SCULPT_CHUNKS` (64)
/// - every `id` is `1..=32` ASCII digits
/// - every span satisfies `start < end <= n_doc_tokens`
/// - spans are mutually non-overlapping
pub fn validate_mongrel_kv_chunk_spans(
    spans: &[MongrelKvChunkSpan],
    n_doc_tokens: u32,
) -> Result<()> {
    if spans.len() > MAX_MONGREL_KV_ATTN_SCULPT_CHUNKS {
        return Err(MindfallError::Validation(format!(
            "too many MongrelKV chunk_spans ({} > max {MAX_MONGREL_KV_ATTN_SCULPT_CHUNKS})",
            spans.len()
        )));
    }
    let mut intervals: Vec<(u32, u32)> = Vec::with_capacity(spans.len());
    for (idx, span) in spans.iter().enumerate() {
        validate_mongrel_kv_chunk_id(&span.id)?;
        if span.start >= span.end {
            return Err(MindfallError::Validation(format!(
                "MongrelKV chunk_spans[{idx}] (id={}) has invalid range [{}, {}) (start must be < end)",
                span.id, span.start, span.end
            )));
        }
        if span.end > n_doc_tokens {
            return Err(MindfallError::Validation(format!(
                "MongrelKV chunk_spans[{idx}] (id={}) end {} exceeds n_doc_tokens {}",
                span.id, span.end, n_doc_tokens
            )));
        }
        intervals.push((span.start, span.end));
    }
    intervals.sort_unstable();
    for pair in intervals.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(MindfallError::Validation(format!(
                "overlapping MongrelKV chunk_spans: [{}, {}) overlaps [{}, {})",
                pair[0].0, pair[0].1, pair[1].0, pair[1].1
            )));
        }
    }
    Ok(())
}

/// Opt-in `MongrelKV` attention sculpting configuration (e.g. `p10b` zero-router
/// positive-only pre-citation ramp + live post-citation cite-lock + decode RoPE shift).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MongrelKvAttnSculptConfig {
    pub rank0_attn_bias: f32,
    pub rank0_head_ramp: f32,
    pub head_ramp_tokens: u32,
    pub slot0_damp: f32,
    pub other_damp: f32,
    pub cite_lock_head_ramp: f32,
    pub cite_lock_noncite_damp: f32,
    pub cite_lock_max_tokens: u32,
    pub decode_pos_shift: u32,
}

impl Default for MongrelKvAttnSculptConfig {
    fn default() -> Self {
        Self::off()
    }
}

impl MongrelKvAttnSculptConfig {
    /// Disabled / no-op attention sculpting configuration.
    pub fn off() -> Self {
        Self {
            rank0_attn_bias: 0.0,
            rank0_head_ramp: 0.0,
            head_ramp_tokens: DEFAULT_MONGREL_KV_HEAD_RAMP_TOKENS,
            slot0_damp: 0.0,
            other_damp: 0.0,
            cite_lock_head_ramp: 0.0,
            cite_lock_noncite_damp: 0.0,
            cite_lock_max_tokens: DEFAULT_MONGREL_KV_CITE_LOCK_MAX_TOKENS,
            decode_pos_shift: 0,
        }
    }

    /// Verified zero-router 9/9 `p10b` preset (positive-only pre-citation ramp,
    /// live post-citation cite-lock, and `+1024` decode RoPE position shift).
    pub fn p10b() -> Self {
        Self {
            rank0_attn_bias: 0.5,
            rank0_head_ramp: 1.2,
            head_ramp_tokens: DEFAULT_MONGREL_KV_HEAD_RAMP_TOKENS,
            slot0_damp: 0.0,
            other_damp: 0.0,
            cite_lock_head_ramp: 1.5,
            cite_lock_noncite_damp: -1.0,
            cite_lock_max_tokens: DEFAULT_MONGREL_KV_CITE_LOCK_MAX_TOKENS,
            decode_pos_shift: 1024,
        }
    }

    /// Parse a named preset (`"off"` | `"none"` -> `Ok(None)`, `"p10b"` -> `Ok(Some(Self::p10b()))`).
    pub fn from_preset(preset: &str) -> Result<Option<Self>> {
        match preset.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Ok(None),
            "p10b" => Ok(Some(Self::p10b())),
            other => Err(MindfallError::Validation(format!(
                "invalid --kv-attn-sculpt preset '{other}' (expected off or p10b)"
            ))),
        }
    }

    /// Returns `true` if any attention-sculpting bias, ramp, cite-lock, or RoPE shift is active.
    pub fn is_active(&self) -> bool {
        self.rank0_attn_bias != 0.0
            || self.rank0_head_ramp != 0.0
            || self.slot0_damp != 0.0
            || self.other_damp != 0.0
            || self.cite_lock_head_ramp != 0.0
            || self.cite_lock_noncite_damp != 0.0
            || self.decode_pos_shift > 0
    }

    /// Fail-closed validation matching `tripi-server` HTTP 400 rules.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("rank0_attn_bias", self.rank0_attn_bias),
            ("rank0_head_ramp", self.rank0_head_ramp),
            ("slot0_damp", self.slot0_damp),
            ("other_damp", self.other_damp),
            ("cite_lock_head_ramp", self.cite_lock_head_ramp),
            ("cite_lock_noncite_damp", self.cite_lock_noncite_damp),
        ] {
            if !val.is_finite() || val.abs() > MAX_MONGREL_KV_ATTN_SCULPT_BIAS_ABS {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV attn sculpt '{name}' ({val}) must be finite with |v| <= {MAX_MONGREL_KV_ATTN_SCULPT_BIAS_ABS}"
                )));
            }
        }
        if !(MIN_MONGREL_KV_HEAD_RAMP_TOKENS..=MAX_MONGREL_KV_HEAD_RAMP_TOKENS)
            .contains(&self.head_ramp_tokens)
        {
            return Err(MindfallError::Validation(format!(
                "MongrelKV attn sculpt 'head_ramp_tokens' ({}) must be in {MIN_MONGREL_KV_HEAD_RAMP_TOKENS}..={MAX_MONGREL_KV_HEAD_RAMP_TOKENS}",
                self.head_ramp_tokens
            )));
        }
        if !(MIN_MONGREL_KV_CITE_LOCK_MAX_TOKENS..=MAX_MONGREL_KV_CITE_LOCK_MAX_TOKENS)
            .contains(&self.cite_lock_max_tokens)
        {
            return Err(MindfallError::Validation(format!(
                "MongrelKV attn sculpt 'cite_lock_max_tokens' ({}) must be in {MIN_MONGREL_KV_CITE_LOCK_MAX_TOKENS}..={MAX_MONGREL_KV_CITE_LOCK_MAX_TOKENS}",
                self.cite_lock_max_tokens
            )));
        }
        Ok(())
    }
}

/// Wire-ready `mongrel_kv_attn_sculpt` JSON payload matching `tripi-server`'s exact C11 contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MongrelKvAttnSculptRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank0_id: Option<String>,
    pub rank0_attn_bias: f32,
    pub rank0_head_ramp: f32,
    pub head_ramp_tokens: u32,
    pub slot0_damp: f32,
    pub other_damp: f32,
    pub cite_lock_head_ramp: f32,
    pub cite_lock_noncite_damp: f32,
    pub cite_lock_max_tokens: u32,
    pub decode_pos_shift: u32,
    pub chunk_spans: Vec<MongrelKvChunkSpan>,
}

impl MongrelKvAttnSculptRequest {
    /// Construct and fail-closed validate a wire request from config knobs + page chunk spans.
    pub fn from_config_and_spans(
        cfg: &MongrelKvAttnSculptConfig,
        rank0_id: Option<String>,
        chunk_spans: Vec<MongrelKvChunkSpan>,
        n_doc_tokens: u32,
    ) -> Result<Self> {
        let req = Self {
            rank0_id,
            rank0_attn_bias: cfg.rank0_attn_bias,
            rank0_head_ramp: cfg.rank0_head_ramp,
            head_ramp_tokens: cfg.head_ramp_tokens,
            slot0_damp: cfg.slot0_damp,
            other_damp: cfg.other_damp,
            cite_lock_head_ramp: cfg.cite_lock_head_ramp,
            cite_lock_noncite_damp: cfg.cite_lock_noncite_damp,
            cite_lock_max_tokens: cfg.cite_lock_max_tokens,
            decode_pos_shift: cfg.decode_pos_shift,
            chunk_spans,
        };
        req.validate(n_doc_tokens)?;
        Ok(req)
    }

    /// Validate all knobs, chunk spans, and `rank0_id` bounds against `n_doc_tokens`.
    pub fn validate(&self, n_doc_tokens: u32) -> Result<()> {
        if n_doc_tokens == 0 {
            return Err(MindfallError::Validation(
                "mongrel_kv_attn_sculpt requires n_doc_tokens > 0".into(),
            ));
        }
        let cfg = MongrelKvAttnSculptConfig {
            rank0_attn_bias: self.rank0_attn_bias,
            rank0_head_ramp: self.rank0_head_ramp,
            head_ramp_tokens: self.head_ramp_tokens,
            slot0_damp: self.slot0_damp,
            other_damp: self.other_damp,
            cite_lock_head_ramp: self.cite_lock_head_ramp,
            cite_lock_noncite_damp: self.cite_lock_noncite_damp,
            cite_lock_max_tokens: self.cite_lock_max_tokens,
            decode_pos_shift: self.decode_pos_shift,
        };
        cfg.validate()?;
        validate_mongrel_kv_chunk_spans(&self.chunk_spans, n_doc_tokens)?;
        if let Some(ref r0) = self.rank0_id {
            validate_mongrel_kv_chunk_id(r0)?;
            if !self.chunk_spans.iter().any(|s| s.id == *r0) {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV attn sculpt rank0_id '{r0}' is not present in chunk_spans"
                )));
            }
        } else if self.rank0_attn_bias != 0.0 || self.rank0_head_ramp != 0.0 {
            return Err(MindfallError::Validation(
                "MongrelKV attn sculpt rank0_id is required when rank0_attn_bias or rank0_head_ramp is non-zero".into(),
            ));
        }
        Ok(())
    }

    /// Return the `[start, end)` token span of the first chunk matching `rank0_id`, if any.
    pub fn rank0_span(&self) -> Option<(u32, u32)> {
        let r0 = self.rank0_id.as_deref()?;
        self.chunk_spans
            .iter()
            .find(|s| s.id == r0)
            .map(|s| (s.start, s.end))
    }
}

/// Unconditionally enumerate every `[mem:<digits>...]` header ID present in `doc_txt`
/// (covering paired `[mem:<id> ...]...[/mem:<id>]`, plain `[mem:<id>]`, and unclosed
/// `[mem:<id> ...]` headers). Fails closed if any `[mem:` tag is malformed (non-digit/empty/
/// overlong ID, missing boundary, or unclosed `]`) so packed pages cannot smuggle omitted
/// or ambiguous constituents past authorization or invalidation.
pub fn extract_all_mem_header_ids(doc_txt: &str) -> Result<Vec<String>> {
    let bytes = doc_txt.as_bytes();
    let n = bytes.len();
    let mut ids = Vec::new();
    let mut seen = HashSet::new();
    let mut cursor = 0usize;
    while cursor < n {
        let Some(rel) = doc_txt[cursor..].find("[mem:") else {
            break;
        };
        let open_start = cursor + rel;
        let id_start = open_start + 5;
        let mut id_end = id_start;
        while id_end < n && bytes[id_end].is_ascii_digit() {
            id_end += 1;
        }
        let id_len = id_end - id_start;
        let next_b = bytes.get(id_end).copied();
        let boundary_ok = matches!(next_b, Some(b']' | b' ' | b'\t' | b'\n' | b'\r'));
        let close_bracket = if id_len > 0 && id_len <= MAX_MONGREL_KV_CHUNK_ID_LEN && boundary_ok {
            doc_txt[id_end..].find(']').map(|r| id_end + r + 1)
        } else {
            None
        };
        let Some(open_end) = close_bracket else {
            return Err(MindfallError::Authorization(format!(
                "malformed or ambiguous [mem: header at byte offset {open_start}; failing closed"
            )));
        };
        let id = &doc_txt[id_start..id_end];
        let parsed = id.parse::<i64>().map_err(|_| {
            MindfallError::Authorization(format!(
                "invalid [mem:{id}] header at byte offset {open_start}: not a 64-bit integer"
            ))
        })?;
        if parsed <= 0 {
            return Err(MindfallError::Authorization(format!(
                "invalid [mem:{id}] header at byte offset {open_start}: memory ID must be positive"
            )));
        }
        if seen.insert(id.to_string()) {
            ids.push(id.to_string());
        }
        cursor = open_end;
    }
    Ok(ids)
}

/// Extract non-overlapping `(byte_start, byte_end, id)` spans for `[mem:<id>]` blocks in `doc_txt`.
///
/// Supports paired `[mem:<digits>...]...[/mem:<digits>]`, plain `[mem:<digits>]`, AND mixed
/// documents containing both formats sequentially without dropping plain headers when paired
/// blocks are present.
pub fn extract_mem_chunk_byte_spans(doc_txt: &str) -> Vec<(usize, usize, String)> {
    let bytes = doc_txt.as_bytes();
    let n = bytes.len();
    // Collect all valid `[mem:<digits>...]` open headers in document order.
    let mut opens: Vec<(usize, usize, String, bool)> = Vec::new();
    let mut cursor = 0usize;
    while cursor < n {
        let Some(rel) = doc_txt[cursor..].find("[mem:") else {
            break;
        };
        let open_start = cursor + rel;
        let id_start = open_start + 5;
        let mut id_end = id_start;
        while id_end < n && bytes[id_end].is_ascii_digit() {
            id_end += 1;
        }
        let id_len = id_end - id_start;
        if id_len == 0 || id_len > MAX_MONGREL_KV_CHUNK_ID_LEN {
            cursor = open_start + 5;
            continue;
        }
        let next_b = bytes.get(id_end).copied();
        let boundary_ok = matches!(next_b, Some(b']' | b' ' | b'\t' | b'\n' | b'\r'));
        if !boundary_ok {
            cursor = open_start + 5;
            continue;
        }
        let Some(rel_gt) = doc_txt[id_end..].find(']') else {
            cursor = open_start + 5;
            continue;
        };
        let open_end = id_end + rel_gt + 1;
        let is_plain = bytes.get(id_end) == Some(&b']');
        opens.push((
            open_start,
            open_end,
            doc_txt[id_start..id_end].to_string(),
            is_plain,
        ));
        cursor = open_end;
    }

    let mut out = Vec::with_capacity(opens.len());
    let mut idx = 0usize;
    while idx < opens.len() {
        let (open_start, open_end, ref id, is_plain) = opens[idx];
        let next_open_start = if idx + 1 < opens.len() {
            opens[idx + 1].0
        } else {
            n
        };
        let close_tag = format!("[/mem:{id}]");
        if let Some(rel_close) = doc_txt[open_end..].find(&close_tag) {
            let block_end = open_end + rel_close + close_tag.len();
            if block_end > open_start {
                out.push((open_start, block_end, id.clone()));
            }
            // Advance past any nested/consumed headers inside this closed block.
            idx += 1;
            while idx < opens.len() && opens[idx].0 < block_end {
                idx += 1;
            }
        } else if is_plain {
            let block_end = next_open_start;
            if block_end > open_start {
                out.push((open_start, block_end, id.clone()));
            }
            idx += 1;
        } else {
            // Unclosed attributed `[mem:<id> ...]` header: span until next header or EOF.
            let block_end = next_open_start;
            if block_end > open_start {
                out.push((open_start, block_end, id.clone()));
            }
            idx += 1;
        }
    }
    out
}

/// Map `[mem:<id>]` chunks in `doc_txt` onto exact 0-based token spans `[start, end)` within
/// `0..n_doc_tokens` using per-token `(byte_start, byte_end)` offsets (`(0, 0)` special tokens
/// skipped). `doc_byte_offset` shifts byte coordinates when `doc_txt` sits inside a larger
/// rendered prompt/template string.
pub fn compute_mem_chunk_token_spans_from_offsets(
    doc_txt: &str,
    doc_byte_offset: usize,
    token_offsets: &[(usize, usize)],
    n_doc_tokens: u32,
) -> Result<Vec<MongrelKvChunkSpan>> {
    let byte_spans = extract_mem_chunk_byte_spans(doc_txt);
    if byte_spans.is_empty() || n_doc_tokens == 0 {
        return Ok(Vec::new());
    }
    let n = n_doc_tokens as usize;
    let bos_shift = if token_offsets.len() + 1 == n {
        1usize
    } else {
        0usize
    };
    if token_offsets.len() + bos_shift != n {
        return Err(MindfallError::Validation(format!(
            "token_offsets length ({}) + bos_shift ({bos_shift}) does not match n_doc_tokens ({n})",
            token_offsets.len()
        )));
    }
    let byte_to_tok = |b_pos: usize| -> usize {
        for (ti, &(st, en)) in token_offsets.iter().enumerate() {
            if st == 0 && en == 0 {
                continue;
            }
            if en > b_pos {
                return (ti + bos_shift).min(n);
            }
        }
        n
    };
    let mut spans = Vec::with_capacity(byte_spans.len());
    let mut cursor = 0usize;
    for (b_st, b_en, id) in byte_spans {
        let Some(abs_st) = doc_byte_offset.checked_add(b_st) else {
            return Err(MindfallError::Validation(
                "byte offset overflow computing chunk spans".into(),
            ));
        };
        let Some(abs_en) = doc_byte_offset.checked_add(b_en) else {
            return Err(MindfallError::Validation(
                "byte offset overflow computing chunk spans".into(),
            ));
        };
        let t_st = byte_to_tok(abs_st).min(n);
        let t_en = byte_to_tok(abs_en).clamp(t_st, n);
        let eff_st = cursor.max(t_st);
        let eff_en = eff_st.max(t_en);
        if eff_en > eff_st {
            spans.push(MongrelKvChunkSpan {
                id,
                start: eff_st as u32,
                end: eff_en as u32,
            });
            cursor = eff_en;
        }
    }
    validate_mongrel_kv_chunk_spans(&spans, n_doc_tokens)?;
    Ok(spans)
}

/// Compute exact `[mem:<id>]` chunk token spans for `doc_txt` inside `rendered_prefix` using a
/// HuggingFace `tokenizers::Tokenizer`. Fails closed if `doc_txt` is absent from `rendered_prefix`.
pub fn compute_mem_chunk_token_spans_with_tokenizer(
    tokenizer: &tokenizers::Tokenizer,
    rendered_prefix: &str,
    doc_txt: &str,
    n_doc_tokens: u32,
) -> Result<Vec<MongrelKvChunkSpan>> {
    if doc_txt.is_empty() || n_doc_tokens == 0 {
        return Ok(Vec::new());
    }
    let Some(doc_byte_offset) = rendered_prefix.find(doc_txt) else {
        return Err(MindfallError::Validation(
            "doc_txt not found in rendered_prefix while computing MongrelKV chunk spans".into(),
        ));
    };
    let encoding = tokenizer
        .encode(rendered_prefix, false)
        .map_err(|e| MindfallError::Runtime(format!("tokenizer encode failed: {e}")))?;
    compute_mem_chunk_token_spans_from_offsets(
        doc_txt,
        doc_byte_offset,
        encoding.get_offsets(),
        n_doc_tokens,
    )
}

/// Parse chunk spans JSON in either array form (`[{"id":"1","start":0,"end":100}]`) or
/// object form (`{"chunk_spans":[...],"rank0_id":"1"}`), rejecting unknown keys fail-closed.
pub fn parse_mongrel_kv_chunk_spans_json(
    raw: &str,
) -> Result<(Vec<MongrelKvChunkSpan>, Option<String>)> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct SpansEnvelope {
        chunk_spans: Vec<MongrelKvChunkSpan>,
        #[serde(default)]
        rank0_id: Option<String>,
    }

    let trimmed = raw.trim();
    if trimmed.starts_with('[') {
        let spans: Vec<MongrelKvChunkSpan> = serde_json::from_str(trimmed).map_err(|e| {
            MindfallError::Validation(format!("invalid chunk_spans JSON array: {e}"))
        })?;
        validate_mongrel_kv_chunk_spans(&spans, u32::MAX)?;
        Ok((spans, None))
    } else if trimmed.starts_with('{') {
        let env: SpansEnvelope = serde_json::from_str(trimmed).map_err(|e| {
            MindfallError::Validation(format!("invalid chunk_spans JSON object: {e}"))
        })?;
        validate_mongrel_kv_chunk_spans(&env.chunk_spans, u32::MAX)?;
        if let Some(ref r0) = env.rank0_id {
            validate_mongrel_kv_chunk_id(r0)?;
        }
        Ok((env.chunk_spans, env.rank0_id))
    } else {
        Err(MindfallError::Validation(
            "chunk_spans JSON must be an array or object".into(),
        ))
    }
}

/// Parse compact CLI chunk spans `id:start:end,id2:start2:end2` (fail-closed).
pub fn parse_mongrel_kv_chunk_spans_csv(spec: &str) -> Result<Vec<MongrelKvChunkSpan>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(MindfallError::Validation(
            "chunk_spans spec must not be empty".into(),
        ));
    }
    let mut out = Vec::new();
    for entry in trimmed.split(',') {
        let part = entry.trim();
        let fields: Vec<&str> = part.split(':').collect();
        if fields.len() != 3 {
            return Err(MindfallError::Validation(format!(
                "invalid chunk span '{part}': expected id:start:end"
            )));
        }
        let id = fields[0].trim();
        validate_mongrel_kv_chunk_id(id)?;
        let start: u32 = fields[1].trim().parse().map_err(|_| {
            MindfallError::Validation(format!("invalid chunk span start in '{part}'"))
        })?;
        let end: u32 = fields[2].trim().parse().map_err(|_| {
            MindfallError::Validation(format!("invalid chunk span end in '{part}'"))
        })?;
        if start >= end {
            return Err(MindfallError::Validation(format!(
                "invalid chunk span '{part}': start ({start}) must be < end ({end})"
            )));
        }
        out.push(MongrelKvChunkSpan {
            id: id.to_string(),
            start,
            end,
        });
    }
    validate_mongrel_kv_chunk_spans(&out, u32::MAX)?;
    Ok(out)
}

/// Versioned logical memory-page manifest uniting Text, Literal, and Latent transports (P4.3).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryPageManifest {
    pub memory_id: i64,
    pub revision_id: i64,
    pub parent_id: Option<i64>,
    pub lineage_id: i64,
    pub principal_scope: (i64, i64),
    pub policy_generation: u64,
    pub transaction_generation: u64,
    pub valid_from_ts: i64,
    pub valid_to_ts: i64,
    pub content_hash: String,
    pub source_byte_ranges: Vec<(usize, usize)>,
    pub tokenizer_fingerprint: String,
    pub token_ids: Vec<u32>,
    pub byte_token_map: Vec<(usize, usize)>,
    pub embedder_fingerprint: String,
    pub representation_kind: String,
    pub model_fingerprint: String,
    pub adapter_fingerprint: Option<String>,
    pub layer_set: Vec<u16>,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub quantization: String,
    pub position_contract: String,
    pub payload_reference: String,
    pub checksum: String,
    /// Optional `HMAC-SHA256` authenticating all manifest scope, policy, validity,
    /// fingerprint, and integrity fields (closing Codex R14 P1 #1 when keyed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_hmac_hex: Option<String>,
    /// Composite manifest schema version. `None` for pre-existing Bolt pages, `Some(2)` for
    /// composite hybrid pages. Skipped when absent so frozen Bolt HMAC bytes are unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_schema: Option<u32>,
    /// Ordered constituent revisions bound by a schema-2 composite page.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ordered_revisions: Vec<OrderedRevision>,
    /// SHA-256 of the prefix token IDs encoded as little-endian `u32`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_token_sha256: Option<String>,
    /// Prefix token count captured in the page.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_pos: Option<u32>,
    /// Served `tmax` the page was captured against.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tmax: Option<u32>,
    /// Must be `Some(false)` / `None`; a thinking-on page fails closed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    /// Census-recorded evidence/question separator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub separator: Option<String>,
    /// Owning family label (`cascade` / `qwen4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    /// Audit-only SHA-256 of the continuation question.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub question_sha256: Option<String>,
    /// SHA-256 of the capture system prompt, or of the empty string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt_sha256: Option<String>,
    /// Optional explicit `[mem:<id>]` chunk token spans within a packed `MongrelKV` page.
    /// Skipped when empty so frozen Bolt manifest canonical bytes / HMAC are unchanged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chunk_spans: Vec<MongrelKvChunkSpan>,
    /// Optional retrieval rank-0 chunk ID within `chunk_spans` for attention sculpting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank0_chunk_id: Option<String>,
    /// True when the page originates from a raw `.lat` blob whose chunk token layout is unknown
    /// (for example CLI `--kv-page` / `--bench-kv-turn` without explicit `--kv-chunk-spans`).
    /// Skipped when false so frozen Bolt manifest canonical bytes / HMAC are unchanged.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub chunk_layout_unknown: bool,
    /// Optional explicit immutable list of constituent memory IDs encoded inside a packed
    /// `MongrelKV` page (independent of optional sculpting `chunk_spans`).
    /// Skipped when empty so frozen Bolt manifest canonical bytes / HMAC are unchanged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constituent_memory_ids: Vec<i64>,
    /// Optional original capture position (`P_i`) of the first retained token in this page
    /// (for pages whose leading BOS/system/framing prefix of length `P_i` was stripped).
    /// `None` / `Some(0)` means retained token 0 was captured at position 0.
    /// Skipped when absent so frozen Bolt manifest canonical bytes / HMAC are unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub captured_token_origin: Option<u32>,
    /// Canonical 64-hex SHA-256 media digest bound to an `MHSP v3` multimodal page.
    /// Skipped when absent so frozen Bolt/text manifest canonical bytes and HMACs are unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_digest: Option<String>,
    /// Canvas M-RoPE continuation delta bound to an `MHSP v3` multimodal page.
    /// Skipped when absent so frozen Bolt/text manifest canonical bytes and HMACs are unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mrope_delta: Option<i32>,
    /// Canvas M-RoPE dimension sections `[t, h, w]` bound to an `MHSP v3` multimodal page.
    /// Skipped when absent so frozen Bolt/text manifest canonical bytes and HMACs are unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mrope_sec: Option<[u16; 3]>,
    /// Next visual item index (`0..=16`) encoded in an `MHSP v3` multimodal page.
    /// Skipped when absent so frozen Bolt/text manifest canonical bytes and HMACs are unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_image_idx: Option<u8>,
    /// Full 64-hex SHA-256 fingerprint of the multimodal projector GGUF (`mmproj`).
    /// Skipped when absent so frozen Bolt/text manifest canonical bytes and HMACs are unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj_fingerprint: Option<String>,
}

impl MemoryPageManifest {
    fn canonical_signing_bytes(&self) -> Result<Vec<u8>> {
        let mut unsigned = self.clone();
        unsigned.manifest_hmac_hex = None;
        Ok(serde_json::to_vec(&unsigned)?)
    }

    /// Compute and attach `manifest_hmac_hex` covering all manifest fields.
    pub fn sign_hmac(&mut self, key: &[u8]) -> Result<()> {
        if key.is_empty() {
            return Err(MindfallError::Validation(
                "manifest HMAC key must not be empty".into(),
            ));
        }
        let msg = self.canonical_signing_bytes()?;
        self.manifest_hmac_hex = Some(hmac_sha256_hex(key, &msg));
        Ok(())
    }

    /// Verify `manifest_hmac_hex` in constant time; fails closed if missing or invalid.
    pub fn verify_hmac(&self, key: &[u8]) -> Result<()> {
        if key.is_empty() {
            return Err(MindfallError::Validation(
                "manifest HMAC key must not be empty".into(),
            ));
        }
        let Some(ref tag) = self.manifest_hmac_hex else {
            return Err(MindfallError::Authorization(format!(
                "page {} missing required manifest_hmac_hex signature",
                self.payload_reference
            )));
        };
        let msg = self.canonical_signing_bytes()?;
        let expected = hmac_sha256_hex(key, &msg);
        if !constant_time_eq(tag.as_bytes(), expected.as_bytes()) {
            return Err(MindfallError::Authorization(format!(
                "page {} manifest HMAC-SHA256 authentication failed",
                self.payload_reference
            )));
        }
        Ok(())
    }

    /// Fail closed unless `layer_set` matches the exact sorted layer IDs for `scope`.
    pub fn validate_mongrel_kv_scope(&self, scope: MongrelKvScope) -> Result<()> {
        if scope.is_dynamic_layer_set() {
            if self.layer_set.is_empty()
                || self.layer_set.len() > MKKV_MAX_GENERIC_LAYERS
                || !self.layer_set.windows(2).all(|w| w[1] > w[0])
            {
                return Err(MindfallError::Validation(format!(
                    "page {} layer_set {:?} is invalid for MongrelKvScope::{} (expected 1..={MKKV_MAX_GENERIC_LAYERS} strictly ascending layer IDs)",
                    self.payload_reference,
                    self.layer_set,
                    scope.as_str()
                )));
            }
            return Ok(());
        }
        let expected = scope.layer_ids();
        if self.layer_set.as_slice() != expected {
            return Err(MindfallError::Validation(format!(
                "page {} layer_set {:?} does not match MongrelKvScope::{} ({:?})",
                self.payload_reference,
                self.layer_set,
                scope.as_str(),
                expected
            )));
        }
        Ok(())
    }

    /// Resolve the complete, deduplicated list of constituent memory IDs bound by this
    /// manifest, any explicit or resolved `chunk_spans`, and any extra `[mem:<id>]` tag IDs.
    /// Fails closed on any non-positive or non-i64 chunk ID so packed pages cannot smuggle
    /// unvalidated subordinate memories past authorization or invalidation.
    pub fn resolve_constituent_memory_ids(
        &self,
        resolved_chunk_spans: &[MongrelKvChunkSpan],
        extra_tag_ids: &[String],
    ) -> Result<Vec<i64>> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        if self.memory_id > 0 && seen.insert(self.memory_id) {
            out.push(self.memory_id);
        }
        for &cid in &self.constituent_memory_ids {
            if cid <= 0 {
                return Err(MindfallError::Validation(format!(
                    "KV page {} has non-positive constituent_memory_id={cid}",
                    self.payload_reference
                )));
            }
            if seen.insert(cid) {
                out.push(cid);
            }
        }
        let mut parse_and_push = |raw_id: &str, label: &str| -> Result<()> {
            let cid = raw_id.parse::<i64>().map_err(|_| {
                MindfallError::Authorization(format!(
                    "KV page {} {label} id '{raw_id}' is not a valid positive 64-bit memory ID",
                    self.payload_reference
                ))
            })?;
            if cid <= 0 {
                return Err(MindfallError::Authorization(format!(
                    "KV page {} {label} id '{raw_id}' must be a positive memory ID",
                    self.payload_reference
                )));
            }
            if seen.insert(cid) {
                out.push(cid);
            }
            Ok(())
        };
        for sp in &self.chunk_spans {
            parse_and_push(&sp.id, "chunk_span")?;
        }
        for sp in resolved_chunk_spans {
            parse_and_push(&sp.id, "resolved_chunk_span")?;
        }
        for tid in extra_tag_ids {
            parse_and_push(tid, "raw_mem_tag")?;
        }
        Ok(out)
    }
}

/// Immutable payload bundle associated with a `MemoryPageManifest` (P4.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagePayload {
    pub raw_bytes: Vec<u8>,
    pub latent_blob: Option<Vec<u8>>,
}

struct PageStoreLockGuard(fs::File);

impl Drop for PageStoreLockGuard {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

/// Exact IEEE-754 BF16 -> FP32 widening.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Exact IEEE-754 FP32 -> BF16 round-to-nearest-even narrowing (preserving NaN).
pub fn f32_to_bf16(val: f32) -> u16 {
    let u = val.to_bits();
    if val.is_nan() {
        return ((u >> 16) as u16) | 0x0040;
    }
    let rounding_bias = 0x7FFFu32.wrapping_add((u >> 16) & 1);
    (u.wrapping_add(rounding_bias) >> 16) as u16
}

/// Exact IEEE-754 binary16 (FP16) -> FP32 widening.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 0u32;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e += 1;
            }
            f &= 0x03FF;
            sign | ((127 - 15 + 1 - e) << 23) | (f << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Exact IEEE-754 FP32 -> binary16 (FP16) round-to-nearest-even narrowing.
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 31) as u16) << 15;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return if frac != 0 {
            sign | 0x7E00
        } else {
            sign | 0x7C00
        };
    }
    let unb = exp - 127 + 15;
    if unb >= 0x1F {
        return sign | 0x7C00;
    }
    if unb <= 0 {
        if unb < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - unb) as u32;
        let half_lsb = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let mut out = mant >> shift;
        let rem = mant & rem_mask;
        if rem > half_lsb || (rem == half_lsb && (out & 1) == 1) {
            out += 1;
        }
        return sign | (out as u16);
    }
    let mut h_exp = unb as u16;
    let mut h_frac = (frac >> 13) as u16;
    let rem = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) == 1) {
        h_frac += 1;
        if h_frac == 0x0400 {
            h_frac = 0;
            h_exp += 1;
            if h_exp >= 0x1F {
                return sign | 0x7C00;
            }
        }
    }
    sign | (h_exp << 10) | h_frac
}

/// Pack a contiguous FP32 tensor into canonical `MongrelKV` v1 `(data, scales_f16)` bytes,
/// matching Python `pack_quantized_tensor` bit-for-bit.
pub fn quantize_tensor_to_mongrel_kv(
    values: &[f32],
    quant: KvQuantKind,
) -> Result<(Vec<u8>, Vec<u8>)> {
    match quant {
        KvQuantKind::Bf16 => {
            let cap = values.len().checked_mul(2).ok_or_else(|| {
                MindfallError::Validation("MongrelKV bf16 byte length overflow".into())
            })?;
            let mut data = Vec::with_capacity(cap);
            for &v in values {
                data.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            Ok((data, Vec::new()))
        }
        KvQuantKind::Int8Group32 | KvQuantKind::Int4Group32 => {
            if !values.len().is_multiple_of(32) {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV {} element count {} must be divisible by group_size=32",
                    quant.as_str(),
                    values.len()
                )));
            }
            let qmax = if quant == KvQuantKind::Int8Group32 {
                127.0f32
            } else {
                7.0f32
            };
            let n_groups = values.len() / 32;
            let data_cap = if quant == KvQuantKind::Int8Group32 {
                values.len()
            } else {
                values.len() / 2
            };
            let mut data = Vec::with_capacity(data_cap);
            let mut scales = Vec::with_capacity(n_groups * 2);
            for grp in values.as_chunks::<32>().0 {
                let mut amax = 0.0f32;
                for &x in grp {
                    if !x.is_finite() {
                        return Err(MindfallError::Validation(
                            "MongrelKV quantization input contains non-finite value".into(),
                        ));
                    }
                    amax = amax.max(x.abs());
                }
                let raw_scale = if amax > 0.0 { amax / qmax } else { 1.0 };
                let s_bits = f32_to_f16(raw_scale);
                let s_eff_raw = f16_to_f32(s_bits);
                if !s_eff_raw.is_finite() {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV quantization scale overflowed FP16 (amax={amax})"
                    )));
                }
                scales.extend_from_slice(&s_bits.to_le_bytes());
                let s_eff = if s_eff_raw > 0.0 { s_eff_raw } else { 1.0 };
                if quant == KvQuantKind::Int8Group32 {
                    for &x in grp {
                        let q = (x / s_eff).round_ties_even().clamp(-127.0, 127.0) as i8;
                        data.push(q as u8);
                    }
                } else {
                    for pair in grp.as_chunks::<2>().0 {
                        let q0 = (pair[0] / s_eff).round_ties_even().clamp(-8.0, 7.0) as i8;
                        let q1 = (pair[1] / s_eff).round_ties_even().clamp(-8.0, 7.0) as i8;
                        let packed = ((q0 as u8) & 0x0F) | (((q1 as u8) & 0x0F) << 4);
                        data.push(packed);
                    }
                }
            }
            Ok((data, scales))
        }
    }
}

/// Scalar reference implementation for `MongrelKV` v1/v2 tensor dequantization.
#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
pub(crate) fn dequantize_mongrel_kv_tensor_to_f32_scalar(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    n_elements: usize,
) -> Result<Vec<f32>> {
    match quant {
        KvQuantKind::Bf16 => {
            let exp_bytes = n_elements
                .checked_mul(2)
                .ok_or_else(|| MindfallError::Validation("MongrelKV bf16 size overflow".into()))?;
            if data.len() != exp_bytes || !scales_f16.is_empty() {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV bf16 buffer length mismatch (data={}, scales={}, expected {exp_bytes}/0)",
                    data.len(),
                    scales_f16.len(),
                )));
            }
            let mut out = vec![0.0f32; n_elements];
            for (dst, c) in out.iter_mut().zip(data.as_chunks::<2>().0.iter()) {
                *dst = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
            Ok(out)
        }
        KvQuantKind::Int8Group32 => {
            if !n_elements.is_multiple_of(32) {
                return Err(MindfallError::Validation(
                    "MongrelKV int8_g32 n_elements must be divisible by 32".into(),
                ));
            }
            let n_groups = n_elements / 32;
            if data.len() != n_elements || scales_f16.len() != n_groups * 2 {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV int8_g32 buffer length mismatch (data={}, scales={}, expected {}/{})",
                    data.len(),
                    scales_f16.len(),
                    n_elements,
                    n_groups * 2
                )));
            }
            let mut out = vec![0.0f32; n_elements];
            for ((grp, sb), dst) in data
                .as_chunks::<32>()
                .0
                .iter()
                .zip(scales_f16.as_chunks::<2>().0.iter())
                .zip(out.as_chunks_mut::<32>().0.iter_mut())
            {
                let s_bits = u16::from_le_bytes([sb[0], sb[1]]);
                if (s_bits & 0x7C00) == 0x7C00 {
                    return Err(MindfallError::Validation(
                        "MongrelKV scales contain non-finite FP16 value".into(),
                    ));
                }
                let scale = f16_to_f32(s_bits);
                for (o, &b) in dst.iter_mut().zip(grp.iter()) {
                    *o = (b as i8 as f32) * scale;
                }
            }
            Ok(out)
        }
        KvQuantKind::Int4Group32 => {
            if !n_elements.is_multiple_of(32) {
                return Err(MindfallError::Validation(
                    "MongrelKV int4_g32 n_elements must be divisible by 32".into(),
                ));
            }
            let n_groups = n_elements / 32;
            if data.len() != n_elements / 2 || scales_f16.len() != n_groups * 2 {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV int4_g32 buffer length mismatch (data={}, scales={}, expected {}/{})",
                    data.len(),
                    scales_f16.len(),
                    n_elements / 2,
                    n_groups * 2
                )));
            }
            let mut out = vec![0.0f32; n_elements];
            for ((grp, sb), dst) in data
                .as_chunks::<16>()
                .0
                .iter()
                .zip(scales_f16.as_chunks::<2>().0.iter())
                .zip(out.as_chunks_mut::<32>().0.iter_mut())
            {
                let s_bits = u16::from_le_bytes([sb[0], sb[1]]);
                if (s_bits & 0x7C00) == 0x7C00 {
                    return Err(MindfallError::Validation(
                        "MongrelKV scales contain non-finite FP16 value".into(),
                    ));
                }
                let scale = f16_to_f32(s_bits);
                for (pair_out, &packed) in dst.as_chunks_mut::<2>().0.iter_mut().zip(grp.iter()) {
                    let lo = ((packed as i8) << 4) >> 4;
                    let hi = (packed as i8) >> 4;
                    pair_out[0] = (lo as f32) * scale;
                    pair_out[1] = (hi as f32) * scale;
                }
            }
            Ok(out)
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn dequantize_mongrel_kv_bf16_neon(data: &[u8], n_elements: usize) -> Vec<f32> {
    use std::arch::aarch64::*;
    let mut out = Vec::<f32>::with_capacity(n_elements);
    let chunks8 = n_elements / 8;
    let out_ptr = out.as_mut_ptr();
    let in_ptr = data.as_ptr();
    unsafe {
        for i in 0..chunks8 {
            let v16 = vreinterpretq_u16_u8(vld1q_u8(in_ptr.add(i * 16)));
            let lo32 = vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(v16)));
            let hi32 = vshlq_n_u32::<16>(vmovl_high_u16(v16));
            vst1q_f32(out_ptr.add(i * 8), vreinterpretq_f32_u32(lo32));
            vst1q_f32(out_ptr.add(i * 8 + 4), vreinterpretq_f32_u32(hi32));
        }
        for i in (chunks8 * 8)..n_elements {
            let val = bf16_to_f32(u16::from_le_bytes([data[i * 2], data[i * 2 + 1]]));
            out_ptr.add(i).write(val);
        }
        out.set_len(n_elements);
    }
    out
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn dequantize_mongrel_kv_int8_g32_neon(
    data: &[u8],
    scales_f16: &[u8],
    n_elements: usize,
) -> Vec<f32> {
    use std::arch::aarch64::*;
    let mut out = vec![0.0f32; n_elements];
    let out_ptr = out.as_mut_ptr();
    for (g_idx, (grp, sb)) in data
        .as_chunks::<32>()
        .0
        .iter()
        .zip(scales_f16.as_chunks::<2>().0.iter())
        .enumerate()
    {
        let scale = f16_to_f32(u16::from_le_bytes([sb[0], sb[1]]));
        unsafe {
            let vs = vdupq_n_f32(scale);
            let a = vld1q_s8(grp.as_ptr() as *const i8);
            let b = vld1q_s8(grp.as_ptr().add(16) as *const i8);

            let a_lo16 = vmovl_s8(vget_low_s8(a));
            let a_hi16 = vmovl_high_s8(a);
            let b_lo16 = vmovl_s8(vget_low_s8(b));
            let b_hi16 = vmovl_high_s8(b);

            let base = out_ptr.add(g_idx * 32);
            vst1q_f32(
                base,
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_lo16))), vs),
            );
            vst1q_f32(
                base.add(4),
                vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_lo16)), vs),
            );
            vst1q_f32(
                base.add(8),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_hi16))), vs),
            );
            vst1q_f32(
                base.add(12),
                vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_hi16)), vs),
            );
            vst1q_f32(
                base.add(16),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_lo16))), vs),
            );
            vst1q_f32(
                base.add(20),
                vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(b_lo16)), vs),
            );
            vst1q_f32(
                base.add(24),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_hi16))), vs),
            );
            vst1q_f32(
                base.add(28),
                vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(b_hi16)), vs),
            );
        }
    }
    out
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn dequantize_mongrel_kv_int4_g32_neon(
    data: &[u8],
    scales_f16: &[u8],
    n_elements: usize,
) -> Vec<f32> {
    use std::arch::aarch64::*;
    let mut out = vec![0.0f32; n_elements];
    let out_ptr = out.as_mut_ptr();
    for (g_idx, (grp, sb)) in data
        .as_chunks::<16>()
        .0
        .iter()
        .zip(scales_f16.as_chunks::<2>().0.iter())
        .enumerate()
    {
        let scale = f16_to_f32(u16::from_le_bytes([sb[0], sb[1]]));
        unsafe {
            let vs = vdupq_n_f32(scale);
            let packed = vld1q_s8(grp.as_ptr() as *const i8);
            let lo = vshrq_n_s8::<4>(vshlq_n_s8::<4>(packed));
            let hi = vshrq_n_s8::<4>(packed);
            let a = vzip1q_s8(lo, hi);
            let b = vzip2q_s8(lo, hi);

            let a_lo16 = vmovl_s8(vget_low_s8(a));
            let a_hi16 = vmovl_high_s8(a);
            let b_lo16 = vmovl_s8(vget_low_s8(b));
            let b_hi16 = vmovl_high_s8(b);

            let base = out_ptr.add(g_idx * 32);
            vst1q_f32(
                base,
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_lo16))), vs),
            );
            vst1q_f32(
                base.add(4),
                vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_lo16)), vs),
            );
            vst1q_f32(
                base.add(8),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_hi16))), vs),
            );
            vst1q_f32(
                base.add(12),
                vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a_hi16)), vs),
            );
            vst1q_f32(
                base.add(16),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_lo16))), vs),
            );
            vst1q_f32(
                base.add(20),
                vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(b_lo16)), vs),
            );
            vst1q_f32(
                base.add(24),
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_hi16))), vs),
            );
            vst1q_f32(
                base.add(28),
                vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(b_hi16)), vs),
            );
        }
    }
    out
}

/// Unpack canonical `MongrelKV` v1/v2 `(data, scales_f16)` bytes into FP32 values,
/// matching Python `unpack_quantized_tensor` bit-for-bit.
///
/// Uses bit-exact AArch64 NEON SIMD paths when compiled for `aarch64` (without
/// requiring `+fp16`), keeping scalar `f16_to_f32` per 32-element group for exact
/// IEEE-754 parity.
pub fn dequantize_mongrel_kv_tensor_to_f32(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    n_elements: usize,
) -> Result<Vec<f32>> {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        match quant {
            KvQuantKind::Bf16 => {
                let exp_bytes = n_elements.checked_mul(2).ok_or_else(|| {
                    MindfallError::Validation("MongrelKV bf16 size overflow".into())
                })?;
                if data.len() != exp_bytes || !scales_f16.is_empty() {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV bf16 buffer length mismatch (data={}, scales={}, expected {exp_bytes}/0)",
                        data.len(),
                        scales_f16.len(),
                    )));
                }
                return Ok(dequantize_mongrel_kv_bf16_neon(data, n_elements));
            }
            KvQuantKind::Int8Group32 => {
                if !n_elements.is_multiple_of(32) {
                    return Err(MindfallError::Validation(
                        "MongrelKV int8_g32 n_elements must be divisible by 32".into(),
                    ));
                }
                let n_groups = n_elements / 32;
                let expected_scales = n_groups.checked_mul(2).ok_or_else(|| {
                    MindfallError::Validation(
                        "MongrelKV int8_g32 scale byte length overflow".into(),
                    )
                })?;
                if data.len() != n_elements || scales_f16.len() != expected_scales {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV int8_g32 buffer length mismatch (data={}, scales={}, expected {}/{})",
                        data.len(),
                        scales_f16.len(),
                        n_elements,
                        expected_scales
                    )));
                }
                if scales_f16
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .any(|sb| (u16::from_le_bytes([sb[0], sb[1]]) & 0x7C00) == 0x7C00)
                {
                    return Err(MindfallError::Validation(
                        "MongrelKV scales contain non-finite FP16 value".into(),
                    ));
                }
                return Ok(dequantize_mongrel_kv_int8_g32_neon(
                    data, scales_f16, n_elements,
                ));
            }
            KvQuantKind::Int4Group32 => {
                if !n_elements.is_multiple_of(32) {
                    return Err(MindfallError::Validation(
                        "MongrelKV int4_g32 n_elements must be divisible by 32".into(),
                    ));
                }
                let n_groups = n_elements / 32;
                let expected_scales = n_groups.checked_mul(2).ok_or_else(|| {
                    MindfallError::Validation(
                        "MongrelKV int4_g32 scale byte length overflow".into(),
                    )
                })?;
                if data.len() != n_elements / 2 || scales_f16.len() != expected_scales {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV int4_g32 buffer length mismatch (data={}, scales={}, expected {}/{})",
                        data.len(),
                        scales_f16.len(),
                        n_elements / 2,
                        expected_scales
                    )));
                }
                if scales_f16
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .any(|sb| (u16::from_le_bytes([sb[0], sb[1]]) & 0x7C00) == 0x7C00)
                {
                    return Err(MindfallError::Validation(
                        "MongrelKV scales contain non-finite FP16 value".into(),
                    ));
                }
                return Ok(dequantize_mongrel_kv_int4_g32_neon(
                    data, scales_f16, n_elements,
                ));
            }
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    dequantize_mongrel_kv_tensor_to_f32_scalar(data, scales_f16, quant, n_elements)
}

/// Decoded `(layers_k_f32, layers_v_f32)` FP32 tensor pair for an `MongrelKV` v1/v2 page.
pub type DecodedPageKv = (Vec<Vec<f32>>, Vec<Vec<f32>>);

/// Dequantize all K and V tensors for a decoded `MongrelKV` v1 or v2 page blob.
///
/// Parallelizes across layers and K/V halves with a bounded worker pool via
/// `std::thread::scope` + `Builder::spawn_scoped` when `blob.layers.len() > 1`
/// and the smallest layer tensor has `>= 65_536` elements. Every started worker
/// is explicitly joined before returning the first error.
pub fn dequantize_mongrel_kv_page_to_f32(blob: &MongrelKvPageBlob) -> Result<DecodedPageKv> {
    let min_tensor_elems = blob
        .layers
        .iter()
        .map(|l| {
            (blob.n_tokens as usize)
                .saturating_mul(blob.n_kv_heads as usize)
                .saturating_mul(l.head_dim as usize)
        })
        .min()
        .unwrap_or(0);
    if blob.layers.len() <= 1 || min_tensor_elems < 65_536 {
        let mut layers_k = Vec::with_capacity(blob.layers.len());
        let mut layers_v = Vec::with_capacity(blob.layers.len());
        for l in &blob.layers {
            let (k, v) =
                dequantize_mongrel_kv_layer_to_f32(l, blob.quant, blob.n_tokens, blob.n_kv_heads)?;
            layers_k.push(k);
            layers_v.push(v);
        }
        return Ok((layers_k, layers_v));
    }

    let is_mla = blob.scope.is_k_only_mla();
    let n_tokens = blob.n_tokens as usize;
    let n_kv_heads = blob.n_kv_heads as usize;
    let mut tasks = Vec::with_capacity(blob.layers.len() * if is_mla { 1 } else { 2 });
    for (idx, l) in blob.layers.iter().enumerate() {
        let eff_quant = l.effective_quant(blob.quant);
        let n_el = n_tokens
            .checked_mul(n_kv_heads)
            .and_then(|v| v.checked_mul(l.head_dim as usize))
            .ok_or_else(|| {
                MindfallError::Validation("MongrelKV layer element count overflow".into())
            })?;
        tasks.push((
            idx,
            false,
            l.k_data.as_slice(),
            l.k_scales_f16.as_slice(),
            eff_quant,
            n_el,
        ));
        if !is_mla {
            tasks.push((
                idx,
                true,
                l.v_data.as_slice(),
                l.v_scales_f16.as_slice(),
                eff_quant,
                n_el,
            ));
        }
    }
    let max_workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8)
        .min(tasks.len());
    type DequantTask<'a> = (usize, bool, &'a [u8], &'a [u8], KvQuantKind, usize);
    let mut chunks: Vec<Vec<DequantTask<'_>>> = (0..max_workers).map(|_| Vec::new()).collect();
    for (t_idx, task) in tasks.into_iter().enumerate() {
        chunks[t_idx % max_workers].push(task);
    }

    let mut layers_k: Vec<Option<Vec<f32>>> = vec![None; blob.layers.len()];
    let mut layers_v: Vec<Option<Vec<f32>>> = vec![None; blob.layers.len()];
    let mut first_err: Option<MindfallError> = None;

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            match std::thread::Builder::new().spawn_scoped(s, move || {
                let mut out = Vec::with_capacity(chunk.len());
                for (idx, is_v, data, scales, eff_q, n_el) in chunk {
                    let vec = dequantize_mongrel_kv_tensor_to_f32(data, scales, eff_q, n_el)?;
                    out.push((idx, is_v, vec));
                }
                Ok::<_, MindfallError>(out)
            }) {
                Ok(h) => handles.push(h),
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(MindfallError::Runtime(format!(
                            "failed to spawn MongrelKV dequant worker: {e}"
                        )));
                    }
                }
            }
        }
        // Always join EVERY started worker before returning any error.
        for h in handles {
            match h.join() {
                Ok(Ok(items)) => {
                    for (idx, is_v, vec) in items {
                        if is_v {
                            layers_v[idx] = Some(vec);
                        } else {
                            layers_k[idx] = Some(vec);
                        }
                    }
                }
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(MindfallError::Runtime(
                            "MongrelKV dequant worker panicked".into(),
                        ));
                    }
                }
            }
        }
    });

    if let Some(err) = first_err {
        return Err(err);
    }
    let final_k = layers_k
        .into_iter()
        .map(|o| o.ok_or_else(|| MindfallError::Runtime("missing dequantized K layer".into())))
        .collect::<Result<Vec<_>>>()?;
    let final_v = if is_mla {
        vec![Vec::new(); blob.layers.len()]
    } else {
        layers_v
            .into_iter()
            .map(|o| o.ok_or_else(|| MindfallError::Runtime("missing dequantized V layer".into())))
            .collect::<Result<Vec<_>>>()?
    };
    Ok((final_k, final_v))
}

/// Dequantize both K and V tensors for one decoded `MongrelKV` v1 or v2 layer blob
/// (returning an empty `V` vector for K-only 1-plane MLA layers).
///
/// Respects per-layer `layer.quant` when present (`MongrelKV` v2), falling back to `quant`
/// for uniform `MongrelKV` v1 pages.
pub fn dequantize_mongrel_kv_layer_to_f32(
    layer: &MongrelKvLayerBlob,
    quant: KvQuantKind,
    n_tokens: u32,
    n_kv_heads: u16,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let eff_quant = layer.effective_quant(quant);
    let n_el = (n_tokens as usize)
        .checked_mul(n_kv_heads as usize)
        .and_then(|v| v.checked_mul(layer.head_dim as usize))
        .ok_or_else(|| {
            MindfallError::Validation("MongrelKV layer element count overflow".into())
        })?;
    let k =
        dequantize_mongrel_kv_tensor_to_f32(&layer.k_data, &layer.k_scales_f16, eff_quant, n_el)?;
    let v = if layer.v_data.is_empty() && layer.v_scales_f16.is_empty() {
        Vec::new()
    } else {
        dequantize_mongrel_kv_tensor_to_f32(&layer.v_data, &layer.v_scales_f16, eff_quant, n_el)?
    };
    Ok((k, v))
}

/// Dequantize all K and V tensors directly from borrowed slices of an `MongrelKV` v1/v2 byte
/// buffer WITHOUT allocating intermediate `Vec<u8>` layer copies (Tier 1 #2).
pub fn dequantize_mongrel_kv_bytes_to_f32(
    bytes: &[u8],
) -> Result<(MongrelKvMetadata, DecodedPageKv)> {
    let meta = inspect_mongrel_kv_metadata(bytes)?;
    let is_mla = meta.scope.is_k_only_mla();
    let n_tokens = meta.n_tokens as usize;
    let n_kv_heads = meta.n_kv_heads as usize;
    let geom = BoltKvGeometry::nemotron_bolt_e4b();
    let desc_size = if meta.is_mixed_v2 {
        MONGREL_KV_V2_LAYER_DESC_BYTES
    } else {
        MONGREL_KV_LAYER_DESC_BYTES
    };
    type BorrowTask<'a> = (usize, bool, &'a [u8], &'a [u8], KvQuantKind, usize);
    let mut tasks: Vec<BorrowTask<'_>> =
        Vec::with_capacity(meta.n_layers * if is_mla { 1 } else { 2 });
    let mut min_tensor_elems = usize::MAX;
    let mut pos = MONGREL_KV_HEADER_BYTES;
    for (idx, &(layer_id, lq)) in meta.layer_quants.iter().enumerate() {
        let d = &bytes[pos..pos + desc_size];
        let (k_len, v_len, ks_len, vs_len) = if meta.is_mixed_v2 {
            (
                u32::from_le_bytes([d[8], d[9], d[10], d[11]]) as usize,
                u32::from_le_bytes([d[12], d[13], d[14], d[15]]) as usize,
                u32::from_le_bytes([d[16], d[17], d[18], d[19]]) as usize,
                u32::from_le_bytes([d[20], d[21], d[22], d[23]]) as usize,
            )
        } else {
            (
                u32::from_le_bytes([d[6], d[7], d[8], d[9]]) as usize,
                u32::from_le_bytes([d[10], d[11], d[12], d[13]]) as usize,
                u32::from_le_bytes([d[14], d[15], d[16], d[17]]) as usize,
                u32::from_le_bytes([d[18], d[19], d[20], d[21]]) as usize,
            )
        };
        pos += desc_size;
        let k_data = &bytes[pos..pos + k_len];
        pos += k_len;
        let v_data = &bytes[pos..pos + v_len];
        pos += v_len;
        let k_scales = &bytes[pos..pos + ks_len];
        pos += ks_len;
        let v_scales = &bytes[pos..pos + vs_len];
        pos += vs_len;
        let hd = meta
            .layer_head_dims
            .get(idx)
            .copied()
            .map(usize::from)
            .unwrap_or_else(|| {
                if meta.scope.is_dynamic_layer_set() || MongrelKvScope::is_global_layer(layer_id) {
                    geom.global_head_dim
                } else {
                    geom.local_head_dim
                }
            });
        let n_el = n_tokens
            .checked_mul(n_kv_heads)
            .and_then(|v| v.checked_mul(hd))
            .ok_or_else(|| {
                MindfallError::Validation("MongrelKV layer element count overflow".into())
            })?;
        min_tensor_elems = min_tensor_elems.min(n_el);
        tasks.push((idx, false, k_data, k_scales, lq, n_el));
        if !is_mla {
            tasks.push((idx, true, v_data, v_scales, lq, n_el));
        }
    }
    if min_tensor_elems == usize::MAX {
        min_tensor_elems = 0;
    }
    let max_decoded_bytes = resolve_max_mongrel_kv_decoded_bytes()?;
    let mut total_decoded_bytes = 0usize;
    for &(_, _, _, _, _, n_el) in &tasks {
        let tensor_bytes = n_el
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| {
                MindfallError::Validation("MongrelKV decoded FP32 tensor byte size overflow".into())
            })?;
        total_decoded_bytes = total_decoded_bytes
            .checked_add(tensor_bytes)
            .ok_or_else(|| {
                MindfallError::Validation("MongrelKV aggregate decoded byte size overflow".into())
            })?;
    }
    if total_decoded_bytes > max_decoded_bytes {
        return Err(MindfallError::Validation(format!(
            "MongrelKV aggregate decoded FP32 size ({total_decoded_bytes} B) exceeds ceiling ({max_decoded_bytes} B)"
        )));
    }

    if meta.n_layers <= 1 || min_tensor_elems < 65_536 {
        let mut layers_k = vec![Vec::new(); meta.n_layers];
        let mut layers_v = vec![Vec::new(); meta.n_layers];
        for (idx, is_v, data, scales, lq, n_el) in tasks {
            let v = dequantize_mongrel_kv_tensor_to_f32(data, scales, lq, n_el)?;
            if is_v {
                layers_v[idx] = v;
            } else {
                layers_k[idx] = v;
            }
        }
        return Ok((meta, (layers_k, layers_v)));
    }

    let max_workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8)
        .min(tasks.len());
    let mut chunks: Vec<Vec<BorrowTask<'_>>> = (0..max_workers).map(|_| Vec::new()).collect();
    for (t_idx, task) in tasks.into_iter().enumerate() {
        chunks[t_idx % max_workers].push(task);
    }
    let mut layers_k: Vec<Option<Vec<f32>>> = vec![None; meta.n_layers];
    let mut layers_v: Vec<Option<Vec<f32>>> = vec![None; meta.n_layers];
    let mut first_err: Option<MindfallError> = None;
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            match std::thread::Builder::new().spawn_scoped(s, move || {
                let mut out = Vec::with_capacity(chunk.len());
                for (idx, is_v, data, scales, lq, n_el) in chunk {
                    out.push((
                        idx,
                        is_v,
                        dequantize_mongrel_kv_tensor_to_f32(data, scales, lq, n_el)?,
                    ));
                }
                Ok::<_, MindfallError>(out)
            }) {
                Ok(h) => handles.push(h),
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(MindfallError::Runtime(format!(
                            "failed to spawn borrowed MongrelKV dequant worker: {e}"
                        )));
                    }
                }
            }
        }
        for h in handles {
            match h.join() {
                Ok(Ok(items)) => {
                    for (idx, is_v, vec) in items {
                        if is_v {
                            layers_v[idx] = Some(vec);
                        } else {
                            layers_k[idx] = Some(vec);
                        }
                    }
                }
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(MindfallError::Runtime(
                            "borrowed MongrelKV dequant worker panicked".into(),
                        ));
                    }
                }
            }
        }
    });
    if let Some(err) = first_err {
        return Err(err);
    }
    let final_k = layers_k
        .into_iter()
        .map(|o| o.ok_or_else(|| MindfallError::Runtime("missing dequantized K layer".into())))
        .collect::<Result<Vec<_>>>()?;
    let final_v = if is_mla {
        vec![Vec::new(); meta.n_layers]
    } else {
        layers_v
            .into_iter()
            .map(|o| o.ok_or_else(|| MindfallError::Runtime("missing dequantized V layer".into())))
            .collect::<Result<Vec<_>>>()?
    };
    Ok((meta, (final_k, final_v)))
}

/// Cross-check a `MemoryPageManifest` against zero-copy parsed `MongrelKvMetadata`.
pub fn verify_manifest_matches_mongrel_kv_metadata(
    manifest: &MemoryPageManifest,
    meta: &MongrelKvMetadata,
) -> Result<()> {
    manifest.validate_mongrel_kv_scope(meta.scope)?;
    if meta.scope.is_dynamic_layer_set() {
        let meta_lids: Vec<u16> = meta.layer_quants.iter().map(|&(lid, _)| lid).collect();
        if manifest.layer_set != meta_lids {
            return Err(MindfallError::Validation(format!(
                "manifest layer_set {:?} != MongrelKV generic_global layers {:?}",
                manifest.layer_set, meta_lids
            )));
        }
    }
    let (exp_quant, exp_dtype) = if meta.is_mixed_v2 {
        ("mixed_v2", "mixed_v2")
    } else {
        match meta.quant {
            KvQuantKind::Bf16 => ("none", "bf16"),
            KvQuantKind::Int8Group32 => ("int8_g32", "int8"),
            KvQuantKind::Int4Group32 => ("int4_g32", "int4"),
        }
    };
    if manifest.quantization != exp_quant {
        return Err(MindfallError::Validation(format!(
            "manifest quantization '{}' != MongrelKV header '{exp_quant}'",
            manifest.quantization
        )));
    }
    if manifest.dtype != exp_dtype {
        return Err(MindfallError::Validation(format!(
            "manifest dtype '{}' != MongrelKV header '{exp_dtype}'",
            manifest.dtype
        )));
    }
    let exp_shape = vec![
        meta.n_layers,
        meta.n_tokens as usize,
        meta.n_kv_heads as usize,
    ];
    if manifest.shape != exp_shape {
        return Err(MindfallError::Validation(format!(
            "manifest shape {:?} != MongrelKV header {:?}",
            manifest.shape, exp_shape
        )));
    }
    if !manifest.chunk_spans.is_empty() {
        validate_mongrel_kv_chunk_spans(&manifest.chunk_spans, meta.n_tokens)?;
    }
    if let Some(ref r0) = manifest.rank0_chunk_id {
        validate_mongrel_kv_chunk_id(r0)?;
        if !manifest.chunk_spans.is_empty() && !manifest.chunk_spans.iter().any(|s| s.id == *r0) {
            return Err(MindfallError::Validation(format!(
                "manifest rank0_chunk_id '{r0}' is not present in manifest.chunk_spans"
            )));
        }
    }
    Ok(())
}

/// Cross-check a `MemoryPageManifest` against an optional `.lat` payload (`MongrelKV` v1/v2).
pub fn verify_manifest_and_mongrel_kv_blob(
    manifest: &MemoryPageManifest,
    latent_opt: Option<&[u8]>,
) -> Result<Option<MongrelKvPageBlob>> {
    if manifest.representation_kind == "mongrel_kv" && latent_opt.is_none() {
        return Err(MindfallError::Validation(
            "mongrel_kv manifest missing .lat payload".into(),
        ));
    }
    let Some(latent) = latent_opt else {
        return Ok(None);
    };
    // Validate MongrelKV v1/v2 strictly for `mongrel_kv` manifests or any blob carrying MongrelKV magic.
    if manifest.representation_kind != "mongrel_kv" && !latent.starts_with(MONGREL_KV_MAGIC) {
        return Ok(None);
    }
    let blob = decode_mongrel_kv_blob(latent)?;
    let meta = MongrelKvMetadata {
        version: if blob.is_mixed_v2 {
            MONGREL_KV_VERSION_V2
        } else {
            MONGREL_KV_VERSION
        },
        is_mixed_v2: blob.is_mixed_v2,
        scope: blob.scope,
        quant: blob.quant,
        group_size: blob.group_size,
        n_tokens: blob.n_tokens,
        n_kv_heads: blob.n_kv_heads,
        n_layers: blob.layers.len(),
        layer_quants: blob
            .layers
            .iter()
            .map(|l| (l.layer_id, l.effective_quant(blob.quant)))
            .collect(),
        layer_head_dims: blob.layers.iter().map(|l| l.head_dim).collect(),
    };
    verify_manifest_matches_mongrel_kv_metadata(manifest, &meta)?;
    Ok(Some(blob))
}

/// Canonical inputs uniquely identifying an authorized exact-prefix MongrelKV cache entry (Codex Idea #4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MongrelKvPrefixKeyInput {
    pub tenant_id: i64,
    pub repo_id: i64,
    pub snapshot_epoch: u64,
    pub policy_generation: u64,
    /// Ordered `(memory_id, revision_id, content_hash)` tuples of retained evidence blocks.
    pub ordered_revisions: Vec<(i64, i64, String)>,
    pub tokenizer_fingerprint: String,
    pub model_fingerprint: String,
    pub adapter_fingerprint: Option<String>,
    pub scope: MongrelKvScope,
    pub quant: KvQuantKind,
    pub position_contract: String,
    /// Typed wire format discriminator (`None` for uniform v1, `Some(2)` for mixed v2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format_version: Option<u16>,
    /// Canonical sorted `(layer_id, quant)` map for mixed v2 pages (never collides with uniform v1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_quants: Option<Vec<(u16, KvQuantKind)>>,
    /// Optional SHA-256 of the capture system prompt bound into exact-prefix cache keys
    /// so capture-prompt changes can never silently collide (Batch 6 / Kimi `#997`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt_sha256: Option<String>,
}

fn validate_positive_tenant_id(tenant_id: i64) -> Result<u64> {
    if tenant_id <= 0 {
        return Err(MindfallError::Validation(format!(
            "invalid tenant_id ({tenant_id}): must be > 0"
        )));
    }
    Ok(tenant_id as u64)
}

impl MongrelKvPrefixKeyInput {
    /// Compute the deterministic SHA-256 hex exact-prefix cache key.
    ///
    /// Fails closed when `tenant_id <= 0`.
    pub fn compute_hex(&self) -> Result<String> {
        validate_positive_tenant_id(self.tenant_id)?;
        let bytes = serde_json::to_vec(self)?;
        Ok(sha256_bytes_hex(&bytes))
    }
}

/// One authorized resident KV page slot inside an `AuthorizedKvInjectionPlan`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorizedKvPageSlot {
    pub page_ref: String,
    pub memory_id: i64,
    pub revision_id: i64,
    pub token_start: usize,
    pub token_len: usize,
    pub blob_bytes: usize,
    pub content_hash: String,
}

/// Fail-closed injection plan uniting exact-prefix cache keying, segmented-KV layout
/// checks, and pin-aware working-set residency accounting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorizedKvInjectionPlan {
    pub prefix_key: String,
    pub total_evidence_tokens: usize,
    pub total_blob_bytes: usize,
    pub slots: Vec<AuthorizedKvPageSlot>,
    pub segments: Vec<KvSegmentSpan>,
}

/// Expected quantization contract passed to `plan_authorized_kv_injection_any`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExpectedPageQuant {
    /// Uniform `MongrelKV` v1 quantization.
    UniformV1(KvQuantKind),
    /// Per-layer mixed `MongrelKV` v2 quantization (`"mixed_v2"`, e.g. `l23q8_restq4`).
    MixedV2,
}

impl ExpectedPageQuant {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UniformV1(q) => q.as_str(),
            Self::MixedV2 => "mixed_v2",
        }
    }

    const fn key_quant(self) -> KvQuantKind {
        match self {
            Self::UniformV1(q) => q,
            Self::MixedV2 => KvQuantKind::Bf16,
        }
    }
}

/// Authorize, verify, lay out, and admit ordered `MongrelKV` v1 pages into `WorkingSetController`.
#[allow(clippy::too_many_arguments)]
pub fn plan_authorized_kv_injection(
    store: &MemoryPageStore,
    working_set: &mut WorkingSetController,
    page_refs: &[String],
    req_tenant: i64,
    req_repo: i64,
    snapshot_epoch: u64,
    min_policy_gen: u64,
    now_ns: i64,
    expected_tokenizer_fp: &str,
    expected_model_fp: &str,
    expected_adapter_fp: Option<&str>,
    expected_scope: MongrelKvScope,
    expected_quant: KvQuantKind,
    system_tokens: usize,
    query_tokens: usize,
) -> Result<AuthorizedKvInjectionPlan> {
    plan_authorized_kv_injection_any(
        store,
        working_set,
        page_refs,
        req_tenant,
        req_repo,
        snapshot_epoch,
        min_policy_gen,
        now_ns,
        expected_tokenizer_fp,
        expected_model_fp,
        expected_adapter_fp,
        expected_scope,
        ExpectedPageQuant::UniformV1(expected_quant),
        system_tokens,
        query_tokens,
    )
}

/// Lightweight filesystem stat fingerprint for a single page artifact file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageFileStatFingerprint {
    pub len: u64,
    pub mtime_sec: i64,
    pub mtime_nsec: i64,
    pub ctime_sec: i64,
    pub ctime_nsec: i64,
    pub dev: u64,
    pub ino: u64,
}

/// Stat snapshot across the three files of a published page (`manifest`, `raw`, `lat`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageArtifactStatSnapshot {
    pub manifest: Option<PageFileStatFingerprint>,
    pub raw: Option<PageFileStatFingerprint>,
    pub lat: Option<PageFileStatFingerprint>,
}

impl PageArtifactStatSnapshot {
    pub fn is_empty(&self) -> bool {
        self.manifest.is_none() && self.raw.is_none() && self.lat.is_none()
    }

    pub fn total_payload_bytes(&self) -> u64 {
        self.raw
            .map_or(0, |s| s.len)
            .saturating_add(self.lat.map_or(0, |s| s.len))
    }
}

/// Outcome of probing a previously completed page on disk for reuse/deduplication.
#[derive(Debug)]
pub enum CompletedPageProbe {
    /// On-disk artifact verified intact (manifest, headers, and digests/stat-fingerprint valid).
    Intact {
        manifest: Box<MemoryPageManifest>,
        stat: PageArtifactStatSnapshot,
    },
    /// On-disk artifact is missing or provably corrupt/incomplete and eligible for safe recovery.
    CorruptOrIncomplete,
    /// Non-destructive failure (lowered policy byte cap, rotated/mismatched HMAC key, or
    /// transient OS/IO error): caller must fail closed WITHOUT deleting files.
    NonDestructiveError(String),
}

fn stat_optional_file(path: &Path) -> Result<Option<PageFileStatFingerprint>> {
    let meta = match fs::metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(MindfallError::Runtime(format!(
                "stat {}: {e}",
                path.display()
            )));
        }
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        Ok(Some(PageFileStatFingerprint {
            len: meta.len(),
            mtime_sec: meta.mtime(),
            mtime_nsec: meta.mtime_nsec(),
            ctime_sec: meta.ctime(),
            ctime_nsec: meta.ctime_nsec(),
            dev: meta.dev(),
            ino: meta.ino(),
        }))
    }
    #[cfg(not(unix))]
    {
        let (mtime_sec, mtime_nsec) = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| (d.as_secs() as i64, d.subsec_nanos() as i64))
            .unwrap_or((0, 0));
        Ok(Some(PageFileStatFingerprint {
            len: meta.len(),
            mtime_sec,
            mtime_nsec,
            ctime_sec: 0,
            ctime_nsec: 0,
            dev: 0,
            ino: 0,
        }))
    }
}

fn read_bounded_optional_file(path: &Path, max_bytes: usize) -> Result<Option<Vec<u8>>> {
    let file = match fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(MindfallError::Runtime(format!(
                "open {}: {e}",
                path.display()
            )));
        }
    };
    let limit = (max_bytes as u64).saturating_add(1);
    let mut buf = Vec::new();
    file.take(limit)
        .read_to_end(&mut buf)
        .map_err(|e| MindfallError::Runtime(format!("read {}: {e}", path.display())))?;
    if buf.len() > max_bytes {
        return Err(MindfallError::Validation(format!(
            "file {} exceeds size limit {max_bytes} bytes",
            path.display()
        )));
    }
    Ok(Some(buf))
}

#[derive(Debug)]
enum OnDiskPageIntegrityError {
    /// Provably corrupt or incomplete artifact (ONLY variant eligible for quarantine).
    CorruptOrIncomplete,
    /// Existing valid file exceeds the currently configured byte cap (NEVER delete!).
    PolicyCapExceeded(String),
    /// Manifest HMAC failed verification under the active key (NEVER delete!).
    AuthMismatch(String),
    /// Transient OS/IO failure (`EIO`/`EMFILE`/`EACCES`, NEVER delete!).
    TransientIo(MindfallError),
}

/// Maximum total payload size for which `enqueue()` runs inline streaming SHA-256 even when
/// file stat fingerprints are unchanged; larger pages (`> 16 MiB`) with unchanged stat use
/// O(1)-RAM header/manifest validation on the caller thread.
const ENQUEUE_INLINE_STREAM_VERIFY_MAX_BYTES: u64 = 16 * 1024 * 1024;
/// Raw payload ceiling aligned with `load_verified_for_cartridge` (1 GiB).
const MAX_INTEGRITY_RAW_BYTES: u64 = 1024 * 1024 * 1024;

fn is_valid_nonzero_hex64(value: &str) -> bool {
    value.len() == 64
        && value.bytes().all(|b| b.is_ascii_hexdigit())
        && !value.bytes().all(|b| b == b'0')
}

fn verify_manifest_matches_mhsp_multimodal_ext(
    manifest: &MemoryPageManifest,
    ext: Option<&MhspMultimodalExt>,
) -> Result<()> {
    match ext {
        Some(mm) => {
            if mm.has_media() {
                let expected_hex = mm.media_digest_hex();
                let Some(ref got_digest) = manifest.media_digest else {
                    return Err(MindfallError::Validation(format!(
                        "page {} MHSP v3 carries HAS_MEDIA but manifest omits media_digest",
                        manifest.payload_reference
                    )));
                };
                let got_lower = got_digest.to_ascii_lowercase();
                if !constant_time_eq(got_lower.as_bytes(), expected_hex.as_bytes()) {
                    return Err(MindfallError::Validation(format!(
                        "page {} manifest media_digest does not match MHSP v3 header",
                        manifest.payload_reference
                    )));
                }
                if manifest.next_image_idx != Some(mm.next_image_idx) {
                    return Err(MindfallError::Validation(format!(
                        "page {} manifest next_image_idx {:?} != MHSP v3 header {}",
                        manifest.payload_reference, manifest.next_image_idx, mm.next_image_idx
                    )));
                }
            } else {
                if manifest.media_digest.is_some() {
                    return Err(MindfallError::Validation(format!(
                        "page {} manifest declares media_digest but MHSP v3 HAS_MEDIA is unset",
                        manifest.payload_reference
                    )));
                }
                if manifest.next_image_idx.is_some() {
                    return Err(MindfallError::Validation(format!(
                        "page {} manifest declares next_image_idx {:?} but MHSP v3 HAS_MEDIA is unset",
                        manifest.payload_reference, manifest.next_image_idx
                    )));
                }
                if manifest.mmproj_fingerprint.is_some() {
                    return Err(MindfallError::Validation(format!(
                        "page {} manifest declares mmproj_fingerprint but MHSP v3 HAS_MEDIA is unset",
                        manifest.payload_reference
                    )));
                }
            }
            if mm.has_canvas_mrope() {
                if manifest.mrope_delta != Some(mm.mrope_delta) {
                    return Err(MindfallError::Validation(format!(
                        "page {} manifest mrope_delta {:?} != MHSP v3 header {}",
                        manifest.payload_reference, manifest.mrope_delta, mm.mrope_delta
                    )));
                }
                if manifest.mrope_sec != Some(mm.mrope_sec) {
                    return Err(MindfallError::Validation(format!(
                        "page {} manifest mrope_sec {:?} != MHSP v3 header {:?}",
                        manifest.payload_reference, manifest.mrope_sec, mm.mrope_sec
                    )));
                }
            } else {
                if manifest.mrope_delta.is_some() {
                    return Err(MindfallError::Validation(format!(
                        "page {} manifest declares mrope_delta {:?} but MHSP v3 HAS_CANVAS_MROPE is unset",
                        manifest.payload_reference, manifest.mrope_delta
                    )));
                }
                if manifest.mrope_sec.is_some() {
                    return Err(MindfallError::Validation(format!(
                        "page {} manifest declares mrope_sec {:?} but MHSP v3 HAS_CANVAS_MROPE is unset",
                        manifest.payload_reference, manifest.mrope_sec
                    )));
                }
            }
        }
        None => {
            if manifest.media_digest.is_some()
                || manifest.mrope_delta.is_some()
                || manifest.mrope_sec.is_some()
                || manifest.next_image_idx.is_some()
                || manifest.mmproj_fingerprint.is_some()
            {
                return Err(MindfallError::Validation(format!(
                    "page {} manifest carries multimodal fields but .lat blob is not MHSP v3",
                    manifest.payload_reference
                )));
            }
        }
    }
    Ok(())
}

fn verify_manifest_matches_hybrid_envelope(
    manifest: &MemoryPageManifest,
    envelope: &HybridEnvelope,
    declared_family: HybridFamily,
    magic_family: HybridFamily,
) -> Result<()> {
    if declared_family != magic_family {
        return Err(MindfallError::Validation(format!(
            "page {} declares family {} but its .lat magic is {}",
            manifest.payload_reference,
            declared_family.as_str(),
            magic_family.as_str()
        )));
    }
    let _ = envelope.recurrent_quant()?;
    if let Some(n_pos) = manifest.n_pos {
        if n_pos != envelope.n_pos {
            return Err(MindfallError::Validation(format!(
                "page {} manifest n_pos {n_pos} != page header {}",
                manifest.payload_reference, envelope.n_pos
            )));
        }
    }
    if let Some(tmax) = manifest.tmax {
        if tmax != envelope.tmax {
            return Err(MindfallError::Validation(format!(
                "page {} manifest tmax {tmax} != page header {}",
                manifest.payload_reference, envelope.tmax
            )));
        }
    }
    if let Some(ref prefix) = manifest.prefix_token_sha256 {
        let hex = digest_to_hex(&envelope.prefix_token_sha256);
        if !prefix.eq_ignore_ascii_case(&hex) {
            return Err(MindfallError::Validation(format!(
                "page {} manifest prefix_token_sha256 does not match the page header",
                manifest.payload_reference
            )));
        }
    }
    let env_model_hex = digest_to_hex(&envelope.model_fingerprint);
    if !manifest
        .model_fingerprint
        .eq_ignore_ascii_case(&env_model_hex)
    {
        return Err(MindfallError::Validation(format!(
            "page {} manifest model_fingerprint '{}' != hybrid envelope '{env_model_hex}'",
            manifest.payload_reference, manifest.model_fingerprint
        )));
    }
    let env_tok_hex = digest_to_hex(&envelope.tokenizer_fingerprint);
    if !manifest
        .tokenizer_fingerprint
        .eq_ignore_ascii_case(&env_tok_hex)
    {
        return Err(MindfallError::Validation(format!(
            "page {} manifest tokenizer_fingerprint '{}' != hybrid envelope '{env_tok_hex}'",
            manifest.payload_reference, manifest.tokenizer_fingerprint
        )));
    }
    let env_adapter_hex = digest_to_hex(&envelope.adapter_fingerprint);
    let env_adapter_zero = envelope.adapter_fingerprint.iter().all(|&b| b == 0);
    match manifest.adapter_fingerprint.as_deref() {
        Some(a) => {
            if !a.eq_ignore_ascii_case(&env_adapter_hex) {
                return Err(MindfallError::Validation(format!(
                    "page {} manifest adapter_fingerprint '{a}' != hybrid envelope '{env_adapter_hex}'",
                    manifest.payload_reference
                )));
            }
        }
        None => {
            if !env_adapter_zero {
                return Err(MindfallError::Validation(format!(
                    "page {} manifest omits adapter_fingerprint but hybrid envelope carries '{env_adapter_hex}'",
                    manifest.payload_reference
                )));
            }
        }
    }
    Ok(())
}

fn read_bounded_file(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    let file = fs::File::open(path)
        .map_err(|e| MindfallError::Runtime(format!("open {}: {e}", path.display())))?;
    let limit = (max_bytes as u64).saturating_add(1);
    let mut buf = Vec::new();
    file.take(limit)
        .read_to_end(&mut buf)
        .map_err(|e| MindfallError::Runtime(format!("read {}: {e}", path.display())))?;
    if buf.len() > max_bytes {
        return Err(MindfallError::Validation(format!(
            "file {} exceeds size limit {max_bytes} bytes",
            path.display()
        )));
    }
    Ok(buf)
}

fn digest_to_hex(digest: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = Vec::with_capacity(digest.len() * 2);
    for &b in digest {
        buf.push(HEX[(b >> 4) as usize]);
        buf.push(HEX[(b & 0x0F) as usize]);
    }
    // SAFETY: `HEX` contains only ASCII hex bytes.
    unsafe { String::from_utf8_unchecked(buf) }
}

pub fn compute_combined_checksum(raw_bytes: &[u8], latent_opt: Option<&[u8]>) -> String {
    let mut hasher = Sha256::new();
    hasher.update(raw_bytes);
    if let Some(latent) = latent_opt {
        hasher.update([0x01]);
        hasher.update(latent);
    } else {
        hasher.update([0x00]);
    }
    digest_to_hex(&hasher.finalize())
}

/// Authorize, verify, lay out, and admit ordered `MongrelKV` v1 or mixed `v2` (`"mixed_v2"`)
/// pages into `WorkingSetController`.
#[allow(clippy::too_many_arguments)]
pub fn plan_authorized_kv_injection_any(
    store: &MemoryPageStore,
    working_set: &mut WorkingSetController,
    page_refs: &[String],
    req_tenant: i64,
    req_repo: i64,
    snapshot_epoch: u64,
    min_policy_gen: u64,
    now_ns: i64,
    expected_tokenizer_fp: &str,
    expected_model_fp: &str,
    expected_adapter_fp: Option<&str>,
    expected_scope: MongrelKvScope,
    expected_quant: ExpectedPageQuant,
    system_tokens: usize,
    query_tokens: usize,
) -> Result<AuthorizedKvInjectionPlan> {
    plan_authorized_kv_injection_any_with_hmac(
        store,
        working_set,
        page_refs,
        req_tenant,
        req_repo,
        snapshot_epoch,
        min_policy_gen,
        now_ns,
        expected_tokenizer_fp,
        expected_model_fp,
        expected_adapter_fp,
        expected_scope,
        expected_quant,
        system_tokens,
        query_tokens,
        None,
    )
}

/// Variant of `plan_authorized_kv_injection_any` that enforces manifest HMAC-SHA256
/// verification whenever `manifest_hmac_key` is `Some(key)`.
#[allow(clippy::too_many_arguments)]
pub fn plan_authorized_kv_injection_any_with_hmac(
    store: &MemoryPageStore,
    working_set: &mut WorkingSetController,
    page_refs: &[String],
    req_tenant: i64,
    req_repo: i64,
    snapshot_epoch: u64,
    min_policy_gen: u64,
    now_ns: i64,
    expected_tokenizer_fp: &str,
    expected_model_fp: &str,
    expected_adapter_fp: Option<&str>,
    expected_scope: MongrelKvScope,
    expected_quant: ExpectedPageQuant,
    system_tokens: usize,
    query_tokens: usize,
    manifest_hmac_key: Option<&[u8]>,
) -> Result<AuthorizedKvInjectionPlan> {
    plan_authorized_kv_injection_any_with_hmac_and_system_prompt(
        store,
        working_set,
        page_refs,
        req_tenant,
        req_repo,
        snapshot_epoch,
        min_policy_gen,
        now_ns,
        expected_tokenizer_fp,
        expected_model_fp,
        expected_adapter_fp,
        expected_scope,
        expected_quant,
        system_tokens,
        query_tokens,
        manifest_hmac_key,
        None,
    )
}

/// Variant of `plan_authorized_kv_injection_any_with_hmac` that additionally enforces
/// `manifest.system_prompt_sha256` against `expected_system_prompt_sha256` when provided
/// and binds the verified `system_prompt_sha256` into `MongrelKvPrefixKeyInput` (Batch 6 / Kimi `#997`).
#[allow(clippy::too_many_arguments)]
pub fn plan_authorized_kv_injection_any_with_hmac_and_system_prompt(
    store: &MemoryPageStore,
    working_set: &mut WorkingSetController,
    page_refs: &[String],
    req_tenant: i64,
    req_repo: i64,
    snapshot_epoch: u64,
    min_policy_gen: u64,
    now_ns: i64,
    expected_tokenizer_fp: &str,
    expected_model_fp: &str,
    expected_adapter_fp: Option<&str>,
    expected_scope: MongrelKvScope,
    expected_quant: ExpectedPageQuant,
    system_tokens: usize,
    query_tokens: usize,
    manifest_hmac_key: Option<&[u8]>,
    expected_system_prompt_sha256: Option<&str>,
) -> Result<AuthorizedKvInjectionPlan> {
    let tenant_u64 = validate_positive_tenant_id(req_tenant)?;
    let mut loaded: Vec<(MemoryPageManifest, Vec<u8>, MongrelKvPageBlob)> =
        Vec::with_capacity(page_refs.len());
    for pref in page_refs {
        // P1-03: Validate manifest ONCE before reading payload bytes via bounded File::take
        // (no manifest reload TOCTOU race and no unbounded fs::read).
        let manifest = store.read_manifest(pref)?;
        if let Some(key) = manifest_hmac_key {
            manifest.verify_hmac(key)?;
        }
        if manifest.principal_scope != (req_tenant, req_repo) {
            return Err(MindfallError::Authorization(format!(
                "KV page {pref} scope {:?} does not match requested ({req_tenant}, {req_repo})",
                manifest.principal_scope
            )));
        }
        if manifest.policy_generation < min_policy_gen {
            return Err(MindfallError::Authorization(format!(
                "KV page {pref} policy_generation {} revoked (min {min_policy_gen})",
                manifest.policy_generation
            )));
        }
        if now_ns < manifest.valid_from_ts || now_ns > manifest.valid_to_ts {
            return Err(MindfallError::Authorization(format!(
                "KV page {pref} not valid at timestamp {now_ns} ([{}, {}])",
                manifest.valid_from_ts, manifest.valid_to_ts
            )));
        }
        if manifest.tokenizer_fingerprint != expected_tokenizer_fp {
            return Err(MindfallError::Validation(format!(
                "KV page {pref} tokenizer mismatch"
            )));
        }
        if manifest.model_fingerprint != expected_model_fp {
            return Err(MindfallError::Validation(format!(
                "KV page {pref} model fingerprint mismatch"
            )));
        }
        if manifest.adapter_fingerprint.as_deref() != expected_adapter_fp {
            return Err(MindfallError::Validation(format!(
                "KV page {pref} adapter_fingerprint mismatch"
            )));
        }
        if let Some(exp_sys) = expected_system_prompt_sha256 {
            if manifest.system_prompt_sha256.as_deref() != Some(exp_sys) {
                return Err(MindfallError::Validation(format!(
                    "KV page {pref} system_prompt_sha256 mismatch"
                )));
            }
        }
        let raw_bytes = read_bounded_file(
            &store.root().join(format!("{pref}.raw")),
            MAX_MONGREL_KV_BLOB_BYTES,
        )?;
        if sha256_bytes_hex(&raw_bytes) != manifest.content_hash {
            return Err(MindfallError::Validation(format!(
                "KV page {pref} corrupted raw payload (SHA-256 mismatch)"
            )));
        }
        let lat_bytes = read_bounded_file(
            &store.root().join(format!("{pref}.lat")),
            MAX_MONGREL_KV_BLOB_BYTES,
        )?;
        if compute_combined_checksum(&raw_bytes, Some(&lat_bytes)) != manifest.checksum {
            return Err(MindfallError::Validation(format!(
                "KV page {pref} corrupted combined payload (checksum mismatch)"
            )));
        }
        let blob =
            verify_manifest_and_mongrel_kv_blob(&manifest, Some(&lat_bytes))?.ok_or_else(|| {
                MindfallError::Validation(format!("KV page {pref} missing MongrelKV payload"))
            })?;
        let quant_matches = match expected_quant {
            ExpectedPageQuant::UniformV1(q) => !blob.is_mixed_v2 && blob.quant == q,
            ExpectedPageQuant::MixedV2 => blob.is_mixed_v2,
        };
        if blob.scope != expected_scope || !quant_matches {
            return Err(MindfallError::Validation(format!(
                "KV page {pref} ({}/{}) does not match expected ({}/{})",
                blob.scope.as_str(),
                blob.effective_quant_str(),
                expected_scope.as_str(),
                expected_quant.as_str()
            )));
        }
        loaded.push((manifest, lat_bytes, blob));
    }

    let mut segments = Vec::new();
    let mut cursor = 0usize;
    if system_tokens > 0 {
        segments.push(KvSegmentSpan {
            kind: KvSegmentKind::System,
            token_start: cursor,
            token_len: system_tokens,
        });
        cursor = cursor.saturating_add(system_tokens);
    }
    if query_tokens > 0 {
        segments.push(KvSegmentSpan {
            kind: KvSegmentKind::Query,
            token_start: cursor,
            token_len: query_tokens,
        });
        cursor = cursor.saturating_add(query_tokens);
    }
    let mut slots = Vec::with_capacity(loaded.len());
    let mut ordered_revisions = Vec::with_capacity(loaded.len());
    let mut total_evidence_tokens = 0usize;
    let mut total_blob_bytes = 0usize;
    let mut expected_pos_contract: Option<String> = None;
    let mut plan_system_prompt_sha256: Option<Option<String>> =
        expected_system_prompt_sha256.map(|s| Some(s.to_string()));
    for (manifest, lat_bytes, blob) in &loaded {
        let t_len = blob.n_tokens as usize;
        segments.push(KvSegmentSpan {
            kind: KvSegmentKind::EvidenceBlock {
                memory_id: manifest.memory_id,
                principal_id: req_tenant,
            },
            token_start: cursor,
            token_len: t_len,
        });
        slots.push(AuthorizedKvPageSlot {
            page_ref: manifest.payload_reference.clone(),
            memory_id: manifest.memory_id,
            revision_id: manifest.revision_id,
            token_start: cursor,
            token_len: t_len,
            blob_bytes: lat_bytes.len(),
            content_hash: manifest.content_hash.clone(),
        });
        ordered_revisions.push((
            manifest.memory_id,
            manifest.revision_id,
            manifest.content_hash.clone(),
        ));
        if manifest.position_contract.is_empty() {
            return Err(MindfallError::Validation(format!(
                "KV page {} has empty position_contract",
                manifest.payload_reference
            )));
        }
        match &expected_pos_contract {
            None => expected_pos_contract = Some(manifest.position_contract.clone()),
            Some(exp) if exp != &manifest.position_contract => {
                return Err(MindfallError::Validation(format!(
                    "KV page {} position_contract '{}' != plan contract '{exp}'",
                    manifest.payload_reference, manifest.position_contract
                )));
            }
            Some(_) => {}
        }
        match &plan_system_prompt_sha256 {
            None => plan_system_prompt_sha256 = Some(manifest.system_prompt_sha256.clone()),
            Some(exp_sys) if exp_sys != &manifest.system_prompt_sha256 => {
                return Err(MindfallError::Validation(format!(
                    "KV page {} system_prompt_sha256 {:?} conflicts with plan {:?}",
                    manifest.payload_reference, manifest.system_prompt_sha256, exp_sys
                )));
            }
            Some(_) => {}
        }
        cursor = cursor.saturating_add(t_len);
        total_evidence_tokens = total_evidence_tokens.saturating_add(t_len);
        total_blob_bytes = total_blob_bytes.saturating_add(lat_bytes.len());
    }
    let pos_contract = expected_pos_contract.unwrap_or_default();
    let resolved_system_prompt_sha256 = plan_system_prompt_sha256.flatten();
    validate_segmented_layout(&segments, req_tenant)?;

    let (format_version, layer_quants) = match expected_quant {
        ExpectedPageQuant::MixedV2 => {
            let mut lqs: Vec<(u16, KvQuantKind)> = loaded
                .first()
                .map(|(_, _, b)| {
                    b.layers
                        .iter()
                        .map(|l| (l.layer_id, l.effective_quant(b.quant)))
                        .collect()
                })
                .unwrap_or_default();
            lqs.sort_by_key(|&(lid, _)| lid);
            // Verify every page in the mixed-v2 plan uses the exact same per-layer quant map.
            for (m, _, b) in loaded.iter().skip(1) {
                let mut other: Vec<(u16, KvQuantKind)> = b
                    .layers
                    .iter()
                    .map(|l| (l.layer_id, l.effective_quant(b.quant)))
                    .collect();
                other.sort_by_key(|&(lid, _)| lid);
                if other != lqs {
                    return Err(MindfallError::Validation(format!(
                        "KV page {} mixed_v2 per-layer quant map conflicts with plan",
                        m.payload_reference
                    )));
                }
            }
            (Some(MONGREL_KV_VERSION_V2), Some(lqs))
        }
        ExpectedPageQuant::UniformV1(_) => (None, None),
    };
    let prefix_key = MongrelKvPrefixKeyInput {
        tenant_id: req_tenant,
        repo_id: req_repo,
        snapshot_epoch,
        policy_generation: min_policy_gen,
        ordered_revisions,
        tokenizer_fingerprint: expected_tokenizer_fp.to_string(),
        model_fingerprint: expected_model_fp.to_string(),
        adapter_fingerprint: expected_adapter_fp.map(str::to_string),
        scope: expected_scope,
        quant: expected_quant.key_quant(),
        position_contract: pos_contract,
        format_version,
        layer_quants,
        system_prompt_sha256: resolved_system_prompt_sha256,
    }
    .compute_hex()?;

    // Stage all admissions atomically on a clone, temporarily pinning requested slots so
    // page B evicts unrelated unpinned entries rather than page A when all requested slots fit.
    let mut staged_ws = working_set.clone();
    let mut cache_keys = Vec::with_capacity(slots.len());
    for slot in &slots {
        let cache_key = format!(
            "mongrelkv:{req_tenant}:{req_repo}:{}:{}",
            slot.page_ref, slot.revision_id
        );
        staged_ws.admit(cache_key.clone(), slot.blob_bytes, tenant_u64, 1, true)?;
        cache_keys.push(cache_key);
    }
    for ck in &cache_keys {
        if staged_ws.get(ck).is_none() {
            return Err(MindfallError::Protocol(format!(
                "working-set budget cannot hold all plan slots simultaneously (evicted '{ck}')"
            )));
        }
    }
    for ck in &cache_keys {
        staged_ws.unpin(ck)?;
    }
    *working_set = staged_ws;

    Ok(AuthorizedKvInjectionPlan {
        prefix_key,
        total_evidence_tokens,
        total_blob_bytes,
        slots,
        segments,
    })
}

/// Persisted append-only scoped page catalog inside a `MemoryPageStore`.
///
/// Rebuildable at any time from published `*.manifest.json` files on disk.
pub const PAGE_CATALOG_FILENAME: &str = "_mindfall_page_catalog.jsonl";
const PAGE_CATALOG_VERSION: u32 = 2;
const MAX_PAGE_CATALOG_BYTES: usize = 64 * 1024 * 1024;

fn hash_mkkv_exact_bundle(tenant_id: i64, constituents: &[i64]) -> u64 {
    let mut buf = Vec::with_capacity(24 + constituents.len().saturating_mul(8));
    buf.extend_from_slice(b"mkkv_exact_v1\0");
    buf.extend_from_slice(&tenant_id.to_le_bytes());
    buf.extend_from_slice(&(constituents.len() as u64).to_le_bytes());
    for &cid in constituents {
        buf.extend_from_slice(&cid.to_le_bytes());
    }
    xxh3_64(&buf)
}

fn hash_hybrid_ordered_revisions(ordered_revisions: &[OrderedRevision]) -> u64 {
    let mut buf = Vec::with_capacity(32 + ordered_revisions.len().saturating_mul(88));
    buf.extend_from_slice(b"hybrid_revs_v1\0");
    buf.extend_from_slice(&(ordered_revisions.len() as u64).to_le_bytes());
    for rev in ordered_revisions {
        buf.extend_from_slice(&rev.memory_id.to_le_bytes());
        buf.extend_from_slice(&rev.revision_id.to_le_bytes());
        buf.extend_from_slice(&(rev.content_hash.len() as u64).to_le_bytes());
        buf.extend_from_slice(rev.content_hash.as_bytes());
    }
    xxh3_64(&buf)
}

fn hash_hybrid_exact_bundle_from_digest(
    family: &str,
    tenant_id: i64,
    revisions_digest: u64,
) -> u64 {
    let mut buf = Vec::with_capacity(48 + family.len());
    buf.extend_from_slice(b"hybrid_exact_v2\0");
    buf.extend_from_slice(&(family.len() as u64).to_le_bytes());
    buf.extend_from_slice(family.as_bytes());
    buf.extend_from_slice(&tenant_id.to_le_bytes());
    buf.extend_from_slice(&revisions_digest.to_le_bytes());
    xxh3_64(&buf)
}

fn hash_hybrid_exact_bundle(
    family: &str,
    tenant_id: i64,
    ordered_revisions: &[OrderedRevision],
) -> u64 {
    let rev_digest = hash_hybrid_ordered_revisions(ordered_revisions);
    hash_hybrid_exact_bundle_from_digest(family, tenant_id, rev_digest)
}

/// Snapshot of `MemoryPageStore` filesystem / catalog I/O counters for observability
/// and scaling regression verification.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageStoreMetricsSnapshot {
    pub dir_scans: u64,
    pub manifest_opens: u64,
    pub json_parses: u64,
    pub catalog_hits: u64,
    pub catalog_rebuilds: u64,
    #[serde(default)]
    pub catalog_candidates_examined: u64,
}

#[derive(Debug, Default)]
struct PageStoreMetrics {
    dir_scans: AtomicU64,
    manifest_opens: AtomicU64,
    json_parses: AtomicU64,
    catalog_hits: AtomicU64,
    catalog_rebuilds: AtomicU64,
    catalog_candidates_examined: AtomicU64,
}

impl PageStoreMetrics {
    fn snapshot(&self) -> PageStoreMetricsSnapshot {
        PageStoreMetricsSnapshot {
            dir_scans: self.dir_scans.load(Ordering::Relaxed),
            manifest_opens: self.manifest_opens.load(Ordering::Relaxed),
            json_parses: self.json_parses.load(Ordering::Relaxed),
            catalog_hits: self.catalog_hits.load(Ordering::Relaxed),
            catalog_rebuilds: self.catalog_rebuilds.load(Ordering::Relaxed),
            catalog_candidates_examined: self.catalog_candidates_examined.load(Ordering::Relaxed),
        }
    }

    fn reset(&self) {
        self.dir_scans.store(0, Ordering::Relaxed);
        self.manifest_opens.store(0, Ordering::Relaxed);
        self.json_parses.store(0, Ordering::Relaxed);
        self.catalog_hits.store(0, Ordering::Relaxed);
        self.catalog_rebuilds.store(0, Ordering::Relaxed);
        self.catalog_candidates_examined.store(0, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DirStamp {
    mtime_sec: i64,
    mtime_nsec: u32,
    ctime_sec: i64,
    ctime_nsec: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileIdentity {
    dev: u64,
    ino: u64,
}

fn dir_stamp(path: &Path) -> Option<DirStamp> {
    let md = fs::metadata(path).ok()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        Some(DirStamp {
            mtime_sec: md.mtime(),
            mtime_nsec: md.mtime_nsec() as u32,
            ctime_sec: md.ctime(),
            ctime_nsec: md.ctime_nsec() as u32,
        })
    }
    #[cfg(not(unix))]
    {
        let mtime = md
            .modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?;
        Some(DirStamp {
            mtime_sec: mtime.as_secs() as i64,
            mtime_nsec: mtime.subsec_nanos(),
            ctime_sec: 0,
            ctime_nsec: 0,
        })
    }
}

fn file_identity_and_len_from_md(md: &fs::Metadata) -> Option<(FileIdentity, u64)> {
    if !md.is_file() {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        Some((
            FileIdentity {
                dev: md.dev(),
                ino: md.ino(),
            },
            md.len(),
        ))
    }
    #[cfg(not(unix))]
    {
        let mtime = md
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        Some((FileIdentity { dev: 0, ino: mtime }, md.len()))
    }
}

fn file_identity_and_len(path: &Path) -> Option<(FileIdentity, u64)> {
    let md = fs::metadata(path).ok()?;
    file_identity_and_len_from_md(&md)
}

fn file_mtime_from_md(md: &fs::Metadata) -> Option<(i64, u32)> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        Some((md.mtime(), md.mtime_nsec() as u32))
    }
    #[cfg(not(unix))]
    {
        let mtime = md
            .modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?;
        Some((mtime.as_secs() as i64, mtime.subsec_nanos()))
    }
}

fn catalog_mtime_is_fresh(cat_mtime: Option<(i64, u32)>, cur_dir_stamp: Option<DirStamp>) -> bool {
    match (cat_mtime, cur_dir_stamp) {
        (Some(cm), Some(ds)) => cm >= (ds.mtime_sec, ds.mtime_nsec),
        (Some(_), None) => true,
        (None, _) => false,
    }
}

fn is_readonly_or_permission_io_err(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::ReadOnlyFilesystem
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InFlightPrefixWalAppend {
    writer_id: u64,
    wal_identity: FileIdentity,
    min_len: u64,
    max_len: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PrefixIndexDiskCache {
    ckpt_identity: FileIdentity,
    ckpt_len: u64,
    ckpt_disk_revision: u64,
    ckpt_xxh3: u64,
    wal_identity: Option<FileIdentity>,
    wal_len: u64,
    wal_records: usize,
    tombstone_count: usize,
    tombstones_json_bytes: u64,
    merged_disk_entries_json_bytes: u64,
    disk_revision: u64,
    last_writer_id: u64,
    last_writer_generation: u64,
    last_writer_seq: u64,
    max_tombstone_rev: u64,
    tombstone_horizon_rev: u64,
    max_foreign_tombstone_rev: u64,
    foreign_horizon_rev: u64,
    has_external_merged_entries: bool,
    /// If `Some(w)`, every tombstone currently persisted on disk was written solely by writer `w`.
    /// When `None` (or `Some(other != w)`), writer `w` must reconcile against on-disk tombstones
    /// until `w.reconciled_disk_revision >= max_foreign_tombstone_rev`.
    tombstones_only_from_writer: Option<u64>,
    /// Bounded in-flight WAL append window owned by this process under `_lock` so the same
    /// writer's concurrent foreground readers do not false-miss and cold-reload during `fsync`.
    in_flight_wal: Option<InFlightPrefixWalAppend>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct PageCatalogEntry {
    page_ref: String,
    tenant_id: i64,
    repo_id: i64,
    memory_id: i64,
    constituent_memory_ids: Vec<i64>,
    representation_kind: String,
    quantization: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hybrid_family: Option<String>,
    is_composite: bool,
    policy_generation: u64,
    revision_id: i64,
    valid_from_ts: i64,
    constituents_valid: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    exact_bundle_hash: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hybrid_revisions_digest: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    media_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mmproj_fingerprint: Option<String>,
}

impl PageCatalogEntry {
    fn from_manifest(manifest: &MemoryPageManifest) -> Self {
        let hybrid_family = manifest.hybrid_family().map(|f| f.as_str().to_string());
        let is_mkkv =
            manifest.representation_kind == "mongrel_kv" && manifest.quantization == "mixed_v2";
        let is_composite_hybrid = manifest.is_composite() && hybrid_family.is_some();
        let mut constituents = Vec::new();
        let mut seen = HashSet::new();
        let mut constituents_valid = true;
        if is_composite_hybrid && manifest.validate_multimodal_fields().is_err() {
            // Multimodal-invalid composite hybrid manifest (e.g. malformed `media_digest` or
            // `mmproj_fingerprint`, or incomplete multimodal field combos): fail closed in the
            // catalog by marking `constituents_valid = false` with empty constituents so
            // `validate_v2()` accepts it without infinite rebuilds while all exact-bundle and
            // multimodal lookups exclude it.
            constituents_valid = false;
        } else if manifest.is_composite() && !manifest.ordered_revisions.is_empty() {
            for rev in &manifest.ordered_revisions {
                if seen.insert(rev.memory_id) {
                    constituents.push(rev.memory_id);
                }
            }
        } else if is_composite_hybrid {
            constituents_valid = false;
        } else if let Ok(ids) = manifest.resolve_constituent_memory_ids(&[], &[]) {
            for id in ids {
                if seen.insert(id) {
                    constituents.push(id);
                }
            }
            if is_mkkv && constituents.is_empty() {
                constituents_valid = false;
            }
        } else {
            constituents_valid = false;
            constituents.push(manifest.memory_id);
        }
        let (exact_bundle_hash, hybrid_revisions_digest) = if is_mkkv && constituents_valid {
            (
                Some(hash_mkkv_exact_bundle(
                    manifest.principal_scope.0,
                    &constituents,
                )),
                None,
            )
        } else if is_composite_hybrid && constituents_valid {
            let fam = hybrid_family.as_deref().unwrap();
            let rev_digest = hash_hybrid_ordered_revisions(&manifest.ordered_revisions);
            (
                Some(hash_hybrid_exact_bundle_from_digest(
                    fam,
                    manifest.principal_scope.0,
                    rev_digest,
                )),
                Some(rev_digest),
            )
        } else {
            (None, None)
        };
        let is_qwen4_composite =
            is_composite_hybrid && constituents_valid && hybrid_family.as_deref() == Some("qwen4");
        let media_digest = if is_qwen4_composite {
            manifest
                .media_digest
                .as_deref()
                .map(str::to_ascii_lowercase)
        } else {
            None
        };
        let mmproj_fingerprint = if is_qwen4_composite {
            manifest
                .mmproj_fingerprint
                .as_deref()
                .map(str::to_ascii_lowercase)
        } else {
            None
        };
        Self {
            page_ref: manifest.payload_reference.clone(),
            tenant_id: manifest.principal_scope.0,
            repo_id: manifest.principal_scope.1,
            memory_id: manifest.memory_id,
            constituent_memory_ids: constituents,
            representation_kind: manifest.representation_kind.clone(),
            quantization: manifest.quantization.clone(),
            hybrid_family,
            is_composite: manifest.is_composite(),
            policy_generation: manifest.policy_generation,
            revision_id: manifest.revision_id,
            valid_from_ts: manifest.valid_from_ts,
            constituents_valid,
            exact_bundle_hash,
            hybrid_revisions_digest,
            media_digest,
            mmproj_fingerprint,
        }
    }

    fn is_mkkv_v2(&self) -> bool {
        self.representation_kind == "mongrel_kv" && self.quantization == "mixed_v2"
    }

    fn effective_mkkv_exact_hash(&self) -> u64 {
        self.exact_bundle_hash
            .unwrap_or_else(|| hash_mkkv_exact_bundle(self.tenant_id, &self.constituent_memory_ids))
    }

    /// Strictly validate version-2 catalog entry completeness and exact-bundle hash consistency.
    /// Any incomplete or inconsistent entry fails closed so `ensure_catalog_fresh` rebuilds from
    /// authoritative manifests on disk. Every manifest parseable by `try_read_manifest` satisfies
    /// `PageCatalogEntry::from_manifest(&m).validate_v2() == true`.
    fn validate_v2(&self) -> bool {
        if validate_safe_ref(&self.page_ref).is_err() {
            return false;
        }
        let expected_family = HybridFamily::from_representation_kind(&self.representation_kind)
            .map(HybridFamily::as_str);
        if self.hybrid_family.as_deref() != expected_family {
            return false;
        }
        if self.constituents_valid {
            let mut seen = HashSet::with_capacity(self.constituent_memory_ids.len());
            if !self
                .constituent_memory_ids
                .iter()
                .all(|cid| seen.insert(*cid))
            {
                return false;
            }
        }
        if let Some(ref md) = self.media_digest {
            if !self.is_composite
                || !self.constituents_valid
                || self.hybrid_family.as_deref() != Some("qwen4")
                || !is_valid_nonzero_hex64(md)
                || md.bytes().any(|b| b.is_ascii_uppercase())
            {
                return false;
            }
        }
        if let Some(ref fp) = self.mmproj_fingerprint {
            if !self.is_composite
                || !self.constituents_valid
                || self.hybrid_family.as_deref() != Some("qwen4")
                || !is_valid_nonzero_hex64(fp)
                || fp.bytes().any(|b| b.is_ascii_uppercase())
            {
                return false;
            }
        }
        if self.is_mkkv_v2() {
            if self.hybrid_revisions_digest.is_some() {
                return false;
            }
            if self.constituents_valid {
                !self.constituent_memory_ids.is_empty()
                    && self.exact_bundle_hash
                        == Some(hash_mkkv_exact_bundle(
                            self.tenant_id,
                            &self.constituent_memory_ids,
                        ))
            } else {
                self.exact_bundle_hash.is_none()
                    && (self.constituent_memory_ids.is_empty()
                        || self.constituent_memory_ids.as_slice() == [self.memory_id])
            }
        } else if self.is_composite {
            if let Some(fam) = self.hybrid_family.as_deref() {
                if self.constituents_valid {
                    !self.constituent_memory_ids.is_empty()
                        && self.hybrid_revisions_digest.is_some_and(|rev_digest| {
                            self.exact_bundle_hash
                                == Some(hash_hybrid_exact_bundle_from_digest(
                                    fam,
                                    self.tenant_id,
                                    rev_digest,
                                ))
                        })
                } else {
                    self.exact_bundle_hash.is_none()
                        && self.hybrid_revisions_digest.is_none()
                        && self.constituent_memory_ids.is_empty()
                }
            } else {
                self.exact_bundle_hash.is_none() && self.hybrid_revisions_digest.is_none()
            }
        } else {
            self.exact_bundle_hash.is_none() && self.hybrid_revisions_digest.is_none()
        }
    }
}

/// Static ranking key for an MKKV catalog entry: higher static quality sorts FIRST
/// (`constituent_len ASC`, `policy_generation DESC`, `revision_id DESC`, `valid_from_ts DESC`,
/// `page_ref ASC`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct MkkvStaticRankKey {
    constituent_len: usize,
    rev_policy_generation: std::cmp::Reverse<u64>,
    rev_revision_id: std::cmp::Reverse<i64>,
    rev_valid_from_ts: std::cmp::Reverse<i64>,
    page_ref: String,
}

impl MkkvStaticRankKey {
    fn from_entry(entry: &PageCatalogEntry) -> Self {
        Self {
            constituent_len: entry.constituent_memory_ids.len(),
            rev_policy_generation: std::cmp::Reverse(entry.policy_generation),
            rev_revision_id: std::cmp::Reverse(entry.revision_id),
            rev_valid_from_ts: std::cmp::Reverse(entry.valid_from_ts),
            page_ref: entry.page_ref.clone(),
        }
    }

    fn min_for_len(len: usize) -> Self {
        Self {
            constituent_len: len,
            rev_policy_generation: std::cmp::Reverse(u64::MAX),
            rev_revision_id: std::cmp::Reverse(i64::MAX),
            rev_valid_from_ts: std::cmp::Reverse(i64::MAX),
            page_ref: String::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct HybridStaticRankKey {
    rev_policy_generation: std::cmp::Reverse<u64>,
    page_ref: String,
}

impl HybridStaticRankKey {
    fn from_entry(entry: &PageCatalogEntry) -> Self {
        Self {
            rev_policy_generation: std::cmp::Reverse(entry.policy_generation),
            page_ref: entry.page_ref.clone(),
        }
    }
}

/// Complete ranking key mirroring `MindfallRuntime::resolve_kv_page_from_store`'s exact
/// 11-tuple candidate ordering (`Ord` places higher-ranked candidates GREATER for `BinaryHeap`).
#[derive(Debug, Clone, PartialEq, Eq)]
struct MkkvFullRankKey {
    exact_ordered_match: bool,
    weighted_coverage: u64,
    matched_count: usize,
    unwanted_count: usize,
    exact_prefix_match: bool,
    ordered_prefix_len: usize,
    primary_rank: usize,
    policy_generation: u64,
    revision_id: i64,
    valid_from_ts: i64,
    page_ref_is_max_bound: bool,
    page_ref: String,
}

impl Ord for MkkvFullRankKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.exact_ordered_match
            .cmp(&other.exact_ordered_match)
            .then_with(|| self.weighted_coverage.cmp(&other.weighted_coverage))
            .then_with(|| self.matched_count.cmp(&other.matched_count))
            .then_with(|| other.unwanted_count.cmp(&self.unwanted_count))
            .then_with(|| self.exact_prefix_match.cmp(&other.exact_prefix_match))
            .then_with(|| self.ordered_prefix_len.cmp(&other.ordered_prefix_len))
            .then_with(|| other.primary_rank.cmp(&self.primary_rank))
            .then_with(|| self.policy_generation.cmp(&other.policy_generation))
            .then_with(|| self.revision_id.cmp(&other.revision_id))
            .then_with(|| self.valid_from_ts.cmp(&other.valid_from_ts))
            .then_with(|| self.page_ref_is_max_bound.cmp(&other.page_ref_is_max_bound))
            .then_with(|| other.page_ref.cmp(&self.page_ref))
    }
}

impl PartialOrd for MkkvFullRankKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTermBucket {
    Long,
    Short(usize),
}

#[derive(Debug, Clone)]
struct ActiveTermScan {
    rank: usize,
    mem_id: i64,
    long_start_len: usize,
    bucket: ActiveTermBucket,
    last_key: Option<MkkvStaticRankKey>,
}

/// Stateful, zero-lock-held-I/O streaming candidate ranker for automatic MKKV page resolution.
///
/// Yields candidate `page_ref`s in provably identical global rank order to scanning and sorting
/// every manifest on disk, while resolving exact-bundle queries and hot-key partial-coverage
/// queries in O(1) examined entries and O(1) manifest opens.
#[derive(Debug, Clone)]
pub struct MkkvCandidateCursor {
    tenant_id: i64,
    desired_memory_ids: Vec<i64>,
    desired_first_valid_from_ts: Option<i64>,
    rank_map: HashMap<i64, usize>,
    inactive_hit_ids: HashSet<i64>,
    catalog_version: u64,
    initialized: bool,
    foreign_mode: bool,
    foreign_queue: VecDeque<String>,
    exact_checked: bool,
    /// Remaining unscanned active term ranks (indices into `desired_memory_ids`).
    unscanned_ranks: Vec<usize>,
    active_scan: Option<ActiveTermScan>,
    inactive_scanned: bool,
    seen_refs: HashSet<String>,
    yielded_refs: HashSet<String>,
    excluded_memory_ids: HashSet<i64>,
    heap: BinaryHeap<MkkvFullRankKey>,
}

impl MkkvCandidateCursor {
    /// Exclude additional memory IDs (already covered by previously selected superpage sources)
    /// so subsequent candidate batches skip overlapping pages and hot buckets in O(1).
    pub fn exclude_memory_ids(&mut self, ids: impl IntoIterator<Item = i64>) {
        let mut changed = false;
        for id in ids {
            if self.excluded_memory_ids.insert(id) {
                changed = true;
            }
        }
        if changed {
            self.unscanned_ranks.retain(|&r| {
                !self
                    .excluded_memory_ids
                    .contains(&self.desired_memory_ids[r])
            });
            if let Some(ref active) = self.active_scan {
                if self.excluded_memory_ids.contains(&active.mem_id) {
                    self.active_scan = None;
                }
            }
        }
    }

    fn reset_scan_preserving_yielded(&mut self, new_version: u64) {
        self.catalog_version = new_version;
        self.initialized = false;
        self.foreign_mode = false;
        self.foreign_queue.clear();
        self.exact_checked = false;
        self.unscanned_ranks.clear();
        self.active_scan = None;
        self.inactive_scanned = false;
        self.seen_refs.clear();
        self.heap.clear();
    }

    fn score_entry(&self, entry: &PageCatalogEntry) -> Option<MkkvFullRankKey> {
        if !entry.is_mkkv_v2() || !entry.constituents_valid {
            return None;
        }
        if !self.excluded_memory_ids.is_empty()
            && (self.excluded_memory_ids.contains(&entry.memory_id)
                || entry
                    .constituent_memory_ids
                    .iter()
                    .any(|cid| self.excluded_memory_ids.contains(cid)))
        {
            return None;
        }
        let constituents = &entry.constituent_memory_ids;
        let mut seen_ids = HashSet::with_capacity(constituents.len());
        let mut matched_count = 0usize;
        let mut weighted_coverage = 0u64;
        let mut hits_inactive = false;
        for &cid in constituents {
            if seen_ids.insert(cid) {
                if let Some(&rank) = self.rank_map.get(&cid) {
                    matched_count = matched_count.saturating_add(1);
                    weighted_coverage = weighted_coverage
                        .saturating_add(1_000_000u64 / ((rank as u64).saturating_add(1)));
                } else if self.inactive_hit_ids.contains(&cid) {
                    hits_inactive = true;
                }
            }
        }
        if matched_count == 0 {
            if hits_inactive {
                return Some(MkkvFullRankKey {
                    exact_ordered_match: false,
                    weighted_coverage: 0,
                    matched_count: 0,
                    unwanted_count: constituents.len(),
                    exact_prefix_match: false,
                    ordered_prefix_len: 0,
                    primary_rank: usize::MAX,
                    policy_generation: entry.policy_generation,
                    revision_id: entry.revision_id,
                    valid_from_ts: entry.valid_from_ts,
                    page_ref_is_max_bound: false,
                    page_ref: entry.page_ref.clone(),
                });
            }
            return None;
        }
        let unwanted_count = constituents.len().saturating_sub(matched_count);
        let ordered_prefix_len = constituents
            .iter()
            .zip(self.desired_memory_ids.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let exact_ordered_match = !self.desired_memory_ids.is_empty()
            && constituents.as_slice() == self.desired_memory_ids.as_slice()
            && self
                .desired_first_valid_from_ts
                .is_none_or(|ts| entry.valid_from_ts == ts);
        let exact_prefix_match = !constituents.is_empty()
            && constituents.len() <= self.desired_memory_ids.len()
            && ordered_prefix_len == constituents.len();
        let primary_rank = self
            .rank_map
            .get(&entry.memory_id)
            .copied()
            .unwrap_or(usize::MAX);
        Some(MkkvFullRankKey {
            exact_ordered_match,
            weighted_coverage,
            matched_count,
            unwanted_count,
            exact_prefix_match,
            ordered_prefix_len,
            primary_rank,
            policy_generation: entry.policy_generation,
            revision_id: entry.revision_id,
            valid_from_ts: entry.valid_from_ts,
            page_ref_is_max_bound: false,
            page_ref: entry.page_ref.clone(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum PageCatalogRecord {
    Header { version: u32 },
    Put { entry: Box<PageCatalogEntry> },
    Remove { page_ref: String },
}

#[derive(Debug, Default)]
struct ScopedPageCatalogState {
    loaded: bool,
    catalog_version: u64,
    log_len: u64,
    log_identity: Option<FileIdentity>,
    known_dir_stamp: Option<DirStamp>,
    entries: HashMap<String, PageCatalogEntry>,
    mkkv_by_memory: HashMap<i64, BTreeSet<String>>,
    mkkv_by_tenant_memory: HashMap<(i64, i64), BTreeSet<MkkvStaticRankKey>>,
    mkkv_exact_by_scope_hash: HashMap<(i64, u64), BTreeSet<MkkvStaticRankKey>>,
    hybrid_by_family: HashMap<String, BTreeSet<String>>,
    hybrid_exact_by_scope_hash: HashMap<(String, i64, u64), BTreeSet<HybridStaticRankKey>>,
    hybrid_by_tenant_media_digest: HashMap<(i64, String), BTreeSet<HybridStaticRankKey>>,
    composite_by_memory: HashMap<i64, BTreeSet<String>>,
}

impl ScopedPageCatalogState {
    fn insert_entry(&mut self, entry: PageCatalogEntry) {
        if self.entries.contains_key(&entry.page_ref) {
            self.remove_entry(&entry.page_ref);
        }
        self.catalog_version = self.catalog_version.saturating_add(1);
        let pref = entry.page_ref.clone();
        if entry.is_mkkv_v2() {
            let rank_key = MkkvStaticRankKey::from_entry(&entry);
            for &mid in &entry.constituent_memory_ids {
                self.mkkv_by_memory
                    .entry(mid)
                    .or_default()
                    .insert(pref.clone());
                self.mkkv_by_tenant_memory
                    .entry((entry.tenant_id, mid))
                    .or_default()
                    .insert(rank_key.clone());
            }
            if entry.constituents_valid && !entry.constituent_memory_ids.is_empty() {
                let h = entry.effective_mkkv_exact_hash();
                self.mkkv_exact_by_scope_hash
                    .entry((entry.tenant_id, h))
                    .or_default()
                    .insert(rank_key);
            }
        }
        if let Some(ref fam) = entry.hybrid_family {
            self.hybrid_by_family
                .entry(fam.clone())
                .or_default()
                .insert(pref.clone());
            if entry.is_composite && entry.constituents_valid {
                let hkey = HybridStaticRankKey::from_entry(&entry);
                if let Some(h) = entry.exact_bundle_hash {
                    self.hybrid_exact_by_scope_hash
                        .entry((fam.clone(), entry.tenant_id, h))
                        .or_default()
                        .insert(hkey.clone());
                }
                if fam == "qwen4" {
                    if let Some(ref md) = entry.media_digest {
                        self.hybrid_by_tenant_media_digest
                            .entry((entry.tenant_id, md.clone()))
                            .or_default()
                            .insert(hkey);
                    }
                }
            }
        }
        if entry.is_composite {
            for &mid in &entry.constituent_memory_ids {
                self.composite_by_memory
                    .entry(mid)
                    .or_default()
                    .insert(pref.clone());
            }
        }
        self.entries.insert(pref, entry);
    }

    fn remove_entry(&mut self, page_ref: &str) {
        let Some(old) = self.entries.remove(page_ref) else {
            return;
        };
        self.catalog_version = self.catalog_version.saturating_add(1);
        if old.is_mkkv_v2() {
            let rank_key = MkkvStaticRankKey::from_entry(&old);
            for &mid in &old.constituent_memory_ids {
                if let Some(bucket) = self.mkkv_by_memory.get_mut(&mid) {
                    bucket.remove(page_ref);
                    if bucket.is_empty() {
                        self.mkkv_by_memory.remove(&mid);
                    }
                }
                if let Some(bucket) = self.mkkv_by_tenant_memory.get_mut(&(old.tenant_id, mid)) {
                    bucket.remove(&rank_key);
                    if bucket.is_empty() {
                        self.mkkv_by_tenant_memory.remove(&(old.tenant_id, mid));
                    }
                }
            }
            if old.constituents_valid && !old.constituent_memory_ids.is_empty() {
                let h = old.effective_mkkv_exact_hash();
                if let Some(bucket) = self.mkkv_exact_by_scope_hash.get_mut(&(old.tenant_id, h)) {
                    bucket.remove(&rank_key);
                    if bucket.is_empty() {
                        self.mkkv_exact_by_scope_hash.remove(&(old.tenant_id, h));
                    }
                }
            }
        }
        if let Some(ref fam) = old.hybrid_family {
            if let Some(bucket) = self.hybrid_by_family.get_mut(fam) {
                bucket.remove(page_ref);
                if bucket.is_empty() {
                    self.hybrid_by_family.remove(fam);
                }
            }
            if old.is_composite && old.constituents_valid {
                let hkey = HybridStaticRankKey::from_entry(&old);
                if let Some(h) = old.exact_bundle_hash {
                    if let Some(bucket) =
                        self.hybrid_exact_by_scope_hash
                            .get_mut(&(fam.clone(), old.tenant_id, h))
                    {
                        bucket.remove(&hkey);
                        if bucket.is_empty() {
                            self.hybrid_exact_by_scope_hash.remove(&(
                                fam.clone(),
                                old.tenant_id,
                                h,
                            ));
                        }
                    }
                }
                if fam == "qwen4" {
                    if let Some(ref md) = old.media_digest {
                        if let Some(bucket) = self
                            .hybrid_by_tenant_media_digest
                            .get_mut(&(old.tenant_id, md.clone()))
                        {
                            bucket.remove(&hkey);
                            if bucket.is_empty() {
                                self.hybrid_by_tenant_media_digest
                                    .remove(&(old.tenant_id, md.clone()));
                            }
                        }
                    }
                }
            }
        }
        if old.is_composite {
            for &mid in &old.constituent_memory_ids {
                if let Some(bucket) = self.composite_by_memory.get_mut(&mid) {
                    bucket.remove(page_ref);
                    if bucket.is_empty() {
                        self.composite_by_memory.remove(&mid);
                    }
                }
            }
        }
    }
}

struct DirWriteGuard<'a> {
    store: &'a MemoryPageStore,
}

impl<'a> DirWriteGuard<'a> {
    fn enter(store: &'a MemoryPageStore) -> Self {
        store.dir_writes_inflight.fetch_add(1, Ordering::AcqRel);
        Self { store }
    }
}

impl Drop for DirWriteGuard<'_> {
    fn drop(&mut self) {
        self.store.note_known_dir_stamp();
        self.store
            .dir_writes_inflight
            .fetch_sub(1, Ordering::AcqRel);
    }
}

/// Directory-backed immutable staging store for versioned memory pages (P4.3).
///
/// Always stages into `*.tmp` and atomically renames into place; never mutates
/// existing published pages in place.
#[derive(Debug, Clone)]
pub struct MemoryPageStore {
    root: PathBuf,
    canonical_root: PathBuf,
    metrics: Arc<PageStoreMetrics>,
    catalog: Arc<Mutex<ScopedPageCatalogState>>,
    dir_writes_inflight: Arc<AtomicUsize>,
    catalog_publish_epoch: Arc<AtomicU64>,
    prefix_index_cache: Arc<Mutex<Option<PrefixIndexDiskCache>>>,
    max_catalog_bytes: usize,
}

pub fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    digest_to_hex(&hasher.finalize())
}

fn validate_safe_ref(page_ref: &str) -> Result<()> {
    if page_ref.is_empty()
        || page_ref.contains('/')
        || page_ref.contains('\\')
        || page_ref.contains("..")
        || page_ref.contains('\0')
    {
        return Err(MindfallError::Validation(format!(
            "invalid payload_reference '{page_ref}'"
        )));
    }
    Ok(())
}

/// Maximum permitted size of a serialized page manifest JSON file (1 MiB).
pub const MAX_MANIFEST_BYTES: usize = 1024 * 1024;

impl MemoryPageStore {
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let root_buf = root.as_ref().to_path_buf();
        if !root_buf.is_dir() {
            fs::create_dir_all(&root_buf)
                .map_err(|e| MindfallError::Runtime(format!("create page store dir: {e}")))?;
        }
        let canonical_root = fs::canonicalize(&root_buf).unwrap_or_else(|_| root_buf.clone());
        Ok(Self {
            root: root_buf,
            canonical_root,
            metrics: Arc::new(PageStoreMetrics::default()),
            catalog: Arc::new(Mutex::new(ScopedPageCatalogState::default())),
            dir_writes_inflight: Arc::new(AtomicUsize::new(0)),
            catalog_publish_epoch: Arc::new(AtomicU64::new(0)),
            prefix_index_cache: Arc::new(Mutex::new(None)),
            max_catalog_bytes: MAX_PAGE_CATALOG_BYTES,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub(crate) fn canonical_root(&self) -> &Path {
        &self.canonical_root
    }

    /// Snapshot filesystem / catalog metrics recorded by this `MemoryPageStore` handle.
    pub fn metrics_snapshot(&self) -> PageStoreMetricsSnapshot {
        self.metrics.snapshot()
    }

    /// Reset filesystem / catalog metric counters on this `MemoryPageStore` handle.
    pub fn reset_metrics(&self) {
        self.metrics.reset();
    }

    fn note_known_dir_stamp(&self) {
        // Compute `dir_stamp` completely OUTSIDE `self.catalog` mutex (zero lock-held I/O).
        let stamp = dir_stamp(&self.root);
        if let Ok(mut cat) = self.catalog.lock() {
            if cat.loaded {
                cat.known_dir_stamp = stamp;
            }
        }
    }

    /// Advance `_mindfall_page_catalog.jsonl`'s mtime to `>= dir.mtime` (without altering
    /// file identity, length, or the parent directory's mtime) after an authorized internal
    /// write under `_mindfall_pages.lock`, so cold handles can distinguish legitimate writes
    /// from external drops or crash-window half-publishes with zero directory scans.
    fn sync_catalog_mtime_to_dir_locked(&self) {
        let path = self.catalog_path();
        let Ok(f) = fs::OpenOptions::new().write(true).open(&path) else {
            return;
        };
        let now = std::time::SystemTime::now();
        let target = fs::metadata(&self.root)
            .ok()
            .and_then(|md| md.modified().ok())
            .map_or(now, |dm| dm.max(now));
        let _ = f.set_modified(target);
    }

    /// Return `true` iff on-disk `_mindfall_prefix_kv_index.json` (+ companion delta WAL)
    /// may contain tombstones or a pruned tombstone horizon from an external writer newer
    /// than `reconciled_disk_revision` (O(1) fast check on uncontended Unix path).
    pub(crate) fn prefix_index_may_have_external_tombstones_after(
        &self,
        writer_id: u64,
        reconciled_disk_revision: u64,
    ) -> bool {
        let target = self.root.join(PREFIX_KV_INDEX_FILENAME);
        let wal_target = self.root.join(PREFIX_KV_INDEX_WAL_FILENAME);
        let Some((cur_id, cur_len)) = file_identity_and_len(&target) else {
            // If an orphan WAL exists without a base checkpoint, return true so load_from_store
            // fails closed rather than silently treating the store as clean.
            return wal_target.exists();
        };
        let cur_wal = file_identity_and_len(&wal_target);
        let cur_wal_id = cur_wal.map(|(id, _)| id);
        let cur_wal_len = cur_wal.map_or(0, |(_, len)| len);
        #[cfg(unix)]
        if let Ok(guard) = self.prefix_index_cache.lock() {
            if let Some(cached) = *guard {
                let wal_matches_committed =
                    cached.wal_identity == cur_wal_id && cached.wal_len == cur_wal_len;
                let wal_matches_in_flight = cached.in_flight_wal.is_some_and(|inf| {
                    inf.writer_id == writer_id
                        && cur_wal_id == Some(inf.wal_identity)
                        && cur_wal_len >= inf.min_len
                        && cur_wal_len <= inf.max_len
                });
                if cached.ckpt_identity == cur_id
                    && cached.ckpt_len == cur_len
                    && (wal_matches_committed || wal_matches_in_flight)
                    && cached.last_writer_id == writer_id
                    && (cached.tombstones_only_from_writer == Some(writer_id)
                        || (cached.max_foreign_tombstone_rev <= reconciled_disk_revision
                            && cached.foreign_horizon_rev <= reconciled_disk_revision))
                {
                    return false;
                }
            }
        }
        #[cfg(not(unix))]
        let _ = (
            cur_id,
            cur_len,
            cur_wal_id,
            cur_wal_len,
            writer_id,
            reconciled_disk_revision,
        );
        true
    }

    /// Observe the current on-disk `PrefixKvCacheIndex` `disk_revision` (O(1) stat-cached on
    /// Unix; falls back to bounded read if cache is cold or checkpoint/WAL files changed).
    pub(crate) fn current_prefix_index_disk_revision(&self) -> u64 {
        let target = self.root.join(PREFIX_KV_INDEX_FILENAME);
        let wal_target = self.root.join(PREFIX_KV_INDEX_WAL_FILENAME);
        let Some((cur_id, cur_len)) = file_identity_and_len(&target) else {
            return 0;
        };
        let cur_wal = file_identity_and_len(&wal_target);
        let cur_wal_id = cur_wal.map(|(id, _)| id);
        let cur_wal_len = cur_wal.map_or(0, |(_, len)| len);
        #[cfg(unix)]
        if let Ok(guard) = self.prefix_index_cache.lock() {
            if let Some(cached) = *guard {
                let wal_matches_committed =
                    cached.wal_identity == cur_wal_id && cached.wal_len == cur_wal_len;
                let wal_matches_in_flight = cached.in_flight_wal.is_some_and(|inf| {
                    cur_wal_id == Some(inf.wal_identity)
                        && cur_wal_len >= inf.min_len
                        && cur_wal_len <= inf.max_len
                });
                if cached.ckpt_identity == cur_id
                    && cached.ckpt_len == cur_len
                    && (wal_matches_committed || wal_matches_in_flight)
                {
                    // Conservative lower bound: returns the already-committed `disk_revision`
                    // strictly below any in-flight WAL append so concurrent tombstones always supersede.
                    return cached.disk_revision;
                }
            }
        }
        #[cfg(not(unix))]
        let _ = (cur_id, cur_len, cur_wal_id, cur_wal_len);
        PrefixKvCacheIndex::load_from_store(self)
            .map(|idx| idx.base_disk_revision())
            .unwrap_or(0)
    }

    fn catalog_path(&self) -> PathBuf {
        self.root.join(PAGE_CATALOG_FILENAME)
    }

    fn serialize_catalog_file(entries: &HashMap<String, PageCatalogEntry>) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(entries.len().saturating_mul(160).saturating_add(64));
        serde_json::to_writer(
            &mut out,
            &PageCatalogRecord::Header {
                version: PAGE_CATALOG_VERSION,
            },
        )?;
        out.push(b'\n');
        let mut sorted: Vec<&PageCatalogEntry> = entries.values().collect();
        sorted.sort_by(|a, b| a.page_ref.cmp(&b.page_ref));
        for entry in sorted {
            serde_json::to_writer(
                &mut out,
                &PageCatalogRecord::Put {
                    entry: Box::new(entry.clone()),
                },
            )?;
            out.push(b'\n');
        }
        Ok(out)
    }

    fn append_catalog_record_locked(
        &self,
        rec: &PageCatalogRecord,
    ) -> Result<Option<(FileIdentity, u64)>> {
        let path = self.catalog_path();
        if !path.is_file() {
            return Ok(None);
        }
        let mut line = serde_json::to_vec(rec)?;
        line.push(b'\n');
        let mut f = fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .map_err(|e| MindfallError::Runtime(format!("open {}: {e}", path.display())))?;
        use std::io::Write as _;
        f.write_all(&line)
            .map_err(|e| MindfallError::Runtime(format!("append {}: {e}", path.display())))?;
        f.sync_data()
            .map_err(|e| MindfallError::Runtime(format!("sync {}: {e}", path.display())))?;
        Ok(file_identity_and_len(&path))
    }

    fn parse_catalog_records(bytes: &[u8], expect_header: bool) -> Option<Vec<PageCatalogRecord>> {
        if !bytes.is_empty() && !bytes.ends_with(b"\n") {
            return None;
        }
        let mut saw_header = !expect_header;
        let mut out = Vec::new();
        for line in bytes.split(|&b| b == b'\n') {
            if line.is_empty() {
                continue;
            }
            let rec = serde_json::from_slice::<PageCatalogRecord>(line).ok()?;
            match &rec {
                PageCatalogRecord::Header { version } => {
                    if *version != PAGE_CATALOG_VERSION {
                        return None;
                    }
                    saw_header = true;
                }
                PageCatalogRecord::Put { entry } => {
                    if !saw_header || !entry.validate_v2() {
                        return None;
                    }
                    out.push(rec);
                }
                PageCatalogRecord::Remove { page_ref } => {
                    if !saw_header || validate_safe_ref(page_ref).is_err() {
                        return None;
                    }
                    out.push(rec);
                }
            }
        }
        if saw_header {
            Some(out)
        } else {
            None
        }
    }

    fn apply_catalog_records(cat: &mut ScopedPageCatalogState, records: Vec<PageCatalogRecord>) {
        for rec in records {
            match rec {
                PageCatalogRecord::Header { .. } => {}
                PageCatalogRecord::Put { entry } => cat.insert_entry(*entry),
                PageCatalogRecord::Remove { page_ref } => cat.remove_entry(&page_ref),
            }
        }
    }

    /// Scan all authoritative `*.manifest.json` files on disk, write compacted
    /// `_mindfall_page_catalog.jsonl`, and swap into the in-memory catalog while
    /// strictly observing the lock hierarchy: `_mindfall_pages.lock` -> `self.catalog`
    /// (and NEVER holding `self.catalog` across disk I/O or lock acquisition).
    fn rebuild_catalog_while_store_locked(&self) -> Result<usize> {
        let mut fresh = ScopedPageCatalogState::default();
        let refs = self.list_manifest_refs()?;
        for page_ref in refs {
            match self.try_read_manifest(&page_ref) {
                Ok(Some(manifest)) => {
                    fresh.insert_entry(PageCatalogEntry::from_manifest(&manifest));
                }
                Ok(None) | Err(_) => continue,
            }
        }
        let count = fresh.entries.len();
        let path = self.catalog_path();
        if let Ok(bytes) = Self::serialize_catalog_file(&fresh.entries) {
            // Keep rebuilt in-memory catalog usable even if directory is read-only.
            if Self::write_atomic(&path, &bytes).is_ok() {
                self.sync_catalog_mtime_to_dir_locked();
            }
        }
        if let Some((id, len)) = file_identity_and_len(&path) {
            fresh.log_identity = Some(id);
            fresh.log_len = len;
        }
        fresh.known_dir_stamp = dir_stamp(&self.root);
        fresh.loaded = true;
        {
            let mut cat = self
                .catalog
                .lock()
                .map_err(|_| MindfallError::Runtime("page catalog mutex poisoned".into()))?;
            *cat = fresh;
        }
        self.metrics
            .catalog_rebuilds
            .fetch_add(1, Ordering::Relaxed);
        Ok(count)
    }

    /// Force a clean rebuild and compaction of `_mindfall_page_catalog.jsonl` from the
    /// authoritative `*.manifest.json` files currently on disk. Returns indexed page count.
    pub fn rebuild_page_catalog(&self) -> Result<usize> {
        let _dir_guard = DirWriteGuard::enter(self);
        let _lock = self.acquire_page_store_lock()?;
        self.rebuild_catalog_while_store_locked()
    }

    /// Try to satisfy catalog freshness from the on-disk catalog file WITHOUT holding
    /// `self.catalog` across any disk I/O or JSON parsing.
    ///
    /// Returns `Ok(true)` if the in-memory catalog is now fresh, or `Ok(false)` if a
    /// full rebuild from authoritative manifests is required.
    fn try_refresh_catalog_from_disk(&self, allow_inflight_bypass: bool) -> Result<bool> {
        let path = self.catalog_path();
        let max_bytes = self.max_catalog_bytes;
        let (was_loaded, prev_id, prev_len, prev_dir_stamp) = {
            let cat = self
                .catalog
                .lock()
                .map_err(|_| MindfallError::Runtime("page catalog mutex poisoned".into()))?;
            (
                cat.loaded,
                cat.log_identity,
                cat.log_len,
                cat.known_dir_stamp,
            )
        };

        let cur_dir_stamp = dir_stamp(&self.root);
        let Some((cur_id, cur_len)) = file_identity_and_len(&path) else {
            // Read-only mount fallback: if we already rebuilt in-memory without being able
            // to persist a catalog file (`prev_id.is_none()`) and the directory stamp has not
            // changed, avoid rescanning on every subsequent query.
            if was_loaded && prev_id.is_none() && prev_dir_stamp == cur_dir_stamp {
                self.metrics.catalog_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(true);
            }
            return Ok(false);
        };
        let write_inflight =
            allow_inflight_bypass && self.dir_writes_inflight.load(Ordering::Acquire) > 0;

        // Fast hit: same file identity & length and no unobserved external dir change.
        if was_loaded && prev_id == Some(cur_id) && prev_len == cur_len {
            if prev_dir_stamp == cur_dir_stamp || write_inflight {
                self.metrics.catalog_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(true);
            }
            return Ok(false);
        }

        // Cross-handle append: read and parse ONLY the appended tail OUTSIDE `self.catalog`,
        // verifying open-fd identity (closing stat->open TOCTOU) and catalog mtime freshness.
        if was_loaded
            && prev_id == Some(cur_id)
            && cur_len > prev_len
            && (cur_len as usize) <= max_bytes
        {
            if let Ok(mut f) = fs::File::open(&path) {
                if let Ok(md) = f.metadata() {
                    if let Some((open_id, open_len)) = file_identity_and_len_from_md(&md) {
                        let open_mtime = file_mtime_from_md(&md);
                        if open_id == cur_id
                            && open_len >= cur_len
                            && (open_len as usize) <= max_bytes
                            && (write_inflight || catalog_mtime_is_fresh(open_mtime, cur_dir_stamp))
                            && f.seek(SeekFrom::Start(prev_len)).is_ok()
                        {
                            let delta_cap = (open_len - prev_len) as usize;
                            let mut tail = Vec::with_capacity(delta_cap);
                            if f.take((delta_cap as u64).saturating_add(1))
                                .read_to_end(&mut tail)
                                .is_ok()
                                && tail.len() == delta_cap
                            {
                                if let Some(records) = Self::parse_catalog_records(&tail, false) {
                                    let mut cat = self.catalog.lock().map_err(|_| {
                                        MindfallError::Runtime("page catalog mutex poisoned".into())
                                    })?;
                                    if cat.loaded
                                        && cat.log_identity == Some(open_id)
                                        && cat.log_len == prev_len
                                    {
                                        Self::apply_catalog_records(&mut cat, records);
                                        cat.log_len = open_len;
                                        cat.known_dir_stamp = cur_dir_stamp;
                                        self.metrics.catalog_hits.fetch_add(1, Ordering::Relaxed);
                                        return Ok(true);
                                    } else if cat.loaded
                                        && cat.log_identity == Some(open_id)
                                        && cat.log_len >= open_len
                                    {
                                        self.metrics.catalog_hits.fetch_add(1, Ordering::Relaxed);
                                        return Ok(true);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Cold load or compacted catalog replacement: read & parse completely OUTSIDE
        // `self.catalog`, refusing stale catalogs whose mtime trails the directory mtime.
        if (cur_len as usize) <= max_bytes {
            if let Ok(f) = fs::File::open(&path) {
                if let Ok(md) = f.metadata() {
                    if let Some((open_id, open_len)) = file_identity_and_len_from_md(&md) {
                        let open_mtime = file_mtime_from_md(&md);
                        if (open_len as usize) <= max_bytes
                            && catalog_mtime_is_fresh(open_mtime, cur_dir_stamp)
                        {
                            let mut bytes = Vec::with_capacity(open_len as usize);
                            if f.take((max_bytes as u64).saturating_add(1))
                                .read_to_end(&mut bytes)
                                .is_ok()
                                && bytes.len() <= max_bytes
                            {
                                if let Some(records) = Self::parse_catalog_records(&bytes, true) {
                                    let mut fresh = ScopedPageCatalogState::default();
                                    Self::apply_catalog_records(&mut fresh, records);
                                    fresh.loaded = true;
                                    fresh.log_identity = Some(open_id);
                                    fresh.log_len = bytes.len() as u64;
                                    fresh.known_dir_stamp = cur_dir_stamp;
                                    {
                                        let mut cat = self.catalog.lock().map_err(|_| {
                                            MindfallError::Runtime(
                                                "page catalog mutex poisoned".into(),
                                            )
                                        })?;
                                        *cat = fresh;
                                    }
                                    self.metrics.catalog_hits.fetch_add(1, Ordering::Relaxed);
                                    return Ok(true);
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok(false)
    }

    fn ensure_catalog_fresh(&self) -> Result<()> {
        if self.try_refresh_catalog_from_disk(true)? {
            return Ok(());
        }
        // Single-flight rebuild completely outside `self.catalog` mutex to preserve strict
        // lock ordering (`_mindfall_pages.lock` -> `self.catalog`) and avoid K duplicate
        // rebuilds when K readers observe a stamp miss simultaneously.
        let _dir_guard = DirWriteGuard::enter(self);
        let _lock = self.acquire_page_store_lock_or_readonly()?;
        // Holding `_mindfall_pages.lock`: no other internal store write is in flight, so
        // disable `allow_inflight_bypass` lest our own `DirWriteGuard` mask an external drop.
        if self.try_refresh_catalog_from_disk(false)? {
            return Ok(());
        }
        let _ = self.rebuild_catalog_while_store_locked()?;
        Ok(())
    }

    /// Return candidate `mongrel_kv` `mixed_v2` `page_ref`s referencing any ID in `memory_ids`
    /// in O(|memory_ids|) without scanning the page directory.
    ///
    /// Returns tenant-matching refs when present; otherwise returns any foreign-tenant refs
    /// colliding on `memory_ids` so caller authorization still fails closed on forged
    /// cross-tenant pages without touching unrelated pages.
    pub fn candidate_mkkv_refs_for_memories(
        &self,
        tenant_id: i64,
        memory_ids: &[i64],
    ) -> Result<Vec<String>> {
        if memory_ids.is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_catalog_fresh()?;
        let cat = self
            .catalog
            .lock()
            .map_err(|_| MindfallError::Runtime("page catalog mutex poisoned".into()))?;
        let mut tenant_refs = HashSet::new();
        let mut foreign_refs = HashSet::new();
        for &mid in memory_ids {
            if let Some(refs) = cat.mkkv_by_memory.get(&mid) {
                for r in refs {
                    if let Some(entry) = cat.entries.get(r) {
                        if entry.tenant_id == tenant_id {
                            tenant_refs.insert(r.clone());
                        } else {
                            foreign_refs.insert(r.clone());
                        }
                    }
                }
            }
        }
        let mut out: Vec<String> = if !tenant_refs.is_empty() {
            tenant_refs.into_iter().collect()
        } else {
            foreign_refs.into_iter().collect()
        };
        out.sort();
        Ok(out)
    }

    /// Open a streaming, provably-exact candidate ranker for automatic MKKV page resolution.
    ///
    /// Performs O(1) exact-bundle lookup first and O(1) rarest-constituent + length-bucketed
    /// branch-and-bound partial coverage ranking without scanning hot-key posting lists or
    /// opening non-winning manifests from disk.
    pub fn open_mkkv_candidate_cursor(
        &self,
        tenant_id: i64,
        desired_memory_ids: Vec<i64>,
        desired_first_valid_from_ts: Option<i64>,
        inactive_hit_ids: HashSet<i64>,
    ) -> Result<MkkvCandidateCursor> {
        self.ensure_catalog_fresh()?;
        let mut dedup_desired = Vec::with_capacity(desired_memory_ids.len());
        let mut rank_map = HashMap::with_capacity(desired_memory_ids.len());
        for mid in desired_memory_ids {
            let next_rank = dedup_desired.len();
            if let std::collections::hash_map::Entry::Vacant(e) = rank_map.entry(mid) {
                e.insert(next_rank);
                dedup_desired.push(mid);
            }
        }
        let catalog_version = self
            .catalog
            .lock()
            .map_err(|_| MindfallError::Runtime("page catalog mutex poisoned".into()))?
            .catalog_version;
        Ok(MkkvCandidateCursor {
            tenant_id,
            desired_memory_ids: dedup_desired,
            desired_first_valid_from_ts,
            rank_map,
            inactive_hit_ids,
            catalog_version,
            initialized: false,
            foreign_mode: false,
            foreign_queue: VecDeque::new(),
            exact_checked: false,
            unscanned_ranks: Vec::new(),
            active_scan: None,
            inactive_scanned: false,
            seen_refs: HashSet::new(),
            yielded_refs: HashSet::new(),
            excluded_memory_ids: HashSet::new(),
            heap: BinaryHeap::new(),
        })
    }

    /// Fetch the next `batch_size` highest-ranked candidate MKKV `page_ref`s from `cursor`
    /// completely in memory (holding `self.catalog` briefly with zero disk I/O).
    pub fn next_ranked_mkkv_candidates(
        &self,
        cursor: &mut MkkvCandidateCursor,
        batch_size: usize,
    ) -> Result<Vec<String>> {
        if batch_size == 0
            || (cursor.desired_memory_ids.is_empty() && cursor.inactive_hit_ids.is_empty())
        {
            return Ok(Vec::new());
        }
        let cat = self
            .catalog
            .lock()
            .map_err(|_| MindfallError::Runtime("page catalog mutex poisoned".into()))?;
        if cursor.initialized && cursor.catalog_version != cat.catalog_version {
            cursor.reset_scan_preserving_yielded(cat.catalog_version);
        }

        let mut examined: u64 = 0;

        if !cursor.initialized {
            cursor.catalog_version = cat.catalog_version;
            cursor.initialized = true;

            let any_tenant_match = cursor
                .desired_memory_ids
                .iter()
                .chain(cursor.inactive_hit_ids.iter())
                .any(|&mid| {
                    cat.mkkv_by_tenant_memory
                        .get(&(cursor.tenant_id, mid))
                        .is_some_and(|s| !s.is_empty())
                });
            if !any_tenant_match {
                cursor.foreign_mode = true;
                let mut foreign = BTreeSet::new();
                for &mid in cursor
                    .desired_memory_ids
                    .iter()
                    .chain(cursor.inactive_hit_ids.iter())
                {
                    if let Some(refs) = cat.mkkv_by_memory.get(&mid) {
                        for r in refs {
                            if let Some(entry) = cat.entries.get(r) {
                                if entry.tenant_id != cursor.tenant_id {
                                    examined = examined.saturating_add(1);
                                    foreign.insert(r.clone());
                                }
                            }
                        }
                    }
                }
                for r in foreign {
                    if !cursor.yielded_refs.contains(&r) {
                        cursor.foreign_queue.push_back(r);
                    }
                }
            } else {
                cursor.unscanned_ranks = (0..cursor.desired_memory_ids.len())
                    .filter(|&r| {
                        let mid = cursor.desired_memory_ids[r];
                        !cursor.excluded_memory_ids.contains(&mid)
                            && cat
                                .mkkv_by_tenant_memory
                                .get(&(cursor.tenant_id, mid))
                                .is_some_and(|s| !s.is_empty())
                    })
                    .collect();
            }
        }

        let mut out = Vec::with_capacity(batch_size);

        if cursor.foreign_mode {
            while out.len() < batch_size {
                let Some(pref) = cursor.foreign_queue.pop_front() else {
                    break;
                };
                if cursor.yielded_refs.insert(pref.clone()) {
                    out.push(pref);
                }
            }
            if examined > 0 {
                self.metrics
                    .catalog_candidates_examined
                    .fetch_add(examined, Ordering::Relaxed);
            }
            return Ok(out);
        }

        // Stage 1: O(1) direct exact-bundle lookup keyed by (tenant_id, exact_bundle_hash).
        if !cursor.exact_checked {
            cursor.exact_checked = true;
            if !cursor.desired_memory_ids.is_empty()
                && !cursor
                    .desired_memory_ids
                    .iter()
                    .any(|id| cursor.excluded_memory_ids.contains(id))
            {
                let h = hash_mkkv_exact_bundle(cursor.tenant_id, &cursor.desired_memory_ids);
                if let Some(bucket) = cat.mkkv_exact_by_scope_hash.get(&(cursor.tenant_id, h)) {
                    for key in bucket {
                        examined = examined.saturating_add(1);
                        let Some(entry) = cat.entries.get(&key.page_ref) else {
                            continue;
                        };
                        if entry.tenant_id != cursor.tenant_id
                            || !entry.constituents_valid
                            || entry.constituent_memory_ids != cursor.desired_memory_ids
                        {
                            continue;
                        }
                        if cursor.seen_refs.insert(entry.page_ref.clone()) {
                            if let Some(scored) = cursor.score_entry(entry) {
                                cursor.heap.push(scored);
                            }
                        }
                    }
                }
            }
        }

        let weight_of = |rank: usize| -> u64 { 1_000_000u64 / ((rank as u64).saturating_add(1)) };

        let max_prefix_in = |ranks: &[usize]| -> usize {
            let mut k = 0usize;
            while ranks.contains(&k) {
                k += 1;
            }
            k
        };

        let top_k_other_weights = |ranks: &[usize], exclude_rank: usize, k: usize| -> u64 {
            if k == 0 {
                return 0;
            }
            if ranks.len() <= 16 {
                let mut ws = [0u64; 16];
                let mut n = 0usize;
                for &r in ranks {
                    if r != exclude_rank {
                        ws[n] = weight_of(r);
                        n += 1;
                    }
                }
                let slice = &mut ws[..n];
                slice.sort_unstable_by(|a, b| b.cmp(a));
                slice.iter().take(k).copied().sum()
            } else {
                let mut ws: Vec<u64> = ranks
                    .iter()
                    .copied()
                    .filter(|&r| r != exclude_rank)
                    .map(weight_of)
                    .collect();
                ws.sort_unstable_by(|a, b| b.cmp(a));
                ws.into_iter().take(k).sum()
            }
        };

        let inactive_upper_bound = || -> MkkvFullRankKey {
            MkkvFullRankKey {
                exact_ordered_match: false,
                weighted_coverage: 0,
                matched_count: 0,
                unwanted_count: 0,
                exact_prefix_match: false,
                ordered_prefix_len: 0,
                primary_rank: usize::MAX,
                policy_generation: u64::MAX,
                revision_id: i64::MAX,
                valid_from_ts: i64::MAX,
                page_ref_is_max_bound: true,
                page_ref: String::new(),
            }
        };

        // Stage 2 & 3: Provably-exact rarest-first + length-bucketed branch-and-bound ranker.
        while out.len() < batch_size {
            // Fast pop any Stage 1 `exact_ordered_match == true` entries before touching posting lists.
            if cursor
                .heap
                .peek()
                .is_some_and(|top| top.exact_ordered_match)
            {
                let top = cursor.heap.pop().unwrap();
                if cursor.yielded_refs.contains(&top.page_ref) {
                    continue;
                }
                if let Some(entry) = cat.entries.get(&top.page_ref) {
                    if !cursor.excluded_memory_ids.is_empty()
                        && (cursor.excluded_memory_ids.contains(&entry.memory_id)
                            || entry
                                .constituent_memory_ids
                                .iter()
                                .any(|cid| cursor.excluded_memory_ids.contains(cid)))
                    {
                        continue;
                    }
                    cursor.yielded_refs.insert(top.page_ref.clone());
                    out.push(top.page_ref);
                }
                continue;
            }

            // Pick the smallest remaining posting list when no active scan is in progress.
            if cursor.active_scan.is_none() && !cursor.unscanned_ranks.is_empty() {
                let mut best_pos = 0usize;
                let mut best_len = usize::MAX;
                for (pos, &r) in cursor.unscanned_ranks.iter().enumerate() {
                    let mid = cursor.desired_memory_ids[r];
                    let len = cat
                        .mkkv_by_tenant_memory
                        .get(&(cursor.tenant_id, mid))
                        .map_or(0, BTreeSet::len);
                    if len < best_len {
                        best_len = len;
                        best_pos = pos;
                    }
                }
                let r = cursor.unscanned_ranks.swap_remove(best_pos);
                let m_u_now = cursor.unscanned_ranks.len() + 1;
                cursor.active_scan = Some(ActiveTermScan {
                    rank: r,
                    mem_id: cursor.desired_memory_ids[r],
                    long_start_len: m_u_now,
                    bucket: ActiveTermBucket::Long,
                    last_key: None,
                });
            }

            // When all active terms are exhausted, load inactive-hit candidates once and drain heap.
            let Some((act_rank, act_mem_id, act_long_start_len, act_bucket)) = cursor
                .active_scan
                .as_ref()
                .map(|a| (a.rank, a.mem_id, a.long_start_len, a.bucket))
            else {
                if !cursor.inactive_scanned {
                    cursor.inactive_scanned = true;
                    for &mid in &cursor.inactive_hit_ids {
                        if cursor.excluded_memory_ids.contains(&mid) {
                            continue;
                        }
                        if let Some(posting) =
                            cat.mkkv_by_tenant_memory.get(&(cursor.tenant_id, mid))
                        {
                            for key in posting {
                                examined = examined.saturating_add(1);
                                if cursor.seen_refs.insert(key.page_ref.clone()) {
                                    if let Some(entry) = cat.entries.get(&key.page_ref) {
                                        if let Some(scored) = cursor.score_entry(entry) {
                                            cursor.heap.push(scored);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                let Some(top) = cursor.heap.pop() else {
                    break;
                };
                if cursor.yielded_refs.contains(&top.page_ref) {
                    continue;
                }
                if let Some(entry) = cat.entries.get(&top.page_ref) {
                    if !cursor.excluded_memory_ids.is_empty()
                        && (cursor.excluded_memory_ids.contains(&entry.memory_id)
                            || entry
                                .constituent_memory_ids
                                .iter()
                                .any(|cid| cursor.excluded_memory_ids.contains(cid)))
                    {
                        continue;
                    }
                    cursor.yielded_refs.insert(top.page_ref.clone());
                    out.push(top.page_ref);
                }
                continue;
            };

            // Peek next unexamined element in the active posting-list bucket (zero-clone borrow).
            let next_key_opt: Option<&MkkvStaticRankKey> = cat
                .mkkv_by_tenant_memory
                .get(&(cursor.tenant_id, act_mem_id))
                .and_then(|posting| {
                    use std::ops::Bound;
                    let last_key_ref = cursor
                        .active_scan
                        .as_ref()
                        .and_then(|a| a.last_key.as_ref());
                    match act_bucket {
                        ActiveTermBucket::Long => match last_key_ref {
                            Some(lk) => posting
                                .range::<MkkvStaticRankKey, _>((
                                    Bound::Excluded(lk),
                                    Bound::Unbounded,
                                ))
                                .next(),
                            None => {
                                let start = MkkvStaticRankKey::min_for_len(act_long_start_len);
                                posting
                                    .range::<MkkvStaticRankKey, _>((
                                        Bound::Included(&start),
                                        Bound::Unbounded,
                                    ))
                                    .next()
                            }
                        },
                        ActiveTermBucket::Short(len_l) => {
                            let end = MkkvStaticRankKey::min_for_len(len_l + 1);
                            match last_key_ref {
                                Some(lk) => posting
                                    .range::<MkkvStaticRankKey, _>((
                                        Bound::Excluded(lk),
                                        Bound::Excluded(&end),
                                    ))
                                    .next(),
                                None => {
                                    let start = MkkvStaticRankKey::min_for_len(len_l);
                                    posting
                                        .range::<MkkvStaticRankKey, _>((
                                            Bound::Included(&start),
                                            Bound::Excluded(&end),
                                        ))
                                        .next()
                                }
                            }
                        }
                    }
                });

            let Some(nk) = next_key_opt else {
                // Current bucket is exhausted: advance to next shorter length bucket or finish term.
                let next_bucket = match act_bucket {
                    ActiveTermBucket::Long => {
                        if act_long_start_len > 1 {
                            Some(ActiveTermBucket::Short(act_long_start_len - 1))
                        } else {
                            None
                        }
                    }
                    ActiveTermBucket::Short(len_l) => {
                        if len_l > 1 {
                            Some(ActiveTermBucket::Short(len_l - 1))
                        } else {
                            None
                        }
                    }
                };
                match next_bucket {
                    Some(b) => {
                        if let Some(ref mut act) = cursor.active_scan {
                            act.bucket = b;
                            act.last_key = None;
                        }
                    }
                    None => {
                        cursor.active_scan = None;
                    }
                }
                continue;
            };

            // Build exact upper bound across ALL remaining unseen entries (stack fast path for
            // <= 16 active terms; unbounded Vec fallback for arbitrarily large desired lists):
            let mut u_buf = [0usize; 16];
            let mut u_heap = Vec::new();
            let u_ranks: &[usize] = if cursor.unscanned_ranks.len() < u_buf.len() {
                u_buf[0] = act_rank;
                let n_extra = cursor.unscanned_ranks.len();
                u_buf[1..1 + n_extra].copy_from_slice(&cursor.unscanned_ranks);
                &u_buf[..1 + n_extra]
            } else {
                u_heap.reserve(cursor.unscanned_ranks.len() + 1);
                u_heap.push(act_rank);
                u_heap.extend_from_slice(&cursor.unscanned_ranks);
                &u_heap
            };
            let m_u = u_ranks.len();
            let w_u: u64 = u_ranks.iter().copied().map(weight_of).sum();
            let max_prefix_u = max_prefix_in(u_ranks);
            let min_rank_u = u_ranks.iter().copied().min().unwrap_or(usize::MAX);

            let ub_cur = match act_bucket {
                ActiveTermBucket::Long => {
                    let min_unwanted = nk.constituent_len.saturating_sub(m_u);
                    MkkvFullRankKey {
                        exact_ordered_match: false,
                        weighted_coverage: w_u,
                        matched_count: m_u,
                        unwanted_count: min_unwanted,
                        exact_prefix_match: nk.constituent_len == m_u && max_prefix_u == m_u,
                        ordered_prefix_len: max_prefix_u,
                        primary_rank: min_rank_u,
                        policy_generation: nk.rev_policy_generation.0,
                        revision_id: nk.rev_revision_id.0,
                        valid_from_ts: nk.rev_valid_from_ts.0,
                        page_ref_is_max_bound: false,
                        page_ref: nk.page_ref.clone(),
                    }
                }
                ActiveTermBucket::Short(len_l) => {
                    let max_m = len_l.min(m_u);
                    let max_w = weight_of(act_rank).saturating_add(top_k_other_weights(
                        u_ranks,
                        act_rank,
                        max_m.saturating_sub(1),
                    ));
                    let min_unwanted = len_l.saturating_sub(max_m);
                    MkkvFullRankKey {
                        exact_ordered_match: false,
                        weighted_coverage: max_w,
                        matched_count: max_m,
                        unwanted_count: min_unwanted,
                        exact_prefix_match: min_unwanted == 0
                            && len_l <= max_prefix_u
                            && act_rank < len_l,
                        ordered_prefix_len: max_prefix_u.min(len_l),
                        primary_rank: min_rank_u,
                        policy_generation: nk.rev_policy_generation.0,
                        revision_id: nk.rev_revision_id.0,
                        valid_from_ts: nk.rev_valid_from_ts.0,
                        page_ref_is_max_bound: false,
                        page_ref: nk.page_ref.clone(),
                    }
                }
            };

            let rem_short_max_len = match act_bucket {
                ActiveTermBucket::Long => act_long_start_len.saturating_sub(1),
                ActiveTermBucket::Short(len_l) => len_l.saturating_sub(1),
            };
            let ub_rem_short = if rem_short_max_len > 0 {
                let max_m = rem_short_max_len.min(m_u);
                let max_w = weight_of(act_rank).saturating_add(top_k_other_weights(
                    u_ranks,
                    act_rank,
                    max_m.saturating_sub(1),
                ));
                Some(MkkvFullRankKey {
                    exact_ordered_match: false,
                    weighted_coverage: max_w,
                    matched_count: max_m,
                    unwanted_count: 0,
                    exact_prefix_match: max_prefix_u > 0,
                    ordered_prefix_len: max_prefix_u.min(rem_short_max_len),
                    primary_rank: min_rank_u,
                    policy_generation: u64::MAX,
                    revision_id: i64::MAX,
                    valid_from_ts: i64::MAX,
                    page_ref_is_max_bound: true,
                    page_ref: String::new(),
                })
            } else {
                None
            };

            let ub_other = if !cursor.unscanned_ranks.is_empty() {
                let w_other: u64 = cursor.unscanned_ranks.iter().copied().map(weight_of).sum();
                let m_other = cursor.unscanned_ranks.len();
                let max_prefix_other = max_prefix_in(&cursor.unscanned_ranks);
                let min_rank_other = cursor
                    .unscanned_ranks
                    .iter()
                    .copied()
                    .min()
                    .unwrap_or(usize::MAX);
                Some(MkkvFullRankKey {
                    exact_ordered_match: false,
                    weighted_coverage: w_other,
                    matched_count: m_other,
                    unwanted_count: 0,
                    exact_prefix_match: max_prefix_other > 0,
                    ordered_prefix_len: max_prefix_other,
                    primary_rank: min_rank_other,
                    policy_generation: u64::MAX,
                    revision_id: i64::MAX,
                    valid_from_ts: i64::MAX,
                    page_ref_is_max_bound: true,
                    page_ref: String::new(),
                })
            } else if !cursor.inactive_scanned && !cursor.inactive_hit_ids.is_empty() {
                Some(inactive_upper_bound())
            } else {
                None
            };

            let mut ub_all = ub_cur;
            if let Some(ref ubr) = ub_rem_short {
                if ubr > &ub_all {
                    ub_all = ubr.clone();
                }
            }
            if let Some(ref ubo) = ub_other {
                if ubo > &ub_all {
                    ub_all = ubo.clone();
                }
            }

            // If our best discovered candidate strictly dominates ALL remaining unseen entries,
            // it is mathematically guaranteed to be the exact next global optimum!
            if cursor.heap.peek().is_some_and(|top| top > &ub_all) {
                let top = cursor.heap.pop().unwrap();
                if cursor.yielded_refs.contains(&top.page_ref) {
                    continue;
                }
                if let Some(entry) = cat.entries.get(&top.page_ref) {
                    if !cursor.excluded_memory_ids.is_empty()
                        && (cursor.excluded_memory_ids.contains(&entry.memory_id)
                            || entry
                                .constituent_memory_ids
                                .iter()
                                .any(|cid| cursor.excluded_memory_ids.contains(cid)))
                    {
                        continue;
                    }
                    cursor.yielded_refs.insert(top.page_ref.clone());
                    out.push(top.page_ref);
                }
                continue;
            }

            // Otherwise, advance the active posting-list bucket by 1 entry.
            examined = examined.saturating_add(1);
            if let Some(ref mut act) = cursor.active_scan {
                act.last_key = Some(nk.clone());
            }
            if cursor.seen_refs.insert(nk.page_ref.clone()) {
                if let Some(entry) = cat.entries.get(&nk.page_ref) {
                    if let Some(scored) = cursor.score_entry(entry) {
                        cursor.heap.push(scored);
                    }
                }
            }
        }

        if examined > 0 {
            self.metrics
                .catalog_candidates_examined
                .fetch_add(examined, Ordering::Relaxed);
        }
        Ok(out)
    }

    /// Non-blocking single-attempt acquisition of `_mindfall_pages.lock` for cold-miss
    /// catalog eviction (`evict_missing_catalog_ref`). Returns `None` if locked by an active
    /// publisher in any process or if the store directory is read-only.
    fn try_acquire_page_store_lock_nonblocking(&self) -> Option<PageStoreLockGuard> {
        let lock_path = self.root.join("_mindfall_pages.lock");
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .ok()?;
        match file.try_lock() {
            Ok(()) => Some(PageStoreLockGuard(file)),
            Err(_) => None,
        }
    }

    /// Evict a catalog entry whose manifest vanished externally on disk so subsequent queries
    /// do not re-attempt it.
    ///
    /// Serializes against both in-process AND cross-process WAL `Put`-before-manifest
    /// `stage_and_publish` by taking a non-blocking cross-process `_mindfall_pages.lock`
    /// BEFORE checking `man_path.exists()` and holding it across `self.catalog.lock()`
    /// (preserving strict `_mindfall_pages.lock -> self.catalog` order and zero filesystem
    /// I/O inside `self.catalog`). Skips eviction cleanly if a publisher holds the store lock
    /// or the store is read-only.
    pub fn evict_missing_catalog_ref(&self, page_ref: &str) {
        if validate_safe_ref(page_ref).is_err() {
            return;
        }
        let ep_before = self.catalog_publish_epoch.load(Ordering::Acquire);
        if self.dir_writes_inflight.load(Ordering::Acquire) > 0 {
            return;
        }
        let Some(_store_lock) = self.try_acquire_page_store_lock_nonblocking() else {
            return;
        };
        if self.dir_writes_inflight.load(Ordering::Acquire) > 0
            || self.root.join(format!("{page_ref}.manifest.json")).exists()
        {
            return;
        }
        if let Ok(mut cat) = self.catalog.lock() {
            if self.dir_writes_inflight.load(Ordering::Acquire) > 0
                || self.catalog_publish_epoch.load(Ordering::Acquire) != ep_before
            {
                return;
            }
            cat.remove_entry(page_ref);
        }
    }

    fn write_atomic(target: &Path, bytes: &[u8]) -> Result<()> {
        let tmp = target.with_extension(format!(
            "{}.tmp",
            target
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("blob")
        ));
        {
            let mut f = fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&tmp)
                .map_err(|e| MindfallError::Runtime(format!("open {}: {e}", tmp.display())))?;
            use std::io::Write as _;
            f.write_all(bytes)
                .map_err(|e| MindfallError::Runtime(format!("write {}: {e}", tmp.display())))?;
            f.sync_all()
                .map_err(|e| MindfallError::Runtime(format!("sync {}: {e}", tmp.display())))?;
        }
        fs::rename(&tmp, target).map_err(|e| {
            MindfallError::Runtime(format!(
                "rename {} -> {}: {e}",
                tmp.display(),
                target.display()
            ))
        })?;
        if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
            let dir_f = fs::File::open(parent).map_err(|e| {
                MindfallError::Runtime(format!("open parent {}: {e}", parent.display()))
            })?;
            dir_f.sync_all().map_err(|e| {
                MindfallError::Runtime(format!("sync parent {}: {e}", parent.display()))
            })?;
        }
        Ok(())
    }

    /// Acquire the exclusive cross-process page-store lock (`_mindfall_pages.lock`)
    /// using OS process-lifetime `File::try_lock()` so a crashed publisher never leaves
    /// a stale lockfile (Codex R11 P2-01).
    fn acquire_page_store_lock(&self) -> Result<PageStoreLockGuard> {
        let lock_path = self.root.join("_mindfall_pages.lock");
        let existed = lock_path.exists();
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| {
                MindfallError::Runtime(format!(
                    "page store lock unavailable ({}): {e}",
                    lock_path.display()
                ))
            })?;
        self.lock_open_store_file(file, &lock_path, existed)
    }

    /// Acquire `_mindfall_pages.lock` for read-only consumers, falling back to `Ok(None)`
    /// ONLY when opening the lockfile fails with `PermissionDenied` or `ReadOnlyFilesystem`
    /// (allowing read-only mounts to consume atomically-renamed artifacts safely).
    fn acquire_page_store_lock_or_readonly(&self) -> Result<Option<PageStoreLockGuard>> {
        let lock_path = self.root.join("_mindfall_pages.lock");
        let existed = lock_path.exists();
        let file = match fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
        {
            Ok(f) => f,
            Err(e) if is_readonly_or_permission_io_err(&e) => return Ok(None),
            Err(e) => {
                return Err(MindfallError::Runtime(format!(
                    "page store lock unavailable ({}): {e}",
                    lock_path.display()
                )));
            }
        };
        self.lock_open_store_file(file, &lock_path, existed)
            .map(Some)
    }

    fn lock_open_store_file(
        &self,
        file: fs::File,
        lock_path: &Path,
        existed: bool,
    ) -> Result<PageStoreLockGuard> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
        loop {
            match file.try_lock() {
                Ok(()) => {
                    if !existed {
                        self.sync_catalog_mtime_to_dir_locked();
                        self.note_known_dir_stamp();
                    }
                    return Ok(PageStoreLockGuard(file));
                }
                Err(std::fs::TryLockError::WouldBlock) => {
                    if std::time::Instant::now() >= deadline {
                        return Err(MindfallError::Runtime(format!(
                            "page store lock busy ({})",
                            lock_path.display()
                        )));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(std::fs::TryLockError::Error(e)) => {
                    return Err(MindfallError::Runtime(format!(
                        "page store lock error ({}): {e}",
                        lock_path.display()
                    )));
                }
            }
        }
    }

    /// Stage immutable payloads and atomically publish the manifest under the shared store lock (P4.3, R10B P1-02, R11 P1-03).
    ///
    /// Fails closed if any file for `manifest.payload_reference` already exists (strict immutability).
    pub fn stage_and_publish(
        &self,
        manifest: &MemoryPageManifest,
        payload: &PagePayload,
    ) -> Result<()> {
        validate_safe_ref(&manifest.payload_reference)?;
        manifest.validate_multimodal_fields()?;
        let _dir_guard = DirWriteGuard::enter(self);
        let _lock = self.acquire_page_store_lock()?;
        let raw_path = self
            .root
            .join(format!("{}.raw", manifest.payload_reference));
        let lat_path = self
            .root
            .join(format!("{}.lat", manifest.payload_reference));
        let man_path = self
            .root
            .join(format!("{}.manifest.json", manifest.payload_reference));
        if raw_path.exists() || lat_path.exists() || man_path.exists() {
            return Err(MindfallError::Validation(format!(
                "page reference '{}' already exists (immutable page store refuses overwrite)",
                manifest.payload_reference
            )));
        }
        let raw_hash = sha256_bytes_hex(&payload.raw_bytes);
        if raw_hash != manifest.content_hash {
            return Err(MindfallError::Validation(format!(
                "page {} raw content_hash mismatch: computed {raw_hash}, manifest {}",
                manifest.payload_reference, manifest.content_hash
            )));
        }
        let computed_checksum =
            compute_combined_checksum(&payload.raw_bytes, payload.latent_blob.as_deref());
        if computed_checksum != manifest.checksum {
            return Err(MindfallError::Validation(format!(
                "page {} checksum mismatch: computed {computed_checksum}, manifest {}",
                manifest.payload_reference, manifest.checksum
            )));
        }

        let json = serde_json::to_vec_pretty(manifest)?;
        if json.len() > MAX_MANIFEST_BYTES {
            return Err(MindfallError::Validation(format!(
                "page {} serialized manifest ({} bytes) exceeds limit {MAX_MANIFEST_BYTES} bytes",
                manifest.payload_reference,
                json.len()
            )));
        }

        Self::write_atomic(&raw_path, &payload.raw_bytes)?;
        if let Some(ref latent) = payload.latent_blob {
            Self::write_atomic(&lat_path, latent)?;
        }

        // WAL ordering: durably append `Put` to `_mindfall_page_catalog.jsonl` BEFORE committing
        // `.manifest.json` so a crash between rename and catalog update can never leave a
        // published manifest permanently invisible ("dark"). A crash before manifest rename
        // leaves only a harmless orphan `Put` evicted on first `try_read_manifest -> None`.
        let entry = PageCatalogEntry::from_manifest(manifest);
        let pre_append = self.append_catalog_record_locked(&PageCatalogRecord::Put {
            entry: Box::new(entry.clone()),
        });
        if pre_append.is_err() {
            // Fail-safe invalidation before committing manifest so a stale catalog never masks it.
            let _ = fs::remove_file(self.catalog_path());
            if let Ok(mut cat) = self.catalog.lock() {
                cat.loaded = false;
            }
        }

        Self::write_atomic(&man_path, &json)?;
        // Advance publish epoch after manifest becomes durable so a concurrent reader that saw
        // `Put` before rename cannot race and evict this durable entry from `self.catalog`.
        self.catalog_publish_epoch.fetch_add(1, Ordering::AcqRel);

        if let Ok(appended) = pre_append {
            if let Some((id, len)) = appended {
                if (len as usize) >= self.max_catalog_bytes {
                    // Compact bounded catalog once it reaches `max_catalog_bytes` (now that
                    // `man_path` is durable on disk).
                    let _ = self.rebuild_catalog_while_store_locked();
                } else {
                    self.sync_catalog_mtime_to_dir_locked();
                    let stamp = dir_stamp(&self.root);
                    if let Ok(mut cat) = self.catalog.lock() {
                        if cat.loaded {
                            cat.insert_entry(entry);
                            cat.log_identity = Some(id);
                            cat.log_len = len;
                            cat.known_dir_stamp = stamp;
                        }
                    }
                }
            } else {
                let stamp = dir_stamp(&self.root);
                if let Ok(mut cat) = self.catalog.lock() {
                    if cat.loaded {
                        cat.insert_entry(entry);
                        cat.known_dir_stamp = stamp;
                    }
                }
            }
        }
        Ok(())
    }

    /// Return `true` iff `page_ref` is a valid safe reference whose `.manifest.json` file
    /// currently exists on disk.
    pub fn manifest_exists(&self, page_ref: &str) -> bool {
        if validate_safe_ref(page_ref).is_err() {
            return false;
        }
        self.root
            .join(format!("{page_ref}.manifest.json"))
            .is_file()
    }

    /// Quarantine and remove a newly published artifact whose scope epoch raced stale during
    /// disk publication before it was registered into any live session or prefix index.
    pub fn quarantine_raced_page(&self, page_ref: &str) -> Result<()> {
        validate_safe_ref(page_ref)?;
        let _dir_guard = DirWriteGuard::enter(self);
        let _lock = self.acquire_page_store_lock()?;
        for ext in ["manifest.json", "lat", "raw"] {
            let p = self.root.join(format!("{page_ref}.{ext}"));
            match fs::remove_file(&p) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(MindfallError::Runtime(format!(
                        "quarantine remove {}: {e}",
                        p.display()
                    )));
                }
            }
        }
        let dir_f = fs::File::open(&self.root).map_err(|e| {
            MindfallError::Runtime(format!("open page store dir {}: {e}", self.root.display()))
        })?;
        dir_f.sync_all().map_err(|e| {
            MindfallError::Runtime(format!("sync page store dir {}: {e}", self.root.display()))
        })?;
        match self.append_catalog_record_locked(&PageCatalogRecord::Remove {
            page_ref: page_ref.to_string(),
        }) {
            Ok(Some((id, len))) => {
                if (len as usize) >= self.max_catalog_bytes {
                    let _ = self.rebuild_catalog_while_store_locked();
                } else {
                    self.sync_catalog_mtime_to_dir_locked();
                    let stamp = dir_stamp(&self.root);
                    if let Ok(mut cat) = self.catalog.lock() {
                        if cat.loaded {
                            cat.remove_entry(page_ref);
                            cat.log_identity = Some(id);
                            cat.log_len = len;
                            cat.known_dir_stamp = stamp;
                        }
                    }
                }
            }
            Ok(None) => {
                let stamp = dir_stamp(&self.root);
                if let Ok(mut cat) = self.catalog.lock() {
                    if cat.loaded {
                        cat.remove_entry(page_ref);
                        cat.known_dir_stamp = stamp;
                    }
                }
            }
            Err(_) => {
                let _ = fs::remove_file(self.catalog_path());
                if let Ok(mut cat) = self.catalog.lock() {
                    cat.loaded = false;
                }
            }
        }
        Ok(())
    }

    /// Capture filesystem stat fingerprints for `{page_ref}.{manifest.json,raw,lat}`.
    pub fn stat_page_artifact(&self, page_ref: &str) -> Result<PageArtifactStatSnapshot> {
        validate_safe_ref(page_ref)?;
        Ok(PageArtifactStatSnapshot {
            manifest: stat_optional_file(&self.root.join(format!("{page_ref}.manifest.json")))?,
            raw: stat_optional_file(&self.root.join(format!("{page_ref}.raw")))?,
            lat: stat_optional_file(&self.root.join(format!("{page_ref}.lat")))?,
        })
    }

    fn verify_manifest_and_lat_headers_only(
        &self,
        page_ref: &str,
        stat: &PageArtifactStatSnapshot,
        hmac_key: Option<&[u8]>,
    ) -> std::result::Result<(MemoryPageManifest, bool, bool, u64), OnDiskPageIntegrityError> {
        let Some(man_fp) = stat.manifest else {
            return Err(OnDiskPageIntegrityError::CorruptOrIncomplete);
        };
        if man_fp.len > MAX_MANIFEST_BYTES as u64 {
            return Err(OnDiskPageIntegrityError::CorruptOrIncomplete);
        }
        let man_path = self.root.join(format!("{page_ref}.manifest.json"));
        let man_bytes = match read_bounded_optional_file(&man_path, MAX_MANIFEST_BYTES) {
            Ok(Some(b)) => b,
            Ok(None) | Err(MindfallError::Validation(_)) => {
                return Err(OnDiskPageIntegrityError::CorruptOrIncomplete);
            }
            Err(err) => return Err(OnDiskPageIntegrityError::TransientIo(err)),
        };
        let manifest: MemoryPageManifest = serde_json::from_slice(&man_bytes)
            .map_err(|_| OnDiskPageIntegrityError::CorruptOrIncomplete)?;
        if manifest.payload_reference != page_ref {
            return Err(OnDiskPageIntegrityError::CorruptOrIncomplete);
        }
        if let Some(key) = hmac_key {
            manifest
                .verify_hmac(key)
                .map_err(|e| OnDiskPageIntegrityError::AuthMismatch(e.to_string()))?;
        }

        let Some(raw_fp) = stat.raw else {
            return Err(OnDiskPageIntegrityError::CorruptOrIncomplete);
        };
        if raw_fp.len > MAX_INTEGRITY_RAW_BYTES {
            return Err(OnDiskPageIntegrityError::PolicyCapExceeded(format!(
                "page '{page_ref}' .raw size ({} B) exceeds configured limit ({MAX_INTEGRITY_RAW_BYTES} B)",
                raw_fp.len
            )));
        }

        let is_hybrid = manifest.hybrid_family().is_some();
        let is_mkkv = manifest.representation_kind == "mongrel_kv";
        let max_lat_bytes = if is_hybrid {
            crate::hybrid_state_page::MAX_HYBRID_PAGE_BYTES as u64
        } else {
            resolve_max_mongrel_kv_blob_bytes().map_err(OnDiskPageIntegrityError::TransientIo)?
                as u64
        };

        if stat.lat.is_some() && !is_hybrid && !is_mkkv {
            return Err(OnDiskPageIntegrityError::CorruptOrIncomplete);
        }
        if (is_hybrid || is_mkkv) && stat.lat.is_none() {
            return Err(OnDiskPageIntegrityError::CorruptOrIncomplete);
        }

        if let Some(lat_fp) = stat.lat {
            if lat_fp.len > max_lat_bytes {
                return Err(OnDiskPageIntegrityError::PolicyCapExceeded(format!(
                    "page '{page_ref}' .lat size ({} B) exceeds configured cap ({max_lat_bytes} B)",
                    lat_fp.len
                )));
            }
            if is_mkkv {
                let max_lat_usize = usize::try_from(max_lat_bytes).map_err(|_| {
                    OnDiskPageIntegrityError::PolicyCapExceeded(format!(
                        "page '{page_ref}' configured .lat cap overflows usize"
                    ))
                })?;
                let (meta, _) =
                    match self.inspect_latent_metadata_with_len_and_cap(page_ref, max_lat_usize) {
                        Ok(v) => v,
                        Err(MindfallError::Runtime(msg)) => {
                            return Err(OnDiskPageIntegrityError::TransientIo(
                                MindfallError::Runtime(msg),
                            ));
                        }
                        Err(MindfallError::Validation(msg)) if msg.contains("exceeds limit") => {
                            return Err(OnDiskPageIntegrityError::PolicyCapExceeded(msg));
                        }
                        Err(_) => {
                            return Err(OnDiskPageIntegrityError::CorruptOrIncomplete);
                        }
                    };
                verify_manifest_matches_mongrel_kv_metadata(&manifest, &meta)
                    .map_err(|_| OnDiskPageIntegrityError::CorruptOrIncomplete)?;
            } else if is_hybrid {
                manifest
                    .validate_composite_schema()
                    .map_err(|_| OnDiskPageIntegrityError::CorruptOrIncomplete)?;
                let declared = manifest
                    .hybrid_family()
                    .ok_or(OnDiskPageIntegrityError::CorruptOrIncomplete)?;
                let lat_path = self.root.join(format!("{page_ref}.lat"));
                let mut lat_f = match fs::File::open(&lat_path) {
                    Ok(f) => f,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        return Err(OnDiskPageIntegrityError::CorruptOrIncomplete);
                    }
                    Err(e) => {
                        return Err(OnDiskPageIntegrityError::TransientIo(
                            MindfallError::Runtime(format!("open {}: {e}", lat_path.display())),
                        ));
                    }
                };
                let mut prefix = [0u8; crate::hybrid_state_page::HYBRID_ENVELOPE_BYTES];
                match lat_f.read_exact(&mut prefix) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                        return Err(OnDiskPageIntegrityError::CorruptOrIncomplete);
                    }
                    Err(e) => {
                        return Err(OnDiskPageIntegrityError::TransientIo(
                            MindfallError::Runtime(format!("read {}: {e}", lat_path.display())),
                        ));
                    }
                }
                let magic_family = detect_hybrid_family(&prefix)
                    .map_err(|_| OnDiskPageIntegrityError::CorruptOrIncomplete)?;
                let lat_len_usize = usize::try_from(lat_fp.len).map_err(|_| {
                    OnDiskPageIntegrityError::PolicyCapExceeded(format!(
                        "page '{page_ref}' .lat length overflows usize"
                    ))
                })?;
                let envelope = HybridEnvelope::decode_prefix(&prefix, lat_len_usize)
                    .map_err(|_| OnDiskPageIntegrityError::CorruptOrIncomplete)?;
                verify_manifest_matches_hybrid_envelope(
                    &manifest,
                    &envelope,
                    declared,
                    magic_family,
                )
                .map_err(|_| OnDiskPageIntegrityError::CorruptOrIncomplete)?;
                // Also validate the fixed-size inner Qwen4/Cascade header (~58–76 bytes) right
                // after the 152-byte envelope so malformed topology/reserved bytes never pass
                // header-only validation (strictly O(1) RAM, zero tensor decoding).
                let inner_hdr_len = (envelope.header_bytes as usize)
                    .checked_sub(crate::hybrid_state_page::HYBRID_ENVELOPE_BYTES)
                    .ok_or(OnDiskPageIntegrityError::CorruptOrIncomplete)?;
                let max_inner_hdr_len = match magic_family {
                    HybridFamily::Qwen4 => {
                        if envelope.version == HYBRID_STATE_PAGE_VERSION_V3 {
                            MHSP_FIXED_HEADER_BYTES + MHSP_MM_EXT_BYTES
                        } else {
                            MHSP_FIXED_HEADER_BYTES
                        }
                    }
                    HybridFamily::Cascade => {
                        crate::cascade_state_page::CHSP_FIXED_HEADER_BYTES + 2 * (u16::MAX as usize)
                    }
                };
                if inner_hdr_len > max_inner_hdr_len {
                    return Err(OnDiskPageIntegrityError::CorruptOrIncomplete);
                }
                let mut inner_hdr = vec![0u8; inner_hdr_len];
                match lat_f.read_exact(&mut inner_hdr) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                        return Err(OnDiskPageIntegrityError::CorruptOrIncomplete);
                    }
                    Err(e) => {
                        return Err(OnDiskPageIntegrityError::TransientIo(
                            MindfallError::Runtime(format!("read {}: {e}", lat_path.display())),
                        ));
                    }
                }
                match magic_family {
                    HybridFamily::Qwen4 => {
                        if envelope.version == HYBRID_STATE_PAGE_VERSION_V3 {
                            if inner_hdr.len() != MHSP_FIXED_HEADER_BYTES + MHSP_MM_EXT_BYTES {
                                return Err(OnDiskPageIntegrityError::CorruptOrIncomplete);
                            }
                            let h = crate::qwen4_state_page::Qwen4Header::decode(
                                &inner_hdr[..MHSP_FIXED_HEADER_BYTES],
                            )
                            .map_err(|_| OnDiskPageIntegrityError::CorruptOrIncomplete)?;
                            let ext = MhspMultimodalExt::decode(
                                &inner_hdr[MHSP_FIXED_HEADER_BYTES..],
                                envelope.n_pos,
                                envelope.tmax,
                                h.head_dim,
                            )
                            .map_err(|_| OnDiskPageIntegrityError::CorruptOrIncomplete)?;
                            verify_manifest_matches_mhsp_multimodal_ext(&manifest, Some(&ext))
                                .map_err(|_| OnDiskPageIntegrityError::CorruptOrIncomplete)?;
                        } else {
                            crate::qwen4_state_page::Qwen4Header::decode(&inner_hdr)
                                .map_err(|_| OnDiskPageIntegrityError::CorruptOrIncomplete)?;
                            verify_manifest_matches_mhsp_multimodal_ext(&manifest, None)
                                .map_err(|_| OnDiskPageIntegrityError::CorruptOrIncomplete)?;
                        }
                    }
                    HybridFamily::Cascade => {
                        crate::cascade_state_page::CascadeHeader::decode(&inner_hdr)
                            .map_err(|_| OnDiskPageIntegrityError::CorruptOrIncomplete)?;
                        verify_manifest_matches_mhsp_multimodal_ext(&manifest, None)
                            .map_err(|_| OnDiskPageIntegrityError::CorruptOrIncomplete)?;
                    }
                }
            }
        }

        Ok((manifest, is_hybrid, is_mkkv, max_lat_bytes))
    }

    fn verify_on_disk_page_integrity(
        &self,
        page_ref: &str,
        hmac_key: Option<&[u8]>,
    ) -> std::result::Result<(MemoryPageManifest, PageArtifactStatSnapshot), OnDiskPageIntegrityError>
    {
        validate_safe_ref(page_ref).map_err(|_| OnDiskPageIntegrityError::CorruptOrIncomplete)?;
        let stat = self
            .stat_page_artifact(page_ref)
            .map_err(OnDiskPageIntegrityError::TransientIo)?;
        let (manifest, _is_hybrid, _is_mkkv, max_lat_bytes) =
            self.verify_manifest_and_lat_headers_only(page_ref, &stat, hmac_key)?;

        // Stream `.raw` and `.lat` using a fixed 64 KiB buffer (O(1) RAM regardless of 1–3 GiB
        // page size) to verify `content_hash` and `compute_combined_checksum`.
        let mut buf = vec![0u8; 64 * 1024];
        let mut raw_hasher = Sha256::new();
        let mut combined_hasher = Sha256::new();

        let raw_path = self.root.join(format!("{page_ref}.raw"));
        let mut raw_f = match fs::File::open(&raw_path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(OnDiskPageIntegrityError::CorruptOrIncomplete);
            }
            Err(e) => {
                return Err(OnDiskPageIntegrityError::TransientIo(
                    MindfallError::Runtime(format!("open {}: {e}", raw_path.display())),
                ));
            }
        };
        let mut raw_seen = 0u64;
        loop {
            let n = raw_f.read(&mut buf).map_err(|e| {
                OnDiskPageIntegrityError::TransientIo(MindfallError::Runtime(format!(
                    "read {}: {e}",
                    raw_path.display()
                )))
            })?;
            if n == 0 {
                break;
            }
            raw_seen = raw_seen.saturating_add(n as u64);
            if raw_seen > MAX_INTEGRITY_RAW_BYTES {
                return Err(OnDiskPageIntegrityError::PolicyCapExceeded(format!(
                    "page '{page_ref}' .raw grew past configured limit ({MAX_INTEGRITY_RAW_BYTES} B)"
                )));
            }
            raw_hasher.update(&buf[..n]);
            combined_hasher.update(&buf[..n]);
        }
        if digest_to_hex(&raw_hasher.finalize()) != manifest.content_hash {
            return Err(OnDiskPageIntegrityError::CorruptOrIncomplete);
        }

        if stat.lat.is_some() {
            combined_hasher.update([0x01]);
            let lat_path = self.root.join(format!("{page_ref}.lat"));
            let mut lat_f = match fs::File::open(&lat_path) {
                Ok(f) => f,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    return Err(OnDiskPageIntegrityError::CorruptOrIncomplete);
                }
                Err(e) => {
                    return Err(OnDiskPageIntegrityError::TransientIo(
                        MindfallError::Runtime(format!("open {}: {e}", lat_path.display())),
                    ));
                }
            };
            let mut lat_seen = 0u64;
            loop {
                let n = lat_f.read(&mut buf).map_err(|e| {
                    OnDiskPageIntegrityError::TransientIo(MindfallError::Runtime(format!(
                        "read {}: {e}",
                        lat_path.display()
                    )))
                })?;
                if n == 0 {
                    break;
                }
                lat_seen = lat_seen.saturating_add(n as u64);
                if lat_seen > max_lat_bytes {
                    return Err(OnDiskPageIntegrityError::PolicyCapExceeded(format!(
                        "page '{page_ref}' .lat grew past configured cap ({max_lat_bytes} B)"
                    )));
                }
                combined_hasher.update(&buf[..n]);
            }
        } else {
            combined_hasher.update([0x00]);
        }

        if digest_to_hex(&combined_hasher.finalize()) != manifest.checksum {
            return Err(OnDiskPageIntegrityError::CorruptOrIncomplete);
        }

        Ok((manifest, stat))
    }

    /// Probe a previously completed page on disk for deduplication/reuse with O(1) RAM:
    /// - For large pages (`> 16 MiB`) whose stat snapshot is unchanged since completion,
    ///   validates manifest JSON, HMAC, policy caps, and wire headers without synchronously
    ///   hashing multi-GiB `.lat` files on the caller thread.
    /// - For small pages (`<= 16 MiB`) or whenever file stat fingerprints changed, streams
    ///   SHA-256 verification using a fixed 64 KiB buffer.
    /// - Distinguishes provably corrupt/incomplete files from non-destructive errors
    ///   (`PolicyCapExceeded`, `AuthMismatch`, `TransientIo`).
    pub fn verify_completed_page(
        &self,
        page_ref: &str,
        cached_stat: Option<&PageArtifactStatSnapshot>,
        hmac_key: Option<&[u8]>,
    ) -> CompletedPageProbe {
        if let Err(e) = validate_safe_ref(page_ref) {
            return CompletedPageProbe::NonDestructiveError(e.to_string());
        }
        let cur_stat = match self.stat_page_artifact(page_ref) {
            Ok(s) => s,
            Err(err) => return CompletedPageProbe::NonDestructiveError(err.to_string()),
        };
        if cur_stat.manifest.is_none() || cur_stat.raw.is_none() {
            return CompletedPageProbe::CorruptOrIncomplete;
        }
        let use_fast_header_path = cached_stat == Some(&cur_stat)
            && cur_stat.total_payload_bytes() > ENQUEUE_INLINE_STREAM_VERIFY_MAX_BYTES;
        if use_fast_header_path {
            match self.verify_manifest_and_lat_headers_only(page_ref, &cur_stat, hmac_key) {
                Ok((manifest, _, _, _)) => CompletedPageProbe::Intact {
                    manifest: Box::new(manifest),
                    stat: cur_stat,
                },
                Err(OnDiskPageIntegrityError::CorruptOrIncomplete) => {
                    CompletedPageProbe::CorruptOrIncomplete
                }
                Err(
                    OnDiskPageIntegrityError::PolicyCapExceeded(msg)
                    | OnDiskPageIntegrityError::AuthMismatch(msg),
                ) => CompletedPageProbe::NonDestructiveError(msg),
                Err(OnDiskPageIntegrityError::TransientIo(err)) => {
                    CompletedPageProbe::NonDestructiveError(err.to_string())
                }
            }
        } else {
            match self.verify_on_disk_page_integrity(page_ref, hmac_key) {
                Ok((manifest, stat)) => CompletedPageProbe::Intact {
                    manifest: Box::new(manifest),
                    stat,
                },
                Err(OnDiskPageIntegrityError::CorruptOrIncomplete) => {
                    CompletedPageProbe::CorruptOrIncomplete
                }
                Err(
                    OnDiskPageIntegrityError::PolicyCapExceeded(msg)
                    | OnDiskPageIntegrityError::AuthMismatch(msg),
                ) => CompletedPageProbe::NonDestructiveError(msg),
                Err(OnDiskPageIntegrityError::TransientIo(err)) => {
                    CompletedPageProbe::NonDestructiveError(err.to_string())
                }
            }
        }
    }

    /// Safely remove ONLY a provably corrupt or incomplete page artifact occupying `page_ref`.
    ///
    /// Performs O(1)-RAM streaming integrity verification completely OUTSIDE `_mindfall_pages.lock`
    /// so verifying large pages never stalls concurrent publishers past the 1s lock timeout, then
    /// acquires `_mindfall_pages.lock` ONLY to verify the stat snapshot did not race and unlink
    /// the corrupt files + `sync_all` the parent directory.
    ///
    /// Preserves strict immutable-store semantics:
    /// - Intact pages (even with conflicting policy/identity fields) are NEVER deleted (`Ok(false)`).
    /// - Lowered policy size caps (`PolicyCapExceeded`), rotated/wrong HMAC keys (`AuthMismatch`),
    ///   and transient OS/IO errors (`TransientIo`) NEVER delete files and fail closed (`Err`).
    pub fn quarantine_corrupt_manifest_page(
        &self,
        page_ref: &str,
        hmac_key: Option<&[u8]>,
    ) -> Result<bool> {
        validate_safe_ref(page_ref)?;
        // Phase 1: unlocked stat + streaming integrity verification (O(1) RAM, zero lock hold).
        let pre_stat = self.stat_page_artifact(page_ref)?;
        if pre_stat.is_empty() {
            return Ok(false);
        }
        match self.verify_on_disk_page_integrity(page_ref, hmac_key) {
            // Strict immutability: never touch an intact published page on disk.
            Ok(_) => return Ok(false),
            // Never delete authentic pages on lowered byte cap or rotated/wrong HMAC key!
            Err(
                OnDiskPageIntegrityError::PolicyCapExceeded(msg)
                | OnDiskPageIntegrityError::AuthMismatch(msg),
            ) => return Err(MindfallError::Validation(msg)),
            // Never delete on transient OS/IO failure (`EIO`, `EMFILE`, permissions).
            Err(OnDiskPageIntegrityError::TransientIo(err)) => return Err(err),
            Err(OnDiskPageIntegrityError::CorruptOrIncomplete) => {}
        }

        // Phase 2: short critical section under `_mindfall_pages.lock` to verify stat unchanged
        // (guarding against a concurrent atomic publish) and unlink the corrupt files.
        let _dir_guard = DirWriteGuard::enter(self);
        let _lock = self.acquire_page_store_lock()?;
        let locked_stat = self.stat_page_artifact(page_ref)?;
        if locked_stat.is_empty() || locked_stat != pre_stat {
            return Ok(false);
        }
        // On non-Unix targets where `dev`/`ino`/`ctime` are unavailable, re-verify under the
        // exclusive lock before unlinking to eliminate coarse-mtime TOCTOU completely.
        #[cfg(not(unix))]
        match self.verify_on_disk_page_integrity(page_ref, hmac_key) {
            Ok(_) => return Ok(false),
            Err(
                OnDiskPageIntegrityError::PolicyCapExceeded(msg)
                | OnDiskPageIntegrityError::AuthMismatch(msg),
            ) => return Err(MindfallError::Validation(msg)),
            Err(OnDiskPageIntegrityError::TransientIo(err)) => return Err(err),
            Err(OnDiskPageIntegrityError::CorruptOrIncomplete) => {}
        }
        let man_path = self.root.join(format!("{page_ref}.manifest.json"));
        let raw_path = self.root.join(format!("{page_ref}.raw"));
        let lat_path = self.root.join(format!("{page_ref}.lat"));
        for p in [&man_path, &lat_path, &raw_path] {
            match fs::remove_file(p) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(MindfallError::Runtime(format!(
                        "corrupt page quarantine remove {}: {e}",
                        p.display()
                    )));
                }
            }
        }
        let dir_f = fs::File::open(&self.root).map_err(|e| {
            MindfallError::Runtime(format!("open page store dir {}: {e}", self.root.display()))
        })?;
        dir_f.sync_all().map_err(|e| {
            MindfallError::Runtime(format!("sync page store dir {}: {e}", self.root.display()))
        })?;
        match self.append_catalog_record_locked(&PageCatalogRecord::Remove {
            page_ref: page_ref.to_string(),
        }) {
            Ok(Some((id, len))) => {
                if (len as usize) >= self.max_catalog_bytes {
                    let _ = self.rebuild_catalog_while_store_locked();
                } else {
                    self.sync_catalog_mtime_to_dir_locked();
                    let stamp = dir_stamp(&self.root);
                    if let Ok(mut cat) = self.catalog.lock() {
                        if cat.loaded {
                            cat.remove_entry(page_ref);
                            cat.log_identity = Some(id);
                            cat.log_len = len;
                            cat.known_dir_stamp = stamp;
                        }
                    }
                }
            }
            Ok(None) => {
                let stamp = dir_stamp(&self.root);
                if let Ok(mut cat) = self.catalog.lock() {
                    if cat.loaded {
                        cat.remove_entry(page_ref);
                        cat.known_dir_stamp = stamp;
                    }
                }
            }
            Err(_) => {
                let _ = fs::remove_file(self.catalog_path());
                if let Ok(mut cat) = self.catalog.lock() {
                    cat.loaded = false;
                }
            }
        }
        Ok(true)
    }

    /// Read and parse `{page_ref}.manifest.json` directly in O(1) without directory scans.
    ///
    /// Returns `Ok(None)` if `{page_ref}.manifest.json` does not exist or is not a regular file.
    /// Fails closed on unsafe `page_ref` (path traversal), oversized manifest, invalid JSON,
    /// or `payload_reference` mismatch.
    pub fn try_read_manifest(&self, page_ref: &str) -> Result<Option<MemoryPageManifest>> {
        validate_safe_ref(page_ref)?;
        let man_path = self.root.join(format!("{page_ref}.manifest.json"));
        self.metrics.manifest_opens.fetch_add(1, Ordering::Relaxed);
        let file = match fs::File::open(&man_path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(MindfallError::Runtime(format!(
                    "open {}: {e}",
                    man_path.display()
                )));
            }
        };
        let md = file
            .metadata()
            .map_err(|e| MindfallError::Runtime(format!("stat {}: {e}", man_path.display())))?;
        if !md.is_file() {
            return Ok(None);
        }
        let limit = (MAX_MANIFEST_BYTES as u64).saturating_add(1);
        let mut man_bytes = Vec::new();
        file.take(limit)
            .read_to_end(&mut man_bytes)
            .map_err(|e| MindfallError::Runtime(format!("read {}: {e}", man_path.display())))?;
        if man_bytes.len() > MAX_MANIFEST_BYTES {
            return Err(MindfallError::Validation(format!(
                "file {} exceeds size limit {MAX_MANIFEST_BYTES} bytes",
                man_path.display()
            )));
        }
        self.metrics.json_parses.fetch_add(1, Ordering::Relaxed);
        let manifest: MemoryPageManifest = serde_json::from_slice(&man_bytes)?;
        if manifest.payload_reference != page_ref {
            return Err(MindfallError::Validation(format!(
                "manifest payload_reference '{}' != requested ref '{page_ref}'",
                manifest.payload_reference
            )));
        }
        Ok(Some(manifest))
    }

    /// Read and parse only `{page_ref}.manifest.json` without touching payload bytes.
    pub fn read_manifest(&self, page_ref: &str) -> Result<MemoryPageManifest> {
        self.try_read_manifest(page_ref)?.ok_or_else(|| {
            let man_path = self.root.join(format!("{page_ref}.manifest.json"));
            MindfallError::Runtime(format!("open {}: manifest not found", man_path.display()))
        })
    }

    /// Validate and inspect `{page_ref}.lat` header metadata without mutating any session cache
    /// or decoding FP32 tensors.
    pub fn inspect_latent_metadata(&self, page_ref: &str) -> Result<MongrelKvMetadata> {
        let (meta, _len) = self.inspect_latent_metadata_with_len(page_ref)?;
        Ok(meta)
    }

    /// Validate and inspect `{page_ref}.lat` header metadata along with its exact serialized length
    /// using header/descriptor seeks only (never reading multi-MiB K/V payloads from disk),
    /// honoring the active `MONGRELKV_MAX_BLOB_BYTES` ceiling.
    pub fn inspect_latent_metadata_with_len(
        &self,
        page_ref: &str,
    ) -> Result<(MongrelKvMetadata, usize)> {
        let max_blob_bytes = resolve_max_mongrel_kv_blob_bytes()?;
        self.inspect_latent_metadata_with_len_and_cap(page_ref, max_blob_bytes)
    }

    /// Validate and inspect `{page_ref}.lat` header metadata along with its exact serialized length
    /// using header/descriptor seeks only against an explicit `max_blob_bytes` ceiling.
    pub fn inspect_latent_metadata_with_len_and_cap(
        &self,
        page_ref: &str,
        max_blob_bytes: usize,
    ) -> Result<(MongrelKvMetadata, usize)> {
        if max_blob_bytes == 0 || max_blob_bytes > MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES {
            return Err(MindfallError::Validation(format!(
                "MongrelKV max_blob_bytes ({max_blob_bytes}) must be in 1..={MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES}"
            )));
        }
        validate_safe_ref(page_ref)?;
        let lat_path = self.root.join(format!("{page_ref}.lat"));
        let mut file = fs::File::open(&lat_path)
            .map_err(|e| MindfallError::Runtime(format!("open {}: {e}", lat_path.display())))?;
        let file_len_u64 = file
            .metadata()
            .map_err(|e| MindfallError::Runtime(format!("stat {}: {e}", lat_path.display())))?
            .len();
        let file_len = usize::try_from(file_len_u64).map_err(|_| {
            MindfallError::Validation(format!(
                "MongrelKV blob length {file_len_u64} exceeds platform usize"
            ))
        })?;
        if file_len > max_blob_bytes {
            return Err(MindfallError::Validation(format!(
                "MongrelKV blob length {file_len} exceeds limit {max_blob_bytes}"
            )));
        }
        if file_len < MONGREL_KV_HEADER_BYTES {
            return Err(MindfallError::Validation(format!(
                "MongrelKV blob truncated: {file_len} bytes < {MONGREL_KV_HEADER_BYTES}-byte header"
            )));
        }
        let mut hdr = [0u8; MONGREL_KV_HEADER_BYTES];
        file.read_exact(&mut hdr)
            .map_err(|e| MindfallError::Runtime(format!("read {}: {e}", lat_path.display())))?;
        if &hdr[0..4] != MONGREL_KV_MAGIC {
            return Err(MindfallError::Validation(
                "MongrelKV magic mismatch (expected 'MongrelKV')".into(),
            ));
        }
        let version = u16::from_le_bytes([hdr[4], hdr[5]]);
        let scope = scope_from_wire_id(hdr[6])?;
        let quant_byte = hdr[7];
        let group_size = u16::from_le_bytes([hdr[8], hdr[9]]);
        let n_kv_heads = u16::from_le_bytes([hdr[10], hdr[11]]);
        let n_tokens = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
        let n_layers = u16::from_le_bytes([hdr[16], hdr[17]]) as usize;
        let flags = u16::from_le_bytes([hdr[18], hdr[19]]);
        if flags != 0 {
            return Err(MindfallError::Validation(format!(
                "unsupported non-zero MongrelKV flags 0x{flags:04x}"
            )));
        }
        if n_tokens == 0 {
            return Err(MindfallError::Validation(
                "MongrelKV n_tokens must be >= 1".into(),
            ));
        }
        let is_generic_global = scope.is_dynamic_layer_set();
        let geom = BoltKvGeometry::nemotron_bolt_e4b();
        if is_generic_global {
            if n_kv_heads == 0 {
                return Err(MindfallError::Validation(
                    "MongrelKV generic_global n_kv_heads must be >= 1".into(),
                ));
            }
        } else if n_kv_heads as usize != geom.local_nkv || n_kv_heads as usize != geom.global_nkv {
            return Err(MindfallError::Validation(format!(
                "MongrelKV n_kv_heads ({n_kv_heads}) does not match Bolt E4B ({})",
                geom.local_nkv
            )));
        }
        let expected_layers = scope.layer_ids();
        if is_generic_global {
            if n_layers == 0 || n_layers > MKKV_MAX_GENERIC_LAYERS {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV generic_global header n_layers ({n_layers}) must be in 1..={MKKV_MAX_GENERIC_LAYERS}"
                )));
            }
        } else if n_layers != expected_layers.len() {
            return Err(MindfallError::Validation(format!(
                "MongrelKV header n_layers ({n_layers}) != expected {} for scope {}",
                expected_layers.len(),
                scope.as_str()
            )));
        }

        let mut pos = MONGREL_KV_HEADER_BYTES;
        let skip_bytes = |f: &mut fs::File, cursor: &mut usize, len: usize| -> Result<()> {
            let end = cursor
                .checked_add(len)
                .ok_or_else(|| MindfallError::Validation("MongrelKV offset overflow".into()))?;
            if end > file_len {
                return Err(MindfallError::Validation(format!(
                    "MongrelKV truncated payload: need {len} bytes at offset {}",
                    *cursor
                )));
            }
            let delta = i64::try_from(len)
                .map_err(|_| MindfallError::Validation("MongrelKV seek overflow".into()))?;
            f.seek(SeekFrom::Current(delta))
                .map_err(|e| MindfallError::Runtime(format!("seek {}: {e}", lat_path.display())))?;
            *cursor = end;
            Ok(())
        };

        let meta = match version {
            MONGREL_KV_VERSION => {
                let quant = KvQuantKind::from_u8(quant_byte).ok_or_else(|| {
                    MindfallError::Validation(format!("unknown MongrelKV quant_id {quant_byte}"))
                })?;
                if group_size != quant.group_size() {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV group_size ({group_size}) != expected {} for {}",
                        quant.group_size(),
                        quant.as_str()
                    )));
                }
                let mut layer_quants = Vec::with_capacity(n_layers);
                let mut layer_head_dims = Vec::with_capacity(n_layers);
                let mut prev_lid: Option<u16> = None;
                for idx in 0..n_layers {
                    let desc_end =
                        pos.checked_add(MONGREL_KV_LAYER_DESC_BYTES)
                            .ok_or_else(|| {
                                MindfallError::Validation("MongrelKV offset overflow".into())
                            })?;
                    if desc_end > file_len {
                        return Err(MindfallError::Validation(
                            "MongrelKV truncated layer descriptor".into(),
                        ));
                    }
                    let mut d = [0u8; MONGREL_KV_LAYER_DESC_BYTES];
                    file.read_exact(&mut d).map_err(|e| {
                        MindfallError::Runtime(format!("read {}: {e}", lat_path.display()))
                    })?;
                    pos = desc_end;
                    let layer_id = u16::from_le_bytes([d[0], d[1]]);
                    if is_generic_global {
                        if let Some(prev) = prev_lid {
                            if layer_id <= prev {
                                return Err(MindfallError::Validation(format!(
                                    "MongrelKV generic_global layer[{idx}] id ({layer_id}) must be strictly greater than previous ({prev})"
                                )));
                            }
                        }
                        prev_lid = Some(layer_id);
                    } else {
                        let exp_id = *expected_layers.get(idx).ok_or_else(|| {
                            MindfallError::Validation(format!(
                                "MongrelKV layer index {idx} out of bounds for scope {}",
                                scope.as_str()
                            ))
                        })?;
                        if layer_id != exp_id {
                            return Err(MindfallError::Validation(format!(
                                "MongrelKV layer[{idx}] id ({layer_id}) does not match expected {exp_id} for scope {}",
                                scope.as_str()
                            )));
                        }
                    }
                    let exp_global = if is_generic_global {
                        true
                    } else {
                        MongrelKvScope::is_global_layer(layer_id)
                    };
                    let head_dim = u16::from_le_bytes([d[2], d[3]]);
                    if !is_generic_global {
                        let exp_head_dim = if exp_global {
                            geom.global_head_dim
                        } else {
                            geom.local_head_dim
                        } as u16;
                        if head_dim != exp_head_dim {
                            return Err(MindfallError::Validation(format!(
                                "MongrelKV layer {layer_id} head_dim ({head_dim}) does not match expected {exp_head_dim}"
                            )));
                        }
                    } else if head_dim == 0 {
                        return Err(MindfallError::Validation(format!(
                            "MongrelKV generic_global layer {layer_id} head_dim must be >= 1"
                        )));
                    }
                    let is_global_byte = d[4];
                    if is_global_byte > 1 || (is_global_byte == 1) != exp_global || d[5] != 0 {
                        return Err(MindfallError::Validation(format!(
                            "MongrelKV layer {layer_id} invalid v1 descriptor flags"
                        )));
                    }
                    let k_len = u32::from_le_bytes([d[6], d[7], d[8], d[9]]) as usize;
                    let v_len = u32::from_le_bytes([d[10], d[11], d[12], d[13]]) as usize;
                    let ks_len = u32::from_le_bytes([d[14], d[15], d[16], d[17]]) as usize;
                    let vs_len = u32::from_le_bytes([d[18], d[19], d[20], d[21]]) as usize;
                    let (exp_data_len, exp_scales_len) =
                        expected_layer_lengths(quant, n_tokens, n_kv_heads, head_dim)?;
                    let is_mla = scope.is_k_only_mla();
                    let exp_v_data_len = if is_mla { 0 } else { exp_data_len };
                    let exp_v_scales_len = if is_mla { 0 } else { exp_scales_len };
                    if k_len != exp_data_len
                        || v_len != exp_v_data_len
                        || ks_len != exp_scales_len
                        || vs_len != exp_v_scales_len
                    {
                        return Err(MindfallError::Validation(format!(
                            "MongrelKV layer {layer_id} byte length mismatch"
                        )));
                    }
                    let payload_skip = k_len
                        .checked_add(v_len)
                        .and_then(|s| s.checked_add(ks_len))
                        .and_then(|s| s.checked_add(vs_len))
                        .ok_or_else(|| {
                            MindfallError::Validation("MongrelKV payload length overflow".into())
                        })?;
                    skip_bytes(&mut file, &mut pos, payload_skip)?;
                    layer_quants.push((layer_id, quant));
                    layer_head_dims.push(head_dim);
                }
                if pos != file_len {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV trailing bytes after payload: {} unexpected byte(s)",
                        file_len - pos
                    )));
                }
                MongrelKvMetadata {
                    version,
                    is_mixed_v2: false,
                    scope,
                    quant,
                    group_size,
                    n_tokens,
                    n_kv_heads,
                    n_layers,
                    layer_quants,
                    layer_head_dims,
                }
            }
            MONGREL_KV_VERSION_V2 => {
                if quant_byte != MONGREL_KV_QUANT_MIXED_V2 || group_size != 0 {
                    return Err(MindfallError::Validation(
                        "MongrelKV v2 header quant_id/group_size invalid".into(),
                    ));
                }
                let mut layer_quants = Vec::with_capacity(n_layers);
                let mut layer_head_dims = Vec::with_capacity(n_layers);
                let mut prev_lid: Option<u16> = None;
                for idx in 0..n_layers {
                    let desc_end =
                        pos.checked_add(MONGREL_KV_V2_LAYER_DESC_BYTES)
                            .ok_or_else(|| {
                                MindfallError::Validation("MongrelKV v2 offset overflow".into())
                            })?;
                    if desc_end > file_len {
                        return Err(MindfallError::Validation(
                            "MongrelKV v2 truncated layer descriptor".into(),
                        ));
                    }
                    let mut d = [0u8; MONGREL_KV_V2_LAYER_DESC_BYTES];
                    file.read_exact(&mut d).map_err(|e| {
                        MindfallError::Runtime(format!("read {}: {e}", lat_path.display()))
                    })?;
                    pos = desc_end;
                    let layer_id = u16::from_le_bytes([d[0], d[1]]);
                    if is_generic_global {
                        if let Some(prev) = prev_lid {
                            if layer_id <= prev {
                                return Err(MindfallError::Validation(format!(
                                    "MongrelKV v2 generic_global layer[{idx}] id ({layer_id}) must be strictly greater than previous ({prev})"
                                )));
                            }
                        }
                        prev_lid = Some(layer_id);
                    } else {
                        let exp_id = *expected_layers.get(idx).ok_or_else(|| {
                            MindfallError::Validation(format!(
                                "MongrelKV v2 layer index {idx} out of bounds for scope {}",
                                scope.as_str()
                            ))
                        })?;
                        if layer_id != exp_id {
                            return Err(MindfallError::Validation(format!(
                                "MongrelKV v2 layer[{idx}] id ({layer_id}) does not match expected {exp_id} for scope {}",
                                scope.as_str()
                            )));
                        }
                    }
                    let exp_global = if is_generic_global {
                        true
                    } else {
                        MongrelKvScope::is_global_layer(layer_id)
                    };
                    let head_dim = u16::from_le_bytes([d[2], d[3]]);
                    if !is_generic_global {
                        let exp_head_dim = if exp_global {
                            geom.global_head_dim
                        } else {
                            geom.local_head_dim
                        } as u16;
                        if head_dim != exp_head_dim {
                            return Err(MindfallError::Validation(format!(
                                "MongrelKV v2 layer {layer_id} head_dim ({head_dim}) does not match expected {exp_head_dim}"
                            )));
                        }
                    } else if head_dim == 0 {
                        return Err(MindfallError::Validation(format!(
                            "MongrelKV v2 generic_global layer {layer_id} head_dim must be >= 1"
                        )));
                    }
                    let lq = KvQuantKind::from_v2_u8(d[4]).ok_or_else(|| {
                        MindfallError::Validation(format!(
                            "MongrelKV v2 layer {layer_id} invalid layer_quant_id {}",
                            d[4]
                        ))
                    })?;
                    if d[5] != lq.group_size() as u8 || d[6] != 0 || d[7] != 0 {
                        return Err(MindfallError::Validation(format!(
                            "MongrelKV v2 layer {layer_id} invalid descriptor metadata"
                        )));
                    }
                    let k_len = u32::from_le_bytes([d[8], d[9], d[10], d[11]]) as usize;
                    let v_len = u32::from_le_bytes([d[12], d[13], d[14], d[15]]) as usize;
                    let ks_len = u32::from_le_bytes([d[16], d[17], d[18], d[19]]) as usize;
                    let vs_len = u32::from_le_bytes([d[20], d[21], d[22], d[23]]) as usize;
                    let (exp_data_len, exp_scales_len) =
                        expected_layer_lengths(lq, n_tokens, n_kv_heads, head_dim)?;
                    let is_mla = scope.is_k_only_mla();
                    let exp_v_data_len = if is_mla { 0 } else { exp_data_len };
                    let exp_v_scales_len = if is_mla { 0 } else { exp_scales_len };
                    if k_len != exp_data_len
                        || v_len != exp_v_data_len
                        || ks_len != exp_scales_len
                        || vs_len != exp_v_scales_len
                    {
                        return Err(MindfallError::Validation(format!(
                            "MongrelKV v2 layer {layer_id} byte length mismatch"
                        )));
                    }
                    let payload_skip = k_len
                        .checked_add(v_len)
                        .and_then(|s| s.checked_add(ks_len))
                        .and_then(|s| s.checked_add(vs_len))
                        .ok_or_else(|| {
                            MindfallError::Validation("MongrelKV v2 payload length overflow".into())
                        })?;
                    skip_bytes(&mut file, &mut pos, payload_skip)?;
                    layer_quants.push((layer_id, lq));
                    layer_head_dims.push(head_dim);
                }
                if pos != file_len {
                    return Err(MindfallError::Validation(format!(
                        "MongrelKV v2 trailing bytes after payload: {} unexpected byte(s)",
                        file_len - pos
                    )));
                }
                MongrelKvMetadata {
                    version,
                    is_mixed_v2: true,
                    scope,
                    quant: KvQuantKind::Bf16,
                    group_size: 0,
                    n_tokens,
                    n_kv_heads,
                    n_layers,
                    layer_quants,
                    layer_head_dims,
                }
            }
            other => {
                return Err(MindfallError::Validation(format!(
                    "unsupported MongrelKV version {other} (expected {MONGREL_KV_VERSION} or {MONGREL_KV_VERSION_V2})"
                )));
            }
        };
        Ok((meta, file_len))
    }

    /// Load a published page and fail closed on checksum or tokenizer/model mismatch (P4.3).
    /// Load, validate (HMAC + SHA-256 + combined checksum + MongrelKV metadata), and return a
    /// single consistent snapshot of `(manifest, raw_bytes, latent_bytes)` under the
    /// exclusive page-store lock so cartridge packing never separates auth from bytes
    /// (Codex R15 P1-02).
    pub fn load_verified_for_cartridge(
        &self,
        page_ref: &str,
        page_hmac_key: Option<&[u8]>,
    ) -> Result<(MemoryPageManifest, Vec<u8>, Option<Vec<u8>>)> {
        validate_safe_ref(page_ref)?;
        let _lock = self.acquire_page_store_lock()?;
        let man_path = self.root.join(format!("{page_ref}.manifest.json"));
        self.metrics.manifest_opens.fetch_add(1, Ordering::Relaxed);
        let man_bytes = read_bounded_file(&man_path, MAX_MANIFEST_BYTES)?;
        self.metrics.json_parses.fetch_add(1, Ordering::Relaxed);
        let manifest: MemoryPageManifest = serde_json::from_slice(&man_bytes)?;
        if manifest.payload_reference != page_ref {
            return Err(MindfallError::Validation(format!(
                "manifest payload_reference '{}' != '{page_ref}'",
                manifest.payload_reference
            )));
        }
        if let Some(key) = page_hmac_key {
            manifest.verify_hmac(key)?;
        }
        let raw_path = self.root.join(format!("{page_ref}.raw"));
        let raw_bytes = read_bounded_file(&raw_path, MAX_MONGREL_KV_BLOB_BYTES)?;
        if sha256_bytes_hex(&raw_bytes) != manifest.content_hash {
            return Err(MindfallError::Validation(format!(
                "page {page_ref} corrupted raw payload (SHA-256 mismatch)"
            )));
        }
        let lat_path = self.root.join(format!("{page_ref}.lat"));
        let lat_bytes = if lat_path.exists() {
            Some(read_bounded_file(&lat_path, MAX_MONGREL_KV_BLOB_BYTES)?)
        } else {
            None
        };
        let computed = compute_combined_checksum(&raw_bytes, lat_bytes.as_deref());
        if computed != manifest.checksum {
            return Err(MindfallError::Validation(format!(
                "page {page_ref} checksum mismatch: computed {computed}, manifest {}",
                manifest.checksum
            )));
        }
        if manifest.representation_kind == "mongrel_kv" {
            let lat = lat_bytes.as_deref().ok_or_else(|| {
                MindfallError::Validation(format!(
                    "page {page_ref} missing required .lat blob for representation_kind='mongrel_kv'"
                ))
            })?;
            let meta = inspect_mongrel_kv_metadata(lat)?;
            verify_manifest_matches_mongrel_kv_metadata(&manifest, &meta)?;
        }
        Ok((manifest, raw_bytes, lat_bytes))
    }

    pub fn load_verified(
        &self,
        page_ref: &str,
        expected_tokenizer_fp: &str,
        expected_model_fp: &str,
        transport: PageTransport,
    ) -> Result<(MemoryPageManifest, Vec<u8>)> {
        let manifest = self.read_manifest(page_ref)?;
        if manifest.tokenizer_fingerprint != expected_tokenizer_fp {
            return Err(MindfallError::Validation(format!(
                "page {page_ref} tokenizer mismatch: got '{}', expected '{expected_tokenizer_fp}'",
                manifest.tokenizer_fingerprint
            )));
        }
        if transport == PageTransport::Latent && manifest.model_fingerprint != expected_model_fp {
            return Err(MindfallError::Validation(format!(
                "page {page_ref} model fingerprint mismatch: got '{}', expected '{expected_model_fp}'",
                manifest.model_fingerprint
            )));
        }

        let raw_path = self.root.join(format!("{page_ref}.raw"));
        let raw_bytes = fs::read(&raw_path)
            .map_err(|e| MindfallError::Runtime(format!("read {}: {e}", raw_path.display())))?;
        if sha256_bytes_hex(&raw_bytes) != manifest.content_hash {
            return Err(MindfallError::Validation(format!(
                "page {page_ref} corrupted raw payload (SHA-256 mismatch)"
            )));
        }

        let lat_path = self.root.join(format!("{page_ref}.lat"));
        let latent_opt =
            if lat_path.exists() {
                Some(fs::read(&lat_path).map_err(|e| {
                    MindfallError::Runtime(format!("read {}: {e}", lat_path.display()))
                })?)
            } else {
                None
            };

        let computed_checksum = compute_combined_checksum(&raw_bytes, latent_opt.as_deref());
        if computed_checksum != manifest.checksum {
            return Err(MindfallError::Validation(format!(
                "page {page_ref} corrupted combined payload (checksum mismatch)"
            )));
        }

        match transport {
            PageTransport::Text | PageTransport::Literal => Ok((manifest, raw_bytes)),
            PageTransport::Latent => {
                let lat = latent_opt.ok_or_else(|| {
                    MindfallError::Validation(format!(
                        "page {page_ref} has no latent transport blob"
                    ))
                })?;
                // Codex R11 P2-01: enforce shared MongrelKV v1 + manifest metadata validation on load.
                verify_manifest_and_mongrel_kv_blob(&manifest, Some(&lat))?;
                Ok((manifest, lat))
            }
        }
    }

    /// Sweep orphaned `*.tmp` files and unreferenced page blobs while retaining every
    /// blob referenced by `active_refs` under the shared store lock (P4.3, R11 P1-03).
    pub fn recover_orphaned_blobs(&self, active_refs: &HashSet<String>) -> Result<usize> {
        let _dir_guard = DirWriteGuard::enter(self);
        let _guard = self.acquire_page_store_lock()?;
        self.recover_orphaned_blobs_inner(active_refs, true)
    }

    fn recover_orphaned_blobs_inner(
        &self,
        active_refs: &HashSet<String>,
        remove_unreferenced_manifests: bool,
    ) -> Result<usize> {
        let mut removed = 0usize;
        let mut removed_manifests: Vec<String> = Vec::new();
        for entry_res in fs::read_dir(&self.root)
            .map_err(|e| MindfallError::Runtime(format!("read_dir {}: {e}", self.root.display())))?
        {
            let entry =
                entry_res.map_err(|e| MindfallError::Runtime(format!("read_dir entry: {e}")))?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let name = match path.file_name().and_then(|n| n.to_str()) {
                Some(n) => n,
                None => continue,
            };
            if name.ends_with(".tmp") {
                fs::remove_file(&path).map_err(|e| {
                    MindfallError::Runtime(format!("remove {}: {e}", path.display()))
                })?;
                removed += 1;
                continue;
            }
            let is_manifest = name.ends_with(".manifest.json");
            let page_ref = if remove_unreferenced_manifests {
                name.strip_suffix(".manifest.json")
                    .or_else(|| name.strip_suffix(".raw"))
                    .or_else(|| name.strip_suffix(".lat"))
            } else {
                name.strip_suffix(".raw")
                    .or_else(|| name.strip_suffix(".lat"))
            };
            if let Some(r) = page_ref {
                if !active_refs.contains(r) {
                    fs::remove_file(&path).map_err(|e| {
                        MindfallError::Runtime(format!("remove {}: {e}", path.display()))
                    })?;
                    removed += 1;
                    if is_manifest {
                        removed_manifests.push(r.to_string());
                    }
                }
            }
        }
        if !removed_manifests.is_empty() {
            // Rebuild and compact cleanly from authoritative on-disk manifests completely
            // outside `self.catalog` mutex (avoiding both lock-held disk I/O and stale
            // in-memory serialization if another handle published concurrently).
            let _ = self.rebuild_catalog_while_store_locked();
        } else if removed > 0 {
            self.sync_catalog_mtime_to_dir_locked();
        }
        Ok(removed)
    }

    /// Collect the set of `page_ref` names that have a `.manifest.json` file on disk.
    pub fn list_manifest_refs(&self) -> Result<HashSet<String>> {
        self.metrics.dir_scans.fetch_add(1, Ordering::Relaxed);
        let mut refs = HashSet::new();
        for entry_res in fs::read_dir(&self.root)
            .map_err(|e| MindfallError::Runtime(format!("read_dir {}: {e}", self.root.display())))?
        {
            let entry =
                entry_res.map_err(|e| MindfallError::Runtime(format!("read_dir entry: {e}")))?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if let Some(r) = name.strip_suffix(".manifest.json") {
                    refs.insert(r.to_string());
                }
            }
        }
        Ok(refs)
    }

    /// Acquire the shared exclusive lockfile (`_mindfall_pages.lock`) and sweep
    /// orphan `.tmp` / unreferenced `.raw`/`.lat` files without ever deleting manifests (R10B P1-02).
    pub fn sweep_orphan_files_locked(&self) -> Result<(usize, usize)> {
        let _dir_guard = DirWriteGuard::enter(self);
        let _guard = self.acquire_page_store_lock()?;
        let active = self.list_manifest_refs()?;
        let removed = self.recover_orphaned_blobs_inner(&active, false)?;
        Ok((removed, active.len()))
    }

    /// Verify every published page manifest, payload checksum, scope, and `MongrelKV` v1 blob.
    pub fn inspect_all_pages(&self) -> Result<PageStoreInspectionReport> {
        let mut manifest_names: Vec<String> = Vec::new();
        let mut all_files: Vec<String> = Vec::new();
        for entry_res in fs::read_dir(&self.root)
            .map_err(|e| MindfallError::Runtime(format!("read_dir {}: {e}", self.root.display())))?
        {
            let entry =
                entry_res.map_err(|e| MindfallError::Runtime(format!("read_dir entry: {e}")))?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if let Some(r) = name.strip_suffix(".manifest.json") {
                    manifest_names.push(r.to_string());
                }
                all_files.push(name.to_string());
            }
        }
        manifest_names.sort();
        all_files.sort();
        let manifest_set: HashSet<String> = manifest_names.iter().cloned().collect();

        let mut orphan_files = Vec::new();
        for name in &all_files {
            if name.ends_with(".tmp") {
                orphan_files.push(name.clone());
                continue;
            }
            if let Some(r) = name
                .strip_suffix(".raw")
                .or_else(|| name.strip_suffix(".lat"))
            {
                if !manifest_set.contains(r) {
                    orphan_files.push(name.clone());
                }
            }
        }

        let mut report = PageStoreInspectionReport {
            root: self.root.display().to_string(),
            total_manifests: manifest_names.len(),
            orphan_files,
            ..Default::default()
        };

        for page_ref in manifest_names {
            let entry = self.inspect_single_page(&page_ref);
            report.total_raw_bytes = report.total_raw_bytes.saturating_add(entry.raw_bytes);
            report.total_latent_bytes =
                report.total_latent_bytes.saturating_add(entry.latent_bytes);
            if entry.ok {
                report.valid_pages += 1;
            } else {
                report.invalid_pages += 1;
            }
            report.pages.push(entry);
        }

        Ok(report)
    }

    fn inspect_single_page(&self, page_ref: &str) -> PageInspectionEntry {
        let mut entry = PageInspectionEntry {
            page_ref: page_ref.to_string(),
            ok: false,
            error: None,
            raw_bytes: 0,
            latent_bytes: 0,
            mongrel_kv_scope: None,
            mongrel_kv_quant: None,
            mongrel_kv_tokens: None,
            layer_count: None,
        };
        let fail = |mut e: PageInspectionEntry, msg: String| -> PageInspectionEntry {
            e.ok = false;
            e.error = Some(msg);
            e
        };
        if let Err(err) = validate_safe_ref(page_ref) {
            return fail(entry, err.to_string());
        }
        let man_path = self.root.join(format!("{page_ref}.manifest.json"));
        let man_bytes = match fs::read(&man_path) {
            Ok(b) => b,
            Err(err) => return fail(entry, format!("read manifest: {err}")),
        };
        let manifest: MemoryPageManifest = match serde_json::from_slice(&man_bytes) {
            Ok(m) => m,
            Err(err) => return fail(entry, format!("parse manifest: {err}")),
        };
        if manifest.payload_reference != page_ref {
            return fail(
                entry,
                format!(
                    "manifest payload_reference '{}' != filename ref '{page_ref}'",
                    manifest.payload_reference
                ),
            );
        }
        let raw_path = self.root.join(format!("{page_ref}.raw"));
        let raw_bytes = match fs::read(&raw_path) {
            Ok(b) => b,
            Err(err) => return fail(entry, format!("read raw payload: {err}")),
        };
        entry.raw_bytes = raw_bytes.len() as u64;
        if sha256_bytes_hex(&raw_bytes) != manifest.content_hash {
            return fail(entry, "raw payload SHA-256 mismatch".into());
        }

        let lat_path = self.root.join(format!("{page_ref}.lat"));
        let latent_opt = if lat_path.exists() {
            match fs::read(&lat_path) {
                Ok(b) => {
                    entry.latent_bytes = b.len() as u64;
                    Some(b)
                }
                Err(err) => return fail(entry, format!("read latent payload: {err}")),
            }
        } else {
            None
        };

        let computed_checksum = compute_combined_checksum(&raw_bytes, latent_opt.as_deref());
        if computed_checksum != manifest.checksum {
            return fail(entry, "combined payload checksum mismatch".into());
        }

        match verify_manifest_and_mongrel_kv_blob(&manifest, latent_opt.as_deref()) {
            Ok(Some(blob)) => {
                entry.mongrel_kv_scope = Some(blob.scope.as_str().to_string());
                entry.mongrel_kv_quant = Some(blob.effective_quant_str().to_string());
                entry.mongrel_kv_tokens = Some(blob.n_tokens);
                entry.layer_count = Some(blob.layers.len());
            }
            Ok(None) => {}
            Err(err) => return fail(entry, err.to_string()),
        }
        entry.ok = true;
        entry
    }
}

/// Persisted filename for the exact-prefix MongrelKV cache index checkpoint inside a `MemoryPageStore`.
pub const PREFIX_KV_INDEX_FILENAME: &str = "_mindfall_prefix_kv_index.json";
/// Persisted append-only checksummed delta WAL paired with `_mindfall_prefix_kv_index.json`.
pub const PREFIX_KV_INDEX_WAL_FILENAME: &str = "_mindfall_prefix_kv_index.wal.jsonl";
const PREFIX_KV_INDEX_VERSION: u32 = 1;
const PREFIX_WAL_VERSION: u32 = 1;
/// Minimum WAL byte growth before triggering periodic atomic checkpoint compaction.
const PREFIX_WAL_MIN_COMPACT_BYTES: usize = 256 * 1024;
/// Minimum WAL delta records before triggering periodic atomic checkpoint compaction.
const PREFIX_WAL_MIN_COMPACT_RECORDS: usize = 64;
/// Maximum recent local mutation keys retained for O(1) delta persistence before falling back
/// to a full compacted checkpoint.
const MAX_RECENT_PREFIX_TOUCHED_KEYS: usize = 1_024;
/// Maximum permitted serialized size of `_mindfall_prefix_kv_index.json` (64 MiB),
/// enforced on BOTH write and load so a live index can never persist an unloadable file.
pub const MAX_PREFIX_INDEX_BYTES: usize = 64 * 1024 * 1024;
/// Sound upper bound on the serialized fixed header bytes of `PrefixKvCacheIndexState`
/// (all fixed keys, braces, empty map wrappers, and 11 max-width 20-digit `u64`/`u32` fields = 493 B).
const PREFIX_STATE_HEADER_UPPER_BYTES: u64 = 512;
const MAX_PREFIX_INDEX_TOMBSTONES: usize = 16_384;
static NEXT_PREFIX_WRITER_ID: AtomicU64 = AtomicU64::new(1);

struct ByteCountWriter(usize);

impl std::io::Write for ByteCountWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 = self.0.saturating_add(buf.len());
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn json_serialized_len<T: Serialize>(value: &T) -> usize {
    let mut counter = ByteCountWriter(0);
    if serde_json::to_writer(&mut counter, value).is_ok() {
        counter.0
    } else {
        MAX_PREFIX_INDEX_BYTES.saturating_add(1)
    }
}

#[inline]
fn u64_dec_len(mut v: u64) -> usize {
    let mut n = 1usize;
    while v >= 10 {
        v /= 10;
        n += 1;
    }
    n
}

#[inline]
fn i64_dec_len(v: i64) -> usize {
    if v < 0 {
        1 + u64_dec_len(v.unsigned_abs())
    } else {
        u64_dec_len(v as u64)
    }
}

#[inline]
fn is_plain_json_ascii(s: &str) -> bool {
    s.bytes()
        .all(|b| (0x20..=0x7e).contains(&b) && b != b'"' && b != b'\\')
}

/// Exact serialized byte contribution of one `(key, entry)` pair inside `"entries":{...}`
/// including 1 byte for the JSON comma separator (making the sum over all entries a sound
/// upper bound equal to or 1 byte above the exact `"entries":{...}` body length).
fn prefix_map_entry_json_bytes(key: &str, entry: &PrefixKvCacheEntry) -> usize {
    if is_plain_json_ascii(key)
        && is_plain_json_ascii(&entry.prefix_key)
        && is_plain_json_ascii(&entry.page_ref)
    {
        let obs_len = match entry.observation_class {
            PrefixObservationClass::PersistentWorkspace => "persistent_workspace".len(),
            PrefixObservationClass::EphemeralObservation => "ephemeral_observation".len(),
        };
        let mut rev_len = entry.revisions.len().saturating_sub(1);
        for &(m, r) in &entry.revisions {
            rev_len = rev_len
                .saturating_add(3)
                .saturating_add(i64_dec_len(m))
                .saturating_add(i64_dec_len(r));
        }
        // `,"<key>":` = 4 + key.len(); fixed entry JSON template = 185 bytes.
        4usize
            .saturating_add(key.len())
            .saturating_add(185)
            .saturating_add(entry.prefix_key.len())
            .saturating_add(entry.page_ref.len())
            .saturating_add(i64_dec_len(entry.tenant_id))
            .saturating_add(i64_dec_len(entry.repo_id))
            .saturating_add(u64_dec_len(entry.policy_generation))
            .saturating_add(rev_len)
            .saturating_add(u64_dec_len(entry.blob_bytes as u64))
            .saturating_add(u64_dec_len(entry.n_tokens as u64))
            .saturating_add(u64_dec_len(entry.inserted_seq))
            .saturating_add(u64_dec_len(entry.last_hit_seq))
            .saturating_add(u64_dec_len(entry.hit_count))
            .saturating_add(obs_len)
    } else {
        // Exact fallback for any string requiring JSON escaping.
        json_serialized_len(&key)
            .saturating_add(1)
            .saturating_add(json_serialized_len(entry))
            .saturating_add(1)
    }
}

fn tombstones_map_json_bytes(
    revoked_prefix_keys: &BTreeMap<String, PrefixTombstone>,
    revoked_memories: &BTreeMap<String, PrefixTombstone>,
) -> u64 {
    let pk_bytes = if revoked_prefix_keys.is_empty() {
        0
    } else {
        json_serialized_len(revoked_prefix_keys)
    };
    let mem_bytes = if revoked_memories.is_empty() {
        0
    } else {
        json_serialized_len(revoked_memories)
    };
    (pk_bytes as u64).saturating_add(mem_bytes as u64)
}

fn tombstones_delta_upper_bytes(delta: &[(String, PrefixTombstone)]) -> u64 {
    let mut sum = 0u64;
    for (k, tomb) in delta {
        let entry_bytes = json_serialized_len(k)
            .saturating_add(1)
            .saturating_add(json_serialized_len(tomb))
            .saturating_add(1);
        sum = sum.saturating_add(entry_bytes as u64);
    }
    sum
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct PrefixWalDeltaRecord {
    version: u32,
    base_disk_revision: u64,
    base_checkpoint_xxh3: u64,
    disk_revision: u64,
    writer_id: u64,
    writer_generation: u64,
    seq: u64,
    hits: u64,
    misses: u64,
    invalidations: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    upserts: Vec<PrefixKvCacheEntry>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    removals: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    hit_updates: Vec<(String, u64, u64)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    revoked_prefix_keys: Vec<(String, PrefixTombstone)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    revoked_memories: Vec<(String, PrefixTombstone)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tombstone_horizon: Option<(u64, u64, u64)>,
}

struct AppliedPrefixWal {
    applied_records: usize,
    valid_end_offset: u64,
    had_torn_tail: bool,
    has_superseded_records: bool,
}

struct LoadedPrefixDiskState {
    state: PrefixKvCacheIndexState,
    ckpt_disk_revision: u64,
    ckpt_xxh3: u64,
    ckpt_len: u64,
    wal_len: u64,
    wal_records: usize,
    _wal_valid_end: u64,
    had_torn_tail: bool,
    has_superseded_records: bool,
}

fn encode_prefix_wal_line(rec: &PrefixWalDeltaRecord) -> Result<Vec<u8>> {
    let payload = serde_json::to_vec(rec)?;
    let hash = xxh3_64(&payload);
    let mut line = Vec::with_capacity(18 + payload.len());
    use std::io::Write as _;
    write!(&mut line, "{hash:016x}\t").expect("write to Vec cannot fail");
    line.extend_from_slice(&payload);
    line.push(b'\n');
    Ok(line)
}

fn parse_and_apply_prefix_wal_bytes(
    bytes: &[u8],
    ckpt_rev: u64,
    ckpt_xxh3: u64,
    state: &mut PrefixKvCacheIndexState,
) -> Result<AppliedPrefixWal> {
    let mut applied_records = 0usize;
    let mut offset = 0usize;
    let mut valid_end_offset = 0u64;
    let mut had_torn_tail = false;
    let mut has_superseded_records = false;
    let mut last_seen_rev = 0u64;
    let mut last_applied_rev = ckpt_rev;

    while offset < bytes.len() {
        // Trailing all-NUL bytes from crashed filesystem extent pre-allocation are treated
        // cleanly as an uncommitted torn tail.
        if bytes[offset..].iter().all(|&b| b == 0) {
            had_torn_tail = true;
            break;
        }
        let Some(rel_nl) = bytes[offset..].iter().position(|&b| b == b'\n') else {
            // Unterminated final line at EOF -> crashed partial append (torn tail).
            had_torn_tail = true;
            break;
        };
        let line = &bytes[offset..offset + rel_nl];
        let next_offset = offset + rel_nl + 1;
        if line.is_empty() {
            return Err(MindfallError::Validation(
                "corrupt empty line in PrefixKvCacheIndex WAL".into(),
            ));
        }
        let Some(tab_pos) = line.iter().position(|&b| b == b'\t') else {
            return Err(MindfallError::Validation(
                "corrupt PrefixKvCacheIndex WAL framing (missing checksum delimiter)".into(),
            ));
        };
        if tab_pos != 16 {
            return Err(MindfallError::Validation(format!(
                "corrupt PrefixKvCacheIndex WAL checksum length {tab_pos} (expected 16)"
            )));
        }
        let hex_str = std::str::from_utf8(&line[..tab_pos]).map_err(|_| {
            MindfallError::Validation("non-UTF8 checksum in PrefixKvCacheIndex WAL".into())
        })?;
        let expected_hash = u64::from_str_radix(hex_str, 16).map_err(|_| {
            MindfallError::Validation(format!(
                "invalid hex checksum '{hex_str}' in PrefixKvCacheIndex WAL"
            ))
        })?;
        let payload = &line[tab_pos + 1..];
        let actual_hash = xxh3_64(payload);
        if actual_hash != expected_hash {
            return Err(MindfallError::Validation(format!(
                "PrefixKvCacheIndex WAL checksum mismatch at offset {offset}: expected {expected_hash:016x}, computed {actual_hash:016x}"
            )));
        }
        let rec: PrefixWalDeltaRecord = serde_json::from_slice(payload)?;
        if rec.version != PREFIX_WAL_VERSION {
            return Err(MindfallError::Validation(format!(
                "unsupported PrefixKvCacheIndex WAL version {} (expected {PREFIX_WAL_VERSION})",
                rec.version
            )));
        }
        if rec.disk_revision == 0 || rec.disk_revision <= last_seen_rev {
            return Err(MindfallError::Validation(format!(
                "non-monotonic PrefixKvCacheIndex WAL disk_revision {} (prev {last_seen_rev})",
                rec.disk_revision
            )));
        }
        for e in &rec.upserts {
            if e.prefix_key.is_empty() {
                return Err(MindfallError::Validation(
                    "PrefixKvCacheIndex WAL upsert has empty prefix_key".into(),
                ));
            }
            validate_positive_tenant_id(e.tenant_id)?;
            validate_safe_ref(&e.page_ref)?;
        }
        for pk in &rec.removals {
            if pk.is_empty() {
                return Err(MindfallError::Validation(
                    "PrefixKvCacheIndex WAL removal has empty prefix_key".into(),
                ));
            }
        }
        for (pk, _, _) in &rec.hit_updates {
            if pk.is_empty() {
                return Err(MindfallError::Validation(
                    "PrefixKvCacheIndex WAL hit_update has empty prefix_key".into(),
                ));
            }
        }
        last_seen_rev = rec.disk_revision;
        valid_end_offset = next_offset as u64;
        if rec.disk_revision <= ckpt_rev {
            has_superseded_records = true;
        } else {
            if has_superseded_records {
                return Err(MindfallError::Validation(
                    "PrefixKvCacheIndex WAL mixes superseded pre-checkpoint records with post-checkpoint records".into(),
                ));
            }
            if rec.base_disk_revision != ckpt_rev || rec.base_checkpoint_xxh3 != ckpt_xxh3 {
                return Err(MindfallError::Validation(format!(
                    "PrefixKvCacheIndex WAL checkpoint lineage mismatch: record base=({}, {:016x}) != checkpoint ({ckpt_rev}, {ckpt_xxh3:016x})",
                    rec.base_disk_revision, rec.base_checkpoint_xxh3
                )));
            }
            let expected_rev = last_applied_rev.checked_add(1).ok_or_else(|| {
                MindfallError::Validation("PrefixKvCacheIndex WAL disk_revision overflow".into())
            })?;
            if rec.disk_revision != expected_rev {
                return Err(MindfallError::Validation(format!(
                    "non-contiguous PrefixKvCacheIndex WAL disk_revision {} (expected {expected_rev})",
                    rec.disk_revision
                )));
            }
            last_applied_rev = rec.disk_revision;
            apply_prefix_wal_record(state, rec);
            applied_records += 1;
        }
        offset = next_offset;
    }

    Ok(AppliedPrefixWal {
        applied_records,
        valid_end_offset,
        had_torn_tail,
        has_superseded_records,
    })
}

fn same_prefix_entry_incarnation(a: &PrefixKvCacheEntry, b: &PrefixKvCacheEntry) -> bool {
    a.prefix_key == b.prefix_key
        && a.page_ref == b.page_ref
        && a.tenant_id == b.tenant_id
        && a.repo_id == b.repo_id
        && a.policy_generation == b.policy_generation
        && a.revisions == b.revisions
        && a.blob_bytes == b.blob_bytes
        && a.n_tokens == b.n_tokens
        && a.inserted_seq == b.inserted_seq
}

fn apply_prefix_wal_record(state: &mut PrefixKvCacheIndexState, rec: PrefixWalDeltaRecord) {
    state.disk_revision = rec.disk_revision;
    state.last_writer_id = rec.writer_id;
    state.last_writer_generation = rec.writer_generation;
    state.seq = state.seq.max(rec.seq);
    state.hits = state.hits.max(rec.hits);
    state.misses = state.misses.max(rec.misses);
    state.invalidations = state.invalidations.max(rec.invalidations);
    if let Some((h_rev, h_wid, h_wgen)) = rec.tombstone_horizon {
        if h_rev >= state.tombstone_horizon_disk_revision {
            state.tombstone_horizon_disk_revision = h_rev;
            state.tombstone_horizon_writer_id = h_wid;
            state.tombstone_horizon_writer_generation = h_wgen;
        }
    }
    for (pk, tomb) in rec.revoked_prefix_keys {
        state
            .revoked_prefix_keys
            .entry(pk)
            .and_modify(|cur| {
                if tomb.disk_revision >= cur.disk_revision {
                    *cur = tomb;
                }
            })
            .or_insert(tomb);
    }
    for (mk, tomb) in rec.revoked_memories {
        state
            .revoked_memories
            .entry(mk)
            .and_modify(|cur| {
                if tomb.disk_revision >= cur.disk_revision {
                    *cur = tomb;
                }
            })
            .or_insert(tomb);
    }
    if !rec.removals.is_empty() || !rec.upserts.is_empty() || !rec.hit_updates.is_empty() {
        for pk in rec.removals {
            state.entries.remove(&pk);
        }
        for mut e in rec.upserts {
            let pk = e.prefix_key.clone();
            if let Some(prev) = state.entries.get(&pk) {
                if same_prefix_entry_incarnation(&e, prev.entry.as_ref()) {
                    e.last_hit_seq = e.last_hit_seq.max(prev.last_hit_seq);
                    e.hit_count = e.hit_count.max(prev.hit_count);
                }
            }
            state.entries.insert(
                pk,
                SharedPrefixEntry {
                    entry: Arc::new(e),
                    observed_disk_rev: rec.disk_revision,
                },
            );
        }
        for (pk, last_hit_seq, hit_count) in rec.hit_updates {
            state.entries.modify_entry(&pk, |inner| {
                inner.last_hit_seq = inner.last_hit_seq.max(last_hit_seq);
                inner.hit_count = inner.hit_count.max(hit_count);
            });
        }
    }
}

struct InFlightWalCacheGuard<'a> {
    store: &'a MemoryPageStore,
    armed: bool,
}

impl InFlightWalCacheGuard<'_> {
    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for InFlightWalCacheGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            if let Ok(mut guard) = self.store.prefix_index_cache.lock() {
                *guard = None;
            }
        }
    }
}

fn append_prefix_wal_line_locked<'a>(
    store: &'a MemoryPageStore,
    line: &[u8],
    truncate_to: Option<u64>,
    in_flight_writer_id: Option<u64>,
) -> Result<(FileIdentity, u64, InFlightWalCacheGuard<'a>)> {
    let wal_path = store.root().join(PREFIX_KV_INDEX_WAL_FILENAME);
    let existed = wal_path.is_file();
    use std::io::Write as _;
    if let Some(valid_end) = truncate_to {
        if existed {
            let f = fs::OpenOptions::new()
                .write(true)
                .open(&wal_path)
                .map_err(|e| MindfallError::Runtime(format!("open {}: {e}", wal_path.display())))?;
            f.set_len(valid_end).map_err(|e| {
                MindfallError::Runtime(format!("truncate {}: {e}", wal_path.display()))
            })?;
            f.sync_data()
                .map_err(|e| MindfallError::Runtime(format!("sync {}: {e}", wal_path.display())))?;
        }
    }
    let mut f = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&wal_path)
        .map_err(|e| MindfallError::Runtime(format!("open {}: {e}", wal_path.display())))?;
    let mut inflight_guard = InFlightWalCacheGuard {
        store,
        armed: false,
    };
    if let Some(wid) = in_flight_writer_id {
        if let Some((pre_id, pre_len)) = f
            .metadata()
            .ok()
            .and_then(|md| file_identity_and_len_from_md(&md))
        {
            if let Ok(mut guard) = store.prefix_index_cache.lock() {
                if let Some(cached) = guard.as_mut() {
                    if cached.last_writer_id == wid {
                        cached.in_flight_wal = Some(InFlightPrefixWalAppend {
                            writer_id: wid,
                            wal_identity: pre_id,
                            min_len: pre_len,
                            max_len: pre_len.saturating_add(line.len() as u64),
                        });
                        inflight_guard.armed = true;
                    }
                }
            }
        }
    }
    f.write_all(line)
        .map_err(|e| MindfallError::Runtime(format!("append {}: {e}", wal_path.display())))?;
    f.sync_data()
        .map_err(|e| MindfallError::Runtime(format!("sync {}: {e}", wal_path.display())))?;
    let id_len = file_identity_and_len_from_md(
        &f.metadata()
            .map_err(|e| MindfallError::Runtime(format!("stat {}: {e}", wal_path.display())))?,
    )
    .ok_or_else(|| {
        MindfallError::Runtime(format!("stat {}: not a regular file", wal_path.display()))
    })?;
    drop(f);
    if !existed {
        // Ensure newly created WAL directory entry is crash-durable and keep catalog mtime fresh.
        let dir_f = fs::File::open(store.root()).map_err(|e| {
            MindfallError::Runtime(format!("open parent {}: {e}", store.root().display()))
        })?;
        dir_f.sync_all().map_err(|e| {
            MindfallError::Runtime(format!("sync parent {}: {e}", store.root().display()))
        })?;
        store.sync_catalog_mtime_to_dir_locked();
    }
    Ok((id_len.0, id_len.1, inflight_guard))
}

fn remove_prefix_wal_after_checkpoint_locked(store: &MemoryPageStore) -> Result<()> {
    let wal_path = store.root().join(PREFIX_KV_INDEX_WAL_FILENAME);
    if wal_path.exists() {
        fs::remove_file(&wal_path)
            .map_err(|e| MindfallError::Runtime(format!("remove {}: {e}", wal_path.display())))?;
        let dir_f = fs::File::open(store.root()).map_err(|e| {
            MindfallError::Runtime(format!("open parent {}: {e}", store.root().display()))
        })?;
        dir_f.sync_all().map_err(|e| {
            MindfallError::Runtime(format!("sync parent {}: {e}", store.root().display()))
        })?;
    }
    Ok(())
}

fn next_prefix_writer_id() -> u64 {
    let seq = NEXT_PREFIX_WRITER_ID.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut hasher = Sha256::new();
    hasher.update(b"mindfall-prefix-writer-id-v1");
    hasher.update(pid.to_le_bytes());
    hasher.update(nanos.to_le_bytes());
    hasher.update((&seq as *const u64 as usize).to_le_bytes());
    hasher.update(seq.to_le_bytes());
    let digest = hasher.finalize();
    let id = u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ]);
    if id == 0 {
        1
    } else {
        id
    }
}

fn mem_tombstone_key(tenant_id: i64, memory_id: i64) -> String {
    format!("{tenant_id}:{memory_id}")
}

/// Persisted revocation tombstone for cross-writer / watcher reconciliation so stale
/// pre-invalidation snapshots can never resurrect evicted entries on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
struct PrefixTombstone {
    disk_revision: u64,
    #[serde(default)]
    writer_id: u64,
    #[serde(default)]
    writer_generation: u64,
}

/// Prune oldest tombstones past `max_entries`, returning
/// `(max_pruned_disk_revision, sole_writer_and_max_gen)` so callers advance
/// `tombstone_horizon_disk_revision` fail-closed and never resurrect entries whose
/// tombstones aged out of the bounded map.
fn prune_tombstones(
    map: &mut BTreeMap<String, PrefixTombstone>,
    max_entries: usize,
) -> (u64, Option<(u64, u64)>) {
    if map.len() <= max_entries {
        return (0, None);
    }
    let excess = map.len() - max_entries;
    let mut ordered: Vec<(u64, String, u64, u64)> = map
        .iter()
        .map(|(k, v)| (v.disk_revision, k.clone(), v.writer_id, v.writer_generation))
        .collect();
    ordered.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut max_pruned_rev = 0u64;
    let mut sole_writer: Option<(u64, u64)> = None;
    let mut mixed_writers = false;
    for (rev, k, wid, wgen) in ordered.into_iter().take(excess) {
        map.remove(&k);
        if rev > max_pruned_rev {
            max_pruned_rev = rev;
        }
        if wid == 0 {
            mixed_writers = true;
        } else {
            match sole_writer {
                None => sole_writer = Some((wid, wgen)),
                Some((prev_w, prev_g)) if prev_w == wid => {
                    sole_writer = Some((prev_w, prev_g.max(wgen)));
                }
                Some(_) => mixed_writers = true,
            }
        }
    }
    (
        max_pruned_rev,
        (!mixed_writers).then_some(sole_writer).flatten(),
    )
}

fn merge_tombstone_horizon(
    cur_rev: &mut u64,
    cur_writer: &mut u64,
    cur_writer_gen: &mut u64,
    pruned_rev: u64,
    pruned_sole_writer: Option<(u64, u64)>,
) {
    if pruned_rev == 0 {
        return;
    }
    let prev_rev = *cur_rev;
    if pruned_rev > prev_rev {
        *cur_rev = pruned_rev;
    }
    if prev_rev == 0 {
        if let Some((pw, pg)) = pruned_sole_writer {
            *cur_writer = pw;
            *cur_writer_gen = pg;
        } else {
            *cur_writer = 0;
            *cur_writer_gen = 0;
        }
    } else {
        match (*cur_writer, pruned_sole_writer) {
            (w, Some((pw, pg))) if w != 0 && w == pw => {
                *cur_writer_gen = (*cur_writer_gen).max(pg);
            }
            _ => {
                *cur_writer = 0;
                *cur_writer_gen = 0;
            }
        }
    }
}

fn prune_local_revocations<K: Ord + Clone>(map: &mut BTreeMap<K, u64>, max_entries: usize) -> bool {
    if map.len() <= max_entries {
        return false;
    }
    let excess = map.len() - max_entries;
    let mut ordered: Vec<(u64, K)> = map.iter().map(|(k, &g)| (g, k.clone())).collect();
    ordered.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for (_, k) in ordered.into_iter().take(excess) {
        map.remove(&k);
    }
    true
}

fn max_tombstone_rev_of(state: &PrefixKvCacheIndexState) -> u64 {
    let pmax = state
        .revoked_prefix_keys
        .values()
        .map(|t| t.disk_revision)
        .max()
        .unwrap_or(0);
    let mmax = state
        .revoked_memories
        .values()
        .map(|t| t.disk_revision)
        .max()
        .unwrap_or(0);
    pmax.max(mmax)
}

fn tombstone_supersedes_snapshot(
    tomb: PrefixTombstone,
    writer_id: u64,
    generation: u64,
    entry_observed_disk_rev: u64,
) -> bool {
    if tomb.writer_id != 0 && tomb.writer_id == writer_id {
        tomb.writer_generation > generation
    } else {
        tomb.disk_revision > entry_observed_disk_rev
    }
}

fn horizon_supersedes_entry(
    on_disk: &PrefixKvCacheIndexState,
    writer_id: u64,
    generation: u64,
    entry_observed_disk_rev: u64,
) -> bool {
    let horizon = on_disk.tombstone_horizon_disk_revision;
    // Strict `<` (mirrors `tomb.disk_revision > entry_observed_disk_rev`):
    // entries observed AT OR AFTER `horizon` survived/post-date all pruned tombstones.
    if horizon == 0 || entry_observed_disk_rev >= horizon {
        return false;
    }
    // Same-writer exemption requires matching non-zero `writer_id` AND
    // `generation >= tombstone_horizon_writer_generation` (so stale clones/generations
    // cannot resurrect pruned revocations, while harmless writes from another writer do not
    // invalidate this writer's own un-evicted entries).
    !(on_disk.tombstone_horizon_writer_id != 0
        && on_disk.tombstone_horizon_writer_id == writer_id
        && generation >= on_disk.tombstone_horizon_writer_generation)
}

fn entry_superseded_by_disk_tombstones_with_obs(
    prefix_key: &str,
    entry: &SharedPrefixEntry,
    obs_rev: u64,
    on_disk: &PrefixKvCacheIndexState,
    writer_id: u64,
    generation: u64,
) -> bool {
    if horizon_supersedes_entry(on_disk, writer_id, generation, obs_rev) {
        return true;
    }
    if on_disk
        .revoked_prefix_keys
        .get(prefix_key)
        .is_some_and(|&t| tombstone_supersedes_snapshot(t, writer_id, generation, obs_rev))
    {
        return true;
    }
    entry.revisions.iter().any(|&(mid, _)| {
        on_disk
            .revoked_memories
            .get(&mem_tombstone_key(entry.tenant_id, mid))
            .is_some_and(|&t| tombstone_supersedes_snapshot(t, writer_id, generation, obs_rev))
    })
}

/// Cache invalidation class for cached prefix pages (`arXiv:2612.12493`).
///
/// - `PersistentWorkspace` (`r`): derived from mutable repository/workspace files;
///   invalidated immediately whenever `invalidate_repo` runs on workspace edits.
/// - `EphemeralObservation` (`s`/`t`/`x`): derived from immutable bi-temporal search,
///   test, or command execution snapshots; preserved across routine workspace repo edits
///   and evicted only by explicit tenant/policy/memory-revision revocation or `invalidate_repo_all`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PrefixObservationClass {
    #[default]
    PersistentWorkspace,
    EphemeralObservation,
}

/// One exact-prefix entry mapping a canonical `MongrelKvPrefixKeyInput` SHA-256 hex digest
/// to an immutable `MemoryPageStore` `page_ref`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixKvCacheEntry {
    pub prefix_key: String,
    pub page_ref: String,
    pub tenant_id: i64,
    pub repo_id: i64,
    pub policy_generation: u64,
    /// Ordered `(memory_id, revision_id)` pairs covered by this cached prefix.
    pub revisions: Vec<(i64, i64)>,
    pub blob_bytes: usize,
    pub n_tokens: u32,
    pub inserted_seq: u64,
    pub last_hit_seq: u64,
    pub hit_count: u64,
    #[serde(default)]
    pub observation_class: PrefixObservationClass,
}

/// Snapshot of hit/miss/invalidation counters for `PrefixKvCacheIndex`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixKvCacheStats {
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub invalidations: u64,
    pub total_blob_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SharedPrefixEntry {
    entry: Arc<PrefixKvCacheEntry>,
    /// On-disk `disk_revision` observed by the owning `PrefixKvCacheIndex` when this entry
    /// was loaded or inserted. Enables per-entry reconciliation so stale pre-invalidation
    /// entries (`observed_disk_rev < tomb.disk_revision`) are always dropped while freshly
    /// re-admitted entries (`observed_disk_rev >= tomb.disk_revision`) are preserved.
    observed_disk_rev: u64,
}

impl std::ops::Deref for SharedPrefixEntry {
    type Target = PrefixKvCacheEntry;

    fn deref(&self) -> &Self::Target {
        self.entry.as_ref()
    }
}

impl Serialize for SharedPrefixEntry {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        self.entry.as_ref().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SharedPrefixEntry {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        PrefixKvCacheEntry::deserialize(deserializer).map(|e| Self {
            entry: Arc::new(e),
            observed_disk_rev: 0,
        })
    }
}

/// Copy-on-write prefix entry map paired with an exact O(1)-maintained serialized JSON byte sum
/// so `persist_snapshot_locked` can prove in O(1) whether the live compacted checkpoint still fits
/// within `MAX_PREFIX_INDEX_BYTES` without triggering false compactions on overwrite/hit WAL churn.
#[derive(Debug, Clone)]
struct TrackedPrefixEntries {
    map: Arc<BTreeMap<String, SharedPrefixEntry>>,
    json_bytes: u64,
}

impl Default for TrackedPrefixEntries {
    fn default() -> Self {
        Self {
            map: Arc::new(BTreeMap::new()),
            json_bytes: 0,
        }
    }
}

impl PartialEq for TrackedPrefixEntries {
    fn eq(&self, other: &Self) -> bool {
        self.map == other.map
    }
}

impl Eq for TrackedPrefixEntries {}

impl TrackedPrefixEntries {
    fn from_map(map: BTreeMap<String, SharedPrefixEntry>) -> Self {
        let mut json_bytes = 0u64;
        for (k, e) in &map {
            json_bytes =
                json_bytes.saturating_add(prefix_map_entry_json_bytes(k, e.entry.as_ref()) as u64);
        }
        Self {
            map: Arc::new(map),
            json_bytes,
        }
    }

    fn json_bytes(&self) -> u64 {
        self.json_bytes
    }

    fn len(&self) -> usize {
        self.map.len()
    }

    fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    fn get(&self, key: &str) -> Option<&SharedPrefixEntry> {
        self.map.get(key)
    }

    fn iter(&self) -> std::collections::btree_map::Iter<'_, String, SharedPrefixEntry> {
        self.map.iter()
    }

    fn values(&self) -> std::collections::btree_map::Values<'_, String, SharedPrefixEntry> {
        self.map.values()
    }

    fn insert(&mut self, key: String, val: SharedPrefixEntry) -> Option<SharedPrefixEntry> {
        let new_bytes = prefix_map_entry_json_bytes(&key, val.entry.as_ref()) as u64;
        let prev = Arc::make_mut(&mut self.map).insert(key.clone(), val);
        if let Some(ref old) = prev {
            let old_bytes = prefix_map_entry_json_bytes(&key, old.entry.as_ref()) as u64;
            self.json_bytes = self.json_bytes.saturating_sub(old_bytes);
        }
        self.json_bytes = self.json_bytes.saturating_add(new_bytes);
        prev
    }

    fn remove(&mut self, key: &str) -> Option<SharedPrefixEntry> {
        let prev = Arc::make_mut(&mut self.map).remove(key);
        if let Some(ref old) = prev {
            let old_bytes = prefix_map_entry_json_bytes(key, old.entry.as_ref()) as u64;
            self.json_bytes = self.json_bytes.saturating_sub(old_bytes);
        }
        prev
    }

    fn modify_entry<R>(
        &mut self,
        key: &str,
        f: impl FnOnce(&mut PrefixKvCacheEntry) -> R,
    ) -> Option<R> {
        let existing = Arc::make_mut(&mut self.map).get_mut(key)?;
        let old_bytes = prefix_map_entry_json_bytes(key, existing.entry.as_ref()) as u64;
        let out = f(Arc::make_mut(&mut existing.entry));
        let new_bytes = prefix_map_entry_json_bytes(key, existing.entry.as_ref()) as u64;
        self.json_bytes = self
            .json_bytes
            .saturating_sub(old_bytes)
            .saturating_add(new_bytes);
        Some(out)
    }

    fn set_observed_disk_rev(&mut self, key: &str, min_rev: u64) {
        if let Some(existing) = Arc::make_mut(&mut self.map).get_mut(key) {
            existing.observed_disk_rev = existing.observed_disk_rev.max(min_rev);
        }
    }

    fn set_all_observed_disk_rev(&mut self, rev: u64) {
        for e in Arc::make_mut(&mut self.map).values_mut() {
            e.observed_disk_rev = rev;
        }
    }
}

impl Serialize for TrackedPrefixEntries {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        self.map.as_ref().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for TrackedPrefixEntries {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        BTreeMap::<String, SharedPrefixEntry>::deserialize(deserializer).map(Self::from_map)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct PrefixKvCacheIndexState {
    version: u32,
    seq: u64,
    hits: u64,
    misses: u64,
    invalidations: u64,
    #[serde(default)]
    disk_revision: u64,
    #[serde(default)]
    last_writer_id: u64,
    #[serde(default)]
    last_writer_generation: u64,
    #[serde(default)]
    tombstone_horizon_disk_revision: u64,
    #[serde(default)]
    tombstone_horizon_writer_id: u64,
    #[serde(default)]
    tombstone_horizon_writer_generation: u64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    revoked_prefix_keys: BTreeMap<String, PrefixTombstone>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    revoked_memories: BTreeMap<String, PrefixTombstone>,
    entries: TrackedPrefixEntries,
}

impl Default for PrefixKvCacheIndexState {
    fn default() -> Self {
        Self {
            version: PREFIX_KV_INDEX_VERSION,
            seq: 0,
            hits: 0,
            misses: 0,
            invalidations: 0,
            disk_revision: 0,
            last_writer_id: 0,
            last_writer_generation: 0,
            tombstone_horizon_disk_revision: 0,
            tombstone_horizon_writer_id: 0,
            tombstone_horizon_writer_generation: 0,
            revoked_prefix_keys: BTreeMap::new(),
            revoked_memories: BTreeMap::new(),
            entries: TrackedPrefixEntries::default(),
        }
    }
}

/// Immutable, generation-tagged snapshot of `PrefixKvCacheIndex` captured in O(1) under
/// the session mutex so JSON serialization, lockfile acquisition, and file/dir `fsync`
/// can execute outside the session lock in strict generation order.
#[derive(Debug, Clone)]
pub struct PrefixKvCachePersistSnapshot {
    generation: u64,
    writer_id: u64,
    reconciled_disk_rev: u64,
    loaded_disk_rev: Option<u64>,
    /// Canonical root of the `MemoryPageStore` whose `disk_revision` namespace stamped
    /// `observed_disk_rev` on this index's entries; persisting to any other store treats
    /// `observed_disk_rev` as `0` fail-closed so foreign revisions cannot defeat tombstones.
    origin_store_root: Option<PathBuf>,
    /// Shared handle back to the owning `PrefixKvCacheIndex`'s persisted `disk_revision` so
    /// off-lock saves track the highest disk revision written without advancing
    /// `reconciled_disk_revision` (which is what new inserts stamp onto `observed_disk_rev`).
    shared_base_disk_rev: Arc<AtomicU64>,
    /// Shared per-store highest `persist_generation` durably committed by this writer, keyed by
    /// canonical `MemoryPageStore` root so retained `local_revoked_*` entries are persisted
    /// once per destination store without aliasing across different stores or replaying after
    /// an external writer updates `on_disk.last_writer_id`.
    shared_last_persisted_gen_by_store: Arc<Mutex<HashMap<PathBuf, u64>>>,
    shared_last_persisted_seq_by_store: Arc<Mutex<HashMap<PathBuf, u64>>>,
    local_revoked_prefix_keys: BTreeMap<String, u64>,
    local_revoked_memories: BTreeMap<(i64, i64), u64>,
    local_revocations_pruned_gen: u64,
    recent_touched_keys: Vec<(u64, String)>,
    recent_touched_floor_gen: u64,
    recent_hit_keys: Vec<(String, u64)>,
    recent_hit_floor_seq: u64,
    state: PrefixKvCacheIndexState,
}

impl PrefixKvCachePersistSnapshot {
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn entry_count(&self) -> usize {
        self.state.entries.len()
    }

    fn collect_delta_keys_after(&self, persisted_gen: u64) -> Option<BTreeSet<String>> {
        if self.recent_touched_floor_gen == u64::MAX
            || self.recent_touched_floor_gen > persisted_gen
        {
            return None;
        }
        let mut keys = BTreeSet::new();
        for (g, k) in &self.recent_touched_keys {
            if *g > persisted_gen && *g <= self.generation {
                keys.insert(k.clone());
            }
        }
        Some(keys)
    }

    fn collect_hit_keys_after(&self, persisted_seq: u64) -> Option<Vec<String>> {
        if self.recent_hit_floor_seq == u64::MAX || self.recent_hit_floor_seq > persisted_seq {
            return None;
        }
        let mut keys: Vec<String> = self
            .recent_hit_keys
            .iter()
            .filter(|(_, s)| *s > persisted_seq && *s <= self.state.seq)
            .map(|(k, _)| k.clone())
            .collect();
        keys.sort();
        Some(keys)
    }

    fn persisted_gen_for_store(&self, store_key: &Path) -> Option<u64> {
        self.shared_last_persisted_gen_by_store
            .lock()
            .ok()
            .and_then(|m| m.get(store_key).copied())
    }

    fn persisted_seq_for_store(&self, store_key: &Path) -> Option<u64> {
        self.shared_last_persisted_seq_by_store
            .lock()
            .ok()
            .and_then(|m| m.get(store_key).copied())
    }

    fn record_persisted_gen_for_store(&self, store_key: PathBuf) {
        if let Ok(mut m) = self.shared_last_persisted_gen_by_store.lock() {
            m.entry(store_key.clone())
                .and_modify(|entry| {
                    if self.generation > *entry {
                        *entry = self.generation;
                    }
                })
                .or_insert(self.generation);
        }
        if let Ok(mut m) = self.shared_last_persisted_seq_by_store.lock() {
            m.entry(store_key)
                .and_modify(|entry| {
                    if self.state.seq > *entry {
                        *entry = self.state.seq;
                    }
                })
                .or_insert(self.state.seq);
        }
    }
}

/// Captured prior per-key state enabling exact rollback of a standalone `PrefixKvCacheIndex`
/// insertion if a companion `MongrelKvPageSession` registration subsequently fails.
#[derive(Debug, Clone)]
pub(crate) struct PrefixEntryRollbackToken {
    prefix_key: String,
    inserted_seq: u64,
    origin_store_root: Option<PathBuf>,
    prev_entry: Option<SharedPrefixEntry>,
    prev_local_revoked_gen: Option<u64>,
}

impl PrefixEntryRollbackToken {
    pub(crate) fn set_inserted_state(&mut self, seq: u64, origin_store_root: Option<PathBuf>) {
        self.inserted_seq = seq;
        self.origin_store_root = origin_store_root;
    }
}

/// Exact-prefix MongrelKV cache index with atomic lock-protected disk persistence,
/// instant invalidation by `repo_id`/`memory_revision_id`/`policy_generation`,
/// hit/miss counters, and `WorkingSetController` residency integration.
#[derive(Debug)]
pub struct PrefixKvCacheIndex {
    state: PrefixKvCacheIndexState,
    persist_generation: u64,
    writer_id: u64,
    /// Canonical root of the `MemoryPageStore` whose `disk_revision` namespace stamped
    /// `observed_disk_rev` on this index's entries (`None` until loaded/reconciled/bound).
    origin_store_root: Option<PathBuf>,
    /// Highest disk revision observed via load, reconcile, or off-lock persist (tracks disk
    /// progress only; newly inserted entries stamp `reconciled_disk_revision`).
    base_disk_revision: Arc<AtomicU64>,
    /// Highest disk revision against which live in-memory `self.state.entries` have actually
    /// been reconciled (advanced ONLY on load or `reconcile_external_tombstones*`, NEVER by
    /// off-lock `persist_snapshot_locked`, so in-memory warm lookups never skip reconciling
    /// externally revoked entries and newly inserted entries stamp this reconciled watermark).
    reconciled_disk_revision: u64,
    /// Exact on-disk `disk_revision` loaded directly from `origin_store_root` (set ONLY by
    /// `load_from_store_locked`, cleared on cross-store reconcile). Guarantees authoritative
    /// WAL append on save #1 after load only runs when disk has not diverged since load.
    loaded_disk_revision: Option<u64>,
    /// Highest `persist_generation` durably committed to each destination `MemoryPageStore`
    /// root via `persist_snapshot_locked` (prevents replaying already-persisted
    /// `local_revoked_*` entries after an external writer updates `on_disk.last_writer_id`,
    /// rejects stale out-of-order snapshots after intervening foreign writes, and isolates
    /// distinct store destinations).
    last_persisted_gen_by_store: Arc<Mutex<HashMap<PathBuf, u64>>>,
    last_persisted_seq_by_store: Arc<Mutex<HashMap<PathBuf, u64>>>,
    local_revoked_prefix_keys: BTreeMap<String, u64>,
    local_revoked_memories: BTreeMap<(i64, i64), u64>,
    local_revocations_pruned_gen: u64,
    recent_touched_keys: VecDeque<(u64, String)>,
    recent_touched_floor_gen: u64,
    recent_hit_keys: HashMap<String, u64>,
    recent_hit_floor_seq: u64,
}

impl Clone for PrefixKvCacheIndex {
    fn clone(&self) -> Self {
        let cloned_persisted = self
            .last_persisted_gen_by_store
            .lock()
            .map(|m| m.clone())
            .unwrap_or_default();
        let cloned_persisted_seq = self
            .last_persisted_seq_by_store
            .lock()
            .map(|m| m.clone())
            .unwrap_or_default();
        Self {
            state: self.state.clone(),
            persist_generation: self.persist_generation,
            // Assign a fresh unique writer_id so a cloned handle can never spoof the original
            // writer's generation/horizon exemptions, while preserving per-store persisted-gen
            // history in an independent map so already-persisted local revocations are not
            // replayed onto the same store.
            writer_id: next_prefix_writer_id(),
            origin_store_root: self.origin_store_root.clone(),
            base_disk_revision: Arc::new(AtomicU64::new(
                self.base_disk_revision.load(Ordering::Acquire),
            )),
            reconciled_disk_revision: self.reconciled_disk_revision,
            loaded_disk_revision: None,
            last_persisted_gen_by_store: Arc::new(Mutex::new(cloned_persisted)),
            last_persisted_seq_by_store: Arc::new(Mutex::new(cloned_persisted_seq)),
            local_revoked_prefix_keys: self.local_revoked_prefix_keys.clone(),
            local_revoked_memories: self.local_revoked_memories.clone(),
            local_revocations_pruned_gen: self.local_revocations_pruned_gen,
            recent_touched_keys: self.recent_touched_keys.clone(),
            recent_touched_floor_gen: self.recent_touched_floor_gen,
            recent_hit_keys: self.recent_hit_keys.clone(),
            recent_hit_floor_seq: self.recent_hit_floor_seq,
        }
    }
}

impl Default for PrefixKvCacheIndex {
    fn default() -> Self {
        Self {
            state: PrefixKvCacheIndexState::default(),
            persist_generation: 0,
            writer_id: next_prefix_writer_id(),
            origin_store_root: None,
            base_disk_revision: Arc::new(AtomicU64::new(0)),
            reconciled_disk_revision: 0,
            loaded_disk_revision: None,
            last_persisted_gen_by_store: Arc::new(Mutex::new(HashMap::new())),
            last_persisted_seq_by_store: Arc::new(Mutex::new(HashMap::new())),
            local_revoked_prefix_keys: BTreeMap::new(),
            local_revoked_memories: BTreeMap::new(),
            local_revocations_pruned_gen: 0,
            recent_touched_keys: VecDeque::new(),
            recent_touched_floor_gen: 0,
            recent_hit_keys: HashMap::new(),
            recent_hit_floor_seq: 0,
        }
    }
}

impl PrefixKvCacheIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.state.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.state.entries.is_empty()
    }

    /// Monotonic local mutation generation incremented on every entry insert, update, or
    /// invalidation to order asynchronous persistence writes without resurrecting evicted entries.
    pub fn persist_generation(&self) -> u64 {
        self.persist_generation
    }

    pub(crate) fn writer_id(&self) -> u64 {
        self.writer_id
    }

    pub(crate) fn base_disk_revision(&self) -> u64 {
        self.base_disk_revision.load(Ordering::Acquire)
    }

    pub(crate) fn reconciled_disk_revision(&self) -> u64 {
        self.reconciled_disk_revision
    }

    pub(crate) fn entry_observed_disk_rev(&self, prefix_key: &str) -> Option<u64> {
        self.state
            .entries
            .get(prefix_key)
            .map(|e| e.observed_disk_rev)
    }

    pub(crate) fn entry_inserted_seq(&self, prefix_key: &str) -> Option<u64> {
        self.state.entries.get(prefix_key).map(|e| e.inserted_seq)
    }

    pub(crate) fn origin_store_root(&self) -> Option<PathBuf> {
        self.origin_store_root.clone()
    }

    /// Bind `origin_store_root` to `store` if unset and return `rev`, or return `0` fail-closed
    /// when `self` already originated from a different `MemoryPageStore` so foreign disk
    /// revisions can never defeat destination tombstones.
    pub(crate) fn effective_stamp_rev_for_store(
        &mut self,
        store: &MemoryPageStore,
        rev: u64,
    ) -> u64 {
        let store_root = store.canonical_root();
        match self.origin_store_root.as_deref() {
            None => {
                self.origin_store_root = Some(store_root.to_path_buf());
                rev
            }
            Some(origin) if origin == store_root => rev,
            Some(_) => 0,
        }
    }

    /// Drop any in-memory entries superseded by external tombstones or a pruned tombstone
    /// horizon present in `on_disk`, evicting unpinned working-set entries when supplied,
    /// and advance both `reconciled_disk_revision` and `base_disk_revision`.
    pub(crate) fn reconcile_external_tombstones_with_working_set(
        &mut self,
        on_disk: &PrefixKvCacheIndex,
        working_set: Option<&mut WorkingSetController>,
    ) -> usize {
        let cross_store = self.origin_store_root.is_some()
            && on_disk.origin_store_root.is_some()
            && self.origin_store_root != on_disk.origin_store_root;
        let on_disk_max_tomb = max_tombstone_rev_of(&on_disk.state);
        if !cross_store
            && on_disk.state.disk_revision <= self.reconciled_disk_revision
            && on_disk_max_tomb == 0
            && on_disk.state.tombstone_horizon_disk_revision == 0
        {
            if self.origin_store_root.is_none() {
                self.origin_store_root = on_disk.origin_store_root.clone();
            }
            return 0;
        }
        let writer_id = self.writer_id;
        let gen = self.persist_generation;
        let to_drop: Vec<(String, String)> = self
            .state
            .entries
            .iter()
            .filter(|(k, e)| {
                let effective_obs = if cross_store { 0 } else { e.observed_disk_rev };
                entry_superseded_by_disk_tombstones_with_obs(
                    k,
                    e,
                    effective_obs,
                    &on_disk.state,
                    writer_id,
                    gen,
                )
            })
            .map(|(k, e)| (k.clone(), Self::ws_cache_key(e.tenant_id, e.repo_id, k)))
            .collect();
        let dropped = to_drop.len();
        if dropped > 0 {
            if let Some(ws) = working_set {
                for (_, ws_key) in &to_drop {
                    if let Some(e) = ws.get(ws_key) {
                        if e.pin_count == 0 {
                            let _ = ws.remove(ws_key, "reconcile_external_tombstone");
                        }
                    }
                }
            }
            let dropped_keys: Vec<String> = to_drop.iter().map(|(k, _)| k.clone()).collect();
            for (k, _) in to_drop {
                self.state.entries.remove(&k);
            }
            self.state.invalidations = self.state.invalidations.saturating_add(dropped as u64);
            self.bump_persist_generation();
            let gen = self.persist_generation;
            self.record_touched_keys(gen, dropped_keys);
        }
        if cross_store {
            self.invalidate_recent_touched_keys();
            self.invalidate_recent_hit_keys();
            self.loaded_disk_revision = None;
            self.state
                .entries
                .set_all_observed_disk_rev(on_disk.state.disk_revision);
            self.state.disk_revision = on_disk.state.disk_revision;
            self.state.revoked_prefix_keys = on_disk.state.revoked_prefix_keys.clone();
            self.state.revoked_memories = on_disk.state.revoked_memories.clone();
            self.state.tombstone_horizon_disk_revision =
                on_disk.state.tombstone_horizon_disk_revision;
            self.state.tombstone_horizon_writer_id = on_disk.state.tombstone_horizon_writer_id;
            self.state.tombstone_horizon_writer_generation =
                on_disk.state.tombstone_horizon_writer_generation;
            self.reconciled_disk_revision = on_disk.state.disk_revision;
            self.base_disk_revision
                .store(on_disk.state.disk_revision, Ordering::Release);
            self.origin_store_root = on_disk.origin_store_root.clone();
        } else {
            if self.origin_store_root.is_none() {
                self.origin_store_root = on_disk.origin_store_root.clone();
            }
            self.reconciled_disk_revision = self
                .reconciled_disk_revision
                .max(on_disk.state.disk_revision);
            self.base_disk_revision
                .fetch_max(on_disk.state.disk_revision, Ordering::AcqRel);
        }
        dropped
    }

    pub(crate) fn reconcile_external_tombstones(&mut self, on_disk: &PrefixKvCacheIndex) -> usize {
        self.reconcile_external_tombstones_with_working_set(on_disk, None)
    }

    /// Check whether a single cached key `prefix_key` is superseded by external tombstones
    /// or a pruned horizon in `on_disk`; if so, evict it from `self` and `working_set` and
    /// return `true`.
    pub(crate) fn evict_key_if_superseded_by_disk(
        &mut self,
        prefix_key: &str,
        on_disk: &PrefixKvCacheIndex,
        working_set: Option<&mut WorkingSetController>,
    ) -> bool {
        let cross_store = self.origin_store_root.is_some()
            && on_disk.origin_store_root.is_some()
            && self.origin_store_root != on_disk.origin_store_root;
        let superseded = self.state.entries.get(prefix_key).is_some_and(|e| {
            let effective_obs = if cross_store { 0 } else { e.observed_disk_rev };
            entry_superseded_by_disk_tombstones_with_obs(
                prefix_key,
                e,
                effective_obs,
                &on_disk.state,
                self.writer_id,
                self.persist_generation,
            )
        });
        if !superseded {
            if !cross_store {
                if self.origin_store_root.is_none() {
                    self.origin_store_root = on_disk.origin_store_root.clone();
                }
                self.state
                    .entries
                    .set_observed_disk_rev(prefix_key, on_disk.state.disk_revision);
            }
            return false;
        }
        if let Some(old) = self.state.entries.remove(prefix_key) {
            if let Some(ws) = working_set {
                let ws_key = Self::ws_cache_key(old.tenant_id, old.repo_id, prefix_key);
                if let Some(we) = ws.get(&ws_key) {
                    if we.pin_count == 0 {
                        let _ = ws.remove(&ws_key, "reconcile_external_tombstone");
                    }
                }
            }
            self.state.invalidations = self.state.invalidations.saturating_add(1);
            self.bump_persist_generation();
            let gen = self.persist_generation;
            self.record_touched_keys(gen, std::iter::once(prefix_key.to_string()));
        }
        true
    }

    /// Return `true` iff `self` (loaded from disk) contains an external tombstone or pruned
    /// tombstone horizon newer than `enqueued_disk_rev` covering `prefix_key` or any
    /// `(tenant_id, memory_id)` in `memory_ids`.
    pub(crate) fn has_external_tombstone_for_revisions_after(
        &self,
        writer_id: u64,
        writer_generation: u64,
        enqueued_disk_rev: u64,
        tenant_id: i64,
        prefix_key: &str,
        memory_ids: &[i64],
    ) -> bool {
        if horizon_supersedes_entry(&self.state, writer_id, writer_generation, enqueued_disk_rev) {
            return true;
        }
        if self
            .state
            .revoked_prefix_keys
            .get(prefix_key)
            .is_some_and(|&t| t.writer_id != writer_id && t.disk_revision > enqueued_disk_rev)
        {
            return true;
        }
        memory_ids.iter().any(|&mid| {
            self.state
                .revoked_memories
                .get(&mem_tombstone_key(tenant_id, mid))
                .is_some_and(|&t| t.writer_id != writer_id && t.disk_revision > enqueued_disk_rev)
        })
    }

    /// Reload persisted tombstones from `store`, drop any locally cached entries superseded
    /// by external invalidations, and advance `reconciled_disk_revision` / `base_disk_revision`
    /// so newly inserted entries survive subsequent persistence.
    pub fn reconcile_from_store(&mut self, store: &MemoryPageStore) -> Result<usize> {
        let on_disk = Self::load_from_store(store)?;
        Ok(self.reconcile_external_tombstones(&on_disk))
    }

    /// Capture the current entry and local revocation state for `prefix_key` so an uncommitted
    /// standalone insertion can be rolled back exactly if a companion session insert fails.
    pub(crate) fn capture_entry_rollback(&self, prefix_key: &str) -> PrefixEntryRollbackToken {
        PrefixEntryRollbackToken {
            prefix_key: prefix_key.to_string(),
            inserted_seq: 0,
            origin_store_root: self.origin_store_root.clone(),
            prev_entry: self.state.entries.get(prefix_key).cloned(),
            prev_local_revoked_gen: self.local_revoked_prefix_keys.get(prefix_key).copied(),
        }
    }

    /// Restore the exact prior per-key state captured by [`Self::capture_entry_rollback`],
    /// guarded by both `origin_store_root` and `inserted_seq` so a concurrent invalidation,
    /// cross-store reconcile, or newer replacement can never be undone or resurrected.
    pub(crate) fn apply_entry_rollback(&mut self, token: PrefixEntryRollbackToken) -> bool {
        let still_ours = self.origin_store_root == token.origin_store_root
            && self
                .state
                .entries
                .get(&token.prefix_key)
                .is_some_and(|e| e.inserted_seq == token.inserted_seq);
        if !still_ours {
            return false;
        }
        let touched_key = token.prefix_key.clone();
        match token.prev_entry {
            Some(prev) => {
                self.state.entries.insert(token.prefix_key.clone(), prev);
            }
            None => {
                self.state.entries.remove(&token.prefix_key);
            }
        }
        match token.prev_local_revoked_gen {
            Some(gen) => {
                self.local_revoked_prefix_keys.insert(token.prefix_key, gen);
            }
            None => {
                self.local_revoked_prefix_keys.remove(&token.prefix_key);
            }
        }
        self.bump_persist_generation();
        let gen = self.persist_generation;
        self.record_touched_keys(gen, std::iter::once(touched_key));
        true
    }

    /// Capture an O(1) copy-on-write snapshot tagged with the current `persist_generation`
    /// for off-lock persistence via `save_snapshot_to_store`.
    pub fn snapshot_for_persist(&self) -> PrefixKvCachePersistSnapshot {
        PrefixKvCachePersistSnapshot {
            generation: self.persist_generation,
            writer_id: self.writer_id,
            reconciled_disk_rev: self.reconciled_disk_revision,
            loaded_disk_rev: self.loaded_disk_revision,
            origin_store_root: self.origin_store_root.clone(),
            shared_base_disk_rev: Arc::clone(&self.base_disk_revision),
            shared_last_persisted_gen_by_store: Arc::clone(&self.last_persisted_gen_by_store),
            shared_last_persisted_seq_by_store: Arc::clone(&self.last_persisted_seq_by_store),
            local_revoked_prefix_keys: self.local_revoked_prefix_keys.clone(),
            local_revoked_memories: self.local_revoked_memories.clone(),
            local_revocations_pruned_gen: self.local_revocations_pruned_gen,
            recent_touched_keys: self.recent_touched_keys.iter().cloned().collect(),
            recent_touched_floor_gen: self.recent_touched_floor_gen,
            recent_hit_keys: self
                .recent_hit_keys
                .iter()
                .map(|(k, &s)| (k.clone(), s))
                .collect(),
            recent_hit_floor_seq: self.recent_hit_floor_seq,
            state: self.state.clone(),
        }
    }

    /// Capture a snapshot guaranteed to carry a strictly newer generation than any previous
    /// snapshot (useful when forcing a write of an unchanged loaded state).
    pub fn bump_and_snapshot_for_persist(&mut self) -> PrefixKvCachePersistSnapshot {
        self.bump_persist_generation();
        self.snapshot_for_persist()
    }

    fn bump_persist_generation(&mut self) {
        self.persist_generation = self.persist_generation.saturating_add(1);
    }

    fn invalidate_recent_touched_keys(&mut self) {
        self.recent_touched_keys.clear();
        self.recent_touched_floor_gen = u64::MAX;
    }

    fn invalidate_recent_hit_keys(&mut self) {
        self.recent_hit_keys.clear();
        self.recent_hit_floor_seq = u64::MAX;
    }

    fn record_hit_key(&mut self, seq: u64, key: &str) {
        if self.recent_hit_floor_seq == u64::MAX {
            let prev_seq = seq.saturating_sub(1);
            let all_caught_up = self
                .last_persisted_seq_by_store
                .lock()
                .ok()
                .is_some_and(|m| !m.is_empty() && m.values().all(|&s| s >= prev_seq));
            if all_caught_up {
                self.recent_hit_keys.clear();
                self.recent_hit_floor_seq = prev_seq;
            } else {
                return;
            }
        }
        self.recent_hit_keys.insert(key.to_string(), seq);
        if self.recent_hit_keys.len() > 64 {
            if let Some(min_persisted) = self
                .last_persisted_seq_by_store
                .lock()
                .ok()
                .and_then(|m| (!m.is_empty()).then(|| m.values().copied().min()).flatten())
            {
                self.recent_hit_keys.retain(|_, s| *s > min_persisted);
                self.recent_hit_floor_seq = self.recent_hit_floor_seq.max(min_persisted);
            }
        }
        if self.recent_hit_keys.len() > MAX_RECENT_PREFIX_TOUCHED_KEYS {
            self.invalidate_recent_hit_keys();
        }
    }

    fn record_touched_keys(&mut self, gen: u64, keys: impl IntoIterator<Item = String>) {
        if self.recent_touched_floor_gen == u64::MAX {
            let prev_gen = gen.saturating_sub(1);
            let all_caught_up = self
                .last_persisted_gen_by_store
                .lock()
                .ok()
                .is_some_and(|m| !m.is_empty() && m.values().all(|&g| g >= prev_gen));
            if all_caught_up {
                self.recent_touched_keys.clear();
                self.recent_touched_floor_gen = prev_gen;
            } else {
                return;
            }
        }
        for k in keys {
            self.recent_touched_keys.push_back((gen, k));
        }
        if self.recent_touched_keys.len() > 64 {
            if let Some(min_persisted) = self
                .last_persisted_gen_by_store
                .lock()
                .ok()
                .and_then(|m| (!m.is_empty()).then(|| m.values().copied().min()).flatten())
            {
                while self
                    .recent_touched_keys
                    .front()
                    .is_some_and(|(g, _)| *g <= min_persisted)
                {
                    self.recent_touched_keys.pop_front();
                }
                self.recent_touched_floor_gen = self.recent_touched_floor_gen.max(min_persisted);
            }
        }
        if self.recent_touched_keys.len() > MAX_RECENT_PREFIX_TOUCHED_KEYS {
            self.invalidate_recent_touched_keys();
        }
    }

    fn record_local_revoked_prefix_key(&mut self, prefix_key: String, gen: u64) {
        self.local_revoked_prefix_keys.insert(prefix_key, gen);
        if prune_local_revocations(
            &mut self.local_revoked_prefix_keys,
            MAX_PREFIX_INDEX_TOMBSTONES,
        ) {
            self.local_revocations_pruned_gen = self.local_revocations_pruned_gen.max(gen);
        }
    }

    fn record_local_revoked_memory(&mut self, tenant_id: i64, memory_id: i64, gen: u64) {
        self.local_revoked_memories
            .insert((tenant_id, memory_id), gen);
        if prune_local_revocations(
            &mut self.local_revoked_memories,
            MAX_PREFIX_INDEX_TOMBSTONES,
        ) {
            self.local_revocations_pruned_gen = self.local_revocations_pruned_gen.max(gen);
        }
    }

    fn record_memory_invalidation_tombstone(&mut self, tenant_id: i64, memory_id: i64) {
        if tenant_id <= 0 {
            return;
        }
        let max_persisted = self
            .last_persisted_gen_by_store
            .lock()
            .ok()
            .and_then(|m| m.values().copied().max())
            .unwrap_or(0);
        if self.persist_generation == 0 || self.persist_generation <= max_persisted {
            self.bump_persist_generation();
        }
        self.record_local_revoked_memory(tenant_id, memory_id, self.persist_generation);
    }

    /// Atomically persist an off-lock `PrefixKvCachePersistSnapshot` as compact JSON under
    /// `MemoryPageStore`'s exclusive lockfile, enforcing `MAX_PREFIX_INDEX_BYTES` and
    /// reconciling against concurrent writers / watcher invalidations via `disk_revision`
    /// and persisted tombstones so stale snapshots can never resurrect evicted entries.
    pub fn save_snapshot_to_store(
        snapshot: &PrefixKvCachePersistSnapshot,
        store: &MemoryPageStore,
    ) -> Result<(PathBuf, usize)> {
        let _dir_guard = DirWriteGuard::enter(store);
        let _lock = store.acquire_page_store_lock()?;
        let (path, len, _rev) = Self::persist_snapshot_locked(
            snapshot,
            store,
            false,
            MAX_PREFIX_INDEX_BYTES,
            MAX_PREFIX_INDEX_TOMBSTONES,
        )?;
        Ok((path, len))
    }

    fn persist_snapshot_locked(
        snapshot: &PrefixKvCachePersistSnapshot,
        store: &MemoryPageStore,
        allow_same_generation: bool,
        max_bytes: usize,
        max_tombstones: usize,
    ) -> Result<(PathBuf, usize, u64)> {
        let store_key = store.canonical_root().to_path_buf();
        let cross_store = snapshot
            .origin_store_root
            .as_deref()
            .is_some_and(|r| r != store_key.as_path());
        let target = store.root().join(PREFIX_KV_INDEX_FILENAME);
        let wal_target = store.root().join(PREFIX_KV_INDEX_WAL_FILENAME);
        let existing_ckpt = file_identity_and_len(&target);
        let existing_wal = file_identity_and_len(&wal_target);
        if existing_ckpt.is_none() && wal_target.exists() {
            return Err(MindfallError::Validation(
                "PrefixKvCacheIndex WAL exists without base checkpoint file".into(),
            ));
        }

        // Fast path (Unix only, where FileIdentity uses exact (dev, ino)): uncontended
        // same-writer O(1) append-only checksummed WAL delta write + periodic zero-read
        // atomic checkpoint compaction (eliminates O(N^2) cumulative write amplification
        // while preserving generation ordering, tombstone isolation, and max_bytes bounds).
        #[cfg(unix)]
        if !cross_store {
            if let Some((cur_ckpt_id, cur_ckpt_len)) = existing_ckpt {
                let cur_wal_id = existing_wal.map(|(id, _)| id);
                let cur_wal_len = existing_wal.map_or(0, |(_, len)| len);
                let cached_opt = store.prefix_index_cache.lock().ok().and_then(|g| *g);
                if let Some(cached) = cached_opt {
                    if cached.in_flight_wal.is_none()
                        && cached.ckpt_identity == cur_ckpt_id
                        && cached.ckpt_len == cur_ckpt_len
                        && cached.wal_identity == cur_wal_id
                        && cached.wal_len == cur_wal_len
                        && cached.last_writer_id == snapshot.writer_id
                    {
                        let persisted_gen = snapshot
                            .persisted_gen_for_store(&store_key)
                            .map_or(cached.last_writer_generation, |g| {
                                g.max(cached.last_writer_generation)
                            });
                        let stale_gen = if allow_same_generation {
                            snapshot.generation < persisted_gen
                        } else {
                            snapshot.generation <= persisted_gen
                        };
                        if stale_gen {
                            return Err(MindfallError::Validation(format!(
                                "stale prefix index snapshot generation {} (persisted writer generation={})",
                                snapshot.generation, persisted_gen
                            )));
                        }
                        let new_disk_rev = cached.disk_revision.saturating_add(1);
                        let local_pruned_active =
                            snapshot.local_revocations_pruned_gen > persisted_gen;
                        let new_rev_pk: Vec<(String, PrefixTombstone)> = snapshot
                            .local_revoked_prefix_keys
                            .iter()
                            .filter(|(_, &rev_gen)| rev_gen > persisted_gen)
                            .map(|(pk, &rev_gen)| {
                                (
                                    pk.clone(),
                                    PrefixTombstone {
                                        disk_revision: new_disk_rev,
                                        writer_id: snapshot.writer_id,
                                        writer_generation: rev_gen,
                                    },
                                )
                            })
                            .collect();
                        let new_rev_mem: Vec<(String, PrefixTombstone)> = snapshot
                            .local_revoked_memories
                            .iter()
                            .filter(|(_, &rev_gen)| rev_gen > persisted_gen)
                            .map(|(&(tid, mid), &rev_gen)| {
                                (
                                    mem_tombstone_key(tid, mid),
                                    PrefixTombstone {
                                        disk_revision: new_disk_rev,
                                        writer_id: snapshot.writer_id,
                                        writer_generation: rev_gen,
                                    },
                                )
                            })
                            .collect();
                        let has_new_revocations = !new_rev_pk.is_empty() || !new_rev_mem.is_empty();
                        let foreign_tombs_reconciled = cached.max_foreign_tombstone_rev
                            <= snapshot.reconciled_disk_rev
                            && cached.foreign_horizon_rev <= snapshot.reconciled_disk_rev;
                        let next_tomb_count = cached
                            .tombstone_count
                            .saturating_add(new_rev_pk.len())
                            .saturating_add(new_rev_mem.len());

                        if !local_pruned_active
                            && (!cached.has_external_merged_entries || !has_new_revocations)
                            && (foreign_tombs_reconciled || !has_new_revocations)
                            && next_tomb_count <= max_tombstones
                        {
                            let persisted_seq = snapshot
                                .persisted_seq_for_store(&store_key)
                                .map_or(cached.last_writer_seq, |s| s.max(cached.last_writer_seq));
                            if let (Some(delta_keys), Some(hit_keys)) = (
                                snapshot.collect_delta_keys_after(persisted_gen),
                                snapshot.collect_hit_keys_after(persisted_seq),
                            ) {
                                let mut upserts = Vec::new();
                                let mut removals = Vec::new();
                                let mut all_upserts_postdate_foreign_tombs = true;
                                for pk in &delta_keys {
                                    if let Some(entry) = snapshot.state.entries.get(pk) {
                                        if entry.observed_disk_rev
                                            < cached.max_foreign_tombstone_rev
                                            || entry.observed_disk_rev < cached.foreign_horizon_rev
                                        {
                                            all_upserts_postdate_foreign_tombs = false;
                                            break;
                                        }
                                        upserts.push(entry.entry.as_ref().clone());
                                    } else {
                                        removals.push(pk.clone());
                                    }
                                }
                                let mut hit_updates = Vec::new();
                                for pk in hit_keys {
                                    if delta_keys.contains(&pk) {
                                        continue;
                                    }
                                    if let Some(entry) = snapshot.state.entries.get(&pk) {
                                        hit_updates.push((pk, entry.last_hit_seq, entry.hit_count));
                                    }
                                }
                                if all_upserts_postdate_foreign_tombs {
                                    let rec = PrefixWalDeltaRecord {
                                        version: PREFIX_WAL_VERSION,
                                        base_disk_revision: cached.ckpt_disk_revision,
                                        base_checkpoint_xxh3: cached.ckpt_xxh3,
                                        disk_revision: new_disk_rev,
                                        writer_id: snapshot.writer_id,
                                        writer_generation: snapshot.generation,
                                        seq: snapshot.state.seq,
                                        hits: snapshot.state.hits,
                                        misses: snapshot.state.misses,
                                        invalidations: snapshot.state.invalidations,
                                        upserts,
                                        removals,
                                        hit_updates,
                                        revoked_prefix_keys: new_rev_pk.clone(),
                                        revoked_memories: new_rev_mem.clone(),
                                        tombstone_horizon: None,
                                    };
                                    let wal_line = encode_prefix_wal_line(&rec)?;
                                    let next_wal_len =
                                        cur_wal_len.saturating_add(wal_line.len() as u64);
                                    let next_wal_records = cached.wal_records.saturating_add(1);
                                    let next_tombstones_json_bytes = cached
                                        .tombstones_json_bytes
                                        .saturating_add(tombstones_delta_upper_bytes(&new_rev_pk))
                                        .saturating_add(tombstones_delta_upper_bytes(&new_rev_mem));
                                    let next_merged_disk_entries_json_bytes = if cached
                                        .has_external_merged_entries
                                    {
                                        let mut added =
                                            (rec.hit_updates.len() as u64).saturating_mul(40);
                                        for e in &rec.upserts {
                                            added = added.saturating_add(
                                                prefix_map_entry_json_bytes(&e.prefix_key, e)
                                                    as u64,
                                            );
                                        }
                                        cached.merged_disk_entries_json_bytes.saturating_add(added)
                                    } else {
                                        snapshot.state.entries.json_bytes()
                                    };
                                    let compact_byte_limit = (cur_ckpt_len as usize)
                                        .max(PREFIX_WAL_MIN_COMPACT_BYTES)
                                        .min(max_bytes);
                                    let wal_exceeds_file_cap = (next_wal_len as usize) > max_bytes;
                                    let live_ckpt_upper_bytes = PREFIX_STATE_HEADER_UPPER_BYTES
                                        .saturating_add(next_merged_disk_entries_json_bytes)
                                        .saturating_add(next_tombstones_json_bytes);
                                    let live_state_may_exceed_cap =
                                        live_ckpt_upper_bytes > max_bytes as u64;
                                    let should_compact = (next_wal_records
                                        >= PREFIX_WAL_MIN_COMPACT_RECORDS
                                        && (next_wal_len as usize) >= compact_byte_limit)
                                        || wal_exceeds_file_cap
                                        || live_state_may_exceed_cap;

                                    if !should_compact {
                                        let (new_wal_id, new_wal_len, inflight_guard) =
                                            append_prefix_wal_line_locked(
                                                store,
                                                &wal_line,
                                                None,
                                                Some(snapshot.writer_id),
                                            )?;
                                        snapshot
                                            .shared_base_disk_rev
                                            .fetch_max(new_disk_rev, Ordering::AcqRel);
                                        snapshot.record_persisted_gen_for_store(store_key);
                                        let new_max_tomb = if has_new_revocations {
                                            cached.max_tombstone_rev.max(new_disk_rev)
                                        } else {
                                            cached.max_tombstone_rev
                                        };
                                        if let Ok(mut guard) = store.prefix_index_cache.lock() {
                                            *guard = Some(PrefixIndexDiskCache {
                                                ckpt_identity: cur_ckpt_id,
                                                ckpt_len: cur_ckpt_len,
                                                ckpt_disk_revision: cached.ckpt_disk_revision,
                                                ckpt_xxh3: cached.ckpt_xxh3,
                                                wal_identity: Some(new_wal_id),
                                                wal_len: new_wal_len,
                                                wal_records: next_wal_records,
                                                tombstone_count: next_tomb_count,
                                                tombstones_json_bytes: next_tombstones_json_bytes,
                                                merged_disk_entries_json_bytes:
                                                    next_merged_disk_entries_json_bytes,
                                                disk_revision: new_disk_rev,
                                                last_writer_id: snapshot.writer_id,
                                                last_writer_generation: snapshot.generation,
                                                last_writer_seq: snapshot.state.seq,
                                                max_tombstone_rev: new_max_tomb,
                                                tombstone_horizon_rev: cached.tombstone_horizon_rev,
                                                max_foreign_tombstone_rev: cached
                                                    .max_foreign_tombstone_rev,
                                                foreign_horizon_rev: cached.foreign_horizon_rev,
                                                has_external_merged_entries: cached
                                                    .has_external_merged_entries,
                                                tombstones_only_from_writer: cached
                                                    .tombstones_only_from_writer,
                                                in_flight_wal: None,
                                            });
                                        }
                                        inflight_guard.disarm();
                                        return Ok((target, wal_line.len(), new_disk_rev));
                                    }

                                    // Zero-read periodic compaction fast path when no tombstones,
                                    // no horizon, and no externally merged entries exist on disk.
                                    if cached.max_tombstone_rev == 0
                                        && cached.tombstone_horizon_rev == 0
                                        && !cached.has_external_merged_entries
                                        && !has_new_revocations
                                    {
                                        let mut out_state = snapshot.state.clone();
                                        out_state.version = PREFIX_KV_INDEX_VERSION;
                                        out_state.disk_revision = new_disk_rev;
                                        out_state.last_writer_id = snapshot.writer_id;
                                        out_state.last_writer_generation = snapshot.generation;
                                        let bytes = serde_json::to_vec(&out_state)?;
                                        if bytes.len() > max_bytes {
                                            return Err(MindfallError::Validation(format!(
                                                "serialized PrefixKvCacheIndex ({} bytes) exceeds limit {max_bytes} bytes",
                                                bytes.len()
                                            )));
                                        }
                                        let ckpt_xxh3 = xxh3_64(&bytes);
                                        MemoryPageStore::write_atomic(&target, &bytes)?;
                                        remove_prefix_wal_after_checkpoint_locked(store)?;
                                        store.sync_catalog_mtime_to_dir_locked();
                                        snapshot
                                            .shared_base_disk_rev
                                            .fetch_max(new_disk_rev, Ordering::AcqRel);
                                        snapshot.record_persisted_gen_for_store(store_key);
                                        if let Some((new_id, new_len)) =
                                            file_identity_and_len(&target)
                                        {
                                            if let Ok(mut guard) = store.prefix_index_cache.lock() {
                                                *guard = Some(PrefixIndexDiskCache {
                                                    ckpt_identity: new_id,
                                                    ckpt_len: new_len,
                                                    ckpt_disk_revision: new_disk_rev,
                                                    ckpt_xxh3,
                                                    wal_identity: None,
                                                    wal_len: 0,
                                                    wal_records: 0,
                                                    tombstone_count: 0,
                                                    tombstones_json_bytes: 0,
                                                    merged_disk_entries_json_bytes: out_state
                                                        .entries
                                                        .json_bytes(),
                                                    disk_revision: new_disk_rev,
                                                    last_writer_id: snapshot.writer_id,
                                                    last_writer_generation: snapshot.generation,
                                                    last_writer_seq: out_state.seq,
                                                    max_tombstone_rev: 0,
                                                    tombstone_horizon_rev: 0,
                                                    max_foreign_tombstone_rev: 0,
                                                    foreign_horizon_rev: 0,
                                                    has_external_merged_entries: false,
                                                    tombstones_only_from_writer: Some(
                                                        snapshot.writer_id,
                                                    ),
                                                    in_flight_wal: None,
                                                });
                                            }
                                        }
                                        return Ok((target, bytes.len(), new_disk_rev));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Authoritative path: creating initial checkpoint, compacting with tombstones/merged
        // entries, non-Unix targets, cross-store saves, or reconciling concurrent writers/watchers.
        let loaded_disk_opt = if existing_ckpt.is_some() {
            Some(Self::load_state_from_store_locked(store)?)
        } else {
            None
        };

        struct AuthWalCandidate {
            ckpt_disk_revision: u64,
            ckpt_xxh3: u64,
            ckpt_len_disk: u64,
            wal_len_disk: u64,
            wal_records_disk: usize,
            added_rev_pk: Vec<(String, PrefixTombstone)>,
            added_rev_mem: Vec<(String, PrefixTombstone)>,
            merged_flag: bool,
            persisted_gen: u64,
            persisted_seq: u64,
        }
        let mut merged_any_from_disk = false;
        let mut auth_wal_candidate: Option<AuthWalCandidate> = None;
        let mut out_state = if let Some(ref loaded_disk) = loaded_disk_opt {
            let on_disk = &loaded_disk.state;
            let ckpt_len_disk = loaded_disk.ckpt_len;
            let wal_len_disk = loaded_disk.wal_len;
            let wal_records_disk = loaded_disk.wal_records;
            let had_torn_tail = loaded_disk.had_torn_tail;
            let has_superseded_records = loaded_disk.has_superseded_records;
            let prev_writer_gen_opt = (on_disk.last_writer_id == snapshot.writer_id)
                .then_some(on_disk.last_writer_generation);
            let persisted_gen_opt = match (
                snapshot.persisted_gen_for_store(&store_key),
                prev_writer_gen_opt,
            ) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            if let Some(pg) = persisted_gen_opt {
                let stale_gen = if allow_same_generation {
                    snapshot.generation < pg
                } else {
                    snapshot.generation <= pg
                };
                if stale_gen {
                    return Err(MindfallError::Validation(format!(
                        "stale prefix index snapshot generation {} (persisted writer generation={pg})",
                        snapshot.generation
                    )));
                }
            }
            let persisted_gen = persisted_gen_opt.unwrap_or(0);
            let new_disk_rev = on_disk.disk_revision.saturating_add(1);
            let local_pruned_active = snapshot.local_revocations_pruned_gen > persisted_gen;

            let mut merged = BTreeMap::new();
            for (k, entry) in snapshot.state.entries.iter() {
                let effective_obs = if cross_store {
                    0
                } else {
                    entry.observed_disk_rev
                };
                if entry_superseded_by_disk_tombstones_with_obs(
                    k,
                    entry,
                    effective_obs,
                    on_disk,
                    snapshot.writer_id,
                    snapshot.generation,
                ) {
                    continue;
                }
                let mut cloned = entry.clone();
                if let Some(disk_entry) = on_disk.entries.get(k) {
                    if same_prefix_entry_incarnation(
                        cloned.entry.as_ref(),
                        disk_entry.entry.as_ref(),
                    ) {
                        let max_seq = cloned.last_hit_seq.max(disk_entry.last_hit_seq);
                        let max_hits = cloned.hit_count.max(disk_entry.hit_count);
                        if max_seq != cloned.last_hit_seq || max_hits != cloned.hit_count {
                            let inner = Arc::make_mut(&mut cloned.entry);
                            inner.last_hit_seq = max_seq;
                            inner.hit_count = max_hits;
                            merged_any_from_disk = true;
                        }
                    }
                }
                merged.insert(k.clone(), cloned);
            }
            // Preserve unrevoked entries already present on disk (e.g. written by a concurrent
            // process and merged in an earlier or current save) UNLESS unpersisted local
            // revocation history overflowed (fail closed rather than risking resurrecting a
            // pruned local eviction). Only suppress `on_disk.entries` for UNPERSISTED local
            // revocations (`rev_gen > persisted_gen`) so already-persisted tombstones never
            // drop legitimate post-tombstone readmissions written by another handle!
            if !local_pruned_active {
                for (k, entry) in on_disk.entries.iter() {
                    if merged.contains_key(k) {
                        continue;
                    }
                    let locally_revoked_key = snapshot
                        .local_revoked_prefix_keys
                        .get(k)
                        .is_some_and(|&rev_gen| rev_gen > persisted_gen);
                    let locally_revoked_mem = entry.revisions.iter().any(|&(mid, _)| {
                        snapshot
                            .local_revoked_memories
                            .get(&(entry.tenant_id, mid))
                            .is_some_and(|&rev_gen| rev_gen > persisted_gen)
                    });
                    if locally_revoked_key || locally_revoked_mem {
                        continue;
                    }
                    merged.insert(k.clone(), entry.clone());
                    merged_any_from_disk = true;
                }
            }
            let entries = TrackedPrefixEntries::from_map(merged);

            let mut revoked_prefix_keys = on_disk.revoked_prefix_keys.clone();
            let mut revoked_memories = on_disk.revoked_memories.clone();
            if !cross_store {
                for (k, &v) in &snapshot.state.revoked_prefix_keys {
                    if v.disk_revision <= on_disk.tombstone_horizon_disk_revision {
                        continue;
                    }
                    revoked_prefix_keys
                        .entry(k.clone())
                        .and_modify(|cur| {
                            if v.disk_revision > cur.disk_revision {
                                *cur = v;
                            }
                        })
                        .or_insert(v);
                }
                for (k, &v) in &snapshot.state.revoked_memories {
                    if v.disk_revision <= on_disk.tombstone_horizon_disk_revision {
                        continue;
                    }
                    revoked_memories
                        .entry(k.clone())
                        .and_modify(|cur| {
                            if v.disk_revision > cur.disk_revision {
                                *cur = v;
                            }
                        })
                        .or_insert(v);
                }
            }
            // Persist ONLY unpersisted local revocations (`rev_gen > persisted_gen`). When
            // advancing over an existing unreconciled foreign tombstone, record `writer_id: 0`
            // so this writer cannot claim same-writer generation exemption over a foreign
            // revocation it has not yet reconciled (treating reconciled_disk_rev as 0 cross-store).
            let eff_reconciled_rev = if cross_store {
                0
            } else {
                snapshot.reconciled_disk_rev
            };
            let mut added_rev_pk = Vec::new();
            for (pk, &rev_gen) in &snapshot.local_revoked_prefix_keys {
                if rev_gen > persisted_gen {
                    let unreconciled_foreign = revoked_prefix_keys.get(pk).is_some_and(|cur| {
                        cur.writer_id != snapshot.writer_id
                            && cur.disk_revision > eff_reconciled_rev
                    });
                    let (t_writer_id, t_writer_gen) = if unreconciled_foreign {
                        (0, 0)
                    } else {
                        (snapshot.writer_id, rev_gen)
                    };
                    let tomb = PrefixTombstone {
                        disk_revision: new_disk_rev,
                        writer_id: t_writer_id,
                        writer_generation: t_writer_gen,
                    };
                    revoked_prefix_keys.insert(pk.clone(), tomb);
                    added_rev_pk.push((pk.clone(), tomb));
                }
            }
            let mut added_rev_mem = Vec::new();
            for (&(tid, mid), &rev_gen) in &snapshot.local_revoked_memories {
                if rev_gen > persisted_gen {
                    let mkey = mem_tombstone_key(tid, mid);
                    let unreconciled_foreign = revoked_memories.get(&mkey).is_some_and(|cur| {
                        cur.writer_id != snapshot.writer_id
                            && cur.disk_revision > eff_reconciled_rev
                    });
                    let (t_writer_id, t_writer_gen) = if unreconciled_foreign {
                        (0, 0)
                    } else {
                        (snapshot.writer_id, rev_gen)
                    };
                    let tomb = PrefixTombstone {
                        disk_revision: new_disk_rev,
                        writer_id: t_writer_id,
                        writer_generation: t_writer_gen,
                    };
                    revoked_memories.insert(mkey.clone(), tomb);
                    added_rev_mem.push((mkey, tomb));
                }
            }
            let mut horizon_rev = on_disk.tombstone_horizon_disk_revision;
            let mut horizon_writer = on_disk.tombstone_horizon_writer_id;
            let mut horizon_writer_gen = on_disk.tombstone_horizon_writer_generation;
            if local_pruned_active {
                merge_tombstone_horizon(
                    &mut horizon_rev,
                    &mut horizon_writer,
                    &mut horizon_writer_gen,
                    new_disk_rev,
                    Some((snapshot.writer_id, snapshot.local_revocations_pruned_gen)),
                );
            }
            let (p_rev, p_writer) = prune_tombstones(&mut revoked_prefix_keys, max_tombstones);
            merge_tombstone_horizon(
                &mut horizon_rev,
                &mut horizon_writer,
                &mut horizon_writer_gen,
                p_rev,
                p_writer,
            );
            let (m_rev, m_writer) = prune_tombstones(&mut revoked_memories, max_tombstones);
            merge_tombstone_horizon(
                &mut horizon_rev,
                &mut horizon_writer,
                &mut horizon_writer_gen,
                m_rev,
                m_writer,
            );

            // When this writer loaded THIS exact store at its current `disk_revision` (e.g.
            // first write after restart or watcher invalidation) with no merge conflict, no
            // torn tail, and no tombstone pruning, we can append an O(1) WAL delta record
            // directly instead of rewriting a multi-MB checkpoint.
            let can_authoritative_wal_append = !cross_store
                && !had_torn_tail
                && !has_superseded_records
                && !merged_any_from_disk
                && !local_pruned_active
                && p_rev == 0
                && m_rev == 0
                && persisted_gen == 0
                && snapshot.origin_store_root.as_deref() == Some(store_key.as_path())
                && snapshot.loaded_disk_rev == Some(on_disk.disk_revision)
                && snapshot.reconciled_disk_rev == on_disk.disk_revision;
            if can_authoritative_wal_append {
                auth_wal_candidate = Some(AuthWalCandidate {
                    ckpt_disk_revision: loaded_disk.ckpt_disk_revision,
                    ckpt_xxh3: loaded_disk.ckpt_xxh3,
                    ckpt_len_disk,
                    wal_len_disk,
                    wal_records_disk,
                    added_rev_pk,
                    added_rev_mem,
                    merged_flag: merged_any_from_disk,
                    persisted_gen,
                    persisted_seq: on_disk.seq,
                });
            }

            PrefixKvCacheIndexState {
                version: PREFIX_KV_INDEX_VERSION,
                seq: snapshot.state.seq.max(on_disk.seq),
                hits: snapshot.state.hits.max(on_disk.hits),
                misses: snapshot.state.misses.max(on_disk.misses),
                invalidations: snapshot.state.invalidations.max(on_disk.invalidations),
                disk_revision: new_disk_rev,
                last_writer_id: snapshot.writer_id,
                last_writer_generation: snapshot.generation,
                tombstone_horizon_disk_revision: horizon_rev,
                tombstone_horizon_writer_id: horizon_writer,
                tombstone_horizon_writer_generation: horizon_writer_gen,
                revoked_prefix_keys,
                revoked_memories,
                entries,
            }
        } else {
            let new_disk_rev = 1u64;
            let persisted_gen_opt = snapshot.persisted_gen_for_store(&store_key);
            if let Some(pg) = persisted_gen_opt {
                let stale_gen = if allow_same_generation {
                    snapshot.generation < pg
                } else {
                    snapshot.generation <= pg
                };
                if stale_gen {
                    return Err(MindfallError::Validation(format!(
                        "stale prefix index snapshot generation {} (persisted writer generation={pg})",
                        snapshot.generation
                    )));
                }
            }
            let persisted_gen = persisted_gen_opt.unwrap_or(0);
            let mut out = snapshot.state.clone();
            if cross_store {
                out.revoked_prefix_keys.clear();
                out.revoked_memories.clear();
                out.tombstone_horizon_disk_revision = 0;
                out.tombstone_horizon_writer_id = 0;
                out.tombstone_horizon_writer_generation = 0;
            }
            out.disk_revision = new_disk_rev;
            out.last_writer_id = snapshot.writer_id;
            out.last_writer_generation = snapshot.generation;
            for (pk, &rev_gen) in &snapshot.local_revoked_prefix_keys {
                if rev_gen > persisted_gen {
                    out.revoked_prefix_keys.insert(
                        pk.clone(),
                        PrefixTombstone {
                            disk_revision: new_disk_rev,
                            writer_id: snapshot.writer_id,
                            writer_generation: rev_gen,
                        },
                    );
                }
            }
            for (&(tid, mid), &rev_gen) in &snapshot.local_revoked_memories {
                if rev_gen > persisted_gen {
                    out.revoked_memories.insert(
                        mem_tombstone_key(tid, mid),
                        PrefixTombstone {
                            disk_revision: new_disk_rev,
                            writer_id: snapshot.writer_id,
                            writer_generation: rev_gen,
                        },
                    );
                }
            }
            if snapshot.local_revocations_pruned_gen > persisted_gen {
                merge_tombstone_horizon(
                    &mut out.tombstone_horizon_disk_revision,
                    &mut out.tombstone_horizon_writer_id,
                    &mut out.tombstone_horizon_writer_generation,
                    new_disk_rev,
                    Some((snapshot.writer_id, snapshot.local_revocations_pruned_gen)),
                );
            }
            let (p_rev, p_writer) = prune_tombstones(&mut out.revoked_prefix_keys, max_tombstones);
            merge_tombstone_horizon(
                &mut out.tombstone_horizon_disk_revision,
                &mut out.tombstone_horizon_writer_id,
                &mut out.tombstone_horizon_writer_generation,
                p_rev,
                p_writer,
            );
            let (m_rev, m_writer) = prune_tombstones(&mut out.revoked_memories, max_tombstones);
            merge_tombstone_horizon(
                &mut out.tombstone_horizon_disk_revision,
                &mut out.tombstone_horizon_writer_id,
                &mut out.tombstone_horizon_writer_generation,
                m_rev,
                m_writer,
            );
            out
        };

        let max_tomb = max_tombstone_rev_of(&out_state);
        let max_foreign_tomb = out_state
            .revoked_prefix_keys
            .values()
            .chain(out_state.revoked_memories.values())
            .filter(|t| t.writer_id != snapshot.writer_id)
            .map(|t| t.disk_revision)
            .max()
            .unwrap_or(0);
        let foreign_horizon_rev = if out_state.tombstone_horizon_disk_revision > 0
            && out_state.tombstone_horizon_writer_id != snapshot.writer_id
        {
            out_state.tombstone_horizon_disk_revision
        } else {
            0
        };
        let horizon_from_writer = out_state.tombstone_horizon_disk_revision == 0
            || out_state.tombstone_horizon_writer_id == snapshot.writer_id;
        let all_tombstones_from_writer = horizon_from_writer
            && out_state
                .revoked_prefix_keys
                .values()
                .chain(out_state.revoked_memories.values())
                .all(|t| t.writer_id == snapshot.writer_id);
        let tombstones_only_from_writer = all_tombstones_from_writer.then_some(snapshot.writer_id);
        let total_tombstone_count = out_state
            .revoked_prefix_keys
            .len()
            .saturating_add(out_state.revoked_memories.len());
        let out_tombstones_json_bytes =
            tombstones_map_json_bytes(&out_state.revoked_prefix_keys, &out_state.revoked_memories);

        // Attempt O(1) authoritative WAL append when eligible and below compaction threshold.
        if let (
            Some((ckpt_id, _)),
            Some(AuthWalCandidate {
                ckpt_disk_revision,
                ckpt_xxh3,
                ckpt_len_disk,
                wal_len_disk,
                wal_records_disk,
                added_rev_pk,
                added_rev_mem,
                merged_flag,
                persisted_gen,
                persisted_seq,
            }),
        ) = (existing_ckpt, auth_wal_candidate)
        {
            if let (Some(delta_keys), Some(hit_keys)) = (
                snapshot.collect_delta_keys_after(persisted_gen),
                snapshot.collect_hit_keys_after(persisted_seq),
            ) {
                let mut upserts = Vec::new();
                let mut removals = Vec::new();
                for pk in &delta_keys {
                    if let Some(entry) = out_state.entries.get(pk) {
                        upserts.push(entry.entry.as_ref().clone());
                    } else {
                        removals.push(pk.clone());
                    }
                }
                let mut hit_updates = Vec::new();
                for pk in hit_keys {
                    if delta_keys.contains(&pk) {
                        continue;
                    }
                    if let Some(entry) = out_state.entries.get(&pk) {
                        hit_updates.push((pk, entry.last_hit_seq, entry.hit_count));
                    }
                }
                let rec = PrefixWalDeltaRecord {
                    version: PREFIX_WAL_VERSION,
                    base_disk_revision: ckpt_disk_revision,
                    base_checkpoint_xxh3: ckpt_xxh3,
                    disk_revision: out_state.disk_revision,
                    writer_id: snapshot.writer_id,
                    writer_generation: snapshot.generation,
                    seq: out_state.seq,
                    hits: out_state.hits,
                    misses: out_state.misses,
                    invalidations: out_state.invalidations,
                    upserts,
                    removals,
                    hit_updates,
                    revoked_prefix_keys: added_rev_pk,
                    revoked_memories: added_rev_mem,
                    tombstone_horizon: None,
                };
                let wal_line = encode_prefix_wal_line(&rec)?;
                let next_wal_len = wal_len_disk.saturating_add(wal_line.len() as u64);
                let next_wal_records = wal_records_disk.saturating_add(1);
                let compact_byte_limit = (ckpt_len_disk as usize)
                    .max(PREFIX_WAL_MIN_COMPACT_BYTES)
                    .min(max_bytes);
                let wal_exceeds_file_cap = (next_wal_len as usize) > max_bytes;
                let live_ckpt_upper_bytes = PREFIX_STATE_HEADER_UPPER_BYTES
                    .saturating_add(out_state.entries.json_bytes())
                    .saturating_add(out_tombstones_json_bytes);
                let should_compact = (next_wal_records >= PREFIX_WAL_MIN_COMPACT_RECORDS
                    && (next_wal_len as usize) >= compact_byte_limit)
                    || wal_exceeds_file_cap
                    || live_ckpt_upper_bytes > max_bytes as u64;
                if !should_compact {
                    let (new_wal_id, new_wal_len, inflight_guard) =
                        append_prefix_wal_line_locked(store, &wal_line, None, None)?;
                    snapshot
                        .shared_base_disk_rev
                        .fetch_max(out_state.disk_revision, Ordering::AcqRel);
                    snapshot.record_persisted_gen_for_store(store_key);
                    if let Ok(mut guard) = store.prefix_index_cache.lock() {
                        *guard = Some(PrefixIndexDiskCache {
                            ckpt_identity: ckpt_id,
                            ckpt_len: ckpt_len_disk,
                            ckpt_disk_revision,
                            ckpt_xxh3,
                            wal_identity: Some(new_wal_id),
                            wal_len: new_wal_len,
                            wal_records: next_wal_records,
                            tombstone_count: total_tombstone_count,
                            tombstones_json_bytes: out_tombstones_json_bytes,
                            merged_disk_entries_json_bytes: out_state.entries.json_bytes(),
                            disk_revision: out_state.disk_revision,
                            last_writer_id: snapshot.writer_id,
                            last_writer_generation: snapshot.generation,
                            last_writer_seq: out_state.seq,
                            max_tombstone_rev: max_tomb,
                            tombstone_horizon_rev: out_state.tombstone_horizon_disk_revision,
                            max_foreign_tombstone_rev: max_foreign_tomb,
                            foreign_horizon_rev,
                            has_external_merged_entries: merged_flag,
                            tombstones_only_from_writer,
                            in_flight_wal: None,
                        });
                    }
                    inflight_guard.disarm();
                    return Ok((target, wal_line.len(), out_state.disk_revision));
                }
            }
        }

        // Atomic compacted checkpoint write: temp + fsync + rename + dir fsync, then unlink WAL.
        // Crash safety: new checkpoint carries strictly higher `disk_revision` than any prior
        // WAL record, so crashing between checkpoint rename and WAL removal replays idempotently.
        out_state.version = PREFIX_KV_INDEX_VERSION;
        let bytes = serde_json::to_vec(&out_state)?;
        if bytes.len() > max_bytes {
            return Err(MindfallError::Validation(format!(
                "serialized PrefixKvCacheIndex ({} bytes) exceeds limit {max_bytes} bytes",
                bytes.len()
            )));
        }
        let ckpt_xxh3 = xxh3_64(&bytes);
        MemoryPageStore::write_atomic(&target, &bytes)?;
        remove_prefix_wal_after_checkpoint_locked(store)?;
        store.sync_catalog_mtime_to_dir_locked();
        snapshot
            .shared_base_disk_rev
            .fetch_max(out_state.disk_revision, Ordering::AcqRel);
        snapshot.record_persisted_gen_for_store(store_key);

        if let Some((new_id, new_len)) = file_identity_and_len(&target) {
            if let Ok(mut guard) = store.prefix_index_cache.lock() {
                *guard = Some(PrefixIndexDiskCache {
                    ckpt_identity: new_id,
                    ckpt_len: new_len,
                    ckpt_disk_revision: out_state.disk_revision,
                    ckpt_xxh3,
                    wal_identity: None,
                    wal_len: 0,
                    wal_records: 0,
                    tombstone_count: total_tombstone_count,
                    tombstones_json_bytes: out_tombstones_json_bytes,
                    merged_disk_entries_json_bytes: out_state.entries.json_bytes(),
                    disk_revision: out_state.disk_revision,
                    last_writer_id: snapshot.writer_id,
                    last_writer_generation: snapshot.generation,
                    last_writer_seq: out_state.seq,
                    max_tombstone_rev: max_tomb,
                    tombstone_horizon_rev: out_state.tombstone_horizon_disk_revision,
                    max_foreign_tombstone_rev: max_foreign_tomb,
                    foreign_horizon_rev,
                    has_external_merged_entries: merged_any_from_disk,
                    tombstones_only_from_writer,
                    in_flight_wal: None,
                });
            }
        }
        Ok((target, bytes.len(), out_state.disk_revision))
    }

    pub fn ws_cache_key(tenant_id: i64, repo_id: i64, prefix_key: &str) -> String {
        format!("prefix_kv:{tenant_id}:{repo_id}:{prefix_key}")
    }

    pub fn stats(&self) -> PrefixKvCacheStats {
        let total_blob_bytes = self
            .state
            .entries
            .values()
            .fold(0usize, |acc, e| acc.saturating_add(e.blob_bytes));
        PrefixKvCacheStats {
            entries: self.state.entries.len(),
            hits: self.state.hits,
            misses: self.state.misses,
            invalidations: self.state.invalidations,
            total_blob_bytes,
        }
    }

    pub fn get_entry(&self, prefix_key: &str) -> Option<&PrefixKvCacheEntry> {
        self.state.entries.get(prefix_key).map(|e| e.entry.as_ref())
    }

    pub fn compute_key(input: &MongrelKvPrefixKeyInput) -> Result<String> {
        input.compute_hex()
    }

    /// Insert or replace an exact-prefix cache entry as `PersistentWorkspace`, optionally
    /// admitting it into `WorkingSetController`. Fails closed without mutating the index if
    /// validation (`tenant_id <= 0`, unsafe `page_ref`) or working-set admission fails.
    pub fn insert(
        &mut self,
        input: &MongrelKvPrefixKeyInput,
        page_ref: impl Into<String>,
        blob_bytes: usize,
        n_tokens: u32,
        working_set: Option<&mut WorkingSetController>,
    ) -> Result<String> {
        self.insert_with_class(
            input,
            page_ref,
            blob_bytes,
            n_tokens,
            PrefixObservationClass::PersistentWorkspace,
            working_set,
        )
    }

    /// Insert or replace an exact-prefix cache entry with an explicit `PrefixObservationClass`
    /// (`PersistentWorkspace` vs. `EphemeralObservation`), optionally admitting it into
    /// `WorkingSetController`.
    pub fn insert_with_class(
        &mut self,
        input: &MongrelKvPrefixKeyInput,
        page_ref: impl Into<String>,
        blob_bytes: usize,
        n_tokens: u32,
        observation_class: PrefixObservationClass,
        working_set: Option<&mut WorkingSetController>,
    ) -> Result<String> {
        // Stamp with `reconciled_disk_revision()` (NOT off-lock `base_disk_revision()`) so an
        // unreconciled insert can never mask an external watcher tombstone on disk.
        let observed_disk_rev = self.reconciled_disk_revision();
        self.insert_with_class_and_disk_rev(
            input,
            page_ref,
            blob_bytes,
            n_tokens,
            observation_class,
            working_set,
            observed_disk_rev,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn insert_with_class_and_disk_rev(
        &mut self,
        input: &MongrelKvPrefixKeyInput,
        page_ref: impl Into<String>,
        blob_bytes: usize,
        n_tokens: u32,
        observation_class: PrefixObservationClass,
        working_set: Option<&mut WorkingSetController>,
        observed_disk_rev: u64,
    ) -> Result<String> {
        let tenant_u64 = validate_positive_tenant_id(input.tenant_id)?;
        let page_ref = page_ref.into();
        validate_safe_ref(&page_ref)?;
        let prefix_key = input.compute_hex()?;
        if let Some(ws) = working_set {
            let ws_key = Self::ws_cache_key(input.tenant_id, input.repo_id, &prefix_key);
            ws.admit(ws_key, blob_bytes, tenant_u64, 1, false)?;
        }
        self.state.seq = self.state.seq.saturating_add(1);
        let seq = self.state.seq;
        let revisions: Vec<(i64, i64)> = input
            .ordered_revisions
            .iter()
            .map(|(mid, rev, _)| (*mid, *rev))
            .collect();
        // Keep `local_revoked_memories` intact on insert so foreign stale entries referencing
        // the same memory_id on disk stay suppressed during merge-back and the memory tombstone
        // still persists (this newly inserted entry carries a higher `persist_generation`, so
        // `tombstone_supersedes_snapshot` never drops it).
        self.local_revoked_prefix_keys.remove(&prefix_key);
        self.state.entries.insert(
            prefix_key.clone(),
            SharedPrefixEntry {
                entry: Arc::new(PrefixKvCacheEntry {
                    prefix_key: prefix_key.clone(),
                    page_ref,
                    tenant_id: input.tenant_id,
                    repo_id: input.repo_id,
                    policy_generation: input.policy_generation,
                    revisions,
                    blob_bytes,
                    n_tokens,
                    inserted_seq: seq,
                    last_hit_seq: seq,
                    hit_count: 0,
                    observation_class,
                }),
                observed_disk_rev,
            },
        );
        self.bump_persist_generation();
        let gen = self.persist_generation;
        self.record_touched_keys(gen, std::iter::once(prefix_key.clone()));
        Ok(prefix_key)
    }

    /// Update the `PrefixObservationClass` of an existing resident entry (fails closed if absent).
    pub fn set_observation_class(
        &mut self,
        prefix_key: &str,
        observation_class: PrefixObservationClass,
    ) -> Result<()> {
        self.state
            .entries
            .modify_entry(prefix_key, |inner| {
                inner.observation_class = observation_class;
            })
            .ok_or_else(|| {
                MindfallError::Protocol(format!("prefix_key not found in index: {prefix_key}"))
            })?;
        self.bump_persist_generation();
        let gen = self.persist_generation;
        self.record_touched_keys(gen, std::iter::once(prefix_key.to_string()));
        Ok(())
    }

    /// Look up the cached `page_ref` for `input`, updating hit/miss counters and
    /// optionally checking/touching residency in `WorkingSetController`.
    ///
    /// If `working_set` is supplied and the entry was evicted from the working set,
    /// the stale index entry is dropped and this returns `Ok(None)` (counting a miss).
    pub fn lookup(
        &mut self,
        input: &MongrelKvPrefixKeyInput,
        working_set: Option<&mut WorkingSetController>,
    ) -> Result<Option<String>> {
        let prefix_key = input.compute_hex()?;
        Ok(self.lookup_by_key(&prefix_key, working_set))
    }

    /// Look up a cached `page_ref` by precomputed SHA-256 hex prefix key.
    pub fn lookup_by_key(
        &mut self,
        prefix_key: &str,
        working_set: Option<&mut WorkingSetController>,
    ) -> Option<String> {
        let (tenant_id, repo_id) = match self.state.entries.get(prefix_key) {
            Some(e) => (e.tenant_id, e.repo_id),
            None => {
                self.state.misses = self.state.misses.saturating_add(1);
                return None;
            }
        };
        if let Some(ws) = working_set {
            let ws_key = Self::ws_cache_key(tenant_id, repo_id, prefix_key);
            if !ws.touch(&ws_key, 1) {
                self.state.entries.remove(prefix_key);
                self.state.misses = self.state.misses.saturating_add(1);
                self.bump_persist_generation();
                let gen = self.persist_generation;
                self.record_local_revoked_prefix_key(prefix_key.to_string(), gen);
                self.record_touched_keys(gen, std::iter::once(prefix_key.to_string()));
                return None;
            }
        }
        self.state.seq = self.state.seq.saturating_add(1);
        let seq = self.state.seq;
        let page_ref = self.state.entries.modify_entry(prefix_key, |inner| {
            inner.last_hit_seq = seq;
            inner.hit_count = inner.hit_count.saturating_add(1);
            inner.page_ref.clone()
        })?;
        self.state.hits = self.state.hits.saturating_add(1);
        self.record_hit_key(seq, prefix_key);
        Some(page_ref)
    }

    fn evict_matching_entries(
        &mut self,
        reason: &str,
        working_set: Option<&mut WorkingSetController>,
        pred: impl Fn(&PrefixKvCacheEntry) -> bool,
    ) -> Result<usize> {
        let victims: Vec<(String, String)> = self
            .state
            .entries
            .iter()
            .filter(|(_, e)| pred(e))
            .map(|(k, e)| (k.clone(), Self::ws_cache_key(e.tenant_id, e.repo_id, k)))
            .collect();
        if victims.is_empty() {
            return Ok(0);
        }
        if let Some(ws) = working_set {
            // Check pin status across all victims first so invalidation is atomic.
            for (_, ws_key) in &victims {
                if let Some(entry) = ws.get(ws_key) {
                    if entry.pin_count > 0 {
                        return Err(MindfallError::Protocol(format!(
                            "cannot invalidate pinned working-set entry '{ws_key}' (pin_count={})",
                            entry.pin_count
                        )));
                    }
                }
            }
            for (_, ws_key) in &victims {
                ws.remove(ws_key, reason)?;
            }
        }
        let removed = victims.len();
        self.bump_persist_generation();
        let gen = self.persist_generation;
        let mut touched = Vec::with_capacity(removed);
        for (pk, _) in victims {
            self.state.entries.remove(&pk);
            touched.push(pk.clone());
            self.local_revoked_prefix_keys.insert(pk, gen);
        }
        self.record_touched_keys(gen, touched);
        if prune_local_revocations(
            &mut self.local_revoked_prefix_keys,
            MAX_PREFIX_INDEX_TOMBSTONES,
        ) {
            self.local_revocations_pruned_gen = self.local_revocations_pruned_gen.max(gen);
        }
        self.state.invalidations = self.state.invalidations.saturating_add(removed as u64);
        Ok(removed)
    }

    /// Immediately invalidate all `PersistentWorkspace` entries scoped to `(tenant_id, repo_id)`,
    /// preserving immutable `EphemeralObservation` snapshots (`arXiv:2612.12493`).
    pub fn invalidate_repo(&mut self, tenant_id: i64, repo_id: i64) -> usize {
        if tenant_id <= 0 {
            return 0;
        }
        self.evict_matching_entries("invalidate_repo", None, |e| {
            e.tenant_id == tenant_id
                && e.repo_id == repo_id
                && e.observation_class == PrefixObservationClass::PersistentWorkspace
        })
        .unwrap_or(0)
    }

    /// Immediately invalidate all `PersistentWorkspace` entries scoped to `(tenant_id, repo_id)`
    /// and eagerly evict their `WorkingSetController` entries (preserving `EphemeralObservation`
    /// snapshots; fails closed on `tenant_id <= 0` or pinned persistent entries).
    pub fn invalidate_repo_with_working_set(
        &mut self,
        tenant_id: i64,
        repo_id: i64,
        working_set: Option<&mut WorkingSetController>,
    ) -> Result<usize> {
        validate_positive_tenant_id(tenant_id)?;
        self.evict_matching_entries("invalidate_repo", working_set, |e| {
            e.tenant_id == tenant_id
                && e.repo_id == repo_id
                && e.observation_class == PrefixObservationClass::PersistentWorkspace
        })
    }

    /// Hard-purge ALL entries (both `PersistentWorkspace` and `EphemeralObservation`) scoped
    /// to `(tenant_id, repo_id)`.
    pub fn invalidate_repo_all(&mut self, tenant_id: i64, repo_id: i64) -> usize {
        if tenant_id <= 0 {
            return 0;
        }
        self.evict_matching_entries("invalidate_repo_all", None, |e| {
            e.tenant_id == tenant_id && e.repo_id == repo_id
        })
        .unwrap_or(0)
    }

    /// Hard-purge ALL entries (both `PersistentWorkspace` and `EphemeralObservation`) scoped
    /// to `(tenant_id, repo_id)` and eagerly evict their `WorkingSetController` entries.
    pub fn invalidate_repo_all_with_working_set(
        &mut self,
        tenant_id: i64,
        repo_id: i64,
        working_set: Option<&mut WorkingSetController>,
    ) -> Result<usize> {
        validate_positive_tenant_id(tenant_id)?;
        self.evict_matching_entries("invalidate_repo_all", working_set, |e| {
            e.tenant_id == tenant_id && e.repo_id == repo_id
        })
    }

    /// Immediately invalidate entries covering `memory_id` (optionally a specific `revision_id`)
    /// within `tenant_id`.
    pub fn invalidate_memory_revision(
        &mut self,
        tenant_id: i64,
        memory_id: i64,
        revision_id: Option<i64>,
    ) -> usize {
        if tenant_id <= 0 {
            return 0;
        }
        let removed = self
            .evict_matching_entries("invalidate_memory_revision", None, |e| {
                if e.tenant_id != tenant_id {
                    return false;
                }
                match revision_id {
                    Some(rev) => e.revisions.iter().any(|&(m, r)| m == memory_id && r == rev),
                    None => e.revisions.iter().any(|&(m, _)| m == memory_id),
                }
            })
            .unwrap_or(0);
        if removed > 0 && revision_id.is_none() {
            self.record_local_revoked_memory(tenant_id, memory_id, self.persist_generation);
        }
        removed
    }

    /// Immediately invalidate entries covering `memory_id` (optionally a specific `revision_id`)
    /// within `tenant_id` and eagerly evict their `WorkingSetController` entries (fails closed
    /// on `tenant_id <= 0` or pinned entries).
    pub fn invalidate_memory_revision_with_working_set(
        &mut self,
        tenant_id: i64,
        memory_id: i64,
        revision_id: Option<i64>,
        working_set: Option<&mut WorkingSetController>,
    ) -> Result<usize> {
        validate_positive_tenant_id(tenant_id)?;
        let removed =
            self.evict_matching_entries("invalidate_memory_revision", working_set, |e| {
                if e.tenant_id != tenant_id {
                    return false;
                }
                match revision_id {
                    Some(rev) => e.revisions.iter().any(|&(m, r)| m == memory_id && r == rev),
                    None => e.revisions.iter().any(|&(m, _)| m == memory_id),
                }
            })?;
        if removed > 0 && revision_id.is_none() {
            self.record_local_revoked_memory(tenant_id, memory_id, self.persist_generation);
        }
        Ok(removed)
    }

    /// Immediately invalidate entries covering `memory_id` within `tenant_id` in the prefix index
    /// (logical revocation), physically removing every unpinned matching working-set entry while
    /// allowing currently pinned entries to remain physically allocated for active borrowers.
    ///
    /// Returns `(revoked_prefix_entries, deferred_pinned_working_set_entries)`.
    pub fn invalidate_memory_revision_logical(
        &mut self,
        tenant_id: i64,
        memory_id: i64,
        working_set: Option<&mut WorkingSetController>,
    ) -> Result<(usize, usize)> {
        validate_positive_tenant_id(tenant_id)?;
        let victims: Vec<(String, String)> = self
            .state
            .entries
            .iter()
            .filter(|(_, e)| {
                e.tenant_id == tenant_id && e.revisions.iter().any(|&(m, _)| m == memory_id)
            })
            .map(|(k, e)| (k.clone(), Self::ws_cache_key(e.tenant_id, e.repo_id, k)))
            .collect();
        if victims.is_empty() {
            return Ok((0, 0));
        }
        let mut deferred_pinned = 0usize;
        if let Some(ws) = working_set {
            for (_, ws_key) in &victims {
                if let Some(entry) = ws.get(ws_key) {
                    if entry.pin_count > 0 {
                        deferred_pinned = deferred_pinned.saturating_add(1);
                    } else {
                        ws.remove(ws_key, "invalidate_memory_revision")?;
                    }
                }
            }
        }
        let removed = victims.len();
        self.bump_persist_generation();
        let gen = self.persist_generation;
        let mut touched = Vec::with_capacity(removed);
        for (pk, _) in victims {
            self.state.entries.remove(&pk);
            touched.push(pk.clone());
            self.local_revoked_prefix_keys.insert(pk, gen);
        }
        self.record_touched_keys(gen, touched);
        if prune_local_revocations(
            &mut self.local_revoked_prefix_keys,
            MAX_PREFIX_INDEX_TOMBSTONES,
        ) {
            self.local_revocations_pruned_gen = self.local_revocations_pruned_gen.max(gen);
        }
        self.record_local_revoked_memory(tenant_id, memory_id, gen);
        self.state.invalidations = self.state.invalidations.saturating_add(removed as u64);
        Ok((removed, deferred_pinned))
    }

    /// Immediately invalidate entries whose `policy_generation` is strictly below
    /// `min_policy_generation` within `tenant_id`.
    pub fn invalidate_policy_below(&mut self, tenant_id: i64, min_policy_generation: u64) -> usize {
        if tenant_id <= 0 {
            return 0;
        }
        self.evict_matching_entries("invalidate_policy_below", None, |e| {
            e.tenant_id == tenant_id && e.policy_generation < min_policy_generation
        })
        .unwrap_or(0)
    }

    /// Immediately invalidate entries whose `policy_generation` is strictly below
    /// `min_policy_generation` within `tenant_id` and eagerly evict their
    /// `WorkingSetController` entries (fails closed on `tenant_id <= 0` or pinned entries).
    pub fn invalidate_policy_below_with_working_set(
        &mut self,
        tenant_id: i64,
        min_policy_generation: u64,
        working_set: Option<&mut WorkingSetController>,
    ) -> Result<usize> {
        validate_positive_tenant_id(tenant_id)?;
        self.evict_matching_entries("invalidate_policy_below", working_set, |e| {
            e.tenant_id == tenant_id && e.policy_generation < min_policy_generation
        })
    }

    /// Purge all cached entries belonging to `tenant_id`. Fails closed if `tenant_id <= 0`
    /// or (when `working_set` is supplied) if any tenant working-set entries remain pinned.
    pub fn invalidate_tenant(
        &mut self,
        tenant_id: i64,
        working_set: Option<&mut WorkingSetController>,
    ) -> Result<usize> {
        let tenant_u64 = validate_positive_tenant_id(tenant_id)?;
        if let Some(ws) = working_set {
            ws.purge_tenant(tenant_u64)?;
        }
        let victims: Vec<String> = self
            .state
            .entries
            .iter()
            .filter(|(_, e)| e.tenant_id == tenant_id)
            .map(|(k, _)| k.clone())
            .collect();
        let removed = victims.len();
        if removed > 0 {
            self.bump_persist_generation();
            let gen = self.persist_generation;
            let mut touched = Vec::with_capacity(removed);
            for pk in victims {
                self.state.entries.remove(&pk);
                touched.push(pk.clone());
                self.local_revoked_prefix_keys.insert(pk, gen);
            }
            self.record_touched_keys(gen, touched);
            if prune_local_revocations(
                &mut self.local_revoked_prefix_keys,
                MAX_PREFIX_INDEX_TOMBSTONES,
            ) {
                self.local_revocations_pruned_gen = self.local_revocations_pruned_gen.max(gen);
            }
            self.state.invalidations = self.state.invalidations.saturating_add(removed as u64);
        }
        Ok(removed)
    }

    /// Atomically persist the prefix index under `MemoryPageStore`'s exclusive lockfile.
    pub fn save_to_store(&self, store: &MemoryPageStore) -> Result<PathBuf> {
        let _dir_guard = DirWriteGuard::enter(store);
        let _lock = store.acquire_page_store_lock()?;
        self.save_to_store_locked(store)
    }

    /// Load the prefix index from `MemoryPageStore` under its exclusive lockfile (or lock-free
    /// on read-only mounts where opening `_mindfall_pages.lock` returns `PermissionDenied` /
    /// `ReadOnlyFilesystem`, relying on atomic rename durability).
    ///
    /// Returns an empty index if the file has not yet been created; fails closed on
    /// corruption, unsupported version, or invalid `page_ref` entries.
    pub fn load_from_store(store: &MemoryPageStore) -> Result<Self> {
        let _lock = store.acquire_page_store_lock_or_readonly()?;
        Self::load_from_store_locked(store)
    }

    fn save_to_store_locked(&self, store: &MemoryPageStore) -> Result<PathBuf> {
        let snap = self.snapshot_for_persist();
        let (path, _len, _rev) = Self::persist_snapshot_locked(
            &snap,
            store,
            true,
            MAX_PREFIX_INDEX_BYTES,
            MAX_PREFIX_INDEX_TOMBSTONES,
        )?;
        Ok(path)
    }

    fn load_state_from_store_locked(store: &MemoryPageStore) -> Result<LoadedPrefixDiskState> {
        let target = store.root().join(PREFIX_KV_INDEX_FILENAME);
        let wal_target = store.root().join(PREFIX_KV_INDEX_WAL_FILENAME);
        let bytes = read_bounded_file(&target, MAX_PREFIX_INDEX_BYTES)?;
        let ckpt_len = bytes.len() as u64;
        let ckpt_xxh3 = xxh3_64(&bytes);
        let mut state: PrefixKvCacheIndexState = serde_json::from_slice(&bytes)?;
        if state.version != PREFIX_KV_INDEX_VERSION {
            return Err(MindfallError::Validation(format!(
                "unsupported PrefixKvCacheIndex version {} (expected {PREFIX_KV_INDEX_VERSION})",
                state.version
            )));
        }
        for (k, entry) in state.entries.iter() {
            if k != &entry.prefix_key {
                return Err(MindfallError::Validation(format!(
                    "PrefixKvCacheIndex key mismatch: map key '{k}' != entry '{}'",
                    entry.prefix_key
                )));
            }
            validate_positive_tenant_id(entry.tenant_id)?;
            validate_safe_ref(&entry.page_ref)?;
        }
        let ckpt_rev = state.disk_revision;
        let mut wal_len = 0u64;
        let mut wal_records = 0usize;
        let mut wal_valid_end = 0u64;
        let mut had_torn_tail = false;
        let mut has_superseded_records = false;
        if wal_target.exists() {
            let wal_bytes = read_bounded_file(&wal_target, MAX_PREFIX_INDEX_BYTES)?;
            wal_len = wal_bytes.len() as u64;
            let applied =
                parse_and_apply_prefix_wal_bytes(&wal_bytes, ckpt_rev, ckpt_xxh3, &mut state)?;
            wal_valid_end = applied.valid_end_offset;
            had_torn_tail = applied.had_torn_tail;
            has_superseded_records = applied.has_superseded_records;
            wal_records = applied.applied_records;
            if wal_records > 0 {
                // Enforce the same MAX_PREFIX_INDEX_BYTES bound on the reconstructed live
                // checkpoint state so two <= 64 MiB files cannot reconstruct an unpersistable
                // > 64 MiB index on load.
                let live_upper = PREFIX_STATE_HEADER_UPPER_BYTES
                    .saturating_add(state.entries.json_bytes())
                    .saturating_add(tombstones_map_json_bytes(
                        &state.revoked_prefix_keys,
                        &state.revoked_memories,
                    ));
                if live_upper > MAX_PREFIX_INDEX_BYTES as u64 {
                    let exact_len = json_serialized_len(&state);
                    if exact_len > MAX_PREFIX_INDEX_BYTES {
                        return Err(MindfallError::Validation(format!(
                            "reconstructed PrefixKvCacheIndex ({exact_len} bytes) exceeds limit {MAX_PREFIX_INDEX_BYTES} bytes"
                        )));
                    }
                }
            }
        }
        Ok(LoadedPrefixDiskState {
            state,
            ckpt_disk_revision: ckpt_rev,
            ckpt_xxh3,
            ckpt_len,
            wal_len,
            wal_records,
            _wal_valid_end: wal_valid_end,
            had_torn_tail,
            has_superseded_records,
        })
    }

    fn load_from_store_locked(store: &MemoryPageStore) -> Result<Self> {
        let target = store.root().join(PREFIX_KV_INDEX_FILENAME);
        let wal_target = store.root().join(PREFIX_KV_INDEX_WAL_FILENAME);
        if !target.exists() {
            if wal_target.exists() {
                return Err(MindfallError::Validation(
                    "PrefixKvCacheIndex WAL exists without base checkpoint file".into(),
                ));
            }
            let mut empty = Self::new();
            empty.origin_store_root = Some(store.canonical_root().to_path_buf());
            return Ok(empty);
        }
        #[cfg(unix)]
        let before_ckpt = file_identity_and_len(&target);
        #[cfg(unix)]
        let before_wal = file_identity_and_len(&wal_target);
        let loaded = Self::load_state_from_store_locked(store)?;
        let mut state = loaded.state;
        #[cfg(unix)]
        if !loaded.had_torn_tail && !loaded.has_superseded_records {
            if let Some((ckpt_id, ckpt_len)) = before_ckpt {
                if file_identity_and_len(&target) == before_ckpt
                    && file_identity_and_len(&wal_target) == before_wal
                {
                    let wal_id = before_wal.map(|(id, _)| id);
                    let wal_len = before_wal.map_or(0, |(_, len)| len);
                    let max_tomb = max_tombstone_rev_of(&state);
                    let lw = state.last_writer_id;
                    let max_foreign_tomb = state
                        .revoked_prefix_keys
                        .values()
                        .chain(state.revoked_memories.values())
                        .filter(|t| lw == 0 || t.writer_id != lw)
                        .map(|t| t.disk_revision)
                        .max()
                        .unwrap_or(0);
                    let foreign_horizon_rev = if state.tombstone_horizon_disk_revision > 0
                        && (lw == 0 || state.tombstone_horizon_writer_id != lw)
                    {
                        state.tombstone_horizon_disk_revision
                    } else {
                        0
                    };
                    let all_from_lw = lw != 0
                        && (state.tombstone_horizon_disk_revision == 0
                            || state.tombstone_horizon_writer_id == lw)
                        && state
                            .revoked_prefix_keys
                            .values()
                            .chain(state.revoked_memories.values())
                            .all(|t| t.writer_id == lw);
                    let tombstone_count = state
                        .revoked_prefix_keys
                        .len()
                        .saturating_add(state.revoked_memories.len());
                    let tombstones_json_bytes = tombstones_map_json_bytes(
                        &state.revoked_prefix_keys,
                        &state.revoked_memories,
                    );
                    if let Ok(mut guard) = store.prefix_index_cache.lock() {
                        let already_matches = guard.as_ref().is_some_and(|c| {
                            c.ckpt_identity == ckpt_id
                                && c.ckpt_len == ckpt_len
                                && c.wal_identity == wal_id
                                && c.wal_len == wal_len
                        });
                        if !already_matches
                            && guard.as_ref().is_none_or(|c| c.in_flight_wal.is_none())
                        {
                            *guard = Some(PrefixIndexDiskCache {
                                ckpt_identity: ckpt_id,
                                ckpt_len,
                                ckpt_disk_revision: loaded.ckpt_disk_revision,
                                ckpt_xxh3: loaded.ckpt_xxh3,
                                wal_identity: wal_id,
                                wal_len,
                                wal_records: loaded.wal_records,
                                tombstone_count,
                                tombstones_json_bytes,
                                merged_disk_entries_json_bytes: state.entries.json_bytes(),
                                disk_revision: state.disk_revision,
                                last_writer_id: lw,
                                last_writer_generation: state.last_writer_generation,
                                last_writer_seq: state.seq,
                                max_tombstone_rev: max_tomb,
                                tombstone_horizon_rev: state.tombstone_horizon_disk_revision,
                                max_foreign_tombstone_rev: max_foreign_tomb,
                                foreign_horizon_rev,
                                has_external_merged_entries: true,
                                tombstones_only_from_writer: all_from_lw.then_some(lw),
                                in_flight_wal: None,
                            });
                        }
                    }
                }
            }
        }
        let base_disk_revision = state.disk_revision;
        let loaded_seq = state.seq;
        state.entries.set_all_observed_disk_rev(base_disk_revision);
        Ok(Self {
            state,
            persist_generation: 0,
            writer_id: next_prefix_writer_id(),
            origin_store_root: Some(store.canonical_root().to_path_buf()),
            base_disk_revision: Arc::new(AtomicU64::new(base_disk_revision)),
            reconciled_disk_revision: base_disk_revision,
            loaded_disk_revision: Some(base_disk_revision),
            last_persisted_gen_by_store: Arc::new(Mutex::new(HashMap::new())),
            last_persisted_seq_by_store: Arc::new(Mutex::new(HashMap::new())),
            local_revoked_prefix_keys: BTreeMap::new(),
            local_revoked_memories: BTreeMap::new(),
            local_revocations_pruned_gen: 0,
            recent_touched_keys: VecDeque::new(),
            recent_touched_floor_gen: 0,
            recent_hit_keys: HashMap::new(),
            recent_hit_floor_seq: loaded_seq,
        })
    }
}

/// Load a `MemoryPageStore`'s persisted `PrefixKvCacheIndex`, invalidate every entry
/// referencing any memory ID in `mutated_memory_ids` for `tenant_id`, durably record
/// memory-invalidation tombstones + bumped `disk_revision` so concurrent off-lock persist
/// writers cannot resurrect evicted entries, and return the total number of evicted entries.
///
/// Holds a single exclusive page-store lock across load, invalidate, and atomic save
/// so concurrent syncs cannot resurrect evicted entries (Codex R15 P1-03).
pub fn invalidate_sync_report_kv_cache(
    store: &MemoryPageStore,
    tenant_id: i64,
    mutated_memory_ids: &[i64],
) -> Result<usize> {
    validate_positive_tenant_id(tenant_id)?;
    if mutated_memory_ids.is_empty() {
        return Ok(0);
    }
    let _dir_guard = DirWriteGuard::enter(store);
    let _lock = store.acquire_page_store_lock()?;
    let mut idx = PrefixKvCacheIndex::load_from_store_locked(store)?;
    let mut evicted = 0usize;
    for &mid in mutated_memory_ids {
        evicted += idx.invalidate_memory_revision(tenant_id, mid, None);
        idx.record_memory_invalidation_tombstone(tenant_id, mid);
    }
    idx.save_to_store_locked(store)?;
    Ok(evicted)
}

/// Reconcile all pending transactional `kv_invalidation_outbox` receipts for `tenant_id`
/// against `page_store`'s persisted `PrefixKvCacheIndex`, acknowledging receipts ONLY
/// after durable cache invalidation succeeds (Codex R15 P1-04).
pub fn reconcile_store_kv_cache_invalidations(
    store: &crate::store::MindfallStore,
    page_store: &MemoryPageStore,
    tenant_id: i64,
) -> Result<(usize, usize)> {
    validate_positive_tenant_id(tenant_id)?;
    let pending = store.pending_kv_invalidation_receipts(tenant_id)?;
    if pending.is_empty() {
        return Ok((0, 0));
    }
    let outbox_ids: Vec<i64> = pending.iter().map(|&(oid, _)| oid).collect();
    let memory_ids: Vec<i64> = pending.iter().map(|&(_, mid)| mid).collect();
    let evicted = invalidate_sync_report_kv_cache(page_store, tenant_id, &memory_ids)?;
    let _ = page_store.mark_composite_pages_stale_for_memories(&memory_ids)?;
    store.ack_kv_invalidation_receipts(&outbox_ids)?;
    Ok((outbox_ids.len(), evicted))
}

static NEXT_KV_SESSION_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Provenance entry for one source memory page within a `PreparedKvPage`
/// Sealed capture-contract identity bound to every `PreparedKvPage`.
/// Composition requires identical capture contracts across all constituent pages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvCaptureContract {
    pub model_fingerprint: String,
    pub tokenizer_fingerprint: String,
    pub adapter_fingerprint: Option<String>,
    pub position_contract: String,
    pub family: Option<String>,
    pub separator: Option<String>,
    pub system_prompt_sha256: Option<String>,
    pub enable_thinking: Option<bool>,
}

impl KvCaptureContract {
    pub fn from_manifest(manifest: &MemoryPageManifest) -> Self {
        Self {
            model_fingerprint: manifest.model_fingerprint.clone(),
            tokenizer_fingerprint: manifest.tokenizer_fingerprint.clone(),
            adapter_fingerprint: manifest.adapter_fingerprint.clone(),
            position_contract: manifest.position_contract.clone(),
            family: manifest.family.clone(),
            separator: manifest.separator.clone(),
            system_prompt_sha256: manifest.system_prompt_sha256.clone(),
            enable_thinking: manifest.enable_thinking,
        }
    }
}

/// (single-page or RoPE-rebased multi-page superpage).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedKvPageSource {
    pub page_ref: String,
    pub memory_id: i64,
    pub repo_id: i64,
    pub policy_generation: u64,
    pub valid_from_ts: i64,
    pub valid_to_ts: i64,
    pub token_start: u32,
    pub token_len: u32,
    /// Number of leading prefix tokens stripped from this source during superpage composition.
    pub stripped_prefix_tokens: u32,
}

/// Decoded, security-validated KV page ready for execution, sealed to its originating
/// `MongrelKvPageSession`, scope, policy generation, and validity window (Codex R15 P1-01).
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedKvPage {
    pub page_ref: String,
    pub prefix_key: String,
    pub cache_hit: bool,
    pub rebased: bool,
    pub decode_dequant_ms: f64,
    pub rope_rebase_ms: f64,
    pub scope: MongrelKvScope,
    pub quant_label: String,
    pub n_tokens: u32,
    pub blob_bytes: usize,
    pub layers_k_f32: Arc<Vec<Vec<f32>>>,
    pub layers_v_f32: Arc<Vec<Vec<f32>>>,
    tensors_materialized: bool,
    raw_mongrel_kv_bytes: Arc<Vec<u8>>,
    raw_mongrel_kv_sha256: String,
    cached_pos_offset: usize,
    pos_offset: usize,
    captured_token_origin: u32,
    capture_contract: KvCaptureContract,
    is_superpage: bool,
    session_id: u64,
    memory_id: i64,
    tenant_id: i64,
    repo_id: i64,
    policy_generation: u64,
    auth_generation: u64,
    valid_from_ts: i64,
    valid_to_ts: i64,
    is_mixed_v2: bool,
    sources: Vec<PreparedKvPageSource>,
    source_prefix_keys: Vec<String>,
    constituent_memory_ids: Vec<i64>,
    chunk_spans: Vec<MongrelKvChunkSpan>,
    rank0_chunk_id: Option<String>,
    chunk_layout_known: bool,
    _sealed: (),
}

impl PreparedKvPage {
    pub fn memory_id(&self) -> i64 {
        self.memory_id
    }
    pub fn sources(&self) -> &[PreparedKvPageSource] {
        &self.sources
    }
    /// Complete immutable constituent memory IDs encoded in this page (primary + all packed chunks).
    pub fn constituent_memory_ids(&self) -> &[i64] {
        &self.constituent_memory_ids
    }
    /// Whether this page (single, packed multi-chunk, or composed superpage) depends on `memory_id`.
    pub fn references_memory_id(&self, memory_id: i64) -> bool {
        self.memory_id == memory_id
            || self.sources.iter().any(|s| s.memory_id == memory_id)
            || self.constituent_memory_ids.contains(&memory_id)
    }
    pub fn chunk_spans(&self) -> &[MongrelKvChunkSpan] {
        &self.chunk_spans
    }
    pub fn rank0_chunk_id(&self) -> Option<&str> {
        self.rank0_chunk_id.as_deref()
    }
    pub fn chunk_layout_known(&self) -> bool {
        self.chunk_layout_known
    }
    /// Resolve effective `[mem:<id>]` chunk token spans for active attention sculpting.
    /// Fails closed when the page's chunk token layout is unknown (for example raw `.lat`
    /// pages or multi-chunk `[mem:<id>]` payloads without explicit `chunk_spans` or
    /// `byte_token_map`) so sculpting never silently treats an entire packed page as one chunk.
    pub fn resolved_chunk_spans_for_sculpt(&self) -> Result<Vec<MongrelKvChunkSpan>> {
        if !self.chunk_layout_known {
            return Err(MindfallError::Validation(format!(
                "KV page {} has unknown chunk token layout; explicit chunk_spans or manifest byte_token_map are required when kv_attn_sculpt is active",
                self.page_ref
            )));
        }
        self.resolved_chunk_spans()
    }
    /// Resolve effective `[mem:<id>]` chunk token spans for this page.
    /// Uses explicit `chunk_spans` when populated; otherwise derives spans from `sources()`.
    pub fn resolved_chunk_spans(&self) -> Result<Vec<MongrelKvChunkSpan>> {
        if !self.chunk_spans.is_empty() {
            validate_mongrel_kv_chunk_spans(&self.chunk_spans, self.n_tokens)?;
            return Ok(self.chunk_spans.clone());
        }
        let mut out = Vec::with_capacity(self.sources.len());
        for src in &self.sources {
            if src.memory_id < 0 {
                return Err(MindfallError::Validation(format!(
                    "KV page {} source has negative memory_id={}",
                    self.page_ref, src.memory_id
                )));
            }
            let end = src.token_start.checked_add(src.token_len).ok_or_else(|| {
                MindfallError::Validation("KV page source token span overflow".into())
            })?;
            out.push(MongrelKvChunkSpan {
                id: src.memory_id.to_string(),
                start: src.token_start,
                end,
            });
        }
        validate_mongrel_kv_chunk_spans(&out, self.n_tokens)?;
        Ok(out)
    }
    /// Resolve effective retrieval rank-0 chunk ID for this page.
    pub fn resolved_rank0_id(&self) -> Option<String> {
        if let Some(ref r0) = self.rank0_chunk_id {
            return Some(r0.clone());
        }
        if self.chunk_spans.len() == 1 {
            return Some(self.chunk_spans[0].id.clone());
        }
        if self.chunk_spans.is_empty() && self.memory_id >= 0 {
            return Some(self.memory_id.to_string());
        }
        None
    }
    /// Return the `[start, end)` token span of the resolved rank-0 chunk, if any.
    pub fn rank0_span(&self) -> Option<(u32, u32)> {
        let r0 = self.resolved_rank0_id()?;
        let spans = self.resolved_chunk_spans().ok()?;
        spans
            .into_iter()
            .find(|s| s.id == r0)
            .map(|s| (s.start, s.end))
    }
    /// Attach validated explicit chunk spans and optional rank-0 ID to this sealed page.
    ///
    /// P1-2: Never expands `constituent_memory_ids` beyond the sealed authoritative dependency
    /// set recorded at cache admission (introducing previously unknown constituents requires a
    /// fresh page publication and cache key). Also maintains `chunk_layout_known` fail-closed
    /// when spans are cleared or omit known constituents (P2-1).
    pub fn with_chunk_spans(
        mut self,
        chunk_spans: Vec<MongrelKvChunkSpan>,
        rank0_chunk_id: Option<String>,
    ) -> Result<Self> {
        validate_mongrel_kv_chunk_spans(&chunk_spans, self.n_tokens)?;
        if let Some(ref r0) = rank0_chunk_id {
            validate_mongrel_kv_chunk_id(r0)?;
            if !chunk_spans.is_empty() && !chunk_spans.iter().any(|s| s.id == *r0) {
                return Err(MindfallError::Validation(format!(
                    "rank0_chunk_id '{r0}' is not present in chunk_spans"
                )));
            }
        }
        let mut span_ids = HashSet::with_capacity(chunk_spans.len());
        for sp in &chunk_spans {
            let cid = sp.id.parse::<i64>().map_err(|_| {
                MindfallError::Authorization(format!(
                    "KV page {} chunk span id '{}' is not a valid positive 64-bit memory ID",
                    self.page_ref, sp.id
                ))
            })?;
            if cid <= 0 {
                return Err(MindfallError::Authorization(format!(
                    "KV page {} chunk span id '{}' must be a positive memory ID",
                    self.page_ref, sp.id
                )));
            }
            if !self.constituent_memory_ids.contains(&cid) {
                return Err(MindfallError::Authorization(format!(
                    "KV page {} chunk span id '{cid}' is not in the sealed constituent set {:?}",
                    self.page_ref, self.constituent_memory_ids
                )));
            }
            span_ids.insert(cid);
        }
        if chunk_spans.is_empty() {
            // Clearing explicit spans on a multi-constituent page makes the token layout unknown.
            self.chunk_layout_known =
                self.constituent_memory_ids.len() <= 1 && self.sources.len() <= 1;
        } else {
            let all_covered = self
                .constituent_memory_ids
                .iter()
                .all(|cid| span_ids.contains(cid));
            self.chunk_layout_known = all_covered;
        }
        self.chunk_spans = chunk_spans;
        self.rank0_chunk_id = rank0_chunk_id;
        Ok(self)
    }
    /// Override the retrieval rank-0 chunk ID after verifying it matches this page's spans.
    pub fn with_rank0_chunk_id(mut self, rank0_chunk_id: Option<String>) -> Result<Self> {
        if let Some(ref r0) = rank0_chunk_id {
            validate_mongrel_kv_chunk_id(r0)?;
            let spans = self.resolved_chunk_spans()?;
            if !spans.iter().any(|s| s.id == *r0) {
                return Err(MindfallError::Validation(format!(
                    "rank0_chunk_id '{r0}' is not present in page chunk spans"
                )));
            }
        }
        self.rank0_chunk_id = rank0_chunk_id;
        Ok(self)
    }
    pub fn tenant_id(&self) -> i64 {
        self.tenant_id
    }
    pub fn repo_id(&self) -> i64 {
        self.repo_id
    }
    pub fn policy_generation(&self) -> u64 {
        self.policy_generation
    }
    pub fn valid_from_ts(&self) -> i64 {
        self.valid_from_ts
    }
    pub fn valid_to_ts(&self) -> i64 {
        self.valid_to_ts
    }
    pub fn is_mixed_v2(&self) -> bool {
        self.is_mixed_v2
    }
    pub fn raw_mongrel_kv_bytes(&self) -> &[u8] {
        self.raw_mongrel_kv_bytes.as_slice()
    }
    pub fn raw_mongrel_kv_bytes_arc(&self) -> Arc<Vec<u8>> {
        Arc::clone(&self.raw_mongrel_kv_bytes)
    }
    pub fn raw_mongrel_kv_sha256(&self) -> &str {
        &self.raw_mongrel_kv_sha256
    }
    pub fn cached_pos_offset(&self) -> usize {
        self.cached_pos_offset
    }
    pub fn pos_offset(&self) -> usize {
        self.pos_offset
    }
    /// Original capture position (`P_i`) of retained token 0 inside its source capture sequence.
    pub fn captured_token_origin(&self) -> u32 {
        self.captured_token_origin
    }
    /// Sealed capture-contract identity (model/tokenizer/adapter/position/template).
    pub fn capture_contract(&self) -> &KvCaptureContract {
        &self.capture_contract
    }
    pub fn is_superpage(&self) -> bool {
        self.is_superpage
    }
    /// Whether `layers_k_f32`/`layers_v_f32` have been eagerly decoded into FP32 tensors.
    /// `false` for wire-only prepared pages (`PagePrepareMode::WireOnly`) that keep Rust RSS
    /// bounded to the compressed wire payload.
    pub fn tensors_materialized(&self) -> bool {
        self.tensors_materialized
    }
    /// Return FP32 `(layers_k, layers_v)` tensors, lazily dequantizing from the verified wire
    /// payload on demand when prepared in `PagePrepareMode::WireOnly`.
    #[allow(clippy::type_complexity)]
    pub fn materialize_f32(&self) -> Result<(Arc<Vec<Vec<f32>>>, Arc<Vec<Vec<f32>>>)> {
        if self.tensors_materialized {
            return Ok((
                Arc::clone(&self.layers_k_f32),
                Arc::clone(&self.layers_v_f32),
            ));
        }
        if self.cached_pos_offset != self.pos_offset {
            return Err(MindfallError::Validation(format!(
                "KV page {} wire-only handle has nonzero position delta ({} -> {})",
                self.page_ref, self.cached_pos_offset, self.pos_offset
            )));
        }
        let (meta_dec, (layers_k_f32, layers_v_f32)) =
            dequantize_mongrel_kv_bytes_to_f32(&self.raw_mongrel_kv_bytes)?;
        if meta_dec.n_tokens != self.n_tokens || meta_dec.scope != self.scope {
            return Err(MindfallError::Validation(format!(
                "KV page {} lazy materialization metadata mismatch",
                self.page_ref
            )));
        }
        if layers_k_f32
            .iter()
            .chain(layers_v_f32.iter())
            .any(|layer| layer.iter().any(|v| !v.is_finite()))
        {
            return Err(MindfallError::Validation(format!(
                "KV page {} contains non-finite FP32 tensor values",
                self.page_ref
            )));
        }
        Ok((Arc::new(layers_k_f32), Arc::new(layers_v_f32)))
    }
}

/// Tensor materialization policy for `MongrelKvPageSession::prepare_page_with_mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PagePrepareMode {
    /// Decode & dequantize all layers to FP32 immediately (required when RoPE-rebasing a single page).
    #[default]
    EagerF32,
    /// Validate wire framing + FP16/BF16 finiteness in-place with zero FP32 tensor allocation
    /// (~85% lower Rust RSS for single-page wire injection). Tensors materialize lazily on demand
    /// (via `PreparedKvPage::materialize_f32` or an `EagerF32` cache upgrade).
    WireOnly,
}

/// Default decoded FP32 tensor cache budget inside `MongrelKvPageSession` (256 MiB).
/// Sized to retain a full 4,120-token `fa_5_11_17_23` page in every precision (150.9–163.0 MiB)
/// with headroom for metadata and working-set transitions.
pub const DEFAULT_DECODED_CACHE_BYTES: usize = 256 * 1024 * 1024;

/// Cache verification policy for `MongrelKvPageSession::prepare_page`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CacheVerificationMode {
    /// Re-read `.raw`/`.lat` and recompute SHA-256 on every call (strictest default).
    #[default]
    StrictDiskHash,
    /// Opt-in fast path for warm hits: still validates manifest authorization (and HMAC
    /// when configured) plus `(size, mtime_ns)` of both `.raw` and `.lat` against the
    /// pinned entry, avoiding repeated multi-megabyte disk reads/SHA-256. Falls back
    /// transparently to `StrictDiskHash` on any mismatch.
    SessionPinnedTrusted,
}

fn file_size_and_mtime_ns(path: &Path) -> Option<(u64, i128)> {
    let md = fs::metadata(path).ok()?;
    let mtime = md
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?;
    Some((md.len(), mtime.as_nanos() as i128))
}

#[derive(Debug, Clone, PartialEq)]
struct CachedDecodedKv {
    ws_key: String,
    page_ref: String,
    checksum: String,
    raw_len: u64,
    raw_mtime_ns: i128,
    lat_len: u64,
    lat_mtime_ns: i128,
    cached_pos_offset: usize,
    target_pos_offset: usize,
    scope: MongrelKvScope,
    quant_label: String,
    format_version: Option<u16>,
    layer_quants: Option<Vec<(u16, KvQuantKind)>>,
    meta: MongrelKvMetadata,
    memory_id: i64,
    tenant_id: i64,
    repo_id: i64,
    policy_generation: u64,
    valid_from_ts: i64,
    valid_to_ts: i64,
    n_tokens: u32,
    blob_bytes: usize,
    decoded_bytes: usize,
    lru_seq: u64,
    layers_k_f32: Arc<Vec<Vec<f32>>>,
    layers_v_f32: Arc<Vec<Vec<f32>>>,
    tensors_materialized: bool,
    raw_mongrel_kv_bytes: Arc<Vec<u8>>,
    raw_mongrel_kv_sha256: String,
    captured_token_origin: u32,
    capture_contract: KvCaptureContract,
    manifest_chunk_spans: Vec<MongrelKvChunkSpan>,
    manifest_constituent_memory_ids: Vec<i64>,
    byte_token_map: Vec<(usize, usize)>,
    manifest_chunk_layout_unknown: bool,
    constituent_memory_ids: Vec<i64>,
    chunk_spans: Vec<MongrelKvChunkSpan>,
    rank0_chunk_id: Option<String>,
    chunk_layout_known: bool,
}

impl CachedDecodedKv {
    fn matches_manifest_span_metadata(&self, manifest: &MemoryPageManifest) -> bool {
        self.captured_token_origin == manifest.captured_token_origin.unwrap_or(0)
            && self.capture_contract == KvCaptureContract::from_manifest(manifest)
            && self.manifest_chunk_spans == manifest.chunk_spans
            && self.manifest_constituent_memory_ids == manifest.constituent_memory_ids
            && self.rank0_chunk_id == manifest.rank0_chunk_id
            && self.byte_token_map == manifest.byte_token_map
            && self.manifest_chunk_layout_unknown == manifest.chunk_layout_unknown
    }

    fn estimate_bytes(layers_k: &[Vec<f32>], layers_v: &[Vec<f32>], raw_bytes_len: usize) -> usize {
        let k_el: usize = layers_k.iter().map(Vec::len).sum();
        let v_el: usize = layers_v.iter().map(Vec::len).sum();
        k_el.saturating_add(v_el)
            .saturating_mul(std::mem::size_of::<f32>())
            .saturating_add(raw_bytes_len)
    }
}

/// Strict authorization scope verified on transactional hybrid-state branch fork, close,
/// and bookmark restore (`#557`, `arXiv:2612.12493`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchAuthScope {
    pub tenant_id: i64,
    pub repo_id: i64,
    pub session_id: u64,
    pub policy_generation: u64,
    pub snapshot_epoch: u64,
}

/// Canonical provenance tag emitted by `Stage0MaskedBranchSummary::from_stage0_masker`.
pub const STAGE0_BRANCH_MASKER_PROVENANCE: &str = "stage0_deterministic_v1";
/// Maximum character length allowed for a Stage-0 masked branch summary ingested into main state.
pub const MAX_STAGE0_BRANCH_SUMMARY_CHARS: usize = 4096;

/// Explicit restoration semantics of a `BranchCheckpointHandle` (`P1-02`).
///
/// `MetadataBookmarkOnly` makes explicit that `HybridBranchManager` coordinates working-set
/// pinning, strict authorization-scope binding, and Stage-0 masked summary handoff ONLY;
/// physical backend KV/SSM/conv tensor capture and restoration must be performed and verified
/// by an integrated backend transport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BranchRestoreMode {
    #[default]
    MetadataBookmarkOnly,
}

/// Compact Stage-0 masked summary metadata produced on branch close so bulky raw tool/branch
/// observations are archived off-state and NEVER pollute main-thread Mamba-2 SSM / GDN
/// recurrent matrices (`#542`, `#557`, `P1-02`).
///
/// Construct via `Stage0MaskedBranchSummary::from_stage0_masker(...)` so size limits, control-char
/// scrubbing, and SHA-256 raw-observation provenance are enforced fail-closed before close/rewind.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stage0MaskedBranchSummary {
    pub branch_id: u64,
    pub summary_text: String,
    pub masked_observation_refs: Vec<String>,
    pub omitted_raw_bytes: usize,
    pub masked_before_main_ingest: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub masker_provenance: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_input_sha256: Option<String>,
}

impl Stage0MaskedBranchSummary {
    /// Deterministic Stage-0 masker constructor (`P1-02`): validates observation references,
    /// computes `omitted_raw_bytes` and `raw_input_sha256` across all raw off-state observations,
    /// scrubs control characters, enforces `max_summary_chars <= MAX_STAGE0_BRANCH_SUMMARY_CHARS`,
    /// and stamps `STAGE0_BRANCH_MASKER_PROVENANCE`.
    pub fn from_stage0_masker(
        branch_id: u64,
        raw_observations: &[(&str, &str)],
        summary_text: impl Into<String>,
        max_summary_chars: usize,
    ) -> Result<Self> {
        if max_summary_chars == 0 || max_summary_chars > MAX_STAGE0_BRANCH_SUMMARY_CHARS {
            return Err(MindfallError::Validation(format!(
                "Stage-0 masker max_summary_chars ({max_summary_chars}) must be in 1..={MAX_STAGE0_BRANCH_SUMMARY_CHARS}"
            )));
        }
        let raw_summary = summary_text.into();
        let cleaned: String = raw_summary
            .chars()
            .filter(|c| !c.is_control() || *c == '\n' || *c == '\t')
            .collect();
        let trimmed = cleaned.trim();
        if trimmed.is_empty() {
            return Err(MindfallError::Validation(
                "Stage-0 masked branch summary_text must be non-empty".into(),
            ));
        }
        let bounded_summary: String = trimmed.chars().take(max_summary_chars).collect();

        let mut hasher = Sha256::new();
        hasher.update(branch_id.to_le_bytes());
        let mut refs = Vec::with_capacity(raw_observations.len());
        let mut omitted_raw_bytes = 0usize;
        for &(obs_ref, raw_body) in raw_observations {
            let trimmed_ref = obs_ref.trim();
            if trimmed_ref.is_empty() {
                return Err(MindfallError::Validation(
                    "Stage-0 masked observation ref must be non-empty".into(),
                ));
            }
            validate_safe_ref(trimmed_ref)?;
            refs.push(trimmed_ref.to_string());
            omitted_raw_bytes = omitted_raw_bytes.saturating_add(raw_body.len());
            hasher.update((trimmed_ref.len() as u64).to_le_bytes());
            hasher.update(trimmed_ref.as_bytes());
            hasher.update((raw_body.len() as u64).to_le_bytes());
            hasher.update(raw_body.as_bytes());
        }
        let digest = digest_to_hex(&hasher.finalize());
        Ok(Self {
            branch_id,
            summary_text: bounded_summary,
            masked_observation_refs: refs,
            omitted_raw_bytes,
            masked_before_main_ingest: true,
            masker_provenance: Some(STAGE0_BRANCH_MASKER_PROVENANCE.to_string()),
            raw_input_sha256: Some(digest),
        })
    }

    /// Fail-closed validation verifying branch binding, Stage-0 masker provenance,
    /// raw-observation SHA-256 digest, and bounded summary length.
    pub fn validate_stage0_masking(&self, expected_branch_id: u64) -> Result<()> {
        if self.branch_id != expected_branch_id {
            return Err(MindfallError::Validation(format!(
                "Stage-0 summary branch_id {} != closed branch {expected_branch_id}",
                self.branch_id
            )));
        }
        if !self.masked_before_main_ingest {
            return Err(MindfallError::Validation(
                "branch close requires Stage-0 observation masking BEFORE main-thread state ingestion"
                    .into(),
            ));
        }
        if self.masker_provenance.as_deref() != Some(STAGE0_BRANCH_MASKER_PROVENANCE) {
            return Err(MindfallError::Validation(format!(
                "Stage-0 summary missing required masker_provenance '{STAGE0_BRANCH_MASKER_PROVENANCE}' (construct via Stage0MaskedBranchSummary::from_stage0_masker)"
            )));
        }
        let Some(ref raw_sha) = self.raw_input_sha256 else {
            return Err(MindfallError::Validation(
                "Stage-0 summary missing required raw_input_sha256 provenance digest".into(),
            ));
        };
        if raw_sha.len() != 64 || !raw_sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(MindfallError::Validation(format!(
                "Stage-0 summary raw_input_sha256 must be 64 hex chars (got len {})",
                raw_sha.len()
            )));
        }
        if self
            .summary_text
            .chars()
            .any(|c| c.is_control() && c != '\n' && c != '\t')
        {
            return Err(MindfallError::Validation(
                "Stage-0 masked branch summary_text contains forbidden control characters".into(),
            ));
        }
        if self.summary_text.chars().count() > MAX_STAGE0_BRANCH_SUMMARY_CHARS {
            return Err(MindfallError::Validation(format!(
                "Stage-0 masked branch summary_text exceeds max {MAX_STAGE0_BRANCH_SUMMARY_CHARS} chars"
            )));
        }
        let trimmed = self.summary_text.trim();
        if trimmed.is_empty() {
            return Err(MindfallError::Validation(
                "Stage-0 masked branch summary_text must be non-empty".into(),
            ));
        }
        for obs_ref in &self.masked_observation_refs {
            let trimmed_ref = obs_ref.trim();
            if trimmed_ref.is_empty() || trimmed_ref != obs_ref {
                return Err(MindfallError::Validation(
                    "Stage-0 masked observation ref must be non-empty without surrounding whitespace"
                        .into(),
                ));
            }
            validate_safe_ref(trimmed_ref)?;
        }
        Ok(())
    }
}

/// Lifecycle state of a single-level transactional `S_main_pre` branch checkpoint handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BranchCheckpointState {
    /// Branch is active; main-thread `S_main_pre` bookmark is pinned in `WorkingSetController`.
    Active,
    /// Branch closed and rewound to `S_main_pre`; bookmark stays hot-pinned for 1 post-close
    /// turn (`remaining_hot_pin_turns = 1`) before eager unpin + cold demotion (`#542`).
    ClosedHotPinned,
    /// Post-close hot-pin expired; bookmark unpinned and demoted to cold (`hotness=0`).
    Demoted,
}

/// Single-level metadata-only `S_main_pre` hybrid-state bookmark handle (`arXiv:2612.12493`, `P1-02`).
///
/// Coordinates working-set pinning, strict `(tenant_id, repo_id, session_id, policy_generation,
/// snapshot_epoch, auth_generation)` authorization binding, and Stage-0 masked summary handoff.
/// `restore_mode` is explicitly `BranchRestoreMode::MetadataBookmarkOnly`: this handle does NOT
/// itself materialize or restore backend KV/SSM/conv tensor blobs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchCheckpointHandle {
    pub branch_id: u64,
    pub working_set_key: String,
    pub main_pre_state_ref: String,
    pub main_pre_state_sha256: String,
    pub state_bytes: usize,
    pub scope: BranchAuthScope,
    pub auth_generation: u64,
    pub state: BranchCheckpointState,
    pub remaining_hot_pin_turns: u8,
    pub stage0_summary: Option<Stage0MaskedBranchSummary>,
    #[serde(default)]
    pub restore_mode: BranchRestoreMode,
}

/// Single-level (non-nested) transactional `S_main_pre` hybrid-state branch manager.
///
/// Enforces:
/// - At most one active branch at a time (rejects nested forks fail-closed).
/// - Strict `(tenant_id, repo_id, session_id, policy_generation, snapshot_epoch, auth_generation)`
///   verification on fork, close/rewind, and bookmark restore (`#557`).
/// - Mandatory Stage-0 masking (`masked_before_main_ingest == true`) before closing/rewinding
///   so bulky raw tool outputs never enter main-thread Mamba-2 SSM / GDN recurrent state.
/// - 1-turn post-close hot-pin in `WorkingSetController`, followed by eager unpin + cold demotion
///   on `advance_turn`.
#[derive(Debug, Clone)]
pub struct HybridBranchManager {
    session_id: u64,
    next_branch_id: u64,
    active_branch: Option<BranchCheckpointHandle>,
    hot_pinned_closed: Option<BranchCheckpointHandle>,
}

impl HybridBranchManager {
    pub fn new(session_id: u64) -> Self {
        Self {
            session_id,
            next_branch_id: 1,
            active_branch: None,
            hot_pinned_closed: None,
        }
    }

    pub fn active_branch(&self) -> Option<&BranchCheckpointHandle> {
        self.active_branch.as_ref()
    }

    pub fn hot_pinned_closed(&self) -> Option<&BranchCheckpointHandle> {
        self.hot_pinned_closed.as_ref()
    }

    fn validate_sha256_hex(hex_str: &str) -> Result<()> {
        if hex_str.len() != 64 || !hex_str.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(MindfallError::Validation(format!(
                "invalid main_pre_state_sha256 (expected 64 hex chars, got len {})",
                hex_str.len()
            )));
        }
        Ok(())
    }

    fn verify_scope_exact(
        handle: &BranchCheckpointHandle,
        req_scope: &BranchAuthScope,
        current_auth_generation: u64,
        working_set: &WorkingSetController,
        require_pinned: bool,
    ) -> Result<()> {
        validate_positive_tenant_id(req_scope.tenant_id)?;
        if req_scope.tenant_id != handle.scope.tenant_id {
            return Err(MindfallError::Authorization(format!(
                "branch {} tenant {} != requested tenant {}",
                handle.branch_id, handle.scope.tenant_id, req_scope.tenant_id
            )));
        }
        if req_scope.repo_id != handle.scope.repo_id {
            return Err(MindfallError::Authorization(format!(
                "branch {} repo {} != requested repo {}",
                handle.branch_id, handle.scope.repo_id, req_scope.repo_id
            )));
        }
        if req_scope.session_id != handle.scope.session_id {
            return Err(MindfallError::Authorization(format!(
                "branch {} session {} != requested session {}",
                handle.branch_id, handle.scope.session_id, req_scope.session_id
            )));
        }
        if req_scope.policy_generation != handle.scope.policy_generation {
            return Err(MindfallError::Authorization(format!(
                "branch {} policy_generation {} != requested policy_generation {}",
                handle.branch_id, handle.scope.policy_generation, req_scope.policy_generation
            )));
        }
        if req_scope.snapshot_epoch != handle.scope.snapshot_epoch {
            return Err(MindfallError::Authorization(format!(
                "branch {} snapshot_epoch {} != requested snapshot_epoch {}",
                handle.branch_id, handle.scope.snapshot_epoch, req_scope.snapshot_epoch
            )));
        }
        if current_auth_generation != handle.auth_generation {
            return Err(MindfallError::Authorization(format!(
                "branch {} auth_generation {} revoked (active {})",
                handle.branch_id, handle.auth_generation, current_auth_generation
            )));
        }
        let ws_entry = working_set.get(&handle.working_set_key).ok_or_else(|| {
            MindfallError::Authorization(format!(
                "branch {} bookmark '{}' no longer resident in working set",
                handle.branch_id, handle.working_set_key
            ))
        })?;
        if require_pinned && ws_entry.pin_count == 0 {
            return Err(MindfallError::Authorization(format!(
                "branch {} bookmark '{}' is no longer pinned in working set",
                handle.branch_id, handle.working_set_key
            )));
        }
        Ok(())
    }

    fn release_hot_pinned_closed(
        &mut self,
        working_set: &mut WorkingSetController,
    ) -> Result<Option<String>> {
        let Some(mut closed) = self.hot_pinned_closed.take() else {
            return Ok(None);
        };
        if working_set.get(&closed.working_set_key).is_some() {
            if working_set
                .get(&closed.working_set_key)
                .is_some_and(|e| e.pin_count > 0)
            {
                let _ = working_set.unpin(&closed.working_set_key)?;
            }
            if working_set
                .get(&closed.working_set_key)
                .is_some_and(|e| e.pin_count == 0)
            {
                working_set.demote_to_cold(&closed.working_set_key)?;
            }
        }
        closed.state = BranchCheckpointState::Demoted;
        closed.remaining_hot_pin_turns = 0;
        Ok(Some(closed.working_set_key))
    }

    /// Fork a single-level transactional branch anchored at `S_main_pre`.
    /// Fails closed on nested forks, invalid scope/ref/hash, zero size, or working-set rejection.
    pub fn fork_branch(
        &mut self,
        main_pre_state_ref: impl Into<String>,
        main_pre_state_sha256: impl Into<String>,
        state_bytes: usize,
        scope: BranchAuthScope,
        current_auth_generation: u64,
        working_set: &mut WorkingSetController,
    ) -> Result<BranchCheckpointHandle> {
        if self.active_branch.is_some() {
            return Err(MindfallError::Protocol(
                "nested hybrid-state branch fork is not supported; close or abort active branch first"
                    .into(),
            ));
        }
        let tenant_u64 = validate_positive_tenant_id(scope.tenant_id)?;
        if scope.session_id != self.session_id {
            return Err(MindfallError::Authorization(format!(
                "branch fork session_id {} != active session_id {}",
                scope.session_id, self.session_id
            )));
        }
        if state_bytes == 0 {
            return Err(MindfallError::Validation(
                "branch checkpoint state_bytes must be > 0".into(),
            ));
        }
        let state_ref = main_pre_state_ref.into();
        validate_safe_ref(&state_ref)?;
        let state_sha = main_pre_state_sha256.into();
        Self::validate_sha256_hex(&state_sha)?;
        // P2-01: Strict atomic pre-check verifying `state_bytes` + 1 slot fit alongside ALL
        // OTHER pinned entries BEFORE releasing any prior `hot_pinned_closed` bookmark.
        // Only exclude `hot_pinned_closed` when releasing the manager's 1 pin will actually
        // drop its pin_count to 0 (making it evictable); if an external holder still holds a
        // pin (`pin_count > 1`), it remains pinned and non-evictable!
        let prev_becomes_evictable = self.hot_pinned_closed.as_ref().is_some_and(|h| {
            working_set
                .get(&h.working_set_key)
                .is_some_and(|e| e.pin_count <= 1)
        });
        let exclude_prev = if prev_becomes_evictable {
            self.hot_pinned_closed
                .as_ref()
                .map(|h| h.working_set_key.as_str())
        } else {
            None
        };
        let (other_pinned_bytes, other_pinned_entries) =
            working_set.pinned_usage_excluding(exclude_prev);
        let max_bytes = working_set.budget().max_bytes;
        let max_entries = working_set.budget().max_entries;
        if state_bytes > max_bytes
            || max_entries == 0
            || other_pinned_bytes.saturating_add(state_bytes) > max_bytes
            || other_pinned_entries.saturating_add(1) > max_entries
        {
            return Err(MindfallError::Protocol(format!(
                "branch checkpoint ({state_bytes} B) cannot fit alongside other pinned working-set entries ({other_pinned_bytes} B / {other_pinned_entries} entries, budget {max_bytes} B / {max_entries} entries)"
            )));
        }

        // Preserve a snapshot of any prior `hot_pinned_closed` bookmark so if `admit` fails
        // unexpectedly, we restore its pin and handle atomically.
        let prev_closed_backup = self.hot_pinned_closed.clone();
        let prev_ws_hotness_seq = prev_closed_backup.as_ref().and_then(|h| {
            working_set
                .get(&h.working_set_key)
                .map(|e| (e.pin_count > 0, e.hotness_score))
        });

        // Ensure at most one hot-pinned closed bookmark exists before admitting a new branch.
        let _ = self.release_hot_pinned_closed(working_set)?;

        let branch_id = self.next_branch_id;
        let ws_key = format!(
            "s_main_pre:{}:{}:{}:{}",
            scope.tenant_id, scope.repo_id, scope.session_id, branch_id
        );
        if let Err(err) = working_set.admit(ws_key.clone(), state_bytes, tenant_u64, 100, true) {
            if let Some(prev) = prev_closed_backup {
                if let Some((was_pinned, prev_hotness)) = prev_ws_hotness_seq {
                    if was_pinned && working_set.get(&prev.working_set_key).is_some() {
                        let _ = working_set.pin(&prev.working_set_key);
                        let _ = working_set.touch(&prev.working_set_key, prev_hotness);
                    }
                }
                self.hot_pinned_closed = Some(prev);
            }
            return Err(err);
        }
        self.next_branch_id = self.next_branch_id.saturating_add(1);

        let handle = BranchCheckpointHandle {
            branch_id,
            working_set_key: ws_key,
            main_pre_state_ref: state_ref,
            main_pre_state_sha256: state_sha,
            state_bytes,
            scope,
            auth_generation: current_auth_generation,
            state: BranchCheckpointState::Active,
            remaining_hot_pin_turns: 1,
            stage0_summary: None,
            restore_mode: BranchRestoreMode::MetadataBookmarkOnly,
        };
        self.active_branch = Some(handle.clone());
        Ok(handle)
    }

    /// Close the active branch, verify authorization scope & Stage-0 pre-ingest masking,
    /// rewind logical bookmark state to `S_main_pre`, and hold a 1-turn post-close hot-pin.
    pub fn close_and_rewind_branch(
        &mut self,
        branch_id: u64,
        req_scope: &BranchAuthScope,
        current_auth_generation: u64,
        stage0_summary: Stage0MaskedBranchSummary,
        working_set: &mut WorkingSetController,
    ) -> Result<BranchCheckpointHandle> {
        let active = self.active_branch.as_ref().ok_or_else(|| {
            MindfallError::Protocol("no active hybrid-state branch to close".into())
        })?;
        if active.branch_id != branch_id {
            return Err(MindfallError::Protocol(format!(
                "active hybrid-state branch {} != requested branch {branch_id}",
                active.branch_id
            )));
        }
        Self::verify_scope_exact(
            active,
            req_scope,
            current_auth_generation,
            working_set,
            true,
        )?;
        stage0_summary.validate_stage0_masking(branch_id)?;
        let mut handle = self.active_branch.take().ok_or_else(|| {
            MindfallError::Protocol("active hybrid-state branch disappeared".into())
        })?;
        handle.state = BranchCheckpointState::ClosedHotPinned;
        handle.remaining_hot_pin_turns = 1;
        handle.stage0_summary = Some(stage0_summary);
        let _ = working_set.touch(&handle.working_set_key, 10);
        self.hot_pinned_closed = Some(handle.clone());
        Ok(handle)
    }

    /// Re-verify authorization scope and working-set residency before restoring `S_main_pre`
    /// for either the active branch or the 1-turn post-close hot-pinned bookmark.
    pub fn restore_bookmark(
        &self,
        branch_id: u64,
        req_scope: &BranchAuthScope,
        current_auth_generation: u64,
        working_set: &WorkingSetController,
    ) -> Result<&BranchCheckpointHandle> {
        let candidate = self
            .active_branch
            .as_ref()
            .filter(|h| h.branch_id == branch_id)
            .or_else(|| {
                self.hot_pinned_closed
                    .as_ref()
                    .filter(|h| h.branch_id == branch_id)
            })
            .ok_or_else(|| {
                MindfallError::Authorization(format!(
                    "hybrid-state branch bookmark {branch_id} not found or already demoted"
                ))
            })?;
        Self::verify_scope_exact(
            candidate,
            req_scope,
            current_auth_generation,
            working_set,
            true,
        )?;
        Ok(candidate)
    }

    /// Abort and release an active branch (verifying tenant/repo/session ownership even if
    /// policy_generation, snapshot_epoch, or auth_generation has advanced).
    pub fn abort_active_branch(
        &mut self,
        branch_id: u64,
        req_scope: &BranchAuthScope,
        working_set: &mut WorkingSetController,
    ) -> Result<()> {
        validate_positive_tenant_id(req_scope.tenant_id)?;
        let active = self.active_branch.as_ref().ok_or_else(|| {
            MindfallError::Protocol("no active hybrid-state branch to abort".into())
        })?;
        if active.branch_id != branch_id {
            return Err(MindfallError::Protocol(format!(
                "active hybrid-state branch {} != requested branch {branch_id}",
                active.branch_id
            )));
        }
        if req_scope.tenant_id != active.scope.tenant_id
            || req_scope.repo_id != active.scope.repo_id
            || req_scope.session_id != active.scope.session_id
        {
            return Err(MindfallError::Authorization(format!(
                "unauthorized abort for hybrid-state branch {branch_id}"
            )));
        }
        let handle = self.active_branch.take().ok_or_else(|| {
            MindfallError::Protocol("active hybrid-state branch disappeared".into())
        })?;
        if working_set
            .get(&handle.working_set_key)
            .is_some_and(|e| e.pin_count > 0)
        {
            let _ = working_set.unpin(&handle.working_set_key)?;
        }
        if working_set
            .get(&handle.working_set_key)
            .is_some_and(|e| e.pin_count == 0)
        {
            let _ = working_set.remove(&handle.working_set_key, "branch_abort")?;
        }
        Ok(())
    }

    /// Advance turn counter: decrements 1-turn post-close hot-pin and eagerly unpins +
    /// cold-demotes expired closed bookmarks (`arXiv:2612.12493`).
    pub fn advance_turn(&mut self, working_set: &mut WorkingSetController) -> Result<Vec<String>> {
        let mut demoted = Vec::new();
        if let Some(ref mut closed) = self.hot_pinned_closed {
            if closed.remaining_hot_pin_turns > 1 {
                closed.remaining_hot_pin_turns -= 1;
            } else if let Some(key) = self.release_hot_pinned_closed(working_set)? {
                demoted.push(key);
            }
        }
        Ok(demoted)
    }

    fn revoke_handle_from_working_set(
        handle: &BranchCheckpointHandle,
        reason: &str,
        working_set: &mut WorkingSetController,
    ) -> Result<()> {
        if working_set
            .get(&handle.working_set_key)
            .is_some_and(|e| e.pin_count > 0)
        {
            let _ = working_set.unpin(&handle.working_set_key)?;
        }
        if working_set
            .get(&handle.working_set_key)
            .is_some_and(|e| e.pin_count == 0)
        {
            let _ = working_set.remove(&handle.working_set_key, reason)?;
        }
        Ok(())
    }

    /// Revoke any active or post-close hot-pinned branch bookmarks bound to `(tenant_id, repo_id)`
    /// (`P1-01`). Releases the manager's working-set pin and removes unpinned entries immediately.
    pub fn revoke_branches_for_repo(
        &mut self,
        tenant_id: i64,
        repo_id: i64,
        working_set: &mut WorkingSetController,
    ) -> Result<usize> {
        let mut revoked = 0usize;
        if self
            .active_branch
            .as_ref()
            .is_some_and(|h| h.scope.tenant_id == tenant_id && h.scope.repo_id == repo_id)
        {
            if let Some(h) = self.active_branch.take() {
                Self::revoke_handle_from_working_set(&h, "branch_repo_invalidation", working_set)?;
                revoked += 1;
            }
        }
        if self
            .hot_pinned_closed
            .as_ref()
            .is_some_and(|h| h.scope.tenant_id == tenant_id && h.scope.repo_id == repo_id)
        {
            if let Some(h) = self.hot_pinned_closed.take() {
                Self::revoke_handle_from_working_set(&h, "branch_repo_invalidation", working_set)?;
                revoked += 1;
            }
        }
        Ok(revoked)
    }

    /// Revoke any active or post-close hot-pinned branch bookmarks for `tenant_id` whose
    /// `policy_generation < min_policy_gen` (`P1-01`).
    pub fn revoke_branches_below_policy_gen(
        &mut self,
        tenant_id: i64,
        min_policy_gen: u64,
        working_set: &mut WorkingSetController,
    ) -> Result<usize> {
        let mut revoked = 0usize;
        if self.active_branch.as_ref().is_some_and(|h| {
            h.scope.tenant_id == tenant_id && h.scope.policy_generation < min_policy_gen
        }) {
            if let Some(h) = self.active_branch.take() {
                Self::revoke_handle_from_working_set(
                    &h,
                    "branch_policy_invalidation",
                    working_set,
                )?;
                revoked += 1;
            }
        }
        if self.hot_pinned_closed.as_ref().is_some_and(|h| {
            h.scope.tenant_id == tenant_id && h.scope.policy_generation < min_policy_gen
        }) {
            if let Some(h) = self.hot_pinned_closed.take() {
                Self::revoke_handle_from_working_set(
                    &h,
                    "branch_policy_invalidation",
                    working_set,
                )?;
                revoked += 1;
            }
        }
        Ok(revoked)
    }
}

/// Unified session binding `PrefixKvCacheIndex`, `WorkingSetController`,
/// `HybridBranchManager`, `validate_header_before_map` (`P4.2`),
/// `plan_authorized_kv_injection_any`, and `MongrelKV` v1/v2 decode/dequant
/// with a bounded, identity-pinned cached-tensor fast path.
#[derive(Clone)]
pub struct MongrelKvPageSession {
    session_id: u64,
    pub prefix_index: PrefixKvCacheIndex,
    pub working_set: WorkingSetController,
    branch_manager: HybridBranchManager,
    decoded_cache: BTreeMap<String, CachedDecodedKv>,
    decoded_cache_bytes: usize,
    max_decoded_cache_bytes: usize,
    lru_seq: u64,
    rope_dim: usize,
    rope_base: f64,
    verification_mode: CacheVerificationMode,
    hmac_key: Option<Vec<u8>>,
    auth_generation: u64,
    allow_mla_int4: bool,
}

impl std::fmt::Debug for MongrelKvPageSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MongrelKvPageSession")
            .field("session_id", &self.session_id)
            .field("prefix_index", &self.prefix_index)
            .field("working_set", &self.working_set)
            .field("decoded_cache_len", &self.decoded_cache.len())
            .field("decoded_cache_bytes", &self.decoded_cache_bytes)
            .field("max_decoded_cache_bytes", &self.max_decoded_cache_bytes)
            .field("verification_mode", &self.verification_mode)
            .field("hmac_configured", &self.hmac_key.is_some())
            .field("allow_mla_int4", &self.allow_mla_int4)
            .finish()
    }
}

impl MongrelKvPageSession {
    pub fn new(budget: WorkingSetBudget, rope_dim: usize, rope_base: f64) -> Self {
        let session_id = NEXT_KV_SESSION_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self {
            session_id,
            prefix_index: PrefixKvCacheIndex::new(),
            working_set: WorkingSetController::new(budget),
            branch_manager: HybridBranchManager::new(session_id),
            decoded_cache: BTreeMap::new(),
            decoded_cache_bytes: 0,
            max_decoded_cache_bytes: DEFAULT_DECODED_CACHE_BYTES,
            lru_seq: 0,
            rope_dim,
            rope_base,
            verification_mode: CacheVerificationMode::StrictDiskHash,
            hmac_key: None,
            auth_generation: 0,
            allow_mla_int4: false,
        }
    }

    pub fn with_index(
        prefix_index: PrefixKvCacheIndex,
        budget: WorkingSetBudget,
        rope_dim: usize,
        rope_base: f64,
    ) -> Self {
        let session_id = NEXT_KV_SESSION_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self {
            session_id,
            prefix_index,
            working_set: WorkingSetController::new(budget),
            branch_manager: HybridBranchManager::new(session_id),
            decoded_cache: BTreeMap::new(),
            decoded_cache_bytes: 0,
            max_decoded_cache_bytes: DEFAULT_DECODED_CACHE_BYTES,
            lru_seq: 0,
            rope_dim,
            rope_base,
            verification_mode: CacheVerificationMode::StrictDiskHash,
            hmac_key: None,
            auth_generation: 0,
            allow_mla_int4: false,
        }
    }

    /// Open a `MongrelKvPageSession` hydrated with the persisted `PrefixKvCacheIndex` stored
    /// in `page_store` so restarting a single-slot runtime and publishing new pages preserves
    /// previously persisted index entries instead of overwriting them with an empty index.
    ///
    /// Fails closed on a corrupt or incompatible `_mindfall_prefix_kv_index.json`.
    pub fn open_with_store(
        page_store: &MemoryPageStore,
        budget: WorkingSetBudget,
        rope_dim: usize,
        rope_base: f64,
    ) -> Result<Self> {
        let prefix_index = PrefixKvCacheIndex::load_from_store(page_store)?;
        Ok(Self::with_index(prefix_index, budget, rope_dim, rope_base))
    }

    /// Explicitly enable or disable loading historical 4-bit `generic_mla` (`scope_id = 9`)
    /// pages in this session (default `false`: only `int8_g32` and `bf16` are accepted).
    pub fn with_allow_mla_int4(mut self, allow: bool) -> Self {
        self.allow_mla_int4 = allow;
        self
    }

    pub fn set_allow_mla_int4(&mut self, allow: bool) {
        self.allow_mla_int4 = allow;
    }

    pub fn session_id(&self) -> u64 {
        self.session_id
    }

    pub fn auth_generation(&self) -> u64 {
        self.auth_generation
    }

    pub fn active_hybrid_branch(&self) -> Option<&BranchCheckpointHandle> {
        self.branch_manager.active_branch()
    }

    pub fn hot_pinned_hybrid_branch(&self) -> Option<&BranchCheckpointHandle> {
        self.branch_manager.hot_pinned_closed()
    }

    /// Fork a single-level transactional `S_main_pre` branch bookmark in this session.
    pub fn fork_hybrid_branch(
        &mut self,
        main_pre_state_ref: impl Into<String>,
        main_pre_state_sha256: impl Into<String>,
        state_bytes: usize,
        scope: BranchAuthScope,
    ) -> Result<BranchCheckpointHandle> {
        self.branch_manager.fork_branch(
            main_pre_state_ref,
            main_pre_state_sha256,
            state_bytes,
            scope,
            self.auth_generation,
            &mut self.working_set,
        )
    }

    /// Close and rewind the active hybrid-state branch with mandatory Stage-0 masked summary.
    pub fn close_and_rewind_hybrid_branch(
        &mut self,
        branch_id: u64,
        req_scope: &BranchAuthScope,
        stage0_summary: Stage0MaskedBranchSummary,
    ) -> Result<BranchCheckpointHandle> {
        self.branch_manager.close_and_rewind_branch(
            branch_id,
            req_scope,
            self.auth_generation,
            stage0_summary,
            &mut self.working_set,
        )
    }

    /// Re-verify scope & working-set pin before restoring an `S_main_pre` branch bookmark.
    pub fn restore_hybrid_branch_bookmark(
        &self,
        branch_id: u64,
        req_scope: &BranchAuthScope,
    ) -> Result<&BranchCheckpointHandle> {
        self.branch_manager.restore_bookmark(
            branch_id,
            req_scope,
            self.auth_generation,
            &self.working_set,
        )
    }

    /// Abort an active hybrid-state branch and immediately release its working-set pin.
    pub fn abort_hybrid_branch(
        &mut self,
        branch_id: u64,
        req_scope: &BranchAuthScope,
    ) -> Result<()> {
        self.branch_manager
            .abort_active_branch(branch_id, req_scope, &mut self.working_set)
    }

    /// Advance one turn in the session's branch lifecycle (unpinning and cold-demoting any
    /// expired 1-turn post-close hot-pinned bookmark).
    pub fn advance_hybrid_branch_turn(&mut self) -> Result<Vec<String>> {
        self.branch_manager.advance_turn(&mut self.working_set)
    }

    /// Tag a resident `PreparedKvPage` in this session as `PersistentWorkspace` vs.
    /// `EphemeralObservation` (fails closed on session/generation mismatch or missing entry).
    pub fn set_page_observation_class(
        &mut self,
        page: &PreparedKvPage,
        observation_class: PrefixObservationClass,
    ) -> Result<()> {
        if page.session_id != self.session_id || page.auth_generation != self.auth_generation {
            return Err(MindfallError::Authorization(format!(
                "KV page {} does not belong to active MongrelKvPageSession generation",
                page.page_ref
            )));
        }
        self.prefix_index
            .set_observation_class(&page.prefix_key, observation_class)
    }

    /// Invalidate all `PersistentWorkspace` pages AND any hybrid-state branch bookmarks for
    /// `(tenant_id, repo_id)` across `prefix_index`, `working_set`, `decoded_cache`, and
    /// `branch_manager`, while preserving immutable `EphemeralObservation` snapshots (`arXiv:2612.12493`, `P1-01`).
    pub fn invalidate_repo(&mut self, tenant_id: i64, repo_id: i64) -> Result<usize> {
        let evicted = self.prefix_index.invalidate_repo_with_working_set(
            tenant_id,
            repo_id,
            Some(&mut self.working_set),
        )?;
        let _ = self.branch_manager.revoke_branches_for_repo(
            tenant_id,
            repo_id,
            &mut self.working_set,
        )?;
        self.prune_evicted_decoded();
        Ok(evicted)
    }

    /// Hard-purge ALL pages (both `PersistentWorkspace` and `EphemeralObservation`) AND revoke
    /// all active/closed hybrid-state branch bookmarks for `(tenant_id, repo_id)` across
    /// `prefix_index`, `working_set`, `decoded_cache`, and `branch_manager` (`P1-01`).
    pub fn invalidate_repo_all(&mut self, tenant_id: i64, repo_id: i64) -> Result<usize> {
        let evicted = self.prefix_index.invalidate_repo_all_with_working_set(
            tenant_id,
            repo_id,
            Some(&mut self.working_set),
        )?;
        let _ = self.branch_manager.revoke_branches_for_repo(
            tenant_id,
            repo_id,
            &mut self.working_set,
        )?;
        self.prune_evicted_decoded();
        Ok(evicted)
    }

    /// Proactively revoke any hybrid-state branch bookmarks for `tenant_id` below `min_policy_gen` (`P1-01`).
    pub fn revoke_hybrid_branches_below_policy_gen(
        &mut self,
        tenant_id: i64,
        min_policy_gen: u64,
    ) -> Result<usize> {
        self.branch_manager.revoke_branches_below_policy_gen(
            tenant_id,
            min_policy_gen,
            &mut self.working_set,
        )
    }

    /// Fail-closed runtime authorization check ensuring a `PreparedKvPage` originated from
    /// this session, matches the active turn's tenant/repo/policy/validity/format, and
    /// remains resident in both `decoded_cache` and `working_set` (Codex R15 P1-01).
    #[allow(clippy::too_many_arguments)]
    pub fn authorize_prepared_page_for_turn(
        &self,
        page: &PreparedKvPage,
        req_tenant: i64,
        allowed_repos: Option<&std::collections::HashSet<i64>>,
        default_repo_id: i64,
        min_policy_gen: u64,
        now_ns: i64,
        require_v2: bool,
    ) -> Result<()> {
        validate_positive_tenant_id(req_tenant)?;
        if page.session_id != self.session_id {
            return Err(MindfallError::Authorization(format!(
                "KV page {} does not belong to active MongrelKvPageSession",
                page.page_ref
            )));
        }
        if page.tenant_id != req_tenant {
            return Err(MindfallError::Authorization(format!(
                "KV page {} tenant {} != runtime tenant {req_tenant}",
                page.page_ref, page.tenant_id
            )));
        }
        let repo_ok = match allowed_repos {
            Some(set) => set.contains(&page.repo_id),
            None => page.repo_id == default_repo_id,
        };
        if !repo_ok {
            return Err(MindfallError::Authorization(format!(
                "KV page {} repo {} not authorized for runtime turn",
                page.page_ref, page.repo_id
            )));
        }
        if page.policy_generation < min_policy_gen {
            return Err(MindfallError::Authorization(format!(
                "KV page {} policy_generation {} revoked (min {min_policy_gen})",
                page.page_ref, page.policy_generation
            )));
        }
        if page.auth_generation != self.auth_generation {
            return Err(MindfallError::Authorization(format!(
                "KV page {} auth_generation {} revoked (active {})",
                page.page_ref, page.auth_generation, self.auth_generation
            )));
        }
        if now_ns < page.valid_from_ts || now_ns > page.valid_to_ts {
            return Err(MindfallError::Authorization(format!(
                "KV page {} invalid at turn timestamp {now_ns} ([{}, {}])",
                page.page_ref, page.valid_from_ts, page.valid_to_ts
            )));
        }
        if require_v2 && !page.is_mixed_v2 {
            return Err(MindfallError::Validation(format!(
                "KV page {} is not MongrelKV v2 (required for latent KV injection)",
                page.page_ref
            )));
        }
        if page.sources.is_empty() || page.sources.len() != page.source_prefix_keys.len() {
            return Err(MindfallError::Authorization(format!(
                "KV page {} missing source provenance entries",
                page.page_ref
            )));
        }
        for src in &page.sources {
            let src_repo_ok = match allowed_repos {
                Some(set) => set.contains(&src.repo_id),
                None => src.repo_id == default_repo_id,
            };
            if !src_repo_ok {
                return Err(MindfallError::Authorization(format!(
                    "KV page {} source {} repo {} not authorized for runtime turn",
                    page.page_ref, src.page_ref, src.repo_id
                )));
            }
            if src.policy_generation < min_policy_gen {
                return Err(MindfallError::Authorization(format!(
                    "KV page {} source {} policy_generation {} revoked (min {min_policy_gen})",
                    page.page_ref, src.page_ref, src.policy_generation
                )));
            }
            if now_ns < src.valid_from_ts || now_ns > src.valid_to_ts {
                return Err(MindfallError::Authorization(format!(
                    "KV page {} source {} invalid at turn timestamp {now_ns} ([{}, {}])",
                    page.page_ref, src.page_ref, src.valid_from_ts, src.valid_to_ts
                )));
            }
        }
        if !page.is_superpage && page.sources.len() == 1 {
            let cached = self.decoded_cache.get(&page.prefix_key).ok_or_else(|| {
                MindfallError::Authorization(format!(
                    "KV page {} evicted from session decoded cache",
                    page.page_ref
                ))
            })?;
            if cached.page_ref != page.page_ref
                || cached.scope != page.scope
                || cached.memory_id != page.memory_id
                || cached.tenant_id != page.tenant_id
                || cached.repo_id != page.repo_id
                || cached.valid_from_ts != page.valid_from_ts
                || cached.valid_to_ts != page.valid_to_ts
                || cached.n_tokens != page.n_tokens
                || cached.quant_label != page.quant_label
                || !Arc::ptr_eq(&cached.raw_mongrel_kv_bytes, &page.raw_mongrel_kv_bytes)
                || (page.tensors_materialized
                    && (!cached.tensors_materialized
                        || !Arc::ptr_eq(&cached.layers_k_f32, &page.layers_k_f32)
                        || !Arc::ptr_eq(&cached.layers_v_f32, &page.layers_v_f32)))
            {
                return Err(MindfallError::Authorization(format!(
                    "KV page {} no longer matches resident session cache entry",
                    page.page_ref
                )));
            }
            if self.working_set.get(&cached.ws_key).is_none() {
                return Err(MindfallError::Authorization(format!(
                    "KV page {} no longer resident in session working set",
                    page.page_ref
                )));
            }
            // Codex R15B P1-01: Require live prefix_index membership with matching page_ref and policy floor.
            match self.prefix_index.state.entries.get(&page.prefix_key) {
                Some(entry)
                    if entry.page_ref == page.page_ref
                        && entry.tenant_id == page.tenant_id
                        && entry.repo_id == page.repo_id
                        && entry.policy_generation >= min_policy_gen => {}
                _ => {
                    return Err(MindfallError::Authorization(format!(
                        "KV page {} invalidated or absent in session prefix index",
                        page.page_ref
                    )));
                }
            }
        } else {
            // Superpage: verify every constituent source page remains resident & unrevoked.
            for (src, src_pk) in page.sources.iter().zip(page.source_prefix_keys.iter()) {
                let cached = self.decoded_cache.get(src_pk).ok_or_else(|| {
                    MindfallError::Authorization(format!(
                        "KV superpage {} source {} evicted from session decoded cache",
                        page.page_ref, src.page_ref
                    ))
                })?;
                if cached.page_ref != src.page_ref
                    || cached.scope != page.scope
                    || cached.memory_id != src.memory_id
                    || cached.tenant_id != page.tenant_id
                    || cached.repo_id != src.repo_id
                    || cached.valid_from_ts != src.valid_from_ts
                    || cached.valid_to_ts != src.valid_to_ts
                    || src.token_len.checked_add(src.stripped_prefix_tokens)
                        != Some(cached.n_tokens)
                {
                    return Err(MindfallError::Authorization(format!(
                        "KV superpage {} source {} no longer matches resident session cache entry",
                        page.page_ref, src.page_ref
                    )));
                }
                if self.working_set.get(&cached.ws_key).is_none() {
                    return Err(MindfallError::Authorization(format!(
                        "KV superpage {} source {} no longer resident in session working set",
                        page.page_ref, src.page_ref
                    )));
                }
                match self.prefix_index.state.entries.get(src_pk) {
                    Some(entry)
                        if entry.page_ref == src.page_ref
                            && entry.tenant_id == page.tenant_id
                            && entry.repo_id == src.repo_id
                            && entry.policy_generation >= min_policy_gen => {}
                    _ => {
                        return Err(MindfallError::Authorization(format!(
                            "KV superpage {} source {} invalidated or absent in session prefix index",
                            page.page_ref, src.page_ref
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Compose multiple authorized, global-only `MongrelKV` v2 pages from this session
    /// into a single wire-only RoPE-rebased superpage without FP32 materialization,
    /// copying 100% of V and all non-rotary K groups (75% of K on Bolt) verbatim.
    pub fn compose_superpage(
        &self,
        pages: &[PreparedKvPage],
        max_total_tokens: u32,
    ) -> Result<PreparedKvPage> {
        let zeros = vec![0u32; pages.len()];
        self.compose_superpage_with_strip(pages, &zeros, max_total_tokens)
    }

    /// Compose one or more authorized, global-only `MongrelKV` v2 pages with optional
    /// per-page leading BOS/prefix stripping (`strip_prefix_tokens[i]`), applying exact
    /// retained-origin RoPE rebasing `delta_i = O_i - (captured_token_origin_i + strip_i)`
    /// in streaming wire-only mode (no FP32 output allocation; 75% non-rotary K + 100% V
    /// copied verbatim byte-for-byte).
    pub fn compose_superpage_with_strip(
        &self,
        pages: &[PreparedKvPage],
        strip_prefix_tokens: &[u32],
        max_total_tokens: u32,
    ) -> Result<PreparedKvPage> {
        if pages.is_empty() {
            return Err(MindfallError::Validation(
                "compose_superpage requires at least one page".into(),
            ));
        }
        if strip_prefix_tokens.len() != pages.len() {
            return Err(MindfallError::Validation(format!(
                "compose_superpage strip_prefix_tokens len ({}) != pages len ({})",
                strip_prefix_tokens.len(),
                pages.len()
            )));
        }
        if max_total_tokens == 0 {
            return Err(MindfallError::Validation(
                "compose_superpage max_total_tokens must be >= 1".into(),
            ));
        }
        if pages.len() == 1 && strip_prefix_tokens[0] == 0 && pages[0].captured_token_origin == 0 {
            let p = &pages[0];
            if p.session_id != self.session_id || p.auth_generation != self.auth_generation {
                return Err(MindfallError::Authorization(format!(
                    "KV page {} does not belong to active MongrelKvPageSession generation",
                    p.page_ref
                )));
            }
            if p.n_tokens > max_total_tokens {
                return Err(MindfallError::Validation(format!(
                    "KV page {} token count {} exceeds max_total_tokens {max_total_tokens}",
                    p.page_ref, p.n_tokens
                )));
            }
            return Ok(p.clone());
        }

        let first = &pages[0];
        if first.scope.has_local_layers() {
            return Err(MindfallError::Validation(format!(
                "compose_superpage refuses scope {:?} containing local sliding-window layers",
                first.scope
            )));
        }
        if first.capture_contract.model_fingerprint.is_empty()
            || first.capture_contract.tokenizer_fingerprint.is_empty()
            || first.capture_contract.position_contract.is_empty()
        {
            return Err(MindfallError::Validation(format!(
                "KV page {} has incomplete capture contract (model/tokenizer/position_contract)",
                first.page_ref
            )));
        }

        let mut wire_views: Vec<MongrelKvV2WireView<'_>> = Vec::with_capacity(pages.len());
        let mut seen_constituent_ids = HashSet::new();
        let mut total_tokens = 0u32;
        let mut segments = Vec::with_capacity(pages.len());
        let mut retained_counts = Vec::with_capacity(pages.len());

        for (p, &strip_i) in pages.iter().zip(strip_prefix_tokens.iter()) {
            if p.session_id != self.session_id || p.auth_generation != self.auth_generation {
                return Err(MindfallError::Authorization(format!(
                    "KV page {} does not belong to active MongrelKvPageSession generation",
                    p.page_ref
                )));
            }
            if p.tenant_id != first.tenant_id {
                return Err(MindfallError::Authorization(format!(
                    "KV page {} tenant {} != superpage tenant {}",
                    p.page_ref, p.tenant_id, first.tenant_id
                )));
            }
            if !p.is_mixed_v2 {
                return Err(MindfallError::Validation(format!(
                    "KV page {} is not MongrelKV v2",
                    p.page_ref
                )));
            }
            if p.scope != first.scope {
                return Err(MindfallError::Validation(format!(
                    "KV page {} scope {:?} != superpage scope {:?}",
                    p.page_ref, p.scope, first.scope
                )));
            }
            if p.capture_contract != first.capture_contract {
                return Err(MindfallError::Validation(format!(
                    "KV page {} capture contract mismatch against superpage base",
                    p.page_ref
                )));
            }
            if p.cached_pos_offset != 0 || p.pos_offset != 0 {
                return Err(MindfallError::Validation(format!(
                    "KV page {} has nonzero offset (cached={}, target={}); superpage requires origin 0",
                    p.page_ref, p.cached_pos_offset, p.pos_offset
                )));
            }
            if p.n_tokens == 0 || p.sources.is_empty() {
                return Err(MindfallError::Validation(format!(
                    "KV page {} is empty or missing source provenance",
                    p.page_ref
                )));
            }
            if strip_i >= p.n_tokens {
                return Err(MindfallError::Validation(format!(
                    "KV page {} strip_prefix_tokens ({strip_i}) must be < n_tokens ({})",
                    p.page_ref, p.n_tokens
                )));
            }
            if p.sources.len() != p.source_prefix_keys.len() {
                return Err(MindfallError::Validation(format!(
                    "KV page {} source provenance length mismatch",
                    p.page_ref
                )));
            }
            // Enforce disjoint complete constituent sets across pages (primary + sources +
            // subordinate packed constituents), plus no duplicate source IDs within one page.
            let mut page_source_ids = HashSet::new();
            let mut page_all_ids = HashSet::new();
            if p.memory_id > 0 {
                page_all_ids.insert(p.memory_id);
            }
            for src in &p.sources {
                if !page_source_ids.insert(src.memory_id) {
                    return Err(MindfallError::Validation(format!(
                        "compose_superpage duplicate memory_id={} detected within page {}",
                        src.memory_id, p.page_ref
                    )));
                }
                if src.memory_id > 0 {
                    page_all_ids.insert(src.memory_id);
                }
            }
            for &cid in &p.constituent_memory_ids {
                if cid > 0 {
                    page_all_ids.insert(cid);
                }
            }
            for cid in page_all_ids {
                if !seen_constituent_ids.insert(cid) {
                    return Err(MindfallError::Validation(format!(
                        "compose_superpage duplicate memory_id={cid} detected across constituent sets"
                    )));
                }
            }

            let view = parse_mongrel_kv_v2_wire_view(p.raw_mongrel_kv_bytes())?;
            if view.scope != p.scope || view.n_tokens != p.n_tokens {
                return Err(MindfallError::Validation(format!(
                    "KV page {} wire header mismatch against prepared metadata",
                    p.page_ref
                )));
            }
            if let Some(rv) = wire_views.first() {
                if view.n_kv_heads != rv.n_kv_heads || view.layers.len() != rv.layers.len() {
                    return Err(MindfallError::Validation(format!(
                        "KV page {} geometry mismatch against superpage base",
                        p.page_ref
                    )));
                }
                for (la, lb) in rv.layers.iter().zip(view.layers.iter()) {
                    if la.layer_id != lb.layer_id
                        || la.quant != lb.quant
                        || la.head_dim != lb.head_dim
                    {
                        return Err(MindfallError::Validation(format!(
                            "KV page {} layer descriptor mismatch at layer {}",
                            p.page_ref, lb.layer_id
                        )));
                    }
                }
            }
            let retained_len = p.n_tokens - strip_i;
            let seg_start = total_tokens;
            total_tokens = total_tokens.checked_add(retained_len).ok_or_else(|| {
                MindfallError::Validation("compose_superpage total token overflow".into())
            })?;
            if total_tokens > max_total_tokens {
                return Err(MindfallError::Validation(format!(
                    "compose_superpage total tokens {total_tokens} exceeds max_total_tokens {max_total_tokens}"
                )));
            }
            segments.push(KvSegmentSpan {
                kind: KvSegmentKind::EvidenceBlock {
                    memory_id: p.memory_id,
                    principal_id: first.tenant_id,
                },
                token_start: seg_start as usize,
                token_len: retained_len as usize,
            });
            retained_counts.push(retained_len);
            wire_views.push(view);
        }
        validate_segmented_layout(&segments, first.tenant_id)?;

        // Pre-compute exact output wire size & enforce all caps BEFORE allocating any payload buffer.
        let base_view = &wire_views[0];
        let is_mla = first.scope.is_k_only_mla();
        let n_layers = base_view.layers.len();
        let n_kv_heads = base_view.n_kv_heads;
        let mut layer_out_lens: Vec<(usize, usize)> = Vec::with_capacity(n_layers);
        let mut total_wire_bytes = MONGREL_KV_HEADER_BYTES;
        let mut max_head_dim = 0usize;
        for l in &base_view.layers {
            let (exp_data_len, exp_scales_len) =
                expected_layer_lengths(l.quant, total_tokens, n_kv_heads, l.head_dim)?;
            let _ = u32::try_from(exp_data_len).map_err(|_| {
                MindfallError::Validation("compose_superpage k/v layer length exceeds u32".into())
            })?;
            let _ = u32::try_from(exp_scales_len).map_err(|_| {
                MindfallError::Validation("compose_superpage scale length exceeds u32".into())
            })?;
            let exp_v_data_len = if is_mla { 0 } else { exp_data_len };
            let exp_v_scales_len = if is_mla { 0 } else { exp_scales_len };
            total_wire_bytes = total_wire_bytes
                .checked_add(MONGREL_KV_V2_LAYER_DESC_BYTES)
                .and_then(|v| v.checked_add(exp_data_len))
                .and_then(|v| v.checked_add(exp_v_data_len))
                .and_then(|v| v.checked_add(exp_scales_len))
                .and_then(|v| v.checked_add(exp_v_scales_len))
                .ok_or_else(|| {
                    MindfallError::Validation("compose_superpage wire size overflow".into())
                })?;
            max_head_dim = max_head_dim.max(l.head_dim as usize);
            layer_out_lens.push((exp_data_len, exp_scales_len));
        }
        if total_wire_bytes > MAX_MONGREL_KV_BLOB_BYTES {
            return Err(MindfallError::Validation(format!(
                "compose_superpage blob size ({total_wire_bytes} B) exceeds MAX_MONGREL_KV_BLOB_BYTES ({MAX_MONGREL_KV_BLOB_BYTES} B)"
            )));
        }
        if total_wire_bytes > self.max_decoded_cache_bytes {
            return Err(MindfallError::Validation(format!(
                "KV superpage wire size ({total_wire_bytes} B) exceeds session decoded cache cap ({} B)",
                self.max_decoded_cache_bytes
            )));
        }

        // Validate source metadata, validity windows, and chunk spans before writing wire bytes.
        let mut out_sources = Vec::new();
        let mut out_source_pks = Vec::new();
        let mut out_constituent_ids = Vec::new();
        let mut out_chunk_spans = Vec::new();
        let mut token_offset = 0u32;
        let mut min_policy_gen = u64::MAX;
        let mut max_valid_from = i64::MIN;
        let mut min_valid_to = i64::MAX;
        let mut page_deltas: Vec<i128> = Vec::with_capacity(pages.len());

        for ((page, &strip_i), &retained_len) in pages
            .iter()
            .zip(strip_prefix_tokens.iter())
            .zip(retained_counts.iter())
        {
            // Exact retained-origin RoPE delta: delta_i = O_i - P_i, where P_i = origin_i + strip_i.
            let origin_i = (page.captured_token_origin as i128) + (strip_i as i128);
            let delta_i = (token_offset as i128) - origin_i;
            page_deltas.push(delta_i);

            for (src, src_pk) in page.sources.iter().zip(page.source_prefix_keys.iter()) {
                let src_end = src.token_start.checked_add(src.token_len).ok_or_else(|| {
                    MindfallError::Validation(
                        "compose_superpage source token range overflow".into(),
                    )
                })?;
                if src_end <= strip_i {
                    return Err(MindfallError::Validation(format!(
                        "compose_superpage strip_prefix_tokens ({strip_i}) erases source memory_id={} [{}, {})",
                        src.memory_id, src.token_start, src_end
                    )));
                }
                let dropped_from_src = strip_i.saturating_sub(src.token_start);
                let clipped_start = src.token_start.saturating_sub(strip_i);
                let clipped_len = src.token_len - dropped_from_src;
                let new_start = token_offset.checked_add(clipped_start).ok_or_else(|| {
                    MindfallError::Validation("compose_superpage source start overflow".into())
                })?;
                out_sources.push(PreparedKvPageSource {
                    page_ref: src.page_ref.clone(),
                    memory_id: src.memory_id,
                    repo_id: src.repo_id,
                    policy_generation: src.policy_generation,
                    valid_from_ts: src.valid_from_ts,
                    valid_to_ts: src.valid_to_ts,
                    token_start: new_start,
                    token_len: clipped_len,
                    stripped_prefix_tokens: src
                        .stripped_prefix_tokens
                        .saturating_add(dropped_from_src),
                });
                out_source_pks.push(src_pk.clone());
                min_policy_gen = min_policy_gen.min(src.policy_generation);
                max_valid_from = max_valid_from.max(src.valid_from_ts);
                min_valid_to = min_valid_to.min(src.valid_to_ts);
                if src.memory_id > 0 && !out_constituent_ids.contains(&src.memory_id) {
                    out_constituent_ids.push(src.memory_id);
                }
            }
            for &cid in &page.constituent_memory_ids {
                if cid > 0 && !out_constituent_ids.contains(&cid) {
                    out_constituent_ids.push(cid);
                }
            }
            if !page.chunk_spans.is_empty() {
                for sp in &page.chunk_spans {
                    if sp.end <= strip_i {
                        return Err(MindfallError::Validation(format!(
                            "compose_superpage strip_prefix_tokens ({strip_i}) erases chunk span '{}' [{}, {})",
                            sp.id, sp.start, sp.end
                        )));
                    }
                    let clipped_st = sp.start.saturating_sub(strip_i);
                    let clipped_en = sp.end - strip_i;
                    let st = token_offset.checked_add(clipped_st).ok_or_else(|| {
                        MindfallError::Validation(
                            "compose_superpage chunk span start overflow".into(),
                        )
                    })?;
                    let en = token_offset.checked_add(clipped_en).ok_or_else(|| {
                        MindfallError::Validation(
                            "compose_superpage chunk span end overflow".into(),
                        )
                    })?;
                    out_chunk_spans.push(MongrelKvChunkSpan {
                        id: sp.id.clone(),
                        start: st,
                        end: en,
                    });
                }
            } else {
                for src in &page.sources {
                    if src.memory_id >= 0 {
                        let src_end = src.token_start + src.token_len;
                        let clipped_st = src.token_start.saturating_sub(strip_i);
                        let clipped_en = src_end - strip_i;
                        let st = token_offset.saturating_add(clipped_st);
                        let en = token_offset.saturating_add(clipped_en);
                        out_chunk_spans.push(MongrelKvChunkSpan {
                            id: src.memory_id.to_string(),
                            start: st,
                            end: en,
                        });
                    }
                }
            }
            token_offset = token_offset.saturating_add(retained_len);
        }
        if !out_chunk_spans.is_empty() && out_chunk_spans.len() <= MAX_MONGREL_KV_ATTN_SCULPT_CHUNKS
        {
            validate_mongrel_kv_chunk_spans(&out_chunk_spans, total_tokens)?;
        }
        if max_valid_from > min_valid_to {
            return Err(MindfallError::Authorization(format!(
                "compose_superpage disjoint validity windows ([{max_valid_from}, {min_valid_to}])"
            )));
        }
        if is_mla && page_deltas.iter().any(|&d| d != 0) {
            return Err(MindfallError::Validation(
                "compose_superpage refuses nonzero RoPE delta on generic_mla (scope_id=9): MLA places k_pe at [kv_lora_rank..head_dim)"
                    .into(),
            ));
        }

        // Allocate ONE exact-sized wire buffer and stream every layer directly into it
        // (zero intermediate MongrelKvPageBlob and zero FP32 K/V output buffers!).
        let mut out_raw = vec![0u8; total_wire_bytes];
        out_raw[0..4].copy_from_slice(MONGREL_KV_MAGIC);
        out_raw[4..6].copy_from_slice(&MONGREL_KV_VERSION_V2.to_le_bytes());
        out_raw[6] = scope_to_wire_id(first.scope);
        out_raw[7] = MONGREL_KV_QUANT_MIXED_V2;
        out_raw[8..10].copy_from_slice(&0u16.to_le_bytes());
        out_raw[10..12].copy_from_slice(&n_kv_heads.to_le_bytes());
        out_raw[12..16].copy_from_slice(&total_tokens.to_le_bytes());
        out_raw[16..18].copy_from_slice(&(n_layers as u16).to_le_bytes());
        out_raw[18..20].copy_from_slice(&0u16.to_le_bytes());

        let mut cursor = MONGREL_KV_HEADER_BYTES;
        let mut head_buf = vec![0.0f32; max_head_dim];
        let mut rope_rebase_ms = 0.0f64;

        for li in 0..n_layers {
            let bl = &base_view.layers[li];
            let (layer_data_len, layer_scales_len) = layer_out_lens[li];
            let (tok_d, tok_s) = expected_tok_wire_strides(bl.quant, n_kv_heads, bl.head_dim)?;

            let desc = &mut out_raw[cursor..cursor + MONGREL_KV_V2_LAYER_DESC_BYTES];
            desc[0..2].copy_from_slice(&bl.layer_id.to_le_bytes());
            desc[2..4].copy_from_slice(&bl.head_dim.to_le_bytes());
            desc[4] = bl.quant.as_v2_u8();
            desc[5] = bl.quant.group_size() as u8;
            desc[6] = 0;
            desc[7] = 0;
            let v_data_out_len = if is_mla { 0 } else { layer_data_len };
            let v_scales_out_len = if is_mla { 0 } else { layer_scales_len };
            desc[8..12].copy_from_slice(&(layer_data_len as u32).to_le_bytes());
            desc[12..16].copy_from_slice(&(v_data_out_len as u32).to_le_bytes());
            desc[16..20].copy_from_slice(&(layer_scales_len as u32).to_le_bytes());
            desc[20..24].copy_from_slice(&(v_scales_out_len as u32).to_le_bytes());
            cursor += MONGREL_KV_V2_LAYER_DESC_BYTES;

            let layer_payload_len =
                layer_data_len + v_data_out_len + layer_scales_len + v_scales_out_len;
            let layer_slice = &mut out_raw[cursor..cursor + layer_payload_len];
            let (dst_k_all, rest) = layer_slice.split_at_mut(layer_data_len);
            let (dst_v_all, rest) = rest.split_at_mut(v_data_out_len);
            let (dst_ks_all, dst_vs_all) = rest.split_at_mut(layer_scales_len);

            let mut d_off = 0usize;
            let mut s_off = 0usize;
            for (((view, &strip_i), &retained_len), &delta_i) in wire_views
                .iter()
                .zip(strip_prefix_tokens.iter())
                .zip(retained_counts.iter())
                .zip(page_deltas.iter())
            {
                let sl = &view.layers[li];
                let d_bytes = (retained_len as usize) * tok_d;
                let s_bytes = (retained_len as usize) * tok_s;
                let src_d_lo = (strip_i as usize) * tok_d;
                let src_d_hi = (view.n_tokens as usize) * tok_d;
                let src_s_lo = (strip_i as usize) * tok_s;
                let src_s_hi = (view.n_tokens as usize) * tok_s;

                if !is_mla {
                    // V is copied 100% verbatim byte-for-byte (with wire finiteness validation).
                    let src_v = &sl.v_data[src_d_lo..src_d_hi];
                    let src_vs = &sl.v_scales_f16[src_s_lo..src_s_hi];
                    match sl.quant {
                        KvQuantKind::Bf16 => validate_bf16_slice_finite(src_v, "v_data")?,
                        KvQuantKind::Int8Group32 | KvQuantKind::Int4Group32 => {
                            validate_f16_scales_finite(src_vs, "v_scales_f16")?;
                        }
                    }
                    dst_v_all[d_off..d_off + d_bytes].copy_from_slice(src_v);
                    dst_vs_all[s_off..s_off + s_bytes].copy_from_slice(src_vs);
                }

                // K copies non-rotary groups verbatim and rotates ONLY rotary groups when delta_i != 0.
                write_rebased_k_wire_into(
                    sl.k_data,
                    sl.k_scales_f16,
                    strip_i,
                    view.n_tokens,
                    n_kv_heads,
                    sl.head_dim,
                    sl.quant,
                    delta_i,
                    self.rope_dim,
                    self.rope_base,
                    &mut dst_k_all[d_off..d_off + d_bytes],
                    &mut dst_ks_all[s_off..s_off + s_bytes],
                    &mut head_buf[..sl.head_dim as usize],
                    &mut rope_rebase_ms,
                )?;

                d_off += d_bytes;
                s_off += s_bytes;
            }
            cursor += layer_payload_len;
        }
        debug_assert_eq!(cursor, total_wire_bytes);

        let raw_sha = sha256_bytes_hex(&out_raw);
        let blob_bytes = out_raw.len();
        Ok(PreparedKvPage {
            page_ref: format!("superpage:{}:{}", pages.len(), &raw_sha[..16]),
            prefix_key: format!("superpage:{raw_sha}"),
            cache_hit: false,
            rebased: page_deltas.iter().any(|&d| d != 0)
                || strip_prefix_tokens.iter().any(|&s| s != 0),
            decode_dequant_ms: 0.0,
            rope_rebase_ms,
            scope: first.scope,
            quant_label: first.quant_label.clone(),
            n_tokens: total_tokens,
            blob_bytes,
            layers_k_f32: Arc::new(Vec::new()),
            layers_v_f32: Arc::new(Vec::new()),
            tensors_materialized: false,
            raw_mongrel_kv_bytes: Arc::new(out_raw),
            raw_mongrel_kv_sha256: raw_sha,
            cached_pos_offset: 0,
            pos_offset: 0,
            captured_token_origin: 0,
            capture_contract: first.capture_contract.clone(),
            is_superpage: true,
            session_id: self.session_id,
            memory_id: first.memory_id,
            tenant_id: first.tenant_id,
            repo_id: first.repo_id,
            policy_generation: min_policy_gen,
            auth_generation: self.auth_generation,
            valid_from_ts: max_valid_from,
            valid_to_ts: min_valid_to,
            is_mixed_v2: true,
            sources: out_sources,
            source_prefix_keys: out_source_pks,
            constituent_memory_ids: out_constituent_ids,
            chunk_spans: out_chunk_spans,
            rank0_chunk_id: None,
            chunk_layout_known: pages.iter().all(|p| p.chunk_layout_known),
            _sealed: (),
        })
    }

    /// Select strict disk SHA-256 re-verification (default) or opt-in trusted session pinning.
    pub fn set_verification_mode(&mut self, mode: CacheVerificationMode) {
        self.verification_mode = mode;
    }

    /// Configure an optional `HMAC-SHA256` key used to authenticate manifest auth/integrity fields.
    ///
    /// Bumps `auth_generation` so any `PreparedKvPage` minted under a prior key/policy
    /// fails `authorize_prepared_page_for_turn` (Codex R16 P1).
    pub fn set_hmac_key(&mut self, key: Option<Vec<u8>>) {
        if self.hmac_key != key {
            self.auth_generation = self.auth_generation.saturating_add(1);
        }
        self.hmac_key = key;
    }

    /// Override the decoded FP32 tensor cache byte cap (evicting LRU entries immediately).
    pub fn set_max_decoded_cache_bytes(&mut self, max_bytes: usize) {
        self.max_decoded_cache_bytes = max_bytes;
        self.evict_decoded_lru_to_cap(0);
    }

    /// Builder-style override for the decoded FP32 tensor cache byte cap.
    pub fn with_max_decoded_cache_bytes(mut self, max_bytes: usize) -> Self {
        self.set_max_decoded_cache_bytes(max_bytes);
        self
    }

    pub fn max_decoded_cache_bytes(&self) -> usize {
        self.max_decoded_cache_bytes
    }

    pub fn decoded_cache_bytes(&self) -> usize {
        self.decoded_cache_bytes
    }

    pub fn decoded_cache_len(&self) -> usize {
        self.decoded_cache.len()
    }

    /// Build prefix-index `ordered_revisions` covering the primary manifest memory plus
    /// every subordinate constituent memory ID in a packed multi-chunk page.
    /// Single-memory pages keep the exact 1-element tuple for backwards-compatible prefix keys.
    fn build_prefix_ordered_revisions(
        manifest: &MemoryPageManifest,
        constituent_memory_ids: &[i64],
    ) -> Vec<(i64, i64, String)> {
        let mut revs = vec![(
            manifest.memory_id,
            manifest.revision_id,
            manifest.content_hash.clone(),
        )];
        for &cid in constituent_memory_ids {
            if cid != manifest.memory_id {
                revs.push((cid, 0, format!("constituent:{cid}")));
            }
        }
        revs
    }

    /// Immediately invalidate every cached prefix, working-set, and decoded FP32 entry
    /// belonging to `(tenant_id, memory_id)` (including packed multi-chunk pages referencing
    /// `memory_id` as any constituent) so superseded/retired pages cannot be reused.
    ///
    /// Pinned working-set entries are logically revoked immediately (removed from `prefix_index`
    /// and `decoded_cache` so no new turn can authorize them) while allowing active borrowers to
    /// hold their working-set pin until released.
    pub fn invalidate_memory(&mut self, tenant_id: i64, memory_id: i64) -> Result<usize> {
        let (evicted, _deferred_pinned) = self.prefix_index.invalidate_memory_revision_logical(
            tenant_id,
            memory_id,
            Some(&mut self.working_set),
        )?;
        self.prune_evicted_decoded();
        let extra_keys: Vec<String> = self
            .decoded_cache
            .iter()
            .filter(|(_, v)| {
                v.tenant_id == tenant_id
                    && (v.memory_id == memory_id || v.constituent_memory_ids.contains(&memory_id))
            })
            .map(|(k, _)| k.clone())
            .collect();
        let mut removed_decoded = 0usize;
        for k in extra_keys {
            if let Some(removed) = self.decoded_cache.remove(&k) {
                self.decoded_cache_bytes = self
                    .decoded_cache_bytes
                    .saturating_sub(removed.decoded_bytes);
                removed_decoded = removed_decoded.saturating_add(1);
            }
        }
        Ok(evicted.max(removed_decoded))
    }

    /// Temporarily pin a prepared page's resident working-set entry (or entries for a superpage)
    /// so subsequent candidate admissions in the same turn cannot evict it. Returns the pinned
    /// working-set keys to be passed back to `unpin_working_set_keys`.
    pub fn pin_prepared_page(&mut self, page: &PreparedKvPage) -> Result<Vec<String>> {
        let mut keys: Vec<String> = Vec::with_capacity(page.source_prefix_keys.len().max(1));
        let pks: Vec<&str> = if !page.is_superpage && page.sources.len() <= 1 {
            vec![page.prefix_key.as_str()]
        } else {
            page.source_prefix_keys.iter().map(String::as_str).collect()
        };
        for pk in pks {
            let ws_key = self
                .decoded_cache
                .get(pk)
                .map(|c| c.ws_key.clone())
                .ok_or_else(|| {
                    MindfallError::Protocol(format!(
                        "cannot pin KV page {}: prefix key not resident in decoded cache",
                        page.page_ref
                    ))
                })?;
            if let Err(e) = self.working_set.pin(&ws_key) {
                for pinned in &keys {
                    let _ = self.working_set.unpin(pinned);
                }
                return Err(e);
            }
            keys.push(ws_key);
        }
        Ok(keys)
    }

    /// Release working-set pins previously acquired via `pin_prepared_page`.
    pub fn unpin_working_set_keys(&mut self, keys: &[String]) {
        for key in keys {
            let _ = self.working_set.unpin(key);
        }
    }

    /// Sum of decoded cache bytes occupied by entries whose working-set slot is currently pinned
    /// (excluding `exclude_prefix_key`, if being replaced in-place).
    fn pinned_decoded_cache_bytes(&self, exclude_prefix_key: Option<&str>) -> usize {
        self.decoded_cache
            .iter()
            .filter(|(k, v)| {
                exclude_prefix_key.is_none_or(|ex| k.as_str() != ex)
                    && self
                        .working_set
                        .get(&v.ws_key)
                        .is_some_and(|e| e.pin_count > 0)
            })
            .map(|(_, v)| v.decoded_bytes)
            .fold(0usize, |acc, b| acc.saturating_add(b))
    }

    fn evict_decoded_lru_to_cap(&mut self, incoming_bytes: usize) {
        self.evict_decoded_lru_to_cap_excluding(incoming_bytes, None);
    }

    fn evict_decoded_lru_to_cap_excluding(
        &mut self,
        incoming_bytes: usize,
        exclude_prefix_key: Option<&str>,
    ) {
        while self.decoded_cache_bytes.saturating_add(incoming_bytes) > self.max_decoded_cache_bytes
        {
            let Some(oldest_key) = self
                .decoded_cache
                .iter()
                .filter(|(k, v)| {
                    exclude_prefix_key.is_none_or(|ex| k.as_str() != ex)
                        && self
                            .working_set
                            .get(&v.ws_key)
                            .is_none_or(|e| e.pin_count == 0)
                })
                .min_by_key(|(k, v)| (v.lru_seq, *k))
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some(removed) = self.decoded_cache.remove(&oldest_key) {
                self.decoded_cache_bytes = self
                    .decoded_cache_bytes
                    .saturating_sub(removed.decoded_bytes);
            }
        }
    }

    /// Lazily upgrade a cached `WireOnly` entry to `EagerF32` in-place while preserving
    /// its `raw_mongrel_kv_bytes` `Arc` identity (so existing `WireOnly` handles stay valid)
    /// and respecting `max_decoded_cache_bytes` and pinned entries.
    fn upgrade_cached_entry_to_f32(&mut self, prefix_key: &str) -> Result<f64> {
        let (raw_bytes, old_bytes, page_ref, cached_pos, target_pos) = {
            let cached = self.decoded_cache.get(prefix_key).ok_or_else(|| {
                MindfallError::Runtime(format!(
                    "cannot upgrade missing decoded cache entry '{prefix_key}'"
                ))
            })?;
            if cached.tensors_materialized {
                return Ok(0.0);
            }
            (
                Arc::clone(&cached.raw_mongrel_kv_bytes),
                cached.decoded_bytes,
                cached.page_ref.clone(),
                cached.cached_pos_offset,
                cached.target_pos_offset,
            )
        };
        if cached_pos != target_pos {
            return Err(MindfallError::Validation(format!(
                "KV page {page_ref} wire-only cache entry has unexpected position delta ({cached_pos} -> {target_pos})"
            )));
        }
        // Check aggregate FP32 decoded cache budget BEFORE allocating dequantized tensors.
        let pre_meta = inspect_mongrel_kv_metadata(&raw_bytes)?;
        let est_decoded_bytes = pre_meta.estimate_decoded_cache_bytes(raw_bytes.len());
        if est_decoded_bytes > self.max_decoded_cache_bytes {
            return Err(MindfallError::Validation(format!(
                "KV page {page_ref} estimated decoded size ({est_decoded_bytes} B) exceeds session decoded cache cap ({} B)",
                self.max_decoded_cache_bytes
            )));
        }
        let pre_pinned_other = self.pinned_decoded_cache_bytes(Some(prefix_key));
        if pre_pinned_other.saturating_add(est_decoded_bytes) > self.max_decoded_cache_bytes {
            return Err(MindfallError::Protocol(format!(
                "cannot upgrade KV page {page_ref} ({est_decoded_bytes} B): pinned decoded entries ({pre_pinned_other} B) block decoded cache cap ({} B)",
                self.max_decoded_cache_bytes
            )));
        }
        let t_dec0 = std::time::Instant::now();
        let (_meta_dec, (layers_k_f32, layers_v_f32)) =
            dequantize_mongrel_kv_bytes_to_f32(&raw_bytes)?;
        let decode_dequant_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
        if layers_k_f32
            .iter()
            .chain(layers_v_f32.iter())
            .any(|layer| layer.iter().any(|v| !v.is_finite()))
        {
            return Err(MindfallError::Validation(format!(
                "KV page {page_ref} contains non-finite FP32 tensor values"
            )));
        }
        let new_decoded_bytes =
            CachedDecodedKv::estimate_bytes(&layers_k_f32, &layers_v_f32, raw_bytes.len());
        if new_decoded_bytes > self.max_decoded_cache_bytes {
            return Err(MindfallError::Validation(format!(
                "KV page {page_ref} decoded size ({new_decoded_bytes} B) exceeds session decoded cache cap ({} B)",
                self.max_decoded_cache_bytes
            )));
        }
        let pinned_other = self.pinned_decoded_cache_bytes(Some(prefix_key));
        if pinned_other.saturating_add(new_decoded_bytes) > self.max_decoded_cache_bytes {
            return Err(MindfallError::Protocol(format!(
                "cannot upgrade KV page {page_ref} ({new_decoded_bytes} B): pinned decoded entries ({pinned_other} B) block decoded cache cap ({} B)",
                self.max_decoded_cache_bytes
            )));
        }
        let extra_bytes = new_decoded_bytes.saturating_sub(old_bytes);
        self.evict_decoded_lru_to_cap_excluding(extra_bytes, Some(prefix_key));
        let cached = self
            .decoded_cache
            .get_mut(prefix_key)
            .expect("upgrade target entry excluded from eviction");
        cached.layers_k_f32 = Arc::new(layers_k_f32);
        cached.layers_v_f32 = Arc::new(layers_v_f32);
        cached.tensors_materialized = true;
        cached.decoded_bytes = new_decoded_bytes;
        self.decoded_cache_bytes = self
            .decoded_cache_bytes
            .saturating_sub(old_bytes)
            .saturating_add(new_decoded_bytes);
        Ok(decode_dequant_ms)
    }

    fn prune_evicted_decoded(&mut self) {
        let mut to_remove = Vec::new();
        for (pk, entry) in &self.decoded_cache {
            if self.working_set.get(&entry.ws_key).is_none() {
                to_remove.push(pk.clone());
            }
        }
        for pk in to_remove {
            if let Some(removed) = self.decoded_cache.remove(&pk) {
                self.decoded_cache_bytes = self
                    .decoded_cache_bytes
                    .saturating_sub(removed.decoded_bytes);
            }
        }
    }

    /// Prepare one authorized `MongrelKV` v1/v2 page for execution.
    ///
    /// Security & correctness invariants:
    /// - Validates manifest scope, policy generation, temporal validity, fingerprints,
    ///   and both `.raw`/`.lat` file metadata size bounds BEFORE reading/decoding payload bytes.
    /// - Recomputes combined SHA-256 independently from disk bytes and verifies it via
    ///   `validate_header_before_map` (`P4.2`) against `manifest.checksum`.
    ///   NOTE: `manifest.checksum` is integrity-only and does not authenticate
    ///   `principal_scope`/`policy_generation` until signed manifests are introduced.
    /// - Retains at most ONE decoded FP32 tensor variant per `prefix_key`, pinned to
    ///   `(page_ref, checksum, cached_pos_offset, target_pos_offset)` and strictly bounded
    ///   by `max_decoded_cache_bytes`. Warm hits return the actual cached rebased tensors
    ///   (`cache_hit = true, rebased = false, decode_dequant_ms = 0.0, rope_rebase_ms = 0.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_page(
        &mut self,
        store: &MemoryPageStore,
        page_ref: &str,
        req_tenant: i64,
        req_repo: i64,
        snapshot_epoch: u64,
        min_policy_gen: u64,
        now_ns: i64,
        expected_tokenizer_fp: &str,
        expected_model_fp: &str,
        expected_adapter_fp: Option<&str>,
        expected_scope: MongrelKvScope,
        expected_quant: ExpectedPageQuant,
        cached_pos_offset: usize,
        target_pos_offset: usize,
    ) -> Result<PreparedKvPage> {
        self.prepare_page_with_mode(
            store,
            page_ref,
            req_tenant,
            req_repo,
            snapshot_epoch,
            min_policy_gen,
            now_ns,
            expected_tokenizer_fp,
            expected_model_fp,
            expected_adapter_fp,
            expected_scope,
            expected_quant,
            cached_pos_offset,
            target_pos_offset,
            PagePrepareMode::EagerF32,
        )
    }

    /// Prepare one authorized `MongrelKV` v1/v2 page in wire-only mode (`PagePrepareMode::WireOnly`),
    /// validating wire framing and BF16/FP16 finiteness in-place with zero FP32 tensor allocation
    /// when `cached_pos_offset == target_pos_offset`. Automatically upgrades to `EagerF32` when
    /// nonzero RoPE rebasing is requested.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_page_wire_only(
        &mut self,
        store: &MemoryPageStore,
        page_ref: &str,
        req_tenant: i64,
        req_repo: i64,
        snapshot_epoch: u64,
        min_policy_gen: u64,
        now_ns: i64,
        expected_tokenizer_fp: &str,
        expected_model_fp: &str,
        expected_adapter_fp: Option<&str>,
        expected_scope: MongrelKvScope,
        expected_quant: ExpectedPageQuant,
        cached_pos_offset: usize,
        target_pos_offset: usize,
    ) -> Result<PreparedKvPage> {
        self.prepare_page_with_mode(
            store,
            page_ref,
            req_tenant,
            req_repo,
            snapshot_epoch,
            min_policy_gen,
            now_ns,
            expected_tokenizer_fp,
            expected_model_fp,
            expected_adapter_fp,
            expected_scope,
            expected_quant,
            cached_pos_offset,
            target_pos_offset,
            PagePrepareMode::WireOnly,
        )
    }

    fn evict_warm_key_if_externally_revoked(
        &mut self,
        store: &MemoryPageStore,
        prefix_key: &str,
    ) -> Result<bool> {
        let cross_store = self
            .prefix_index
            .origin_store_root
            .as_deref()
            .is_some_and(|r| r != store.canonical_root());
        let check_rev = if cross_store {
            0
        } else {
            self.prefix_index
                .entry_observed_disk_rev(prefix_key)
                .map_or(self.prefix_index.reconciled_disk_revision(), |obs| {
                    obs.min(self.prefix_index.reconciled_disk_revision())
                })
        };
        if !store.prefix_index_may_have_external_tombstones_after(
            self.prefix_index.writer_id(),
            check_rev,
        ) {
            return Ok(false);
        }
        let on_disk = PrefixKvCacheIndex::load_from_store(store)?;
        let evicted = self.prefix_index.evict_key_if_superseded_by_disk(
            prefix_key,
            &on_disk,
            Some(&mut self.working_set),
        );
        if evicted {
            if let Some(prev) = self.decoded_cache.remove(prefix_key) {
                self.decoded_cache_bytes =
                    self.decoded_cache_bytes.saturating_sub(prev.decoded_bytes);
            }
        }
        Ok(evicted)
    }

    /// Prepare one authorized `MongrelKV` v1/v2 page with explicit `PagePrepareMode`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_page_with_mode(
        &mut self,
        store: &MemoryPageStore,
        page_ref: &str,
        req_tenant: i64,
        req_repo: i64,
        snapshot_epoch: u64,
        min_policy_gen: u64,
        now_ns: i64,
        expected_tokenizer_fp: &str,
        expected_model_fp: &str,
        expected_adapter_fp: Option<&str>,
        expected_scope: MongrelKvScope,
        expected_quant: ExpectedPageQuant,
        cached_pos_offset: usize,
        target_pos_offset: usize,
        prepare_mode: PagePrepareMode,
    ) -> Result<PreparedKvPage> {
        validate_positive_tenant_id(req_tenant)?;
        // Capture on-disk `PrefixKvCacheIndex` revision BEFORE reading/verifying manifest+payload
        // so a watcher invalidation racing mid-prepare can never be masked by a post-decode stamp.
        let prep_disk_rev = store.current_prefix_index_disk_revision();
        let effective_mode = if cached_pos_offset != target_pos_offset {
            PagePrepareMode::EagerF32
        } else {
            prepare_mode
        };
        // 1. Read ONLY the manifest first and enforce authorization (+ optional HMAC) BEFORE touching payload bytes.
        let manifest = store.read_manifest(page_ref)?;
        if let Some(ref key) = self.hmac_key {
            manifest.verify_hmac(key)?;
        }
        if manifest.principal_scope != (req_tenant, req_repo) {
            return Err(MindfallError::Authorization(format!(
                "KV page {page_ref} scope {:?} does not match requested ({req_tenant}, {req_repo})",
                manifest.principal_scope
            )));
        }
        if manifest.policy_generation < min_policy_gen {
            return Err(MindfallError::Authorization(format!(
                "KV page {page_ref} policy_generation {} revoked (min {min_policy_gen})",
                manifest.policy_generation
            )));
        }
        if now_ns < manifest.valid_from_ts || now_ns > manifest.valid_to_ts {
            return Err(MindfallError::Authorization(format!(
                "KV page {page_ref} not valid at timestamp {now_ns} ([{}, {}])",
                manifest.valid_from_ts, manifest.valid_to_ts
            )));
        }
        if manifest.tokenizer_fingerprint != expected_tokenizer_fp {
            return Err(MindfallError::Validation(format!(
                "KV page {page_ref} tokenizer mismatch"
            )));
        }
        if manifest.model_fingerprint != expected_model_fp {
            return Err(MindfallError::Validation(format!(
                "KV page {page_ref} model fingerprint mismatch"
            )));
        }
        if manifest.adapter_fingerprint.as_deref() != expected_adapter_fp {
            return Err(MindfallError::Validation(format!(
                "KV page {page_ref} adapter_fingerprint mismatch"
            )));
        }
        if manifest.representation_kind != "mongrel_kv" {
            return Err(MindfallError::Validation(format!(
                "KV page {page_ref} representation_kind '{}' != 'mongrel_kv'",
                manifest.representation_kind
            )));
        }
        manifest.validate_mongrel_kv_scope(expected_scope)?;
        let exp_manifest_quant = match expected_quant {
            ExpectedPageQuant::MixedV2 => ("mixed_v2", "mixed_v2"),
            ExpectedPageQuant::UniformV1(KvQuantKind::Bf16) => ("none", "bf16"),
            ExpectedPageQuant::UniformV1(KvQuantKind::Int8Group32) => ("int8_g32", "int8"),
            ExpectedPageQuant::UniformV1(KvQuantKind::Int4Group32) => ("int4_g32", "int4"),
        };
        if manifest.quantization != exp_manifest_quant.0 || manifest.dtype != exp_manifest_quant.1 {
            return Err(MindfallError::Validation(format!(
                "KV page {page_ref} manifest ({}/{}) != expected ({}/{})",
                manifest.quantization, manifest.dtype, exp_manifest_quant.0, exp_manifest_quant.1
            )));
        }
        if manifest.position_contract.is_empty() {
            return Err(MindfallError::Validation(format!(
                "KV page {page_ref} has empty position_contract"
            )));
        }

        let raw_path = store.root().join(format!("{page_ref}.raw"));
        let lat_path = store.root().join(format!("{page_ref}.lat"));

        // 1b. Opt-in SessionPinnedTrusted warm fast path: skip multi-MB disk read/SHA-256
        //     when manifest auth (+ HMAC if configured), checksum, and file (size, mtime_ns) match.
        if self.verification_mode == CacheVerificationMode::SessionPinnedTrusted {
            if let (Some((rl, rm)), Some((ll, lm))) = (
                file_size_and_mtime_ns(&raw_path),
                file_size_and_mtime_ns(&lat_path),
            ) {
                let matched_pk = self
                    .decoded_cache
                    .iter()
                    .find(|(_, c)| {
                        c.page_ref == page_ref
                            && c.checksum == manifest.checksum
                            && c.raw_len == rl
                            && c.raw_mtime_ns == rm
                            && c.lat_len == ll
                            && c.lat_mtime_ns == lm
                            && c.cached_pos_offset == cached_pos_offset
                            && c.target_pos_offset == target_pos_offset
                            && c.scope == expected_scope
                            && c.matches_manifest_span_metadata(&manifest)
                            && match expected_quant {
                                ExpectedPageQuant::MixedV2 => {
                                    c.format_version == Some(MONGREL_KV_VERSION_V2)
                                }
                                ExpectedPageQuant::UniformV1(_) => c.format_version.is_none(),
                            }
                    })
                    .map(|(pk, c)| {
                        (
                            pk.clone(),
                            c.format_version,
                            c.layer_quants.clone(),
                            c.constituent_memory_ids.clone(),
                        )
                    });
                if let Some((_cand_pk, fv, lqs, cached_constituents)) = matched_pk {
                    let key_input = MongrelKvPrefixKeyInput {
                        tenant_id: req_tenant,
                        repo_id: req_repo,
                        snapshot_epoch,
                        policy_generation: min_policy_gen,
                        ordered_revisions: Self::build_prefix_ordered_revisions(
                            &manifest,
                            &cached_constituents,
                        ),
                        tokenizer_fingerprint: expected_tokenizer_fp.to_string(),
                        model_fingerprint: expected_model_fp.to_string(),
                        adapter_fingerprint: expected_adapter_fp.map(str::to_string),
                        scope: expected_scope,
                        quant: expected_quant.key_quant(),
                        position_contract: manifest.position_contract.clone(),
                        format_version: fv,
                        layer_quants: lqs,
                        system_prompt_sha256: manifest.system_prompt_sha256.clone(),
                    };
                    let pk = key_input.compute_hex()?;
                    let _ = self.evict_warm_key_if_externally_revoked(store, &pk)?;
                    if self
                        .prefix_index
                        .lookup_by_key(&pk, Some(&mut self.working_set))
                        .as_deref()
                        == Some(page_ref)
                        && self.decoded_cache.get(&pk).is_some_and(|c| {
                            c.page_ref == page_ref
                                && c.checksum == manifest.checksum
                                && c.raw_len == rl
                                && c.raw_mtime_ns == rm
                                && c.lat_len == ll
                                && c.lat_mtime_ns == lm
                                && c.cached_pos_offset == cached_pos_offset
                                && c.target_pos_offset == target_pos_offset
                                && c.scope == expected_scope
                                && c.matches_manifest_span_metadata(&manifest)
                        })
                    {
                        self.lru_seq = self.lru_seq.saturating_add(1);
                        let seq = self.lru_seq;
                        let (cached_meta, needs_upgrade) = {
                            let c = self.decoded_cache.get(&pk).expect("checked present above");
                            (
                                c.meta.clone(),
                                effective_mode == PagePrepareMode::EagerF32
                                    && !c.tensors_materialized,
                            )
                        };
                        verify_manifest_matches_mongrel_kv_metadata(&manifest, &cached_meta)?;
                        let upgrade_ms = if needs_upgrade {
                            self.upgrade_cached_entry_to_f32(&pk)?
                        } else {
                            0.0
                        };
                        let cached = self
                            .decoded_cache
                            .get_mut(&pk)
                            .expect("checked present above");
                        cached.lru_seq = seq;
                        return Ok(PreparedKvPage {
                            page_ref: page_ref.to_string(),
                            prefix_key: pk.clone(),
                            cache_hit: true,
                            rebased: false,
                            decode_dequant_ms: upgrade_ms,
                            rope_rebase_ms: 0.0,
                            scope: cached.scope,
                            quant_label: cached.quant_label.clone(),
                            n_tokens: cached.n_tokens,
                            blob_bytes: cached.blob_bytes,
                            layers_k_f32: Arc::clone(&cached.layers_k_f32),
                            layers_v_f32: Arc::clone(&cached.layers_v_f32),
                            tensors_materialized: cached.tensors_materialized,
                            raw_mongrel_kv_bytes: Arc::clone(&cached.raw_mongrel_kv_bytes),
                            raw_mongrel_kv_sha256: cached.raw_mongrel_kv_sha256.clone(),
                            cached_pos_offset: cached.cached_pos_offset,
                            pos_offset: cached.target_pos_offset,
                            captured_token_origin: cached.captured_token_origin,
                            capture_contract: cached.capture_contract.clone(),
                            is_superpage: false,
                            session_id: self.session_id,
                            memory_id: cached.memory_id,
                            tenant_id: cached.tenant_id,
                            repo_id: cached.repo_id,
                            policy_generation: cached.policy_generation,
                            auth_generation: self.auth_generation,
                            valid_from_ts: cached.valid_from_ts,
                            valid_to_ts: cached.valid_to_ts,
                            is_mixed_v2: cached.meta.is_mixed_v2,
                            sources: vec![PreparedKvPageSource {
                                page_ref: page_ref.to_string(),
                                memory_id: cached.memory_id,
                                repo_id: cached.repo_id,
                                policy_generation: cached.policy_generation,
                                valid_from_ts: cached.valid_from_ts,
                                valid_to_ts: cached.valid_to_ts,
                                token_start: 0,
                                token_len: cached.n_tokens,
                                stripped_prefix_tokens: 0,
                            }],
                            source_prefix_keys: vec![pk],
                            constituent_memory_ids: cached.constituent_memory_ids.clone(),
                            chunk_spans: cached.chunk_spans.clone(),
                            rank0_chunk_id: cached.rank0_chunk_id.clone(),
                            chunk_layout_known: cached.chunk_layout_known,
                            _sealed: (),
                        });
                    }
                }
            }
        }

        // 2. Read `.raw` and `.lat` with bounded File::take (no metadata-vs-read TOCTOU race).
        let raw_stat = file_size_and_mtime_ns(&raw_path).unwrap_or((0, 0));
        let lat_stat = file_size_and_mtime_ns(&lat_path).unwrap_or((0, 0));
        let raw_bytes = read_bounded_file(&raw_path, MAX_MONGREL_KV_BLOB_BYTES)?;
        if sha256_bytes_hex(&raw_bytes) != manifest.content_hash {
            return Err(MindfallError::Validation(format!(
                "KV page {page_ref} corrupted raw payload (SHA-256 mismatch)"
            )));
        }
        let lat_bytes = read_bounded_file(&lat_path, MAX_MONGREL_KV_BLOB_BYTES)?;
        let recomputed_checksum = compute_combined_checksum(&raw_bytes, Some(&lat_bytes));

        // P4.2 header gate comparing manifest checksum against independently recomputed digest.
        let hdr = PageSecurityHeader {
            page_id: manifest.memory_id.max(0) as u64,
            principal_id: req_tenant,
            policy_generation: manifest.policy_generation,
            representation_fp: manifest.model_fingerprint.clone(),
            dims: vec![lat_bytes.len()],
            element_bytes: 1,
            payload_len: lat_bytes.len(),
            signature_hex: manifest.checksum.clone(),
        };
        validate_header_before_map(
            &hdr,
            expected_model_fp,
            &recomputed_checksum,
            min_policy_gen,
        )?;

        // 4. Zero-copy validate MongrelKV header / layer descriptors (no payload copy on warm hits).
        let meta = inspect_mongrel_kv_metadata(&lat_bytes)?;
        verify_manifest_matches_mongrel_kv_metadata(&manifest, &meta)?;
        let captured_token_origin = manifest.captured_token_origin.unwrap_or(0);
        if captured_token_origin.checked_add(meta.n_tokens).is_none() {
            return Err(MindfallError::Validation(format!(
                "KV page {page_ref} captured_token_origin ({captured_token_origin}) + n_tokens ({}) overflows u32",
                meta.n_tokens
            )));
        }
        let capture_contract = KvCaptureContract::from_manifest(&manifest);
        let quant_matches = match expected_quant {
            ExpectedPageQuant::UniformV1(q) => !meta.is_mixed_v2 && meta.quant == q,
            ExpectedPageQuant::MixedV2 => meta.is_mixed_v2,
        };
        if meta.scope != expected_scope || !quant_matches {
            return Err(MindfallError::Validation(format!(
                "KV page {page_ref} ({}/{}) does not match expected ({}/{})",
                meta.scope.as_str(),
                meta.effective_quant_str(),
                expected_scope.as_str(),
                expected_quant.as_str()
            )));
        }
        if meta.scope.is_k_only_mla() && !self.allow_mla_int4 {
            validate_mla_production_metadata(&meta)?;
        }

        // P0-1: Always enumerate raw `[mem:<id>]` headers independently of explicit spans or
        // byte-token mapping so packed pages cannot smuggle omitted constituents past
        // authorization or invalidation.
        let (raw_str_opt, raw_header_ids) = match std::str::from_utf8(&raw_bytes) {
            Ok(raw_str) => {
                let ids = extract_all_mem_header_ids(raw_str)?;
                (Some(raw_str), ids)
            }
            Err(_) => {
                if !manifest.chunk_spans.is_empty() || manifest.constituent_memory_ids.len() > 1 {
                    return Err(MindfallError::Authorization(format!(
                        "KV page {page_ref} raw payload is not valid UTF-8; packed constituent provenance cannot be verified"
                    )));
                }
                (None, Vec::new())
            }
        };

        let (resolved_chunk_spans, raw_layout_known) = if !manifest.chunk_spans.is_empty() {
            validate_mongrel_kv_chunk_spans(&manifest.chunk_spans, meta.n_tokens)?;
            // Fail closed if raw text declares any `[mem:<id>]` header omitted from explicit spans.
            for rid in &raw_header_ids {
                if !manifest.chunk_spans.iter().any(|sp| sp.id == *rid) {
                    return Err(MindfallError::Authorization(format!(
                        "KV page {page_ref} explicit chunk_spans omits raw [mem:{rid}] constituent header"
                    )));
                }
            }
            (manifest.chunk_spans.clone(), !manifest.chunk_layout_unknown)
        } else if !manifest.byte_token_map.is_empty() {
            if let Some(raw_str) = raw_str_opt {
                let spans = compute_mem_chunk_token_spans_from_offsets(
                    raw_str,
                    0,
                    &manifest.byte_token_map,
                    meta.n_tokens,
                )?;
                let bspans = extract_mem_chunk_byte_spans(raw_str);
                let all_raw_mapped = raw_header_ids
                    .iter()
                    .all(|rid| spans.iter().any(|sp| sp.id == *rid));
                let known =
                    !manifest.chunk_layout_unknown && spans.len() == bspans.len() && all_raw_mapped;
                (spans, known)
            } else {
                (Vec::new(), false)
            }
        } else {
            let mem_id_str = manifest.memory_id.to_string();
            let ambiguous_mem_tags = match raw_str_opt {
                Some(_) => {
                    raw_header_ids.len() > 1
                        || (raw_header_ids.len() == 1 && raw_header_ids[0] != mem_id_str)
                }
                None => true,
            };
            (
                Vec::new(),
                !manifest.chunk_layout_unknown && !ambiguous_mem_tags,
            )
        };
        let constituent_memory_ids =
            manifest.resolve_constituent_memory_ids(&resolved_chunk_spans, &raw_header_ids)?;
        // P2-1: Multi-constituent pages require complete mapped span coverage before sculpting.
        let chunk_layout_known = if constituent_memory_ids.len() > 1 {
            raw_layout_known
                && !resolved_chunk_spans.is_empty()
                && constituent_memory_ids.iter().all(|cid| {
                    let cid_s = cid.to_string();
                    resolved_chunk_spans.iter().any(|sp| sp.id == cid_s)
                })
        } else {
            raw_layout_known
        };

        let (format_version, layer_quants) = if meta.is_mixed_v2 {
            let mut lqs = meta.layer_quants.clone();
            lqs.sort_by_key(|&(lid, _)| lid);
            (Some(MONGREL_KV_VERSION_V2), Some(lqs))
        } else {
            (None, None)
        };
        let key_input = MongrelKvPrefixKeyInput {
            tenant_id: req_tenant,
            repo_id: req_repo,
            snapshot_epoch,
            policy_generation: min_policy_gen,
            ordered_revisions: Self::build_prefix_ordered_revisions(
                &manifest,
                &constituent_memory_ids,
            ),
            tokenizer_fingerprint: expected_tokenizer_fp.to_string(),
            model_fingerprint: expected_model_fp.to_string(),
            adapter_fingerprint: expected_adapter_fp.map(str::to_string),
            scope: expected_scope,
            quant: expected_quant.key_quant(),
            position_contract: manifest.position_contract.clone(),
            format_version,
            layer_quants: layer_quants.clone(),
            system_prompt_sha256: manifest.system_prompt_sha256.clone(),
        };
        let prefix_key = key_input.compute_hex()?;

        // 5. Warm hit fast path: require exact match on (prefix_key, page_ref, checksum,
        //    cached_pos_offset, target_pos_offset, expected_scope) AND live working-set residency.
        let _ = self.evict_warm_key_if_externally_revoked(store, &prefix_key)?;
        if let Some(hit_ref) = self
            .prefix_index
            .lookup_by_key(&prefix_key, Some(&mut self.working_set))
        {
            if hit_ref == page_ref {
                let is_exact_cached = self.decoded_cache.get(&prefix_key).is_some_and(|c| {
                    c.page_ref == page_ref
                        && c.checksum == recomputed_checksum
                        && c.cached_pos_offset == cached_pos_offset
                        && c.target_pos_offset == target_pos_offset
                        && c.scope == expected_scope
                        && c.matches_manifest_span_metadata(&manifest)
                });
                if is_exact_cached {
                    let needs_upgrade = effective_mode == PagePrepareMode::EagerF32
                        && !self
                            .decoded_cache
                            .get(&prefix_key)
                            .expect("checked present above")
                            .tensors_materialized;
                    let upgrade_ms = if needs_upgrade {
                        self.upgrade_cached_entry_to_f32(&prefix_key)?
                    } else {
                        0.0
                    };
                    self.lru_seq = self.lru_seq.saturating_add(1);
                    let seq = self.lru_seq;
                    let cached = self
                        .decoded_cache
                        .get_mut(&prefix_key)
                        .expect("checked present above");
                    cached.lru_seq = seq;
                    return Ok(PreparedKvPage {
                        page_ref: page_ref.to_string(),
                        prefix_key: prefix_key.clone(),
                        cache_hit: true,
                        rebased: false,
                        decode_dequant_ms: upgrade_ms,
                        rope_rebase_ms: 0.0,
                        scope: cached.scope,
                        quant_label: cached.quant_label.clone(),
                        n_tokens: cached.n_tokens,
                        blob_bytes: cached.blob_bytes,
                        layers_k_f32: Arc::clone(&cached.layers_k_f32),
                        layers_v_f32: Arc::clone(&cached.layers_v_f32),
                        tensors_materialized: cached.tensors_materialized,
                        raw_mongrel_kv_bytes: Arc::clone(&cached.raw_mongrel_kv_bytes),
                        raw_mongrel_kv_sha256: cached.raw_mongrel_kv_sha256.clone(),
                        cached_pos_offset: cached.cached_pos_offset,
                        pos_offset: cached.target_pos_offset,
                        captured_token_origin: cached.captured_token_origin,
                        capture_contract: cached.capture_contract.clone(),
                        is_superpage: false,
                        session_id: self.session_id,
                        memory_id: cached.memory_id,
                        tenant_id: cached.tenant_id,
                        repo_id: cached.repo_id,
                        policy_generation: cached.policy_generation,
                        auth_generation: self.auth_generation,
                        valid_from_ts: cached.valid_from_ts,
                        valid_to_ts: cached.valid_to_ts,
                        is_mixed_v2: cached.meta.is_mixed_v2,
                        sources: vec![PreparedKvPageSource {
                            page_ref: page_ref.to_string(),
                            memory_id: cached.memory_id,
                            repo_id: cached.repo_id,
                            policy_generation: cached.policy_generation,
                            valid_from_ts: cached.valid_from_ts,
                            valid_to_ts: cached.valid_to_ts,
                            token_start: 0,
                            token_len: cached.n_tokens,
                            stripped_prefix_tokens: 0,
                        }],
                        source_prefix_keys: vec![prefix_key],
                        constituent_memory_ids: cached.constituent_memory_ids.clone(),
                        chunk_spans: cached.chunk_spans.clone(),
                        rank0_chunk_id: cached.rank0_chunk_id.clone(),
                        chunk_layout_known: cached.chunk_layout_known,
                        _sealed: (),
                    });
                }
            }
        }

        // 6. Miss path: validate segmented layout directly (no second disk read/SHA-256),
        //    decode blob, dequantize (NEON + layer-parallel), rebase in parallel, and Arc-cache.
        let single_seg = [KvSegmentSpan {
            kind: KvSegmentKind::EvidenceBlock {
                memory_id: manifest.memory_id,
                principal_id: req_tenant,
            },
            token_start: 0,
            token_len: meta.n_tokens as usize,
        }];
        validate_segmented_layout(&single_seg, req_tenant)?;

        let (
            layers_k_f32,
            layers_v_f32,
            tensors_materialized,
            decode_dequant_ms,
            rebased,
            rope_rebase_ms,
        ) = if effective_mode == PagePrepareMode::WireOnly {
            let t_val0 = std::time::Instant::now();
            let _ = validate_mongrel_kv_wire_finite(&lat_bytes)?;
            let val_ms = t_val0.elapsed().as_secs_f64() * 1000.0;
            (Vec::new(), Vec::new(), false, val_ms, false, 0.0)
        } else {
            let t_dec0 = std::time::Instant::now();
            let (_meta_dec, (mut layers_k_f32, layers_v_f32)) =
                dequantize_mongrel_kv_bytes_to_f32(&lat_bytes)?;
            let decode_dequant_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;

            // Codex R16 P2: Reject non-finite tensor values before caching or returning.
            if layers_k_f32
                .iter()
                .chain(layers_v_f32.iter())
                .any(|layer| layer.iter().any(|v| !v.is_finite()))
            {
                return Err(MindfallError::Validation(format!(
                    "KV page {page_ref} contains non-finite FP32 tensor values"
                )));
            }

            let geom = BoltKvGeometry::nemotron_bolt_e4b();
            let has_local_layers = meta.has_local_layers();
            let global_indices: Vec<(usize, usize)> = meta
                .layer_quants
                .iter()
                .enumerate()
                .filter(|(_, &(lid, _))| {
                    meta.scope.is_dynamic_layer_set() || MongrelKvScope::is_global_layer(lid)
                })
                .map(|(idx, _)| {
                    let hd = meta
                        .layer_head_dims
                        .get(idx)
                        .copied()
                        .map(usize::from)
                        .unwrap_or(geom.global_head_dim);
                    (idx, hd)
                })
                .collect();

            let delta = (target_pos_offset as i128) - (cached_pos_offset as i128);
            let (rebased, rope_rebase_ms) = if delta == 0 {
                (false, 0.0)
            } else {
                // Codex R16 P2: Refuse nonzero-offset rebasing on scopes with local sliding-window layers
                // (e.g. fa_plus_22 L22) until validated local RoPE frequencies/window logic is implemented.
                if has_local_layers {
                    return Err(MindfallError::Validation(format!(
                        "KV page {page_ref} scope {:?} includes local sliding-window layers; nonzero RoPE rebase delta={delta} is unsupported",
                        meta.scope
                    )));
                }
                if meta.scope.is_k_only_mla() {
                    return Err(MindfallError::Validation(format!(
                        "KV page {page_ref} scope generic_mla (scope_id=9) places k_pe at [kv_lora_rank..head_dim); nonzero RoPE rebase delta={delta} is unsupported"
                    )));
                }
                let t_rb0 = std::time::Instant::now();
                let uniform_hd = global_indices
                    .first()
                    .map(|&(_, hd)| hd)
                    .filter(|&first_hd| global_indices.iter().all(|&(_, hd)| hd == first_hd));
                if let Some(table_hd) = uniform_hd {
                    let table =
                        PartialRopeDeltaTable::new(delta, table_hd, self.rope_dim, self.rope_base)?;
                    table.apply_layers_in_place(&mut layers_k_f32, &global_indices)?;
                } else {
                    for &(idx, hd) in &global_indices {
                        let table =
                            PartialRopeDeltaTable::new(delta, hd, self.rope_dim, self.rope_base)?;
                        table.apply_batch_in_place(&mut layers_k_f32[idx], hd)?;
                    }
                }
                (true, t_rb0.elapsed().as_secs_f64() * 1000.0)
            };
            (
                layers_k_f32,
                layers_v_f32,
                true,
                decode_dequant_ms,
                rebased,
                rope_rebase_ms,
            )
        };

        let raw_len = lat_bytes.len();
        let decoded_bytes = CachedDecodedKv::estimate_bytes(&layers_k_f32, &layers_v_f32, raw_len);
        if decoded_bytes > self.max_decoded_cache_bytes {
            return Err(MindfallError::Validation(format!(
                "KV page {page_ref} decoded size ({decoded_bytes} B) exceeds session decoded cache cap ({} B)",
                self.max_decoded_cache_bytes
            )));
        }
        // P1-4: Verify incoming decoded bytes fit alongside currently pinned decoded entries
        // BEFORE mutating `prefix_index` or `working_set` so a blocked candidate never evicts
        // or destabilizes already-selected superpage sources.
        let pinned_decoded = self.pinned_decoded_cache_bytes(Some(&prefix_key));
        if pinned_decoded.saturating_add(decoded_bytes) > self.max_decoded_cache_bytes {
            return Err(MindfallError::Protocol(format!(
                "cannot admit KV page {page_ref} ({decoded_bytes} B): pinned decoded entries ({pinned_decoded} B) block decoded cache cap ({} B)",
                self.max_decoded_cache_bytes
            )));
        }

        // Stamp this freshly verified page with `prep_disk_rev` captured at the START of
        // `prepare_page_with_mode` so (a) post-watcher re-admissions survive persist while
        // (b) a watcher invalidation racing mid-prepare still supersedes this page fail-closed.
        let effective_prep_rev = self
            .prefix_index
            .effective_stamp_rev_for_store(store, prep_disk_rev);
        self.prefix_index.insert_with_class_and_disk_rev(
            &key_input,
            page_ref,
            lat_bytes.len(),
            meta.n_tokens,
            PrefixObservationClass::PersistentWorkspace,
            Some(&mut self.working_set),
            effective_prep_rev,
        )?;
        // Always clear any prior decoded variant for this prefix_key after working-set admission
        // succeeds, before pruning/replacing.
        if let Some(prev) = self.decoded_cache.remove(&prefix_key) {
            self.decoded_cache_bytes = self.decoded_cache_bytes.saturating_sub(prev.decoded_bytes);
        }
        self.prune_evicted_decoded();

        let ws_key = PrefixKvCacheIndex::ws_cache_key(req_tenant, req_repo, &prefix_key);
        let quant_label = meta.effective_quant_str().to_string();
        let layers_k_arc = Arc::new(layers_k_f32);
        let layers_v_arc = Arc::new(layers_v_f32);
        let raw_mongrel_kv_sha256 = sha256_bytes_hex(&lat_bytes);
        let raw_mongrel_kv_arc = Arc::new(lat_bytes);
        let resolved_rank0_chunk_id = manifest.rank0_chunk_id.clone();

        self.evict_decoded_lru_to_cap(decoded_bytes);
        self.lru_seq = self.lru_seq.saturating_add(1);
        self.decoded_cache.insert(
            prefix_key.clone(),
            CachedDecodedKv {
                ws_key,
                page_ref: page_ref.to_string(),
                checksum: recomputed_checksum,
                raw_len: raw_stat.0,
                raw_mtime_ns: raw_stat.1,
                lat_len: lat_stat.0,
                lat_mtime_ns: lat_stat.1,
                cached_pos_offset,
                target_pos_offset,
                scope: meta.scope,
                quant_label: quant_label.clone(),
                format_version,
                layer_quants,
                meta: meta.clone(),
                memory_id: manifest.memory_id,
                tenant_id: req_tenant,
                repo_id: req_repo,
                policy_generation: manifest.policy_generation,
                valid_from_ts: manifest.valid_from_ts,
                valid_to_ts: manifest.valid_to_ts,
                n_tokens: meta.n_tokens,
                blob_bytes: raw_len,
                decoded_bytes,
                lru_seq: self.lru_seq,
                layers_k_f32: Arc::clone(&layers_k_arc),
                layers_v_f32: Arc::clone(&layers_v_arc),
                tensors_materialized,
                raw_mongrel_kv_bytes: Arc::clone(&raw_mongrel_kv_arc),
                raw_mongrel_kv_sha256: raw_mongrel_kv_sha256.clone(),
                captured_token_origin,
                capture_contract: capture_contract.clone(),
                manifest_chunk_spans: manifest.chunk_spans.clone(),
                manifest_constituent_memory_ids: manifest.constituent_memory_ids.clone(),
                byte_token_map: manifest.byte_token_map.clone(),
                manifest_chunk_layout_unknown: manifest.chunk_layout_unknown,
                constituent_memory_ids: constituent_memory_ids.clone(),
                chunk_spans: resolved_chunk_spans.clone(),
                rank0_chunk_id: resolved_rank0_chunk_id.clone(),
                chunk_layout_known,
            },
        );
        self.decoded_cache_bytes = self.decoded_cache_bytes.saturating_add(decoded_bytes);

        Ok(PreparedKvPage {
            page_ref: page_ref.to_string(),
            prefix_key: prefix_key.clone(),
            cache_hit: false,
            rebased,
            decode_dequant_ms,
            rope_rebase_ms,
            scope: meta.scope,
            quant_label,
            n_tokens: meta.n_tokens,
            blob_bytes: raw_len,
            layers_k_f32: layers_k_arc,
            layers_v_f32: layers_v_arc,
            tensors_materialized,
            raw_mongrel_kv_bytes: raw_mongrel_kv_arc,
            raw_mongrel_kv_sha256,
            cached_pos_offset,
            pos_offset: target_pos_offset,
            captured_token_origin,
            capture_contract,
            is_superpage: false,
            session_id: self.session_id,
            memory_id: manifest.memory_id,
            tenant_id: req_tenant,
            repo_id: req_repo,
            policy_generation: manifest.policy_generation,
            auth_generation: self.auth_generation,
            valid_from_ts: manifest.valid_from_ts,
            valid_to_ts: manifest.valid_to_ts,
            is_mixed_v2: meta.is_mixed_v2,
            sources: vec![PreparedKvPageSource {
                page_ref: page_ref.to_string(),
                memory_id: manifest.memory_id,
                repo_id: req_repo,
                policy_generation: manifest.policy_generation,
                valid_from_ts: manifest.valid_from_ts,
                valid_to_ts: manifest.valid_to_ts,
                token_start: 0,
                token_len: meta.n_tokens,
                stripped_prefix_tokens: 0,
            }],
            source_prefix_keys: vec![prefix_key],
            constituent_memory_ids,
            chunk_spans: resolved_chunk_spans,
            rank0_chunk_id: resolved_rank0_chunk_id,
            chunk_layout_known,
            _sealed: (),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_f32_bits_eq(a: &[f32], b: &[f32], ctx: &str) {
        assert_eq!(a.len(), b.len(), "{ctx}: len mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{ctx}[{i}]: {x} (0x{:08x}) != {y} (0x{:08x})",
                x.to_bits(),
                y.to_bits()
            );
        }
    }

    #[test]
    fn dequantize_mongrel_kv_matches_scalar_bit_exact_all_formats() {
        // 1. Bf16 (odd length, -0.0, +0.0, subnormals, inf, NaN, extremes).
        let mut bf16_bytes = Vec::new();
        let samples: [u16; 13] = [
            0x0000, 0x8000, 0x0001, 0x007f, 0x0080, 0x3f80, 0xbf80, 0x7f7f, 0xff7f, 0x7f80, 0xff80,
            0x7fc0, 0x7fc1,
        ];
        for s in samples {
            bf16_bytes.extend_from_slice(&s.to_le_bytes());
        }
        for i in 0u16..100 {
            bf16_bytes.extend_from_slice(&(i.wrapping_mul(641)).to_le_bytes());
        }
        let n_bf16 = bf16_bytes.len() / 2;
        let s_bf16 =
            dequantize_mongrel_kv_tensor_to_f32_scalar(&bf16_bytes, &[], KvQuantKind::Bf16, n_bf16)
                .unwrap();
        let f_bf16 =
            dequantize_mongrel_kv_tensor_to_f32(&bf16_bytes, &[], KvQuantKind::Bf16, n_bf16)
                .unwrap();
        assert_f32_bits_eq(&s_bf16, &f_bf16, "bf16_odd_special");

        // 2. Int8Group32 covering all -128..=127 byte values across varied FP16 scales
        //    (positive, negative, zero, subnormal, normal).
        let scale_bits: [u16; 8] = [
            0x0000, 0x8000, 0x0001, 0x03ff, 0x3c00, 0xbc00, 0x2a13, 0xae51,
        ];
        let mut i8_data = Vec::with_capacity(256);
        for b in 0u8..=255 {
            i8_data.push(b);
        }
        let mut i8_scales = Vec::with_capacity(16);
        for sb in scale_bits {
            i8_scales.extend_from_slice(&sb.to_le_bytes());
        }
        let s_i8 = dequantize_mongrel_kv_tensor_to_f32_scalar(
            &i8_data,
            &i8_scales,
            KvQuantKind::Int8Group32,
            256,
        )
        .unwrap();
        let f_i8 = dequantize_mongrel_kv_tensor_to_f32(
            &i8_data,
            &i8_scales,
            KvQuantKind::Int8Group32,
            256,
        )
        .unwrap();
        assert_f32_bits_eq(&s_i8, &f_i8, "int8_all_values");

        // 3. Int4Group32 covering ALL 256 packed byte values (0x00..=0xFF -> 512 elements).
        let mut i4_data = Vec::with_capacity(256);
        for b in 0u8..=255 {
            i4_data.push(b);
        }
        let mut i4_scales = Vec::with_capacity(32);
        for g in 0..16 {
            let sb = scale_bits[g % scale_bits.len()];
            i4_scales.extend_from_slice(&sb.to_le_bytes());
        }
        let s_i4 = dequantize_mongrel_kv_tensor_to_f32_scalar(
            &i4_data,
            &i4_scales,
            KvQuantKind::Int4Group32,
            512,
        )
        .unwrap();
        let f_i4 = dequantize_mongrel_kv_tensor_to_f32(
            &i4_data,
            &i4_scales,
            KvQuantKind::Int4Group32,
            512,
        )
        .unwrap();
        assert_f32_bits_eq(&s_i4, &f_i4, "int4_all_256_packed");
    }

    #[test]
    fn dequantize_mongrel_kv_page_parallel_matches_sequential_exact() {
        let scope = MongrelKvScope::Fa5To23GlobalOnly;
        let n_tokens = 128u32; // 128 * 2 * 512 = 131_072 elems per layer -> parallel path
        let n_el = (n_tokens as usize) * 2 * 512;
        let mut layers = Vec::new();
        for &lid in scope.layer_ids() {
            let lq = match lid {
                23 => KvQuantKind::Bf16,
                17 => KvQuantKind::Int8Group32,
                _ => KvQuantKind::Int4Group32,
            };
            let k_src: Vec<f32> = (0..n_el)
                .map(|i| (((i + lid as usize * 17) as f32) * 0.013).sin() * 0.6)
                .collect();
            let v_src: Vec<f32> = (0..n_el)
                .map(|i| (((i + lid as usize * 29) as f32) * 0.017).cos() * 0.6)
                .collect();
            let (k_data, k_scales_f16) = quantize_tensor_to_mongrel_kv(&k_src, lq).unwrap();
            let (v_data, v_scales_f16) = quantize_tensor_to_mongrel_kv(&v_src, lq).unwrap();
            layers.push(MongrelKvLayerBlob {
                layer_id: lid,
                head_dim: 512,
                is_global: true,
                quant: Some(lq),
                k_data,
                v_data,
                k_scales_f16,
                v_scales_f16,
            });
        }
        let page = MongrelKvPageBlob {
            scope,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens,
            n_kv_heads: 2,
            is_mixed_v2: true,
            layers,
        };
        let (par_k, par_v) = dequantize_mongrel_kv_page_to_f32(&page).unwrap();
        for (idx, l) in page.layers.iter().enumerate() {
            let eff_q = l.effective_quant(page.quant);
            let seq_k =
                dequantize_mongrel_kv_tensor_to_f32_scalar(&l.k_data, &l.k_scales_f16, eff_q, n_el)
                    .unwrap();
            let seq_v =
                dequantize_mongrel_kv_tensor_to_f32_scalar(&l.v_data, &l.v_scales_f16, eff_q, n_el)
                    .unwrap();
            assert_f32_bits_eq(&seq_k, &par_k[idx], &format!("par_k_layer_{}", l.layer_id));
            assert_f32_bits_eq(&seq_v, &par_v[idx], &format!("par_v_layer_{}", l.layer_id));
        }
    }

    #[test]
    fn inspect_mongrel_kv_metadata_matches_full_decode_and_rejects_corruption() {
        let scope = MongrelKvScope::Fa5To23GlobalOnly;
        let n_tokens = 2u32;
        let n_el = (n_tokens as usize) * 2 * 512;
        let z = vec![0.0f32; n_el];
        let mut layers = Vec::new();
        for &lid in scope.layer_ids() {
            let lq = if lid == 23 {
                KvQuantKind::Bf16
            } else {
                KvQuantKind::Int8Group32
            };
            let (kd, ks) = quantize_tensor_to_mongrel_kv(&z, lq).unwrap();
            let (vd, vs) = quantize_tensor_to_mongrel_kv(&z, lq).unwrap();
            layers.push(MongrelKvLayerBlob {
                layer_id: lid,
                head_dim: 512,
                is_global: true,
                quant: Some(lq),
                k_data: kd,
                v_data: vd,
                k_scales_f16: ks,
                v_scales_f16: vs,
            });
        }
        let wire = encode_mongrel_kv_blob_v2(&MongrelKvPageBlob {
            scope,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens,
            n_kv_heads: 2,
            is_mixed_v2: true,
            layers,
        })
        .unwrap();
        let meta = inspect_mongrel_kv_metadata(&wire).unwrap();
        assert_eq!(meta.version, MONGREL_KV_VERSION_V2);
        assert!(meta.is_mixed_v2);
        assert_eq!(meta.scope, scope);
        assert_eq!(meta.n_tokens, n_tokens);
        assert_eq!(
            meta.layer_quants,
            vec![
                (5, KvQuantKind::Int8Group32),
                (11, KvQuantKind::Int8Group32),
                (17, KvQuantKind::Int8Group32),
                (23, KvQuantKind::Bf16),
            ]
        );

        let mut bad_magic = wire.clone();
        bad_magic[0] = b'X';
        assert!(inspect_mongrel_kv_metadata(&bad_magic).is_err());

        let mut trailing = wire.clone();
        trailing.push(0);
        assert!(inspect_mongrel_kv_metadata(&trailing).is_err());

        let mut bad_res = wire.clone();
        bad_res[MONGREL_KV_HEADER_BYTES + 6] = 1;
        assert!(inspect_mongrel_kv_metadata(&bad_res).is_err());

        let mut bad_lq = wire.clone();
        bad_lq[MONGREL_KV_HEADER_BYTES + 4] = 0;
        assert!(inspect_mongrel_kv_metadata(&bad_lq).is_err());
    }

    #[test]
    fn prepare_page_warm_hit_uses_arc_and_catches_tampering_and_empty_contract() {
        let scope = MongrelKvScope::Fa5To23GlobalOnly;
        let n_tokens = 2u32;
        let n_el = (n_tokens as usize) * 2 * 512;
        let z: Vec<f32> = (0..n_el).map(|i| ((i as f32) * 0.01).sin()).collect();
        let mut layers = Vec::new();
        for &lid in scope.layer_ids() {
            let lq = if lid == 23 {
                KvQuantKind::Bf16
            } else {
                KvQuantKind::Int8Group32
            };
            let (kd, ks) = quantize_tensor_to_mongrel_kv(&z, lq).unwrap();
            let (vd, vs) = quantize_tensor_to_mongrel_kv(&z, lq).unwrap();
            layers.push(MongrelKvLayerBlob {
                layer_id: lid,
                head_dim: 512,
                is_global: true,
                quant: Some(lq),
                k_data: kd,
                v_data: vd,
                k_scales_f16: ks,
                v_scales_f16: vs,
            });
        }
        let wire = encode_mongrel_kv_blob_v2(&MongrelKvPageBlob {
            scope,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens,
            n_kv_heads: 2,
            is_mixed_v2: true,
            layers,
        })
        .unwrap();
        let raw = b"arc test body".to_vec();
        let checksum = compute_combined_checksum(&raw, Some(&wire));
        let manifest = MemoryPageManifest {
            memory_id: 10,
            revision_id: 1,
            parent_id: None,
            lineage_id: 10,
            principal_scope: (1, 1),
            policy_generation: 2,
            transaction_generation: 1,
            valid_from_ts: 1,
            valid_to_ts: i64::MAX,
            content_hash: sha256_bytes_hex(&raw),
            source_byte_ranges: vec![(0, raw.len())],
            tokenizer_fingerprint: "tok-a".into(),
            token_ids: vec![1, 2],
            byte_token_map: vec![],
            embedder_fingerprint: "emb-a".into(),
            representation_kind: "mongrel_kv".into(),
            model_fingerprint: "bolt-a".into(),
            adapter_fingerprint: None,
            layer_set: scope.layer_ids().to_vec(),
            shape: vec![4, n_tokens as usize, 2],
            dtype: "mixed_v2".into(),
            quantization: "mixed_v2".into(),
            position_contract: "abs_rope_sw512".into(),
            payload_reference: "p_arc".into(),
            checksum,
            manifest_hmac_hex: None,
            ..Default::default()
        };
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(dir.path()).unwrap();
        store
            .stage_and_publish(
                &manifest,
                &PagePayload {
                    raw_bytes: raw,
                    latent_blob: Some(wire.clone()),
                },
            )
            .unwrap();
        let mut session = MongrelKvPageSession::new(
            WorkingSetBudget {
                max_bytes: 4 * 1024 * 1024,
                max_entries: 8,
            },
            128,
            1_000_000.0,
        );
        let cold = session
            .prepare_page(
                &store,
                "p_arc",
                1,
                1,
                1,
                2,
                100,
                "tok-a",
                "bolt-a",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                32,
            )
            .unwrap();
        let warm = session
            .prepare_page(
                &store,
                "p_arc",
                1,
                1,
                1,
                2,
                100,
                "tok-a",
                "bolt-a",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                32,
            )
            .unwrap();
        assert!(warm.cache_hit);
        assert!(Arc::ptr_eq(&cold.layers_k_f32, &warm.layers_k_f32));
        assert!(Arc::ptr_eq(&cold.layers_v_f32, &warm.layers_v_f32));

        // Tampering with `.lat` bytes on disk must fail closed even after a warm hit.
        let mut tampered = wire.clone();
        tampered[MONGREL_KV_HEADER_BYTES + 24] ^= 0xFF;
        std::fs::write(dir.path().join("p_arc.lat"), tampered).unwrap();
        assert!(session
            .prepare_page(
                &store,
                "p_arc",
                1,
                1,
                1,
                2,
                100,
                "tok-a",
                "bolt-a",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                32,
            )
            .is_err());

        // Restore valid `.lat`, then tamper with `.raw` bytes -> must fail closed.
        std::fs::write(dir.path().join("p_arc.lat"), &wire).unwrap();
        std::fs::write(dir.path().join("p_arc.raw"), b"tampered body").unwrap();
        assert!(session
            .prepare_page(
                &store,
                "p_arc",
                1,
                1,
                1,
                2,
                100,
                "tok-a",
                "bolt-a",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                32,
            )
            .is_err());

        // Restore valid `.raw`, then tamper with `.manifest.json` checksum -> must fail closed.
        std::fs::write(dir.path().join("p_arc.raw"), b"arc test body").unwrap();
        let mut bad_man = manifest.clone();
        bad_man.checksum = "0".repeat(64);
        std::fs::write(
            dir.path().join("p_arc.manifest.json"),
            serde_json::to_vec(&bad_man).unwrap(),
        )
        .unwrap();
        assert!(session
            .prepare_page(
                &store,
                "p_arc",
                1,
                1,
                1,
                2,
                100,
                "tok-a",
                "bolt-a",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                32,
            )
            .is_err());

        // Empty position_contract with VALID `.raw`/`.lat` payloads must fail specifically on position_contract.
        let dir2 = tempfile::tempdir().unwrap();
        let store2 = MemoryPageStore::open(dir2.path()).unwrap();
        let mut empty_pc = manifest;
        empty_pc.payload_reference = "p_empty_pc".into();
        empty_pc.position_contract.clear();
        store2
            .stage_and_publish(
                &empty_pc,
                &PagePayload {
                    raw_bytes: b"arc test body".to_vec(),
                    latent_blob: Some(wire),
                },
            )
            .unwrap();
        let empty_err = session
            .prepare_page(
                &store2,
                "p_empty_pc",
                1,
                1,
                1,
                2,
                100,
                "tok-a",
                "bolt-a",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                32,
            )
            .unwrap_err();
        assert!(
            empty_err.to_string().contains("position_contract"),
            "expected position_contract error, got {empty_err}"
        );
    }

    #[test]
    fn dequantize_mongrel_kv_bytes_matches_decoded_bit_exact_v1_and_v2() {
        let scope = MongrelKvScope::Fa5To23GlobalOnly;
        let n_tokens = 128u32;
        let n_kv_heads = 2u16;
        let geom = BoltKvGeometry::nemotron_bolt_e4b();
        let make_vals = |seed_init: u64, n: usize| -> Vec<f32> {
            let mut s = seed_init;
            (0..n)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (((s >> 40) as f32) / (1u32 << 24) as f32 - 0.5) * 1.4
                })
                .collect()
        };

        for q in [
            KvQuantKind::Bf16,
            KvQuantKind::Int8Group32,
            KvQuantKind::Int4Group32,
        ] {
            let mut layers = Vec::new();
            for (li, &lid) in scope.layer_ids().iter().enumerate() {
                let hd = geom.global_head_dim as u16;
                let n_el = (n_tokens as usize) * (n_kv_heads as usize) * (hd as usize);
                let (k_data, k_scales_f16) =
                    quantize_tensor_to_mongrel_kv(&make_vals(0x100 + li as u64, n_el), q).unwrap();
                let (v_data, v_scales_f16) =
                    quantize_tensor_to_mongrel_kv(&make_vals(0x200 + li as u64, n_el), q).unwrap();
                layers.push(MongrelKvLayerBlob {
                    layer_id: lid,
                    head_dim: hd,
                    is_global: true,
                    quant: None,
                    k_data,
                    v_data,
                    k_scales_f16,
                    v_scales_f16,
                });
            }
            let wire = encode_mongrel_kv_blob(&MongrelKvPageBlob {
                scope,
                quant: q,
                group_size: q.group_size(),
                n_tokens,
                n_kv_heads,
                is_mixed_v2: false,
                layers,
            })
            .unwrap();
            let decoded = decode_mongrel_kv_blob(&wire).unwrap();
            let (k_ref, v_ref) = dequantize_mongrel_kv_page_to_f32(&decoded).unwrap();
            let (meta, (k_fast, v_fast)) = dequantize_mongrel_kv_bytes_to_f32(&wire).unwrap();
            assert!(!meta.is_mixed_v2);
            assert_eq!(meta.quant, q);
            for li in 0..k_ref.len() {
                assert_eq!(
                    k_ref[li].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    k_fast[li].iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                assert_eq!(
                    v_ref[li].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    v_fast[li].iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
        }

        for (l23_q, rest_q) in [
            (KvQuantKind::Int8Group32, KvQuantKind::Int4Group32),
            (KvQuantKind::Bf16, KvQuantKind::Int8Group32),
        ] {
            let mut layers = Vec::new();
            for (li, &lid) in scope.layer_ids().iter().enumerate() {
                let lq = if lid == 23 { l23_q } else { rest_q };
                let hd = geom.global_head_dim as u16;
                let n_el = (n_tokens as usize) * (n_kv_heads as usize) * (hd as usize);
                let (k_data, k_scales_f16) =
                    quantize_tensor_to_mongrel_kv(&make_vals(0x300 + li as u64, n_el), lq).unwrap();
                let (v_data, v_scales_f16) =
                    quantize_tensor_to_mongrel_kv(&make_vals(0x400 + li as u64, n_el), lq).unwrap();
                layers.push(MongrelKvLayerBlob {
                    layer_id: lid,
                    head_dim: hd,
                    is_global: true,
                    quant: Some(lq),
                    k_data,
                    v_data,
                    k_scales_f16,
                    v_scales_f16,
                });
            }
            let wire = encode_mongrel_kv_blob_v2(&MongrelKvPageBlob {
                scope,
                quant: KvQuantKind::Bf16,
                group_size: 0,
                n_tokens,
                n_kv_heads,
                is_mixed_v2: true,
                layers,
            })
            .unwrap();
            let decoded = decode_mongrel_kv_blob(&wire).unwrap();
            let (k_ref, v_ref) = dequantize_mongrel_kv_page_to_f32(&decoded).unwrap();
            let (meta, (k_fast, v_fast)) = dequantize_mongrel_kv_bytes_to_f32(&wire).unwrap();
            assert!(meta.is_mixed_v2);
            for li in 0..k_ref.len() {
                assert_eq!(
                    k_ref[li].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    k_fast[li].iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                assert_eq!(
                    v_ref[li].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    v_fast[li].iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn session_pinned_trusted_and_manifest_hmac_fail_closed() {
        let scope = MongrelKvScope::Fa5To23GlobalOnly;
        let n_tokens = 32u32;
        let geom = BoltKvGeometry::nemotron_bolt_e4b();
        let mut layers = Vec::new();
        for &lid in scope.layer_ids() {
            let lq = if lid == 23 {
                KvQuantKind::Int8Group32
            } else {
                KvQuantKind::Int4Group32
            };
            let n_el = (n_tokens as usize) * geom.global_nkv * geom.global_head_dim;
            let (k_data, k_scales_f16) =
                quantize_tensor_to_mongrel_kv(&vec![0.25f32; n_el], lq).unwrap();
            let (v_data, v_scales_f16) =
                quantize_tensor_to_mongrel_kv(&vec![-0.5f32; n_el], lq).unwrap();
            layers.push(MongrelKvLayerBlob {
                layer_id: lid,
                head_dim: geom.global_head_dim as u16,
                is_global: true,
                quant: Some(lq),
                k_data,
                v_data,
                k_scales_f16,
                v_scales_f16,
            });
        }
        let wire = encode_mongrel_kv_blob_v2(&MongrelKvPageBlob {
            scope,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens,
            n_kv_heads: geom.global_nkv as u16,
            is_mixed_v2: true,
            layers,
        })
        .unwrap();
        let raw = b"trusted hmac test body".to_vec();
        let checksum = compute_combined_checksum(&raw, Some(&wire));
        let key = b"super-secret-page-hmac-key-32b!!".to_vec();
        let wrong_key = b"wrong-secret-page-hmac-key-32b!!".to_vec();
        let mut manifest = MemoryPageManifest {
            memory_id: 77,
            revision_id: 1,
            parent_id: None,
            lineage_id: 77,
            principal_scope: (1, 1),
            policy_generation: 3,
            transaction_generation: 1,
            valid_from_ts: 1,
            valid_to_ts: i64::MAX,
            content_hash: sha256_bytes_hex(&raw),
            source_byte_ranges: vec![(0, raw.len())],
            tokenizer_fingerprint: "tok-h".into(),
            token_ids: vec![1, 2],
            byte_token_map: vec![],
            embedder_fingerprint: "emb-h".into(),
            representation_kind: "mongrel_kv".into(),
            model_fingerprint: "bolt-h".into(),
            adapter_fingerprint: None,
            layer_set: scope.layer_ids().to_vec(),
            shape: vec![4, n_tokens as usize, geom.global_nkv],
            dtype: "mixed_v2".into(),
            quantization: "mixed_v2".into(),
            position_contract: "abs_rope_sw512".into(),
            payload_reference: "p_hmac".into(),
            checksum,
            manifest_hmac_hex: None,
            ..Default::default()
        };
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(dir.path()).unwrap();

        // Unsigned manifest must fail closed when session requires HMAC.
        store
            .stage_and_publish(
                &manifest,
                &PagePayload {
                    raw_bytes: raw.clone(),
                    latent_blob: Some(wire.clone()),
                },
            )
            .unwrap();
        let mut session = MongrelKvPageSession::new(
            WorkingSetBudget {
                max_bytes: 4 * 1024 * 1024,
                max_entries: 8,
            },
            128,
            1_000_000.0,
        );
        session.set_hmac_key(Some(key.clone()));
        assert!(session
            .prepare_page(
                &store,
                "p_hmac",
                1,
                1,
                1,
                3,
                100,
                "tok-h",
                "bolt-h",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                32,
            )
            .is_err());

        // Sign manifest and publish under a fresh page_ref -> valid key passes; wrong key fails; tampered fields fail.
        manifest.payload_reference = "p_hmac_signed".into();
        manifest.sign_hmac(&key).unwrap();
        manifest.verify_hmac(&key).unwrap();
        assert!(manifest.verify_hmac(&wrong_key).is_err());
        let mut tampered_scope = manifest.clone();
        tampered_scope.principal_scope = (2, 1);
        assert!(tampered_scope.verify_hmac(&key).is_err());
        let mut tampered_pol = manifest.clone();
        tampered_pol.policy_generation = 99;
        assert!(tampered_pol.verify_hmac(&key).is_err());
        let mut tampered_chk = manifest.clone();
        tampered_chk.checksum = "f".repeat(64);
        assert!(tampered_chk.verify_hmac(&key).is_err());

        store
            .stage_and_publish(
                &manifest,
                &PagePayload {
                    raw_bytes: raw.clone(),
                    latent_blob: Some(wire.clone()),
                },
            )
            .unwrap();
        let cold = session
            .prepare_page(
                &store,
                "p_hmac_signed",
                1,
                1,
                1,
                3,
                100,
                "tok-h",
                "bolt-h",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                32,
            )
            .unwrap();
        assert!(!cold.cache_hit);

        session.set_verification_mode(CacheVerificationMode::SessionPinnedTrusted);
        let warm = session
            .prepare_page(
                &store,
                "p_hmac_signed",
                1,
                1,
                1,
                3,
                100,
                "tok-h",
                "bolt-h",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                32,
            )
            .unwrap();
        assert!(warm.cache_hit);
        assert!(!warm.rebased);
        assert!(Arc::ptr_eq(&cold.layers_k_f32, &warm.layers_k_f32));
        assert!(Arc::ptr_eq(&cold.layers_v_f32, &warm.layers_v_f32));

        // Wrong HMAC key rejects even in SessionPinnedTrusted mode.
        session.set_hmac_key(Some(wrong_key));
        assert!(session
            .prepare_page(
                &store,
                "p_hmac_signed",
                1,
                1,
                1,
                3,
                100,
                "tok-h",
                "bolt-h",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                32,
            )
            .is_err());
        session.set_hmac_key(Some(key));

        // Modifying `.raw` size triggers fallback to StrictDiskHash -> fails closed.
        std::fs::write(
            dir.path().join("p_hmac_signed.raw"),
            b"longer tampered raw payload",
        )
        .unwrap();
        assert!(session
            .prepare_page(
                &store,
                "p_hmac_signed",
                1,
                1,
                1,
                3,
                100,
                "tok-h",
                "bolt-h",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                32,
            )
            .is_err());

        // Restore `.raw`, then change `.lat` size -> fails closed.
        std::fs::write(dir.path().join("p_hmac_signed.raw"), &raw).unwrap();
        let mut bigger_lat = wire.clone();
        bigger_lat.push(0xAA);
        std::fs::write(dir.path().join("p_hmac_signed.lat"), bigger_lat).unwrap();
        assert!(session
            .prepare_page(
                &store,
                "p_hmac_signed",
                1,
                1,
                1,
                3,
                100,
                "tok-h",
                "bolt-h",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                32,
            )
            .is_err());

        // Codex R15 P2-01: Debug formatting MUST NOT expose HMAC secret bytes.
        let dbg = format!("{session:?}");
        assert!(dbg.contains("hmac_configured: true"));
        assert!(!dbg.contains("super-secret"));
        assert!(!dbg.contains("115, 117, 112"));

        // Codex R15 P2-02: SessionPinnedTrusted rejects tampered manifest.shape.
        std::fs::write(dir.path().join("p_hmac_signed.lat"), &wire).unwrap();
        let mut bad_shape = manifest.clone();
        bad_shape.payload_reference = "p_bad_shape".into();
        bad_shape.shape = vec![99, 99, 99];
        bad_shape.manifest_hmac_hex = None;
        let dir_s = tempfile::tempdir().unwrap();
        let store_s = MemoryPageStore::open(dir_s.path()).unwrap();
        store_s
            .stage_and_publish(
                &bad_shape,
                &PagePayload {
                    raw_bytes: raw.clone(),
                    latent_blob: Some(wire.clone()),
                },
            )
            .unwrap();
        let mut sess_s = MongrelKvPageSession::new(
            WorkingSetBudget {
                max_bytes: 4 * 1024 * 1024,
                max_entries: 8,
            },
            128,
            1_000_000.0,
        );
        // Valid page first under p_shape_ok, then overwrite only manifest.shape on disk.
        let mut ok_shape = bad_shape;
        ok_shape.payload_reference = "p_shape_ok".into();
        ok_shape.shape = vec![4, n_tokens as usize, geom.global_nkv];
        store_s
            .stage_and_publish(
                &ok_shape,
                &PagePayload {
                    raw_bytes: raw.clone(),
                    latent_blob: Some(wire.clone()),
                },
            )
            .unwrap();
        sess_s
            .prepare_page(
                &store_s,
                "p_shape_ok",
                1,
                1,
                1,
                3,
                100,
                "tok-h",
                "bolt-h",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                32,
            )
            .unwrap();
        sess_s.set_verification_mode(CacheVerificationMode::SessionPinnedTrusted);
        let mut tampered_shape = ok_shape.clone();
        tampered_shape.shape = vec![99, n_tokens as usize, geom.global_nkv];
        std::fs::write(
            dir_s.path().join("p_shape_ok.manifest.json"),
            serde_json::to_vec(&tampered_shape).unwrap(),
        )
        .unwrap();
        assert!(sess_s
            .prepare_page(
                &store_s,
                "p_shape_ok",
                1,
                1,
                1,
                3,
                100,
                "tok-h",
                "bolt-h",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                32,
            )
            .is_err());

        // Codex R15 P1-02: load_verified_for_cartridge binds auth + payload bytes under one lock.
        let key_c = b"super-secret-page-hmac-key-32b!!";
        let (m_ok, r_ok, l_ok) = store
            .load_verified_for_cartridge("p_hmac_signed", Some(key_c))
            .unwrap();
        assert_eq!(m_ok.payload_reference, "p_hmac_signed");
        assert_eq!(r_ok, raw);
        assert_eq!(l_ok.as_deref(), Some(wire.as_slice()));
        let mut swapped = wire.clone();
        swapped[MONGREL_KV_HEADER_BYTES + 24] ^= 0xFF;
        std::fs::write(dir.path().join("p_hmac_signed.lat"), swapped).unwrap();
        assert!(store
            .load_verified_for_cartridge("p_hmac_signed", Some(key_c))
            .is_err());
    }

    #[test]
    fn default_decoded_cache_holds_4120_token_champion_page_and_caches_sha256() {
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(dir.path()).unwrap();
        let geom = BoltKvGeometry::nemotron_bolt_e4b();
        let scope = MongrelKvScope::Fa5To23GlobalOnly;
        let n_tokens: u32 = 4120;
        let raw = b"champion 4120-token synthetic evidence body".to_vec();
        let layer_ids = scope.layer_ids();
        let mut layers = Vec::with_capacity(layer_ids.len());
        for &lid in layer_ids {
            let q = if lid == 23 {
                KvQuantKind::Int8Group32
            } else {
                KvQuantKind::Int4Group32
            };
            let elems = (n_tokens as usize) * geom.global_nkv * geom.global_head_dim;
            let k_f32 = vec![0.125f32; elems];
            let v_f32 = vec![-0.125f32; elems];
            let (kq, ks) = quantize_tensor_to_mongrel_kv(&k_f32, q).unwrap();
            let (vq, vs) = quantize_tensor_to_mongrel_kv(&v_f32, q).unwrap();
            layers.push(MongrelKvLayerBlob {
                layer_id: lid,
                head_dim: geom.global_head_dim as u16,
                is_global: true,
                quant: Some(q),
                k_data: kq,
                k_scales_f16: ks,
                v_data: vq,
                v_scales_f16: vs,
            });
        }
        let blob = MongrelKvPageBlob {
            scope,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens,
            n_kv_heads: geom.global_nkv as u16,
            is_mixed_v2: true,
            layers,
        };
        let wire = encode_mongrel_kv_blob_v2(&blob).unwrap();
        let expected_raw_sha = sha256_bytes_hex(&wire);
        let manifest = MemoryPageManifest {
            memory_id: 42,
            revision_id: 1,
            parent_id: None,
            lineage_id: 42,
            principal_scope: (1, 1),
            policy_generation: 3,
            transaction_generation: 1,
            valid_from_ts: 1,
            valid_to_ts: i64::MAX,
            content_hash: sha256_bytes_hex(&raw),
            source_byte_ranges: vec![(0, raw.len())],
            tokenizer_fingerprint: "tok-4120".into(),
            token_ids: vec![1, 2],
            byte_token_map: vec![],
            embedder_fingerprint: "emb-4120".into(),
            representation_kind: "mongrel_kv".into(),
            model_fingerprint: "bolt-4120".into(),
            adapter_fingerprint: None,
            layer_set: layer_ids.to_vec(),
            shape: vec![layer_ids.len(), n_tokens as usize, geom.global_nkv],
            dtype: "mixed_v2".into(),
            quantization: "mixed_v2".into(),
            position_contract: "abs_rope_sw512".into(),
            payload_reference: "p4120".into(),
            checksum: compute_combined_checksum(&raw, Some(&wire)),
            manifest_hmac_hex: None,
            ..Default::default()
        };
        store
            .stage_and_publish(
                &manifest,
                &PagePayload {
                    raw_bytes: raw,
                    latent_blob: Some(wire.clone()),
                },
            )
            .unwrap();

        let mut sess = MongrelKvPageSession::new(
            WorkingSetBudget {
                max_bytes: 64 * 1024 * 1024,
                max_entries: 16,
            },
            128,
            1_000_000.0,
        );
        assert_eq!(sess.max_decoded_cache_bytes(), 256 * 1024 * 1024);
        let cold = sess
            .prepare_page(
                &store,
                "p4120",
                1,
                1,
                1,
                3,
                100,
                "tok-4120",
                "bolt-4120",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                0,
            )
            .unwrap();
        assert!(!cold.cache_hit);
        assert_eq!(sess.decoded_cache_len(), 1);
        assert!(sess.decoded_cache_bytes() > 150 * 1024 * 1024);
        assert_eq!(cold.raw_mongrel_kv_sha256(), expected_raw_sha);
        assert!(sess
            .authorize_prepared_page_for_turn(&cold, 1, None, 1, 3, 100, true)
            .is_ok());

        let warm = sess
            .prepare_page(
                &store,
                "p4120",
                1,
                1,
                1,
                3,
                100,
                "tok-4120",
                "bolt-4120",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                0,
            )
            .unwrap();
        assert!(warm.cache_hit);
        assert_eq!(warm.raw_mongrel_kv_sha256(), expected_raw_sha);
        assert!(Arc::ptr_eq(
            &cold.raw_mongrel_kv_bytes_arc(),
            &warm.raw_mongrel_kv_bytes_arc()
        ));

        // Shrinking the cap below the page footprint fails closed directly in prepare_page (M5)
        // without caching or returning an unauthorizable page.
        let mut small_sess = MongrelKvPageSession::new(
            WorkingSetBudget {
                max_bytes: 64 * 1024 * 1024,
                max_entries: 16,
            },
            128,
            1_000_000.0,
        )
        .with_max_decoded_cache_bytes(64 * 1024 * 1024);
        assert_eq!(small_sess.max_decoded_cache_bytes(), 64 * 1024 * 1024);
        let err = small_sess
            .prepare_page(
                &store,
                "p4120",
                1,
                1,
                1,
                3,
                100,
                "tok-4120",
                "bolt-4120",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                0,
            )
            .unwrap_err();
        assert!(
            matches!(err, MindfallError::Validation(ref msg) if msg.contains("exceeds session decoded cache cap")),
            "unexpected error: {err:?}"
        );
        assert_eq!(small_sess.decoded_cache_len(), 0);
    }

    #[test]
    fn f16_to_f32_exact_ieee754_all_65536_values() {
        for h in 0u16..=u16::MAX {
            let sign = if (h & 0x8000) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = (h >> 10) & 0x1F;
            let frac = h & 0x03FF;
            let got = f16_to_f32(h);
            if exp == 0 {
                if frac == 0 {
                    assert_eq!(got.to_bits(), ((h as u32) & 0x8000) << 16, "h={h:#06x}");
                } else {
                    let expected = sign * (frac as f32) * (2.0f32).powi(-24);
                    assert_eq!(got.to_bits(), expected.to_bits(), "subnormal h={h:#06x}");
                }
            } else if exp == 0x1F {
                if frac == 0 {
                    assert!(got.is_infinite() && got.is_sign_positive() == (sign > 0.0));
                } else {
                    assert!(got.is_nan(), "NaN h={h:#06x}");
                }
            } else {
                let expected =
                    sign * (1.0 + (frac as f32) / 1024.0) * (2.0f32).powi(exp as i32 - 15);
                assert_eq!(got.to_bits(), expected.to_bits(), "normal h={h:#06x}");
            }
        }
        assert_eq!(f16_to_f32(0x0001), (2.0f32).powi(-24));
        assert_eq!(f16_to_f32(0x0200), (2.0f32).powi(-15));
        assert_eq!(f16_to_f32(0x03FF), 1023.0 * (2.0f32).powi(-24));
        assert!(bf16_to_f32(f32_to_bf16(f32::from_bits(0x7F80_0001))).is_nan());
    }

    #[test]
    fn quantize_and_dequantize_subnormal_and_overflow_guards() {
        let mut src = vec![0.0f32; 32];
        for (i, v) in src.iter_mut().enumerate() {
            *v = if i % 2 == 0 { 1e-4 } else { -1e-4 };
        }
        for (quant, max_err) in [
            (KvQuantKind::Int4Group32, 2e-5f32),
            (KvQuantKind::Int8Group32, 2e-6f32),
        ] {
            let (data, scales) = quantize_tensor_to_mongrel_kv(&src, quant).unwrap();
            let decoded = dequantize_mongrel_kv_tensor_to_f32(&data, &scales, quant, 32).unwrap();
            for (&orig, &dec) in src.iter().zip(decoded.iter()) {
                assert!(
                    (orig - dec).abs() <= max_err,
                    "quant={quant:?} orig={orig} dec={dec}"
                );
            }
            let mut inf_scales = vec![0u8; 2];
            inf_scales.copy_from_slice(&0x7C00u16.to_le_bytes());
            assert!(dequantize_mongrel_kv_tensor_to_f32(&data, &inf_scales, quant, 32).is_err());
            let mut nan_scales = vec![0u8; 2];
            nan_scales.copy_from_slice(&0x7E00u16.to_le_bytes());
            assert!(dequantize_mongrel_kv_tensor_to_f32(&data, &nan_scales, quant, 32).is_err());
        }

        let mut nan_in = vec![0.0f32; 32];
        nan_in[3] = f32::NAN;
        assert!(quantize_tensor_to_mongrel_kv(&nan_in, KvQuantKind::Int4Group32).is_err());
        assert!(quantize_tensor_to_mongrel_kv(&nan_in, KvQuantKind::Int8Group32).is_err());

        let overflow_in = vec![1e6f32; 32];
        assert!(quantize_tensor_to_mongrel_kv(&overflow_in, KvQuantKind::Int4Group32).is_err());
    }

    #[test]
    fn plan_authorized_kv_injection_with_hmac_enforces_signature() {
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(dir.path()).unwrap();
        let key = b"0123456789abcdef0123456789abcdef";
        let scope = MongrelKvScope::Fa5To23GlobalOnly;
        let geom = BoltKvGeometry::nemotron_bolt_e4b();
        let n_tokens: u32 = 8;
        let raw = b"hmac planner test payload".to_vec();
        let mut layers = Vec::with_capacity(scope.layer_ids().len());
        for &lid in scope.layer_ids() {
            let elems = (n_tokens as usize) * geom.global_nkv * geom.global_head_dim;
            let k_f32 = vec![0.125f32; elems];
            let v_f32 = vec![-0.125f32; elems];
            let (kq, ks) = quantize_tensor_to_mongrel_kv(&k_f32, KvQuantKind::Int8Group32).unwrap();
            let (vq, vs) = quantize_tensor_to_mongrel_kv(&v_f32, KvQuantKind::Int8Group32).unwrap();
            layers.push(MongrelKvLayerBlob {
                layer_id: lid,
                head_dim: geom.global_head_dim as u16,
                is_global: true,
                quant: None,
                k_data: kq,
                k_scales_f16: ks,
                v_data: vq,
                v_scales_f16: vs,
            });
        }
        let blob = MongrelKvPageBlob {
            scope,
            quant: KvQuantKind::Int8Group32,
            group_size: 32,
            n_tokens,
            n_kv_heads: geom.global_nkv as u16,
            is_mixed_v2: false,
            layers,
        };
        let wire = encode_mongrel_kv_blob(&blob).unwrap();
        let mut manifest = MemoryPageManifest {
            memory_id: 7,
            revision_id: 1,
            parent_id: None,
            lineage_id: 7,
            principal_scope: (1, 1),
            policy_generation: 2,
            transaction_generation: 1,
            valid_from_ts: 1,
            valid_to_ts: i64::MAX,
            content_hash: sha256_bytes_hex(&raw),
            source_byte_ranges: vec![(0, raw.len())],
            tokenizer_fingerprint: "tok-h".into(),
            token_ids: vec![1, 2],
            byte_token_map: vec![],
            embedder_fingerprint: "emb-h".into(),
            representation_kind: "mongrel_kv".into(),
            model_fingerprint: "bolt-h".into(),
            adapter_fingerprint: None,
            layer_set: scope.layer_ids().to_vec(),
            shape: vec![scope.layer_ids().len(), n_tokens as usize, geom.global_nkv],
            dtype: "int8".into(),
            quantization: "int8_g32".into(),
            position_contract: "abs_rope_sw512".into(),
            payload_reference: "p_hmac".into(),
            checksum: compute_combined_checksum(&raw, Some(&wire)),
            manifest_hmac_hex: None,
            ..Default::default()
        };
        store
            .stage_and_publish(
                &manifest,
                &PagePayload {
                    raw_bytes: raw.clone(),
                    latent_blob: Some(wire.clone()),
                },
            )
            .unwrap();
        let mut ws = WorkingSetController::new(WorkingSetBudget {
            max_bytes: 16 * 1024 * 1024,
            max_entries: 8,
        });
        assert!(plan_authorized_kv_injection_any_with_hmac(
            &store,
            &mut ws,
            &["p_hmac".into()],
            1,
            1,
            1,
            1,
            100,
            "tok-h",
            "bolt-h",
            None,
            scope,
            ExpectedPageQuant::UniformV1(KvQuantKind::Int8Group32),
            0,
            0,
            Some(key),
        )
        .is_err());

        manifest.payload_reference = "p_hmac_signed".into();
        manifest.sign_hmac(key).unwrap();
        store
            .stage_and_publish(
                &manifest,
                &PagePayload {
                    raw_bytes: raw,
                    latent_blob: Some(wire),
                },
            )
            .unwrap();
        let plan = plan_authorized_kv_injection_any_with_hmac(
            &store,
            &mut ws,
            &["p_hmac_signed".into()],
            1,
            1,
            1,
            1,
            100,
            "tok-h",
            "bolt-h",
            None,
            scope,
            ExpectedPageQuant::UniformV1(KvQuantKind::Int8Group32),
            0,
            0,
            Some(key),
        )
        .unwrap();
        assert_eq!(plan.total_evidence_tokens, n_tokens as usize);
        assert_eq!(plan.slots.len(), 1);

        assert!(plan_authorized_kv_injection_any_with_hmac(
            &store,
            &mut ws,
            &["p_hmac_signed".into()],
            1,
            1,
            1,
            1,
            100,
            "tok-h",
            "bolt-h",
            None,
            scope,
            ExpectedPageQuant::UniformV1(KvQuantKind::Int8Group32),
            0,
            0,
            Some(b"wrong-key-0123456789abcdef012345"),
        )
        .is_err());
    }

    #[test]
    fn prefix_key_and_injection_plan_enforce_system_prompt_sha256() {
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(dir.path()).unwrap();
        let scope = MongrelKvScope::Fa5To23GlobalOnly;
        let quant = KvQuantKind::Int8Group32;
        let geom = BoltKvGeometry::nemotron_bolt_e4b();
        let n_tokens: u32 = 8;
        let elems = (n_tokens as usize) * geom.global_nkv * geom.global_head_dim;
        let k_f32 = vec![0.125f32; elems];
        let v_f32 = vec![-0.125f32; elems];
        let mut layers = Vec::with_capacity(scope.layer_ids().len());
        for &lid in scope.layer_ids() {
            let (kq, ks) = quantize_tensor_to_mongrel_kv(&k_f32, quant).unwrap();
            let (vq, vs) = quantize_tensor_to_mongrel_kv(&v_f32, quant).unwrap();
            layers.push(MongrelKvLayerBlob {
                layer_id: lid,
                head_dim: geom.global_head_dim as u16,
                is_global: true,
                quant: None,
                k_data: kq,
                k_scales_f16: ks,
                v_data: vq,
                v_scales_f16: vs,
            });
        }
        let blob = MongrelKvPageBlob {
            is_mixed_v2: false,
            scope,
            quant,
            group_size: 32,
            n_tokens,
            n_kv_heads: geom.global_nkv as u16,
            layers,
        };
        let wire = encode_mongrel_kv_blob(&blob).unwrap();
        let raw = b"sys-prompt-page".to_vec();
        let sys_a = sha256_bytes_hex(b"system prompt v1");
        let sys_b = sha256_bytes_hex(b"system prompt v2");

        let mk_manifest = |pref: &str, mem_id: i64, sys: Option<String>| MemoryPageManifest {
            memory_id: mem_id,
            revision_id: 1,
            parent_id: None,
            lineage_id: mem_id,
            principal_scope: (1, 1),
            policy_generation: 2,
            transaction_generation: 1,
            valid_from_ts: 0,
            valid_to_ts: 1000,
            content_hash: sha256_bytes_hex(&raw),
            source_byte_ranges: vec![(0, raw.len())],
            tokenizer_fingerprint: "tok-s".into(),
            token_ids: vec![1, 2],
            byte_token_map: vec![],
            embedder_fingerprint: "emb-s".into(),
            representation_kind: "mongrel_kv".into(),
            model_fingerprint: "bolt-s".into(),
            adapter_fingerprint: None,
            layer_set: scope.layer_ids().to_vec(),
            shape: vec![scope.layer_ids().len(), n_tokens as usize, geom.global_nkv],
            dtype: "int8".into(),
            quantization: "int8_g32".into(),
            position_contract: "abs_rope".into(),
            payload_reference: pref.into(),
            checksum: compute_combined_checksum(&raw, Some(&wire)),
            system_prompt_sha256: sys,
            ..Default::default()
        };

        store
            .stage_and_publish(
                &mk_manifest("p_sys_a", 1, Some(sys_a.clone())),
                &PagePayload {
                    raw_bytes: raw.clone(),
                    latent_blob: Some(wire.clone()),
                },
            )
            .unwrap();
        store
            .stage_and_publish(
                &mk_manifest("p_sys_b", 1, Some(sys_b.clone())),
                &PagePayload {
                    raw_bytes: raw.clone(),
                    latent_blob: Some(wire.clone()),
                },
            )
            .unwrap();
        store
            .stage_and_publish(
                &mk_manifest("p_sys_none", 2, None),
                &PagePayload {
                    raw_bytes: raw,
                    latent_blob: Some(wire),
                },
            )
            .unwrap();

        let mut ws = WorkingSetController::new(WorkingSetBudget {
            max_bytes: 16 * 1024 * 1024,
            max_entries: 16,
        });

        // 1. Different system_prompt_sha256 MUST produce distinct exact-prefix cache keys!
        let plan_a = plan_authorized_kv_injection_any_with_hmac_and_system_prompt(
            &store,
            &mut ws,
            &["p_sys_a".into()],
            1,
            1,
            1,
            1,
            100,
            "tok-s",
            "bolt-s",
            None,
            scope,
            ExpectedPageQuant::UniformV1(quant),
            0,
            0,
            None,
            Some(&sys_a),
        )
        .unwrap();
        let plan_b = plan_authorized_kv_injection_any_with_hmac_and_system_prompt(
            &store,
            &mut ws,
            &["p_sys_b".into()],
            1,
            1,
            1,
            1,
            100,
            "tok-s",
            "bolt-s",
            None,
            scope,
            ExpectedPageQuant::UniformV1(quant),
            0,
            0,
            None,
            Some(&sys_b),
        )
        .unwrap();
        assert_ne!(plan_a.prefix_key, plan_b.prefix_key);

        // 2. Explicit expected_system_prompt_sha256 rejects mismatch AND rejects missing (None)!
        assert!(
            plan_authorized_kv_injection_any_with_hmac_and_system_prompt(
                &store,
                &mut ws,
                &["p_sys_a".into()],
                1,
                1,
                1,
                1,
                100,
                "tok-s",
                "bolt-s",
                None,
                scope,
                ExpectedPageQuant::UniformV1(quant),
                0,
                0,
                None,
                Some(&sys_b),
            )
            .is_err()
        );
        assert!(
            plan_authorized_kv_injection_any_with_hmac_and_system_prompt(
                &store,
                &mut ws,
                &["p_sys_none".into()],
                1,
                1,
                1,
                1,
                100,
                "tok-s",
                "bolt-s",
                None,
                scope,
                ExpectedPageQuant::UniformV1(quant),
                0,
                0,
                None,
                Some(&sys_a),
            )
            .is_err()
        );

        // 3. Multi-page plan with conflicting system_prompt_sha256 fails closed even without explicit expected!
        assert!(plan_authorized_kv_injection_any_with_hmac(
            &store,
            &mut ws,
            &["p_sys_a".into(), "p_sys_b".into()],
            1,
            1,
            1,
            1,
            100,
            "tok-s",
            "bolt-s",
            None,
            scope,
            ExpectedPageQuant::UniformV1(quant),
            0,
            0,
            None,
        )
        .is_err());
    }

    #[test]
    fn prepare_page_rejects_oversized_decoded_page_explicitly() {
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(dir.path()).unwrap();
        let scope = MongrelKvScope::Fa5To23GlobalOnly;
        let geom = BoltKvGeometry::nemotron_bolt_e4b();
        let n_tokens: u32 = 2;
        let raw = b"oversized test raw payload".to_vec();
        let mut layers = Vec::with_capacity(scope.layer_ids().len());
        for &lid in scope.layer_ids() {
            let elems = (n_tokens as usize) * geom.global_nkv * geom.global_head_dim;
            let k_f32 = vec![0.125f32; elems];
            let v_f32 = vec![-0.125f32; elems];
            let (kq, ks) = quantize_tensor_to_mongrel_kv(&k_f32, KvQuantKind::Int8Group32).unwrap();
            let (vq, vs) = quantize_tensor_to_mongrel_kv(&v_f32, KvQuantKind::Int8Group32).unwrap();
            layers.push(MongrelKvLayerBlob {
                layer_id: lid,
                head_dim: geom.global_head_dim as u16,
                is_global: true,
                quant: None,
                k_data: kq,
                k_scales_f16: ks,
                v_data: vq,
                v_scales_f16: vs,
            });
        }
        let blob = MongrelKvPageBlob {
            scope,
            quant: KvQuantKind::Int8Group32,
            group_size: 32,
            n_tokens,
            n_kv_heads: geom.global_nkv as u16,
            is_mixed_v2: false,
            layers,
        };
        let wire = encode_mongrel_kv_blob(&blob).unwrap();
        let manifest = MemoryPageManifest {
            memory_id: 9,
            revision_id: 1,
            parent_id: None,
            lineage_id: 9,
            principal_scope: (1, 1),
            policy_generation: 2,
            transaction_generation: 1,
            valid_from_ts: 1,
            valid_to_ts: i64::MAX,
            content_hash: sha256_bytes_hex(&raw),
            source_byte_ranges: vec![(0, raw.len())],
            tokenizer_fingerprint: "tok-o".into(),
            token_ids: vec![1, 2],
            byte_token_map: vec![],
            embedder_fingerprint: "emb-o".into(),
            representation_kind: "mongrel_kv".into(),
            model_fingerprint: "bolt-o".into(),
            adapter_fingerprint: None,
            layer_set: scope.layer_ids().to_vec(),
            shape: vec![scope.layer_ids().len(), n_tokens as usize, geom.global_nkv],
            dtype: "int8".into(),
            quantization: "int8_g32".into(),
            position_contract: "abs_rope_sw512".into(),
            payload_reference: "p_oversized".into(),
            checksum: compute_combined_checksum(&raw, Some(&wire)),
            manifest_hmac_hex: None,
            ..Default::default()
        };
        store
            .stage_and_publish(
                &manifest,
                &PagePayload {
                    raw_bytes: raw,
                    latent_blob: Some(wire),
                },
            )
            .unwrap();

        let mut sess = MongrelKvPageSession::new(
            WorkingSetBudget {
                max_bytes: 16 * 1024 * 1024,
                max_entries: 8,
            },
            64,
            1_000_000.0,
        );
        sess.max_decoded_cache_bytes = 64; // smaller than decoded tensor bytes
        let err = sess
            .prepare_page(
                &store,
                "p_oversized",
                1,
                1,
                1,
                1,
                100,
                "tok-o",
                "bolt-o",
                None,
                scope,
                ExpectedPageQuant::UniformV1(KvQuantKind::Int8Group32),
                0,
                0,
            )
            .unwrap_err();
        assert!(
            matches!(err, MindfallError::Validation(ref msg) if msg.contains("exceeds session decoded cache cap")),
            "unexpected error: {err:?}"
        );
        assert!(sess.prefix_index.state.entries.is_empty());
    }

    #[allow(clippy::too_many_arguments)]
    fn publish_test_v2_page(
        store: &MemoryPageStore,
        page_ref: &str,
        memory_id: i64,
        tenant_id: i64,
        repo_id: i64,
        scope: MongrelKvScope,
        n_tokens: u32,
        policy_generation: u64,
        valid_from_ts: i64,
        valid_to_ts: i64,
        seed: f32,
    ) -> (MongrelKvPageBlob, Vec<u8>) {
        let geom = BoltKvGeometry::nemotron_bolt_e4b();
        let layers: Vec<MongrelKvLayerBlob> = scope
            .layer_ids()
            .iter()
            .enumerate()
            .map(|(li, &lid)| {
                let is_global = MongrelKvScope::is_global_layer(lid);
                let head_dim = if is_global {
                    geom.global_head_dim
                } else {
                    geom.local_head_dim
                };
                let n_el = (n_tokens as usize) * geom.global_nkv * head_dim;
                let k_vals: Vec<f32> = (0..n_el)
                    .map(|i| (((i + li * 7) % 19) as f32 - 9.0) * 0.04 + seed)
                    .collect();
                let v_vals: Vec<f32> = (0..n_el)
                    .map(|i| (((i + li * 11) % 17) as f32 - 8.0) * 0.03 - seed)
                    .collect();
                let lq = if lid == 23 {
                    KvQuantKind::Int8Group32
                } else {
                    KvQuantKind::Int4Group32
                };
                let (k_data, k_scales_f16) = quantize_tensor_to_mongrel_kv(&k_vals, lq).unwrap();
                let (v_data, v_scales_f16) = quantize_tensor_to_mongrel_kv(&v_vals, lq).unwrap();
                MongrelKvLayerBlob {
                    layer_id: lid,
                    head_dim: head_dim as u16,
                    is_global,
                    quant: Some(lq),
                    k_data,
                    k_scales_f16,
                    v_data,
                    v_scales_f16,
                }
            })
            .collect();
        let blob = MongrelKvPageBlob {
            scope,
            quant: KvQuantKind::Int8Group32,
            group_size: 0,
            n_tokens,
            n_kv_heads: geom.global_nkv as u16,
            is_mixed_v2: true,
            layers,
        };
        let wire = encode_mongrel_kv_blob_v2(&blob).unwrap();
        let raw = format!("raw-page-{page_ref}-mem-{memory_id}").into_bytes();
        let manifest = MemoryPageManifest {
            memory_id,
            revision_id: 1,
            parent_id: None,
            lineage_id: memory_id,
            principal_scope: (tenant_id, repo_id),
            policy_generation,
            transaction_generation: 1,
            valid_from_ts,
            valid_to_ts,
            content_hash: sha256_bytes_hex(&raw),
            source_byte_ranges: vec![(0, raw.len())],
            tokenizer_fingerprint: "tok-v1-fp".into(),
            token_ids: vec![1; n_tokens as usize],
            byte_token_map: vec![],
            embedder_fingerprint: "emb-v1-fp".into(),
            representation_kind: "mongrel_kv".into(),
            model_fingerprint: "bolt-e4b-fp".into(),
            adapter_fingerprint: None,
            layer_set: scope.layer_ids().to_vec(),
            shape: vec![scope.layer_ids().len(), n_tokens as usize, geom.global_nkv],
            dtype: "mixed_v2".into(),
            quantization: "mixed_v2".into(),
            position_contract: "abs_rope_sw512".into(),
            payload_reference: page_ref.into(),
            checksum: compute_combined_checksum(&raw, Some(&wire)),
            manifest_hmac_hex: None,
            ..Default::default()
        };
        store
            .stage_and_publish(
                &manifest,
                &PagePayload {
                    raw_bytes: raw,
                    latent_blob: Some(wire.clone()),
                },
            )
            .unwrap();
        (blob, wire)
    }

    #[test]
    fn compose_superpage_rebased_v2_preserves_page0_and_v_exact_and_shifts_k_rope() {
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(dir.path().join("pages")).unwrap();
        let scope = MongrelKvScope::Fa5To23GlobalOnly;
        let (blob0, _) =
            publish_test_v2_page(&store, "sp_p0", 10, 1, 1, scope, 3, 5, 10, 500, 0.05);
        let (blob1, _) =
            publish_test_v2_page(&store, "sp_p1", 11, 1, 1, scope, 2, 3, 20, 400, -0.07);

        let mut sess = MongrelKvPageSession::new(
            WorkingSetBudget {
                max_bytes: 32 * 1024 * 1024,
                max_entries: 16,
            },
            128,
            1_000_000.0,
        );
        let p0 = sess
            .prepare_page(
                &store,
                "sp_p0",
                1,
                1,
                1,
                3,
                100,
                "tok-v1-fp",
                "bolt-e4b-fp",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                0,
            )
            .unwrap();
        let p1 = sess
            .prepare_page(
                &store,
                "sp_p1",
                1,
                1,
                1,
                3,
                100,
                "tok-v1-fp",
                "bolt-e4b-fp",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                0,
            )
            .unwrap();

        let sp = sess
            .compose_superpage(&[p0.clone(), p1.clone()], 64)
            .unwrap();
        assert!(sp.is_mixed_v2());
        assert_eq!(sp.n_tokens, 5);
        assert_eq!(sp.policy_generation(), 3);
        assert_eq!(sp.valid_from_ts(), 20);
        assert_eq!(sp.valid_to_ts(), 400);
        assert_eq!(sp.sources().len(), 2);
        assert_eq!(sp.sources()[0].memory_id, 10);
        assert_eq!(sp.sources()[0].token_start, 0);
        assert_eq!(sp.sources()[0].token_len, 3);
        assert_eq!(sp.sources()[1].memory_id, 11);
        assert_eq!(sp.sources()[1].token_start, 3);
        assert_eq!(sp.sources()[1].token_len, 2);

        // Verify raw wire bytes preserve page 0 K and both pages' V verbatim.
        let sp_blob = decode_mongrel_kv_blob(sp.raw_mongrel_kv_bytes()).unwrap();
        assert_eq!(sp_blob.n_tokens, 5);
        assert!(sp_blob.is_mixed_v2);
        for li in 0..sp_blob.layers.len() {
            let l0 = &blob0.layers[li];
            let l1 = &blob1.layers[li];
            let ls = &sp_blob.layers[li];
            assert_eq!(&ls.k_data[..l0.k_data.len()], l0.k_data.as_slice());
            assert_eq!(
                &ls.k_scales_f16[..l0.k_scales_f16.len()],
                l0.k_scales_f16.as_slice()
            );
            let mut exp_v_data = l0.v_data.clone();
            exp_v_data.extend_from_slice(&l1.v_data);
            assert_eq!(ls.v_data, exp_v_data);
            let mut exp_v_scales = l0.v_scales_f16.clone();
            exp_v_scales.extend_from_slice(&l1.v_scales_f16);
            assert_eq!(ls.v_scales_f16, exp_v_scales);
        }

        // Verify wire-only superpage does NOT eagerly materialize FP32 tensors, and lazy
        // `materialize_f32()` matches the quantized wire bytes and exact delta=3 RoPE reference.
        assert!(!sp.tensors_materialized());
        assert!(sp.layers_k_f32.is_empty());
        assert!(sp.layers_v_f32.is_empty());
        let (sp_k_f32, sp_v_f32) = sp.materialize_f32().unwrap();
        let (_, (wire_k_f32, wire_v_f32)) =
            dequantize_mongrel_kv_bytes_to_f32(sp.raw_mongrel_kv_bytes()).unwrap();
        let geom = BoltKvGeometry::nemotron_bolt_e4b();
        let mut exp_k1 = (*p1.layers_k_f32).clone();
        let global_idx: Vec<(usize, usize)> = (0..exp_k1.len())
            .map(|i| (i, geom.global_head_dim))
            .collect();
        PartialRopeDeltaTable::new(3, geom.global_head_dim, 128, 1_000_000.0)
            .unwrap()
            .apply_layers_in_place(&mut exp_k1, &global_idx)
            .unwrap();
        let p0_elems = p0.layers_k_f32[0].len();
        for li in 0..exp_k1.len() {
            assert_f32_bits_eq(&sp_k_f32[li], &wire_k_f32[li], "superpage_wire_k");
            assert_f32_bits_eq(&sp_v_f32[li], &wire_v_f32[li], "superpage_wire_v");
            let lq = sp_blob.layers[li].quant.unwrap();
            let (q_data, q_scales) = quantize_tensor_to_mongrel_kv(&exp_k1[li], lq).unwrap();
            let exp_k1_dequant =
                dequantize_mongrel_kv_tensor_to_f32(&q_data, &q_scales, lq, exp_k1[li].len())
                    .unwrap();
            assert_f32_bits_eq(
                &sp_k_f32[li][p0_elems..],
                &exp_k1_dequant,
                "rebased_page1_k_wire_parity",
            );
        }

        // Session authorization accepts superpage when all sources are valid.
        sess.authorize_prepared_page_for_turn(&sp, 1, None, 1, 3, 100, true)
            .unwrap();
    }

    #[test]
    fn compose_superpage_codex_issue2_all_4_p1_invariants() {
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(dir.path().join("pages_721")).unwrap();
        let scope = MongrelKvScope::Fa5To23GlobalOnly;
        let geom = BoltKvGeometry::nemotron_bolt_e4b();
        let mut sess = MongrelKvPageSession::new(
            WorkingSetBudget {
                max_bytes: 32 * 1024 * 1024,
                max_entries: 32,
            },
            128,
            1_000_000.0,
        );

        // Helper publishing customizable v2 manifest + blob.
        let publish_custom = |pref: &str,
                              mid: i64,
                              n_tok: u32,
                              seed: f32,
                              mod_fn: &dyn Fn(&mut MemoryPageManifest)|
         -> MongrelKvPageBlob {
            let mut layers = Vec::new();
            for (li, &lid) in scope.layer_ids().iter().enumerate() {
                let lq = match li {
                    0 => KvQuantKind::Bf16,
                    1 => KvQuantKind::Int4Group32,
                    2 => KvQuantKind::Int4Group32,
                    _ => KvQuantKind::Int8Group32,
                };
                let n_el = (n_tok as usize) * geom.global_nkv * geom.global_head_dim;
                let k_vals: Vec<f32> = (0..n_el)
                    .map(|i| (((i * 13 + li * 7) % 53) as f32 - 26.0) * seed)
                    .collect();
                let v_vals: Vec<f32> = (0..n_el)
                    .map(|i| (((i * 17 + li * 5) % 47) as f32 - 23.0) * seed)
                    .collect();
                let (k_data, k_scales_f16) = quantize_tensor_to_mongrel_kv(&k_vals, lq).unwrap();
                let (v_data, v_scales_f16) = quantize_tensor_to_mongrel_kv(&v_vals, lq).unwrap();
                layers.push(MongrelKvLayerBlob {
                    layer_id: lid,
                    head_dim: geom.global_head_dim as u16,
                    is_global: true,
                    quant: Some(lq),
                    k_data,
                    k_scales_f16,
                    v_data,
                    v_scales_f16,
                });
            }
            let blob = MongrelKvPageBlob {
                scope,
                quant: KvQuantKind::Bf16,
                group_size: 0,
                n_tokens: n_tok,
                n_kv_heads: geom.global_nkv as u16,
                is_mixed_v2: true,
                layers,
            };
            let wire = encode_mongrel_kv_blob_v2(&blob).unwrap();
            let raw = format!("[mem:{mid}] body {pref} [/mem:{mid}]").into_bytes();
            let mut man = MemoryPageManifest {
                memory_id: mid,
                revision_id: 1,
                parent_id: None,
                lineage_id: mid,
                principal_scope: (1, 1),
                policy_generation: 3,
                transaction_generation: 1,
                valid_from_ts: 10,
                valid_to_ts: 500,
                content_hash: sha256_bytes_hex(&raw),
                source_byte_ranges: vec![(0, raw.len())],
                tokenizer_fingerprint: "tok-a".into(),
                token_ids: vec![1; n_tok as usize],
                byte_token_map: vec![],
                embedder_fingerprint: "emb-a".into(),
                representation_kind: "mongrel_kv".into(),
                model_fingerprint: "bolt-a".into(),
                adapter_fingerprint: Some("adp-a".into()),
                layer_set: scope.layer_ids().to_vec(),
                shape: vec![4, n_tok as usize, geom.global_nkv],
                dtype: "mixed_v2".into(),
                quantization: "mixed_v2".into(),
                position_contract: "abs_rope_sw512".into(),
                payload_reference: pref.into(),
                checksum: compute_combined_checksum(&raw, Some(&wire)),
                ..Default::default()
            };
            mod_fn(&mut man);
            store
                .stage_and_publish(
                    &man,
                    &PagePayload {
                        raw_bytes: raw,
                        latent_blob: Some(wire),
                    },
                )
                .unwrap();
            blob
        };

        // 1. P1 #1 + P1 #2: Non-rotary 75% K groups (2..7, 10..15) + 100% V stay byte-identical
        //    on rebased page 1 across BF16, Int4Group32, and Int8Group32, with wire-only output.
        let b0 = publish_custom("c721_p0", 100, 3, 0.04, &|_| {});
        let b1 = publish_custom("c721_p1", 101, 4, -0.05, &|_| {});
        let p0 = sess
            .prepare_page_wire_only(
                &store,
                "c721_p0",
                1,
                1,
                1,
                3,
                100,
                "tok-a",
                "bolt-a",
                Some("adp-a"),
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                0,
            )
            .unwrap();
        let p1 = sess
            .prepare_page_wire_only(
                &store,
                "c721_p1",
                1,
                1,
                1,
                3,
                100,
                "tok-a",
                "bolt-a",
                Some("adp-a"),
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                0,
            )
            .unwrap();
        assert!(!p0.tensors_materialized() && !p1.tensors_materialized());
        let sp = sess
            .compose_superpage(&[p0.clone(), p1.clone()], 64)
            .unwrap();
        assert!(!sp.tensors_materialized());
        let sp_blob = decode_mongrel_kv_blob(sp.raw_mongrel_kv_bytes()).unwrap();
        for li in 0..sp_blob.layers.len() {
            let l0 = &b0.layers[li];
            let l1 = &b1.layers[li];
            let ls = &sp_blob.layers[li];
            let lq = ls.quant.unwrap();
            let p0_k_len = l0.k_data.len();
            let p0_ks_len = l0.k_scales_f16.len();
            match lq {
                KvQuantKind::Bf16 => {
                    let head_b = geom.global_head_dim * 2;
                    for hi in 0..(4 * geom.global_nkv) {
                        let s_head = &l1.k_data[hi * head_b..(hi + 1) * head_b];
                        let o_head =
                            &ls.k_data[p0_k_len + hi * head_b..p0_k_len + (hi + 1) * head_b];
                        // Non-rotary BF16 ranges [64..256) and [320..512) are byte-identical!
                        assert_eq!(&o_head[64 * 2..256 * 2], &s_head[64 * 2..256 * 2]);
                        assert_eq!(&o_head[320 * 2..512 * 2], &s_head[320 * 2..512 * 2]);
                    }
                }
                KvQuantKind::Int4Group32 | KvQuantKind::Int8Group32 => {
                    let bpg = if lq == KvQuantKind::Int8Group32 {
                        32
                    } else {
                        16
                    };
                    let gph = geom.global_head_dim / 32; // 16 groups
                    for hi in 0..(4 * geom.global_nkv) {
                        for g in [2usize, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15] {
                            let d_off = (hi * gph + g) * bpg;
                            let s_off = (hi * gph + g) * 2;
                            assert_eq!(
                                &ls.k_data[p0_k_len + d_off..p0_k_len + d_off + bpg],
                                &l1.k_data[d_off..d_off + bpg],
                                "non-rotary K data group {g} must stay verbatim"
                            );
                            assert_eq!(
                                &ls.k_scales_f16[p0_ks_len + s_off..p0_ks_len + s_off + 2],
                                &l1.k_scales_f16[s_off..s_off + 2],
                                "non-rotary K scale group {g} must stay verbatim"
                            );
                        }
                    }
                }
            }
        }

        // 2. P1 #3: BOS/prefix stripping + retained token origin delta_i = O_i - P_i.
        //    (a) Online strip: p0 (n=3, strip=1 -> retained 2, delta_0 = 0 - 1 = -1),
        //                      p1 (n=4, strip=2 -> retained 2, O_1 = 2, P_1 = 2 -> delta_1 = 0 -> verbatim K!)
        let sp_strip = sess
            .compose_superpage_with_strip(&[p0.clone(), p1.clone()], &[1, 2], 64)
            .unwrap();
        assert_eq!(sp_strip.n_tokens, 4);
        assert!(!sp_strip.tensors_materialized());
        assert_eq!(sp_strip.sources()[0].token_start, 0);
        assert_eq!(sp_strip.sources()[0].token_len, 2);
        assert_eq!(sp_strip.sources()[0].stripped_prefix_tokens, 1);
        assert_eq!(sp_strip.sources()[1].token_start, 2);
        assert_eq!(sp_strip.sources()[1].token_len, 2);
        assert_eq!(sp_strip.sources()[1].stripped_prefix_tokens, 2);
        // Session authorization accepts stripped superpage!
        sess.authorize_prepared_page_for_turn(&sp_strip, 1, None, 1, 3, 100, true)
            .unwrap();
        // Because O_1 = 2 == P_1 = 2, delta_1 = 0 -> page 1 retained tokens [2..4) MUST be 100% verbatim!
        let sp_strip_blob = decode_mongrel_kv_blob(sp_strip.raw_mongrel_kv_bytes()).unwrap();
        for li in 0..sp_strip_blob.layers.len() {
            let l1 = &b1.layers[li];
            let ls = &sp_strip_blob.layers[li];
            let (tok_d, tok_s) = expected_tok_wire_strides(
                ls.quant.unwrap(),
                geom.global_nkv as u16,
                geom.global_head_dim as u16,
            )
            .unwrap();
            assert_eq!(
                &ls.k_data[2 * tok_d..4 * tok_d],
                &l1.k_data[2 * tok_d..4 * tok_d]
            );
            assert_eq!(
                &ls.k_scales_f16[2 * tok_s..4 * tok_s],
                &l1.k_scales_f16[2 * tok_s..4 * tok_s]
            );
        }
        // Check page 0's retained tokens [1..3) received exact delta_0 = -1 rotation!
        let (p0_k_f32, _) = p0.materialize_f32().unwrap();
        let (sp_strip_k_f32, _) = sp_strip.materialize_f32().unwrap();
        let tok_elems = geom.global_nkv * geom.global_head_dim;
        let tbl_neg1 =
            PartialRopeDeltaTable::new(-1, geom.global_head_dim, 128, 1_000_000.0).unwrap();
        for li in 0..sp_strip_blob.layers.len() {
            let mut exp_p0_ret = p0_k_f32[li][tok_elems..3 * tok_elems].to_vec();
            tbl_neg1
                .apply_batch_in_place(&mut exp_p0_ret, geom.global_head_dim)
                .unwrap();
            let lq = sp_strip_blob.layers[li].quant.unwrap();
            let (qd, qs) = quantize_tensor_to_mongrel_kv(&exp_p0_ret, lq).unwrap();
            let exp_dq =
                dequantize_mongrel_kv_tensor_to_f32(&qd, &qs, lq, exp_p0_ret.len()).unwrap();
            assert_f32_bits_eq(
                &sp_strip_k_f32[li][..2 * tok_elems],
                &exp_dq,
                "strip_delta_neg1_parity",
            );
        }

        //    (b) Manifest-persisted `captured_token_origin = Some(3)` composed after 3-token p0:
        //        O_1 = 3, P_1 = 3 => delta_1 = 0 (zero rotation, byte-identical K!).
        let b_prestrip = publish_custom("c721_prestrip", 102, 2, 0.06, &|m| {
            m.captured_token_origin = Some(3);
        });
        let p_prestrip = sess
            .prepare_page_wire_only(
                &store,
                "c721_prestrip",
                1,
                1,
                1,
                3,
                100,
                "tok-a",
                "bolt-a",
                Some("adp-a"),
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                0,
            )
            .unwrap();
        assert_eq!(p_prestrip.captured_token_origin(), 3);
        let sp_origin = sess
            .compose_superpage(&[p0.clone(), p_prestrip], 64)
            .unwrap();
        let sp_origin_blob = decode_mongrel_kv_blob(sp_origin.raw_mongrel_kv_bytes()).unwrap();
        for li in 0..sp_origin_blob.layers.len() {
            let p0_k_len = b0.layers[li].k_data.len();
            assert_eq!(
                &sp_origin_blob.layers[li].k_data[p0_k_len..],
                b_prestrip.layers[li].k_data.as_slice()
            );
        }
        //    (c) Single-page online strip rebases to origin 0 and passes turn authorization;
        //        strip >= n_tokens fails closed.
        let sp_one_strip = sess
            .compose_superpage_with_strip(std::slice::from_ref(&p0), &[1], 64)
            .unwrap();
        assert_eq!(sp_one_strip.n_tokens, 2);
        assert!(sp_one_strip.is_superpage());
        sess.authorize_prepared_page_for_turn(&sp_one_strip, 1, None, 1, 3, 100, true)
            .unwrap();
        assert!(matches!(
            sess.compose_superpage_with_strip(std::slice::from_ref(&p0), &[3], 64),
            Err(MindfallError::Validation(_))
        ));

        // 3. P1 #4: Cross-page capture-contract mismatch (model/adapter/position_contract/separator)
        //    and overlapping subordinate `constituent_memory_ids` MUST fail closed.
        publish_custom("c721_diff_sep", 103, 2, 0.03, &|m| {
            m.separator = Some("\n---\n".into());
        });
        let p_diff_sep = sess
            .prepare_page_wire_only(
                &store,
                "c721_diff_sep",
                1,
                1,
                1,
                3,
                100,
                "tok-a",
                "bolt-a",
                Some("adp-a"),
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                0,
            )
            .unwrap();
        assert!(matches!(
            sess.compose_superpage(&[p0.clone(), p_diff_sep], 64),
            Err(MindfallError::Validation(msg)) if msg.contains("capture contract mismatch")
        ));

        publish_custom("c721_diff_adp", 104, 2, 0.03, &|m| {
            m.adapter_fingerprint = Some("adp-other".into());
        });
        let p_diff_adp = sess
            .prepare_page_wire_only(
                &store,
                "c721_diff_adp",
                1,
                1,
                1,
                3,
                100,
                "tok-a",
                "bolt-a",
                Some("adp-other"),
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                0,
            )
            .unwrap();
        assert!(matches!(
            sess.compose_superpage(&[p0.clone(), p_diff_adp], 64),
            Err(MindfallError::Validation(msg)) if msg.contains("capture contract mismatch")
        ));

        publish_custom("c721_pack_a", 200, 2, 0.03, &|m| {
            m.constituent_memory_ids = vec![200, 999];
            m.chunk_spans = vec![
                MongrelKvChunkSpan {
                    id: "200".into(),
                    start: 0,
                    end: 1,
                },
                MongrelKvChunkSpan {
                    id: "999".into(),
                    start: 1,
                    end: 2,
                },
            ];
        });
        publish_custom("c721_pack_b", 201, 2, 0.04, &|m| {
            m.constituent_memory_ids = vec![201, 999];
            m.chunk_spans = vec![
                MongrelKvChunkSpan {
                    id: "201".into(),
                    start: 0,
                    end: 1,
                },
                MongrelKvChunkSpan {
                    id: "999".into(),
                    start: 1,
                    end: 2,
                },
            ];
        });
        let p_pack_a = sess
            .prepare_page_wire_only(
                &store,
                "c721_pack_a",
                1,
                1,
                1,
                3,
                100,
                "tok-a",
                "bolt-a",
                Some("adp-a"),
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                0,
            )
            .unwrap();
        let p_pack_b = sess
            .prepare_page_wire_only(
                &store,
                "c721_pack_b",
                1,
                1,
                1,
                3,
                100,
                "tok-a",
                "bolt-a",
                Some("adp-a"),
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                0,
            )
            .unwrap();
        assert!(matches!(
            sess.compose_superpage(&[p_pack_a, p_pack_b], 64),
            Err(MindfallError::Validation(msg)) if msg.contains("999")
        ));
    }

    #[test]
    fn compose_superpage_rejects_cross_tenant_local_scope_duplicate_and_revoked_policy() {
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(dir.path().join("pages")).unwrap();
        let scope = MongrelKvScope::Fa5To23GlobalOnly;
        publish_test_v2_page(&store, "neg_a", 1, 1, 1, scope, 2, 5, 10, 500, 0.02);
        publish_test_v2_page(&store, "neg_b", 2, 2, 1, scope, 2, 5, 10, 500, 0.03);
        publish_test_v2_page(&store, "neg_c", 3, 1, 1, scope, 2, 2, 10, 500, 0.04);
        publish_test_v2_page(&store, "neg_disjoint", 4, 1, 1, scope, 2, 5, 600, 900, 0.05);
        publish_test_v2_page(
            &store,
            "neg_local_0",
            5,
            1,
            1,
            MongrelKvScope::FaPlus22,
            2,
            5,
            10,
            500,
            0.02,
        );
        publish_test_v2_page(
            &store,
            "neg_local_1",
            6,
            1,
            1,
            MongrelKvScope::FaPlus22,
            2,
            5,
            10,
            500,
            0.03,
        );

        let mut sess = MongrelKvPageSession::new(
            WorkingSetBudget {
                max_bytes: 64 * 1024 * 1024,
                max_entries: 16,
            },
            128,
            1_000_000.0,
        );
        let prep = |s: &mut MongrelKvPageSession, r: &str, t: i64, sc: MongrelKvScope| {
            s.prepare_page(
                &store,
                r,
                t,
                1,
                1,
                2,
                if r == "neg_disjoint" { 700 } else { 100 },
                "tok-v1-fp",
                "bolt-e4b-fp",
                None,
                sc,
                ExpectedPageQuant::MixedV2,
                0,
                0,
            )
            .unwrap()
        };

        let pa = prep(&mut sess, "neg_a", 1, scope);
        let pb = prep(&mut sess, "neg_b", 2, scope);
        let pc = prep(&mut sess, "neg_c", 1, scope);
        let pd = prep(&mut sess, "neg_disjoint", 1, scope);
        let pl0 = prep(&mut sess, "neg_local_0", 1, MongrelKvScope::FaPlus22);
        let pl1 = prep(&mut sess, "neg_local_1", 1, MongrelKvScope::FaPlus22);

        // Cross-tenant rejected
        assert!(matches!(
            sess.compose_superpage(&[pa.clone(), pb], 64),
            Err(MindfallError::Authorization(_))
        ));
        // Local sliding-window scope rejected
        assert!(matches!(
            sess.compose_superpage(&[pl0, pl1], 64),
            Err(MindfallError::Validation(_))
        ));
        // Duplicate memory_id rejected
        assert!(matches!(
            sess.compose_superpage(&[pa.clone(), pa.clone()], 64),
            Err(MindfallError::Validation(_))
        ));
        // Disjoint validity windows rejected
        assert!(matches!(
            sess.compose_superpage(&[pa.clone(), pd], 64),
            Err(MindfallError::Authorization(_))
        ));
        // Source with lower policy_generation causes turn authorization to fail closed
        let sp = sess.compose_superpage(&[pa, pc], 64).unwrap();
        assert_eq!(sp.policy_generation(), 2);
        assert!(matches!(
            sess.authorize_prepared_page_for_turn(&sp, 1, None, 1, 3, 100, true),
            Err(MindfallError::Authorization(_))
        ));
        assert!(sess
            .authorize_prepared_page_for_turn(&sp, 1, None, 1, 2, 100, true)
            .is_ok());
    }
}

/// Composite manifest schema version used by Cascade / Qwen4 hybrid pages.
pub const COMPOSITE_MANIFEST_SCHEMA: u32 = 2;

/// One ordered constituent revision bound by a schema-2 composite hybrid page.
///
/// `revision_id` is frozen to `memories.id`; a per-lineage ordinal or counter is never used.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrderedRevision {
    pub memory_id: i64,
    pub revision_id: i64,
    pub lineage_id: i64,
    pub content_hash: String,
    pub valid_from_ts: i64,
    pub valid_to_ts: i64,
    pub repo_id: i64,
}

impl OrderedRevision {
    /// Fail closed unless `revision_id == memory_id`.
    pub fn validate_identity(&self) -> Result<()> {
        if self.revision_id != self.memory_id {
            return Err(MindfallError::Authorization(format!(
                "composite revision_id {} does not equal memory_id {}",
                self.revision_id, self.memory_id
            )));
        }
        Ok(())
    }
}

/// One stored `memories` row re-read at the turn snapshot for composite authorization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConstituentRevisionRow {
    pub id: i64,
    pub origin_lineage_id: i64,
    pub state: String,
    pub content: String,
    pub repo_id: i64,
    pub valid_from_ts: i64,
    pub valid_to_ts: i64,
    pub pending_invalidation: bool,
}

/// Decoded `.lat` summary of a hybrid-state page used by inspect and candidate scan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HybridPageSummary {
    pub family: HybridFamily,
    pub wire_version: u16,
    pub recurrent_quant: HybridRecurrentQuant,
    pub n_pos: u32,
    pub tmax: u32,
    pub expanded_fp32_bytes: u64,
    pub prefix_token_sha256_hex: String,
    pub ordered_memory_ids: Vec<i64>,
    pub multimodal_ext: Option<MhspMultimodalExt>,
}

/// Result of a family-aware candidate scan over the shared page store.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HybridCandidateScan {
    pub candidates: Vec<String>,
    pub foreign_family_skipped: usize,
    pub stale_skipped: usize,
}

impl MemoryPageManifest {
    /// Whether this manifest declares the schema-2 composite layout.
    pub fn is_composite(&self) -> bool {
        self.manifest_schema == Some(COMPOSITE_MANIFEST_SCHEMA)
    }

    /// Declared hybrid family, if any.
    pub fn hybrid_family(&self) -> Option<HybridFamily> {
        HybridFamily::from_representation_kind(&self.representation_kind)
    }

    /// Whether this manifest carries any `MHSP v3` multimodal or Canvas M-RoPE field.
    pub fn has_multimodal_fields(&self) -> bool {
        self.media_digest.is_some()
            || self.mrope_delta.is_some()
            || self.mrope_sec.is_some()
            || self.next_image_idx.is_some()
            || self.mmproj_fingerprint.is_some()
    }

    /// Fail closed on any `MHSP v3` multimodal or Canvas M-RoPE manifest field invariant.
    pub fn validate_multimodal_fields(&self) -> Result<()> {
        let has_any_mm = self.has_multimodal_fields();
        if !has_any_mm {
            return Ok(());
        }
        if !self.is_composite() {
            return Err(MindfallError::Validation(
                "multimodal manifest fields are only permitted on schema-2 composite qwen4 manifests"
                    .into(),
            ));
        }
        if self.hybrid_family() != Some(HybridFamily::Qwen4) {
            return Err(MindfallError::Validation(
                "schema-2 multimodal manifest fields are only supported for qwen4_hybrid_state (MHSP v3)"
                    .into(),
            ));
        }
        if self.media_digest.is_some() != self.next_image_idx.is_some() {
            return Err(MindfallError::Validation(
                "schema-2 composite manifest media_digest and next_image_idx must either both be present or both be absent"
                    .into(),
            ));
        }
        if let Some(ref digest) = self.media_digest {
            if !is_valid_nonzero_hex64(digest) {
                return Err(MindfallError::Validation(
                    "schema-2 composite manifest media_digest must be a non-zero 64-character hex SHA-256"
                        .into(),
                ));
            }
            match self.next_image_idx {
                Some(idx) if (1..=MHSP_MAX_NEXT_IMAGE_IDX).contains(&idx) => {
                    if (idx as usize) != self.ordered_revisions.len() {
                        return Err(MindfallError::Validation(format!(
                            "schema-2 composite manifest next_image_idx {idx} does not match ordered_revisions count {}",
                            self.ordered_revisions.len()
                        )));
                    }
                }
                other => {
                    return Err(MindfallError::Validation(format!(
                        "schema-2 composite manifest with media_digest requires next_image_idx in 1..={MHSP_MAX_NEXT_IMAGE_IDX} (got {other:?})"
                    )));
                }
            }
        }
        if self.mrope_delta.is_some() != self.mrope_sec.is_some() {
            return Err(MindfallError::Validation(
                "schema-2 composite manifest mrope_delta and mrope_sec must either both be present or both be absent"
                    .into(),
            ));
        }
        if let Some(sec) = self.mrope_sec {
            if sec.contains(&0) {
                return Err(MindfallError::Validation(format!(
                    "schema-2 composite manifest mrope_sec {:?} must have all 3 axes > 0",
                    sec
                )));
            }
        }
        if let Some(ref mmproj_fp) = self.mmproj_fingerprint {
            if self.media_digest.is_none() {
                return Err(MindfallError::Validation(
                    "schema-2 composite manifest mmproj_fingerprint requires media_digest".into(),
                ));
            }
            if !is_valid_nonzero_hex64(mmproj_fp) {
                return Err(MindfallError::Validation(
                    "schema-2 composite manifest mmproj_fingerprint must be a non-zero 64-character hex SHA-256"
                        .into(),
                ));
            }
        }
        Ok(())
    }

    /// Fail closed on any schema-2 manifest invariant.
    pub fn validate_composite_schema(&self) -> Result<()> {
        self.validate_multimodal_fields()?;
        if !self.is_composite() {
            return Ok(());
        }
        if self.ordered_revisions.is_empty() {
            return Err(MindfallError::Validation(
                "schema-2 composite manifest requires a non-empty ordered_revisions list".into(),
            ));
        }
        if self.hybrid_family().is_none() {
            return Err(MindfallError::Validation(format!(
                "schema-2 composite manifest has unsupported representation_kind '{}'",
                self.representation_kind
            )));
        }
        if self.enable_thinking == Some(true) {
            return Err(MindfallError::Validation(
                "schema-2 composite manifest must record enable_thinking == false".into(),
            ));
        }
        for rev in &self.ordered_revisions {
            rev.validate_identity()?;
        }
        Ok(())
    }
}

/// Decoded manifest geometry extracted from a validated `CHSP` or `MHSP` hybrid-state page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HybridManifestGeometry {
    pub layer_set: Vec<u16>,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub quantization: String,
    pub position_contract: String,
}

fn hybrid_quantization_label(kv_type: u8, recurrent_quant: HybridRecurrentQuant) -> String {
    match recurrent_quant {
        HybridRecurrentQuant::Fp32 => {
            if kv_type == 0 {
                "none".to_string()
            } else {
                "q8_0".to_string()
            }
        }
        other => {
            let kv_label = if kv_type == 0 { "f16" } else { "q8_0" };
            format!("{kv_label}+recurrent_{}", other.as_str())
        }
    }
}

fn hybrid_position_contract(recorded: &[u8], n_pos: u32, tmax: u32) -> String {
    let base = if recorded.is_empty() {
        "prefix_restore".to_string()
    } else {
        String::from_utf8_lossy(recorded).into_owned()
    };
    format!("{base}:n_pos={n_pos}:tmax={tmax}")
}

/// Decode a `Qwen4StatePage` into canonical manifest geometry without re-decoding bytes.
pub fn hybrid_manifest_geometry_from_qwen4(
    decoded: &Qwen4StatePage,
) -> Result<HybridManifestGeometry> {
    let recurrent_quant = decoded.recurrent_quant()?;
    let header = &decoded.header;
    let mut layer_set: Vec<u16> = decoded
        .layers
        .iter()
        .map(|layer| layer.row.layer_id)
        .collect();
    layer_set.sort_unstable();
    Ok(HybridManifestGeometry {
        layer_set,
        shape: vec![
            decoded.envelope.n_pos as usize,
            header.n_kv_heads as usize,
            header.head_dim as usize,
        ],
        dtype: header.kv_type.as_str().to_string(),
        quantization: hybrid_quantization_label(header.kv_type.as_u8(), recurrent_quant),
        position_contract: hybrid_position_contract(
            &[],
            decoded.envelope.n_pos,
            decoded.envelope.tmax,
        ),
    })
}

/// Cross-check a manifest against an already-decoded `Qwen4StatePage` without re-decoding `.lat`.
pub fn verify_manifest_and_decoded_qwen4(
    manifest: &MemoryPageManifest,
    decoded: &Qwen4StatePage,
) -> Result<HybridPageSummary> {
    manifest.validate_composite_schema()?;
    let declared = manifest.hybrid_family().ok_or_else(|| {
        MindfallError::Validation(format!(
            "page {} carries qwen4 hybrid magic but manifest representation_kind is '{}'",
            manifest.payload_reference, manifest.representation_kind
        ))
    })?;
    let recurrent_quant = decoded.recurrent_quant()?;
    let rows: Vec<_> = decoded.layers.iter().map(|l| l.row).collect();
    let est = crate::qwen4_state_page::estimate_mhsp_page_sizes_with_version(
        &decoded.header,
        &rows,
        decoded.envelope.n_pos,
        recurrent_quant,
        decoded.multimodal_ext.is_some(),
    )?;
    verify_manifest_matches_hybrid_envelope(
        manifest,
        &decoded.envelope,
        declared,
        HybridFamily::Qwen4,
    )?;
    verify_manifest_matches_mhsp_multimodal_ext(manifest, decoded.multimodal_ext.as_ref())?;
    Ok(HybridPageSummary {
        family: HybridFamily::Qwen4,
        wire_version: decoded.envelope.version,
        recurrent_quant,
        n_pos: decoded.envelope.n_pos,
        tmax: decoded.envelope.tmax,
        expanded_fp32_bytes: est.expanded_total_bytes,
        prefix_token_sha256_hex: decoded
            .envelope
            .prefix_token_sha256
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
        ordered_memory_ids: manifest
            .ordered_revisions
            .iter()
            .map(|r| r.memory_id)
            .collect(),
        multimodal_ext: decoded.multimodal_ext,
    })
}

/// Decode the family header of a validated `CHSP` or `MHSP` page into canonical manifest geometry.
pub fn hybrid_manifest_geometry(
    family: HybridFamily,
    page_bytes: &[u8],
    n_pos: u32,
) -> Result<HybridManifestGeometry> {
    match family {
        HybridFamily::Cascade => {
            let decoded = CascadeStatePage::decode(page_bytes)?;
            let recurrent_quant = decoded.recurrent_quant()?;
            let header = &decoded.header;
            let layer_set: Vec<u16> = (0..header.n_mamba.saturating_add(header.n_attn))
                .filter_map(|id| u16::try_from(id).ok())
                .collect();
            Ok(HybridManifestGeometry {
                layer_set,
                shape: vec![
                    n_pos as usize,
                    header.n_kv_heads as usize,
                    header.head_dim as usize,
                ],
                dtype: header.kv_type.as_str().to_string(),
                quantization: hybrid_quantization_label(header.kv_type.as_u8(), recurrent_quant),
                position_contract: hybrid_position_contract(
                    &header.position_contract,
                    n_pos,
                    decoded.envelope.tmax,
                ),
            })
        }
        HybridFamily::Qwen4 => {
            let decoded = Qwen4StatePage::decode(page_bytes)?;
            let recurrent_quant = decoded.recurrent_quant()?;
            let header = &decoded.header;
            let mut layer_set: Vec<u16> = decoded
                .layers
                .iter()
                .map(|layer| layer.row.layer_id)
                .collect();
            layer_set.sort_unstable();
            Ok(HybridManifestGeometry {
                layer_set,
                shape: vec![
                    n_pos as usize,
                    header.n_kv_heads as usize,
                    header.head_dim as usize,
                ],
                dtype: header.kv_type.as_str().to_string(),
                quantization: hybrid_quantization_label(header.kv_type.as_u8(), recurrent_quant),
                position_contract: hybrid_position_contract(&[], n_pos, decoded.envelope.tmax),
            })
        }
    }
}

/// Compute the exact materialized FP32 byte footprint of a validated `CHSP` or `MHSP` `.lat` blob.
pub fn hybrid_page_expanded_fp32_bytes(family: HybridFamily, latent: &[u8]) -> Result<u64> {
    let magic_family = detect_hybrid_family(latent)?;
    if magic_family != family {
        return Err(MindfallError::Validation(format!(
            "hybrid page magic family '{}' != expected '{}'",
            magic_family.as_str(),
            family.as_str()
        )));
    }
    match family {
        HybridFamily::Cascade => {
            let page = CascadeStatePage::decode(latent)?;
            page.header.expanded_fp32_bytes(page.envelope.n_pos)
        }
        HybridFamily::Qwen4 => {
            let page = Qwen4StatePage::decode(latent)?;
            let rows: Vec<_> = page.layers.iter().map(|l| l.row).collect();
            Ok(
                crate::qwen4_state_page::estimate_mhsp_page_sizes_with_version(
                    &page.header,
                    &rows,
                    page.envelope.n_pos,
                    page.recurrent_quant()?,
                    page.multimodal_ext.is_some(),
                )?
                .expanded_total_bytes,
            )
        }
    }
}

/// Decode and cross-check a hybrid-state `.lat` blob against its manifest.
///
/// A present `.lat` that is neither `MKKV` nor the manifest's declared family codec fails closed.
pub fn verify_manifest_and_hybrid_blob(
    manifest: &MemoryPageManifest,
    latent: &[u8],
) -> Result<HybridPageSummary> {
    manifest.validate_composite_schema()?;
    let magic_family = detect_hybrid_family(latent)?;
    let declared = manifest.hybrid_family().ok_or_else(|| {
        MindfallError::Validation(format!(
            "page {} carries {} hybrid magic but manifest representation_kind is '{}'",
            manifest.payload_reference,
            magic_family.as_str(),
            manifest.representation_kind
        ))
    })?;
    if declared != magic_family {
        return Err(MindfallError::Validation(format!(
            "page {} declares family {} but its .lat magic is {}",
            manifest.payload_reference,
            declared.as_str(),
            magic_family.as_str()
        )));
    }
    let envelope = HybridEnvelope::decode(latent)?;
    let recurrent_quant = envelope.recurrent_quant()?;
    let (expanded_fp32_bytes, multimodal_ext) = match magic_family {
        HybridFamily::Cascade => {
            let page = CascadeStatePage::decode(latent)?;
            (page.header.expanded_fp32_bytes(page.envelope.n_pos)?, None)
        }
        HybridFamily::Qwen4 => {
            let page = Qwen4StatePage::decode(latent)?;
            let rows: Vec<_> = page.layers.iter().map(|l| l.row).collect();
            let est = crate::qwen4_state_page::estimate_mhsp_page_sizes_with_version(
                &page.header,
                &rows,
                page.envelope.n_pos,
                recurrent_quant,
                page.multimodal_ext.is_some(),
            )?;
            (est.expanded_total_bytes, page.multimodal_ext)
        }
    };
    verify_manifest_matches_hybrid_envelope(manifest, &envelope, declared, magic_family)?;
    verify_manifest_matches_mhsp_multimodal_ext(manifest, multimodal_ext.as_ref())?;
    Ok(HybridPageSummary {
        family: magic_family,
        wire_version: envelope.version,
        recurrent_quant,
        n_pos: envelope.n_pos,
        tmax: envelope.tmax,
        expanded_fp32_bytes,
        prefix_token_sha256_hex: envelope
            .prefix_token_sha256
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
        ordered_memory_ids: manifest
            .ordered_revisions
            .iter()
            .map(|r| r.memory_id)
            .collect(),
        multimodal_ext,
    })
}

/// Compress a validated `CHSP` or `MHSP` page into the target disk-storage recurrent-state
/// layout (`Fp32` v1, `Int8Group32` v2, or `Bf16` v2).
///
/// Validates the input page even when it already matches `quant`, so corrupt bytes never slip
/// through silently.
pub fn compress_hybrid_page_for_disk(bytes: &[u8], quant: HybridRecurrentQuant) -> Result<Vec<u8>> {
    let family = detect_hybrid_family(bytes)?;
    let envelope = HybridEnvelope::decode(bytes)?;
    let current = envelope.recurrent_quant()?;
    match family {
        HybridFamily::Cascade => {
            let page = CascadeStatePage::decode(bytes)?;
            if current == quant {
                Ok(bytes.to_vec())
            } else {
                page.encode_with_quant(quant)
            }
        }
        HybridFamily::Qwen4 => {
            let page = Qwen4StatePage::decode(bytes)?;
            if current == quant {
                Ok(bytes.to_vec())
            } else {
                page.encode_with_quant(quant)
            }
        }
    }
}

/// Expand a `CHSP` or `MHSP` page into v1 FP32 wire bytes once on load.
///
/// Legacy `v1` pages are borrowed zero-copy (`Cow::Borrowed`) without re-encoding; `v2` pages
/// decode their disk-quantized recurrent state back to FP32 once and emit canonical `v1` bytes
/// so live inference engines never execute low-bit recurrence.
pub fn expand_hybrid_page_to_v1_fp32(bytes: &[u8]) -> Result<Cow<'_, [u8]>> {
    let family = detect_hybrid_family(bytes)?;
    let envelope = HybridEnvelope::decode(bytes)?;
    if envelope.recurrent_quant()? == HybridRecurrentQuant::Fp32 {
        return Ok(Cow::Borrowed(bytes));
    }
    let expanded = match family {
        HybridFamily::Cascade => CascadeStatePage::decode(bytes)?.encode()?,
        HybridFamily::Qwen4 => Qwen4StatePage::decode(bytes)?.encode()?,
    };
    Ok(Cow::Owned(expanded))
}

/// Authorize every ordered constituent revision of a schema-2 composite page.
///
/// Fails closed unless each tuple matches the re-read row exactly, its repo is authorized, it is
/// visible at `as_of_ts` (or at `now_ts` when no explicit `as_of` is requested), and no pending
/// invalidation receipt exists.
pub fn authorize_composite_revisions(
    manifest: &MemoryPageManifest,
    rows: &[ConstituentRevisionRow],
    authorized_repos: &HashSet<i64>,
    as_of_ts: Option<i64>,
    now_ts: i64,
) -> Result<()> {
    manifest.validate_composite_schema()?;
    if !manifest.is_composite() {
        return Err(MindfallError::Validation(
            "composite authorization requires a schema-2 manifest".into(),
        ));
    }
    if rows.len() != manifest.ordered_revisions.len() {
        return Err(MindfallError::Authorization(format!(
            "composite page {} expects {} constituent rows, got {}",
            manifest.payload_reference,
            manifest.ordered_revisions.len(),
            rows.len()
        )));
    }
    for (idx, (rev, row)) in manifest
        .ordered_revisions
        .iter()
        .zip(rows.iter())
        .enumerate()
    {
        rev.validate_identity()?;
        if row.id != rev.revision_id || row.id != rev.memory_id {
            return Err(MindfallError::Authorization(format!(
                "composite revision[{idx}] stored row id {} != revision_id {}",
                row.id, rev.revision_id
            )));
        }
        if row.origin_lineage_id != rev.lineage_id {
            return Err(MindfallError::Authorization(format!(
                "composite revision[{idx}] lineage {} != row origin_lineage_id {}",
                rev.lineage_id, row.origin_lineage_id
            )));
        }
        let content_hash = sha256_bytes_hex(row.content.as_bytes());
        if content_hash != rev.content_hash {
            return Err(MindfallError::Authorization(format!(
                "composite revision[{idx}] content SHA-256 mismatch for memory {}",
                rev.memory_id
            )));
        }
        if row.repo_id != rev.repo_id {
            return Err(MindfallError::Authorization(format!(
                "composite revision[{idx}] repo {} != row repo_id {}",
                rev.repo_id, row.repo_id
            )));
        }
        if !authorized_repos.contains(&rev.repo_id) {
            return Err(MindfallError::Authorization(format!(
                "composite revision[{idx}] repo {} is not authorized for this turn",
                rev.repo_id
            )));
        }
        if row.state != "active" {
            return Err(MindfallError::Authorization(format!(
                "composite revision[{idx}] memory {} is not active (state='{}')",
                rev.memory_id, row.state
            )));
        }
        if row.valid_from_ts != rev.valid_from_ts || row.valid_to_ts != rev.valid_to_ts {
            return Err(MindfallError::Authorization(format!(
                "composite revision[{idx}] validity window does not match the stored row"
            )));
        }
        // Current expiry is always enforced over the closed [valid_from_ts, valid_to_ts] interval
        // matching MongrelDB store (`VALID_OPEN_END = i64::MAX`) and Bolt runtime semantics.
        if now_ts < row.valid_from_ts || now_ts > row.valid_to_ts {
            return Err(MindfallError::Authorization(format!(
                "composite revision[{idx}] memory {} is not visible at now_ts {now_ts}",
                rev.memory_id
            )));
        }
        if let Some(as_of) = as_of_ts {
            if as_of < row.valid_from_ts || as_of > row.valid_to_ts {
                return Err(MindfallError::Authorization(format!(
                    "composite revision[{idx}] memory {} is not visible at as_of_ts {as_of}",
                    rev.memory_id
                )));
            }
        }
        if row.pending_invalidation {
            return Err(MindfallError::Authorization(format!(
                "composite revision[{idx}] memory {} has a pending invalidation receipt",
                rev.memory_id
            )));
        }
    }
    Ok(())
}

/// `memory_id -> [page_ref]` index used to mark composite pages stale on invalidation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompositePageIndex {
    by_memory: BTreeMap<i64, Vec<String>>,
    stale: HashSet<String>,
}

/// File name of the durable composite invalidation index inside a page store.
pub const COMPOSITE_INDEX_FILENAME: &str = "_mindfall_composite_index.json";

impl CompositePageIndex {
    /// Build the index from every published composite manifest in `store` via its
    /// rebuildable scoped catalog (avoiding per-query scans over non-composite MKKV pages).
    pub fn build(store: &MemoryPageStore) -> Result<Self> {
        store.ensure_catalog_fresh()?;
        let cat = store
            .catalog
            .lock()
            .map_err(|_| MindfallError::Runtime("page catalog mutex poisoned".into()))?;
        let mut index = Self::default();
        for (&mid, refs) in &cat.composite_by_memory {
            let sorted_refs: Vec<String> = refs.iter().cloned().collect();
            index.by_memory.insert(mid, sorted_refs);
        }
        Ok(index)
    }

    /// Register one published composite page.
    pub fn insert_page(&mut self, manifest: &MemoryPageManifest) {
        if !manifest.is_composite() {
            return;
        }
        for rev in &manifest.ordered_revisions {
            let entry = self.by_memory.entry(rev.memory_id).or_default();
            if !entry.iter().any(|r| r == &manifest.payload_reference) {
                entry.push(manifest.payload_reference.clone());
            }
        }
    }

    /// Page refs bound to `memory_id`.
    pub fn pages_for_memory(&self, memory_id: i64) -> &[String] {
        self.by_memory
            .get(&memory_id)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// Mark every composite page bound to `memory_id` stale; returns the number marked.
    pub fn mark_stale_for_memory(&mut self, memory_id: i64) -> usize {
        let mut marked = 0usize;
        if let Some(refs) = self.by_memory.get(&memory_id) {
            for r in refs {
                if self.stale.insert(r.clone()) {
                    marked += 1;
                }
            }
        }
        marked
    }

    /// Whether `page_ref` was marked stale.
    pub fn is_stale(&self, page_ref: &str) -> bool {
        self.stale.contains(page_ref)
    }

    /// Every stale page ref.
    pub fn stale_refs(&self) -> &HashSet<String> {
        &self.stale
    }

    /// Re-apply every stale mark recorded in a persisted snapshot of this index.
    fn merge_persisted_stale(&mut self, persisted: &CompositePageIndex) {
        for page_ref in &persisted.stale {
            self.stale.insert(page_ref.clone());
        }
    }
}

impl MemoryPageStore {
    /// Rebuild the composite index from published manifests and re-apply every stale mark
    /// persisted by a previous process, so invalidations survive a restart.
    pub fn load_composite_index(&self) -> Result<CompositePageIndex> {
        let mut index = CompositePageIndex::build(self)?;
        let path = self.root.join(COMPOSITE_INDEX_FILENAME);
        if !path.exists() {
            return Ok(index);
        }
        let bytes = read_bounded_file(&path, MAX_MANIFEST_BYTES)?;
        let persisted: CompositePageIndex = serde_json::from_slice(&bytes)?;
        index.merge_persisted_stale(&persisted);
        Ok(index)
    }

    /// Load ONLY the persisted stale page_ref set from `_mindfall_composite_index.json`
    /// in O(1) without scanning the page directory (used by explicit `--kv-page` resolution).
    pub fn load_persisted_composite_stale_set(&self) -> Result<HashSet<String>> {
        let path = self.root.join(COMPOSITE_INDEX_FILENAME);
        if !path.exists() {
            return Ok(HashSet::new());
        }
        let bytes = read_bounded_file(&path, MAX_MANIFEST_BYTES)?;
        let persisted: CompositePageIndex = serde_json::from_slice(&bytes)?;
        Ok(persisted.stale)
    }

    /// Persist the composite invalidation index atomically under the exclusive page-store lock.
    pub fn persist_composite_index(&self, index: &CompositePageIndex) -> Result<()> {
        let _dir_guard = DirWriteGuard::enter(self);
        let _lock = self.acquire_page_store_lock()?;
        let path = self.root.join(COMPOSITE_INDEX_FILENAME);
        let json = serde_json::to_vec_pretty(index)?;
        Self::write_atomic(&path, &json)?;
        self.sync_catalog_mtime_to_dir_locked();
        Ok(())
    }

    /// Atomically load, merge pre-existing stale marks, mark every composite page referencing
    /// any id in `memory_ids` stale, and persist `_mindfall_composite_index.json` while holding
    /// the exclusive page-store lock across the entire read-modify-write.
    pub fn mark_composite_pages_stale_for_memories(&self, memory_ids: &[i64]) -> Result<usize> {
        if memory_ids.is_empty() {
            return Ok(0);
        }
        // Build composite mapping from the scoped catalog before acquiring the exclusive lock
        // so `ensure_catalog_fresh` never nests `_mindfall_pages.lock`.
        let mut index = CompositePageIndex::build(self)?;
        let _dir_guard = DirWriteGuard::enter(self);
        let _lock = self.acquire_page_store_lock()?;
        let path = self.root.join(COMPOSITE_INDEX_FILENAME);
        if path.exists() {
            let bytes = read_bounded_file(&path, MAX_MANIFEST_BYTES)?;
            let persisted: CompositePageIndex = serde_json::from_slice(&bytes)?;
            index.merge_persisted_stale(&persisted);
        }
        let mut marked = 0usize;
        for &mid in memory_ids {
            marked += index.mark_stale_for_memory(mid);
        }
        let json = serde_json::to_vec_pretty(&index)?;
        Self::write_atomic(&path, &json)?;
        self.sync_catalog_mtime_to_dir_locked();
        Ok(marked)
    }

    /// Decode and validate the `.raw`, combined checksum, and hybrid `.lat` blob of one published
    /// page so `--inspect-pages` reclassification never masks tampered or missing `.raw` payloads.
    pub fn inspect_hybrid_page(&self, page_ref: &str) -> Result<HybridPageSummary> {
        validate_safe_ref(page_ref)?;
        let manifest = self.read_manifest(page_ref)?;
        if manifest.payload_reference != page_ref {
            return Err(MindfallError::Validation(format!(
                "manifest payload_reference '{}' != filename ref '{page_ref}'",
                manifest.payload_reference
            )));
        }
        let raw_path = self.root.join(format!("{page_ref}.raw"));
        let raw = fs::read(&raw_path)
            .map_err(|e| MindfallError::Runtime(format!("read {}: {e}", raw_path.display())))?;
        if sha256_bytes_hex(&raw) != manifest.content_hash {
            return Err(MindfallError::Validation(format!(
                "page {page_ref} raw payload SHA-256 mismatch"
            )));
        }
        let lat_path = self.root.join(format!("{page_ref}.lat"));
        let latent = fs::read(&lat_path)
            .map_err(|e| MindfallError::Runtime(format!("read {}: {e}", lat_path.display())))?;
        let computed_checksum = compute_combined_checksum(&raw, Some(&latent));
        if computed_checksum != manifest.checksum {
            return Err(MindfallError::Validation(format!(
                "page {page_ref} combined payload checksum mismatch"
            )));
        }
        verify_manifest_and_hybrid_blob(&manifest, &latent)
    }

    /// Family-aware candidate scan via the scoped page catalog: foreign-family pages are
    /// skipped and counted in O(1) without walking unrelated MKKV manifests.
    pub fn scan_hybrid_page_candidates(
        &self,
        family: HybridFamily,
        stale: &CompositePageIndex,
    ) -> Result<HybridCandidateScan> {
        self.ensure_catalog_fresh()?;
        let cat = self
            .catalog
            .lock()
            .map_err(|_| MindfallError::Runtime("page catalog mutex poisoned".into()))?;
        let mut scan = HybridCandidateScan::default();
        let fam_key = family.as_str();
        scan.foreign_family_skipped = cat
            .hybrid_by_family
            .iter()
            .filter(|(k, _)| k.as_str() != fam_key)
            .map(|(_, v)| v.len())
            .sum();
        if let Some(fam_refs) = cat.hybrid_by_family.get(fam_key) {
            for page_ref in fam_refs {
                if stale.is_stale(page_ref) {
                    scan.stale_skipped += 1;
                    continue;
                }
                scan.candidates.push(page_ref.clone());
            }
        }
        Ok(scan)
    }

    /// O(1) exact-bundle hybrid candidate lookup keyed by
    /// `(family, tenant_id, hash(ordered_revisions))` and pre-sorted by
    /// `(policy_generation DESC, page_ref ASC)`, skipping stale entries.
    pub fn scan_hybrid_exact_bundle_candidates(
        &self,
        family: HybridFamily,
        tenant_id: i64,
        ordered_revisions: &[OrderedRevision],
        stale_refs: &HashSet<String>,
    ) -> Result<HybridCandidateScan> {
        self.ensure_catalog_fresh()?;
        let cat = self
            .catalog
            .lock()
            .map_err(|_| MindfallError::Runtime("page catalog mutex poisoned".into()))?;
        let mut scan = HybridCandidateScan::default();
        let fam_key = family.as_str();
        scan.foreign_family_skipped = cat
            .hybrid_by_family
            .iter()
            .filter(|(k, _)| k.as_str() != fam_key)
            .map(|(_, v)| v.len())
            .sum();
        let h = hash_hybrid_exact_bundle(fam_key, tenant_id, ordered_revisions);
        if let Some(bucket) =
            cat.hybrid_exact_by_scope_hash
                .get(&(fam_key.to_string(), tenant_id, h))
        {
            for key in bucket {
                self.metrics
                    .catalog_candidates_examined
                    .fetch_add(1, Ordering::Relaxed);
                if stale_refs.contains(&key.page_ref) {
                    scan.stale_skipped += 1;
                    continue;
                }
                scan.candidates.push(key.page_ref.clone());
            }
        }
        Ok(scan)
    }

    /// O(1) multimodal hybrid candidate lookup keyed by `(tenant_id, media_digest)`
    /// and pre-sorted by `(policy_generation DESC, page_ref ASC)`, skipping stale entries.
    pub fn scan_hybrid_multimodal_candidates(
        &self,
        family: HybridFamily,
        tenant_id: i64,
        media_digest: &str,
        stale_refs: &HashSet<String>,
    ) -> Result<HybridCandidateScan> {
        if family != HybridFamily::Qwen4 {
            return Ok(HybridCandidateScan::default());
        }
        if !is_valid_nonzero_hex64(media_digest) {
            return Err(MindfallError::Validation(
                "multimodal candidate lookup requires a non-zero 64-character hex media_digest"
                    .into(),
            ));
        }
        self.ensure_catalog_fresh()?;
        let cat = self
            .catalog
            .lock()
            .map_err(|_| MindfallError::Runtime("page catalog mutex poisoned".into()))?;
        let mut scan = HybridCandidateScan::default();
        let fam_key = family.as_str();
        scan.foreign_family_skipped = cat
            .hybrid_by_family
            .iter()
            .filter(|(k, _)| k.as_str() != fam_key)
            .map(|(_, v)| v.len())
            .sum();
        let key = (tenant_id, media_digest.to_ascii_lowercase());
        if let Some(bucket) = cat.hybrid_by_tenant_media_digest.get(&key) {
            for hkey in bucket {
                self.metrics
                    .catalog_candidates_examined
                    .fetch_add(1, Ordering::Relaxed);
                if stale_refs.contains(&hkey.page_ref) {
                    scan.stale_skipped += 1;
                    continue;
                }
                scan.candidates.push(hkey.page_ref.clone());
            }
        }
        Ok(scan)
    }
}

#[cfg(test)]
mod hybrid_composite_tests {
    use super::*;

    /// Frozen pre-change Bolt manifest JSON, in canonical field order, with no composite fields.
    const FROZEN_BOLT_MANIFEST_JSON: &str = r#"{"memory_id":7,"revision_id":7,"parent_id":null,"lineage_id":3,"principal_scope":[1,2],"policy_generation":4,"transaction_generation":5,"valid_from_ts":100,"valid_to_ts":0,"content_hash":"abc","source_byte_ranges":[[0,10]],"tokenizer_fingerprint":"tok","token_ids":[1,2],"byte_token_map":[],"embedder_fingerprint":"emb","representation_kind":"mongrel_kv","model_fingerprint":"bolt","adapter_fingerprint":null,"layer_set":[0,1],"shape":[2,3,4],"dtype":"bf16","quantization":"none","position_contract":"rope","payload_reference":"p_frozen","checksum":"sum"}"#;

    fn frozen_bolt_manifest() -> MemoryPageManifest {
        serde_json::from_str(FROZEN_BOLT_MANIFEST_JSON).expect("frozen manifest parses")
    }

    #[test]
    fn frozen_bolt_manifest_signs_and_verifies_byte_for_byte() {
        let manifest = frozen_bolt_manifest();
        assert!(manifest.manifest_schema.is_none());
        assert!(manifest.ordered_revisions.is_empty());
        // New optional fields must not appear in canonical bytes.
        assert_eq!(
            serde_json::to_vec(&manifest).expect("serialize"),
            FROZEN_BOLT_MANIFEST_JSON.as_bytes().to_vec()
        );
        let mut signed = manifest.clone();
        signed.sign_hmac(b"frozen-key").expect("sign");
        signed.verify_hmac(b"frozen-key").expect("verify");
        assert!(signed.verify_hmac(b"other-key").is_err());
        let mut tampered = signed.clone();
        tampered.memory_id = 8;
        assert!(tampered.verify_hmac(b"frozen-key").is_err());
    }

    #[test]
    fn composite_schema_requires_ordered_revisions_and_matching_ids() {
        let mut m = frozen_bolt_manifest();
        m.manifest_schema = Some(COMPOSITE_MANIFEST_SCHEMA);
        m.representation_kind = "cascade_hybrid_state".into();
        let err = m
            .validate_composite_schema()
            .expect_err("empty ordered_revisions must fail");
        assert!(err.to_string().contains("ordered_revisions"), "{err}");

        m.ordered_revisions.push(OrderedRevision {
            memory_id: 11,
            revision_id: 12,
            lineage_id: 3,
            content_hash: "h".into(),
            valid_from_ts: 0,
            valid_to_ts: crate::schema::VALID_OPEN_END,
            repo_id: 2,
        });
        assert!(m.validate_composite_schema().is_err(), "id mismatch");

        m.ordered_revisions[0].revision_id = 11;
        m.enable_thinking = Some(true);
        assert!(m.validate_composite_schema().is_err(), "thinking must fail");
        m.enable_thinking = Some(false);
        m.validate_composite_schema().expect("valid composite");
    }

    fn composite_manifest() -> MemoryPageManifest {
        let mut m = frozen_bolt_manifest();
        m.manifest_schema = Some(COMPOSITE_MANIFEST_SCHEMA);
        m.representation_kind = "qwen4_hybrid_state".into();
        m.ordered_revisions = vec![OrderedRevision {
            memory_id: 11,
            revision_id: 11,
            lineage_id: 3,
            content_hash: sha256_bytes_hex(b"row-content"),
            valid_from_ts: 100,
            valid_to_ts: crate::schema::VALID_OPEN_END,
            repo_id: 2,
        }];
        m
    }

    fn row() -> ConstituentRevisionRow {
        ConstituentRevisionRow {
            id: 11,
            origin_lineage_id: 3,
            state: "active".into(),
            content: "row-content".into(),
            repo_id: 2,
            valid_from_ts: 100,
            valid_to_ts: crate::schema::VALID_OPEN_END,
            pending_invalidation: false,
        }
    }

    /// Turn timestamp used by the composite authorization tests.
    const COMPOSITE_NOW: i64 = 150;

    #[test]
    fn composite_authorization_revalidates_every_revision() {
        let m = composite_manifest();
        let repos: HashSet<i64> = [2].into_iter().collect();
        authorize_composite_revisions(&m, &[row()], &repos, None, COMPOSITE_NOW)
            .expect("authorized");

        let mut bad = row();
        bad.id = 12;
        assert!(
            authorize_composite_revisions(&m, &[bad.clone()], &repos, None, COMPOSITE_NOW).is_err()
        );

        let mut bad = row();
        bad.origin_lineage_id = 9;
        assert!(
            authorize_composite_revisions(&m, &[bad.clone()], &repos, None, COMPOSITE_NOW).is_err()
        );

        let mut bad = row();
        bad.content = "mutated".into();
        assert!(
            authorize_composite_revisions(&m, &[bad.clone()], &repos, None, COMPOSITE_NOW).is_err()
        );

        let mut bad = row();
        bad.repo_id = 5;
        assert!(
            authorize_composite_revisions(&m, &[bad.clone()], &repos, None, COMPOSITE_NOW).is_err()
        );

        let mut bad = row();
        bad.pending_invalidation = true;
        assert!(
            authorize_composite_revisions(&m, &[bad.clone()], &repos, None, COMPOSITE_NOW).is_err()
        );

        let other_repo: HashSet<i64> = [9].into_iter().collect();
        assert!(
            authorize_composite_revisions(&m, &[row()], &other_repo, None, COMPOSITE_NOW).is_err()
        );

        // as_of before valid_from hides the revision.
        assert!(
            authorize_composite_revisions(&m, &[row()], &repos, Some(50), COMPOSITE_NOW).is_err()
        );
    }

    #[test]
    fn composite_authorization_rejects_pending_kv_invalidation_outbox_receipt() {
        let m = composite_manifest();
        let repos: HashSet<i64> = [2].into_iter().collect();
        let mut pending = row();
        pending.pending_invalidation = true;
        let err = authorize_composite_revisions(&m, &[pending], &repos, None, COMPOSITE_NOW)
            .expect_err("a pending kv_invalidation_outbox receipt must deny the page");
        assert!(
            err.to_string().contains("pending invalidation receipt"),
            "{err}"
        );
    }

    #[test]
    fn composite_authorization_enforces_as_of_and_now_boundaries() {
        let repos: HashSet<i64> = [2].into_iter().collect();
        let mut m = composite_manifest();
        m.ordered_revisions[0].valid_to_ts = 200;
        let mut bounded = row();
        bounded.valid_to_ts = 200;

        // Explicit as_of boundaries over the closed [valid_from, valid_to] window.
        authorize_composite_revisions(&m, &[bounded.clone()], &repos, Some(100), COMPOSITE_NOW)
            .expect("as_of == valid_from is visible");
        assert!(
            authorize_composite_revisions(&m, &[bounded.clone()], &repos, Some(99), COMPOSITE_NOW)
                .is_err(),
            "as_of < valid_from must fail closed"
        );
        authorize_composite_revisions(&m, &[bounded.clone()], &repos, Some(200), COMPOSITE_NOW)
            .expect("as_of == valid_to is visible on closed [valid_from, valid_to]");
        assert!(
            authorize_composite_revisions(&m, &[bounded.clone()], &repos, Some(201), COMPOSITE_NOW)
                .is_err(),
            "as_of > valid_to must fail closed"
        );

        // Without as_of the row must still be visible now: now > valid_to denies.
        authorize_composite_revisions(&m, &[bounded.clone()], &repos, None, 200)
            .expect("now == valid_to is visible on closed [valid_from, valid_to]");
        assert!(
            authorize_composite_revisions(&m, &[bounded.clone()], &repos, None, 201).is_err(),
            "now > valid_to must fail closed"
        );

        // Non-active rows always fail closed even inside the closed validity window.
        let mut retired = bounded.clone();
        retired.state = "retired".into();
        assert!(
            authorize_composite_revisions(&m, &[retired], &repos, Some(150), 150).is_err(),
            "non-active row must fail closed even when timestamp is inside validity window"
        );
        assert!(
            authorize_composite_revisions(&m, &[bounded.clone()], &repos, None, 201).is_err(),
            "now > valid_to must fail closed"
        );
        assert!(
            authorize_composite_revisions(&m, &[bounded.clone()], &repos, None, 99).is_err(),
            "now < valid_from must fail closed"
        );

        // An open-ended row (valid_to_ts == 0) stays visible at any now >= valid_from.
        authorize_composite_revisions(&composite_manifest(), &[row()], &repos, None, i64::MAX)
            .expect("open-ended row stays visible");
    }

    #[test]
    fn composite_index_persists_stale_marks_across_restarts() {
        let dir = tempfile::tempdir().unwrap();
        let raw = b"composite raw body".to_vec();
        let lat = b"composite latent blob".to_vec();
        let mut m = composite_manifest();
        m.payload_reference = "hs_qwen4_persist".into();
        m.content_hash = sha256_bytes_hex(&raw);
        m.checksum = compute_combined_checksum(&raw, Some(&lat));
        let store = MemoryPageStore::open(dir.path()).unwrap();
        store
            .stage_and_publish(
                &m,
                &PagePayload {
                    raw_bytes: raw,
                    latent_blob: Some(lat),
                },
            )
            .unwrap();

        let mut index = store.load_composite_index().unwrap();
        assert!(!index.is_stale("hs_qwen4_persist"));
        assert_eq!(index.mark_stale_for_memory(11), 1);
        store.persist_composite_index(&index).unwrap();

        // A fresh store handle (new process) must still observe the invalidation.
        let reopened = MemoryPageStore::open(dir.path()).unwrap();
        let loaded = reopened.load_composite_index().unwrap();
        assert!(
            loaded.is_stale("hs_qwen4_persist"),
            "stale marks must survive a restart"
        );
        assert_eq!(
            loaded.pages_for_memory(11),
            ["hs_qwen4_persist".to_string()]
        );
    }

    #[test]
    fn composite_index_marks_pages_stale_per_memory() {
        let mut index = CompositePageIndex::default();
        let mut m = composite_manifest();
        m.payload_reference = "hs_qwen4_abc".into();
        index.insert_page(&m);
        assert_eq!(index.pages_for_memory(11), ["hs_qwen4_abc".to_string()]);
        assert!(!index.is_stale("hs_qwen4_abc"));
        assert_eq!(index.mark_stale_for_memory(11), 1);
        assert!(index.is_stale("hs_qwen4_abc"));
        assert_eq!(index.mark_stale_for_memory(999), 0);
    }

    #[test]
    fn m6b_explicit_as_of_still_enforces_current_expiry() {
        let m = composite_manifest();
        let mut bounded = row();
        bounded.valid_from_ts = 50;
        bounded.valid_to_ts = 200;
        let mut m2 = m.clone();
        m2.ordered_revisions[0].valid_from_ts = 50;
        m2.ordered_revisions[0].valid_to_ts = 200;
        let repos: HashSet<i64> = [2i64].into_iter().collect();
        let err = authorize_composite_revisions(&m2, &[bounded], &repos, Some(100), 201)
            .expect_err(
                "expired row must fail closed even when historical as_of_ts is inside window",
            );
        assert!(
            matches!(err, MindfallError::Authorization(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn m6c_mark_composite_pages_stale_preserves_existing_marks() {
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(dir.path()).unwrap();
        for (name, mid) in [("hs_qwen4_m11", 11i64), ("hs_qwen4_m22", 22i64)] {
            let raw = format!("raw {name}").into_bytes();
            let lat = format!("lat {name}").into_bytes();
            let mut m = composite_manifest();
            m.payload_reference = name.into();
            m.memory_id = mid;
            m.ordered_revisions[0].memory_id = mid;
            m.content_hash = sha256_bytes_hex(&raw);
            m.checksum = compute_combined_checksum(&raw, Some(&lat));
            store
                .stage_and_publish(
                    &m,
                    &PagePayload {
                        raw_bytes: raw,
                        latent_blob: Some(lat),
                    },
                )
                .unwrap();
        }
        assert_eq!(
            store
                .mark_composite_pages_stale_for_memories(&[11])
                .unwrap(),
            1
        );
        assert_eq!(
            store
                .mark_composite_pages_stale_for_memories(&[22])
                .unwrap(),
            1
        );
        let loaded = store.load_composite_index().unwrap();
        assert!(loaded.is_stale("hs_qwen4_m11"));
        assert!(loaded.is_stale("hs_qwen4_m22"));
    }

    #[test]
    fn m6a_reconcile_marks_composite_pages_stale_before_ack() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("db");
        let pages = dir.path().join("pages");
        let store = crate::store::MindfallStore::create(&db, 4).unwrap();
        let id = 11i64;
        let mk_input = |mem_id: i64, content: &str, ts: i64| crate::store::MemoryInput {
            id: mem_id,
            tenant_id: 1,
            repo_id: 2,
            state: "active".into(),
            memory_kind: "code".into(),
            origin_lineage_id: 11,
            symbol_path: "composite_sym".into(),
            content: content.into(),
            dense_vec: Some(vec![0.1, 0.2, 0.3, 0.4]),
            sparse_terms: vec![(1, 1.0)],
            valid_from_ts: ts,
            valid_to_ts: crate::schema::VALID_OPEN_END,
            ingested_at: ts,
            superseded_by: None,
            trust_ring: crate::MemoryTrustRing::default(),
        };
        store.insert_memory(&mk_input(id, "body v1", 100)).unwrap();
        store
            .supersede_memory(id, &mk_input(12, "body v2", 200), 200)
            .unwrap();
        let ps = MemoryPageStore::open(&pages).unwrap();
        let raw = b"raw comp".to_vec();
        let lat = b"lat comp".to_vec();
        let mut m = composite_manifest();
        m.payload_reference = "hs_qwen4_reconcile".into();
        m.memory_id = id;
        m.ordered_revisions[0].memory_id = id;
        m.content_hash = sha256_bytes_hex(&raw);
        m.checksum = compute_combined_checksum(&raw, Some(&lat));
        ps.stage_and_publish(
            &m,
            &PagePayload {
                raw_bytes: raw,
                latent_blob: Some(lat),
            },
        )
        .unwrap();
        let pending = store.pending_kv_invalidation_receipts(1).unwrap();
        assert!(
            pending.iter().any(|&(_, mid)| mid == id),
            "supersede must enqueue kv_invalidation_outbox receipt for {id}: {pending:?}"
        );
        let (acked, _) = reconcile_store_kv_cache_invalidations(&store, &ps, 1).unwrap();
        assert!(acked >= 1);
        assert!(store
            .pending_kv_invalidation_receipts(1)
            .unwrap()
            .is_empty());
        let loaded = ps.load_composite_index().unwrap();
        assert!(loaded.is_stale("hs_qwen4_reconcile"));
    }

    #[test]
    fn p10b_preset_and_config_validation_fail_closed() {
        let off = MongrelKvAttnSculptConfig::off();
        assert!(!off.is_active());
        off.validate().unwrap();
        assert_eq!(MongrelKvAttnSculptConfig::from_preset("off").unwrap(), None);
        assert_eq!(
            MongrelKvAttnSculptConfig::from_preset("NONE").unwrap(),
            None
        );

        let p10b = MongrelKvAttnSculptConfig::p10b();
        assert!(p10b.is_active());
        p10b.validate().unwrap();
        assert_eq!(p10b.rank0_attn_bias, 0.5);
        assert_eq!(p10b.rank0_head_ramp, 1.2);
        assert_eq!(p10b.head_ramp_tokens, 128);
        assert_eq!(p10b.slot0_damp, 0.0);
        assert_eq!(p10b.other_damp, 0.0);
        assert_eq!(p10b.cite_lock_head_ramp, 1.5);
        assert_eq!(p10b.cite_lock_noncite_damp, -1.0);
        assert_eq!(p10b.cite_lock_max_tokens, 48);
        assert_eq!(p10b.decode_pos_shift, 1024);
        assert_eq!(
            MongrelKvAttnSculptConfig::from_preset("p10b").unwrap(),
            Some(p10b.clone())
        );
        assert!(MongrelKvAttnSculptConfig::from_preset("p09").is_err());

        for bad in [
            MongrelKvAttnSculptConfig {
                rank0_attn_bias: f32::NAN,
                ..p10b.clone()
            },
            MongrelKvAttnSculptConfig {
                cite_lock_noncite_damp: f32::NEG_INFINITY,
                ..p10b.clone()
            },
            MongrelKvAttnSculptConfig {
                rank0_head_ramp: 64.5,
                ..p10b.clone()
            },
            MongrelKvAttnSculptConfig {
                head_ramp_tokens: 0,
                ..p10b.clone()
            },
            MongrelKvAttnSculptConfig {
                head_ramp_tokens: 4097,
                ..p10b.clone()
            },
            MongrelKvAttnSculptConfig {
                cite_lock_max_tokens: 0,
                ..p10b.clone()
            },
            MongrelKvAttnSculptConfig {
                cite_lock_max_tokens: 513,
                ..p10b.clone()
            },
        ] {
            assert!(
                bad.validate().is_err(),
                "expected validation failure: {bad:?}"
            );
        }
    }

    #[test]
    fn chunk_spans_validation_and_request_wire_schema_fail_closed() {
        let p10b = MongrelKvAttnSculptConfig::p10b();
        let spans = vec![
            MongrelKvChunkSpan {
                id: "10001".into(),
                start: 10,
                end: 60,
            },
            MongrelKvChunkSpan {
                id: "59520".into(),
                start: 60,
                end: 120,
            },
            // Duplicate non-overlapping chunk ID is explicitly allowed (#398 item 6).
            MongrelKvChunkSpan {
                id: "59520".into(),
                start: 120,
                end: 140,
            },
        ];
        let req = MongrelKvAttnSculptRequest::from_config_and_spans(
            &p10b,
            Some("59520".into()),
            spans.clone(),
            160,
        )
        .unwrap();
        assert_eq!(req.rank0_span(), Some((60, 120)));

        // Verify exact wire JSON schema matches #394 with zero unknown keys.
        let v = serde_json::to_value(&req).unwrap();
        let obj = v.as_object().unwrap();
        let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            vec![
                "chunk_spans",
                "cite_lock_head_ramp",
                "cite_lock_max_tokens",
                "cite_lock_noncite_damp",
                "decode_pos_shift",
                "head_ramp_tokens",
                "other_damp",
                "rank0_attn_bias",
                "rank0_head_ramp",
                "rank0_id",
                "slot0_damp",
            ]
        );
        assert!(obj.get("rank0_span").is_none());

        // Fail closed on OOB end > n_doc_tokens.
        assert!(MongrelKvAttnSculptRequest::from_config_and_spans(
            &p10b,
            Some("59520".into()),
            spans.clone(),
            139
        )
        .is_err());
        // Fail closed on zero n_doc_tokens.
        assert!(MongrelKvAttnSculptRequest::from_config_and_spans(
            &p10b,
            Some("59520".into()),
            spans.clone(),
            0
        )
        .is_err());
        // Fail closed on inverted / zero-length span.
        assert!(validate_mongrel_kv_chunk_spans(
            &[MongrelKvChunkSpan {
                id: "1".into(),
                start: 10,
                end: 10,
            }],
            20
        )
        .is_err());
        assert!(validate_mongrel_kv_chunk_spans(
            &[MongrelKvChunkSpan {
                id: "1".into(),
                start: 12,
                end: 10,
            }],
            20
        )
        .is_err());
        // Fail closed on overlapping spans (even if passed unsorted).
        assert!(validate_mongrel_kv_chunk_spans(
            &[
                MongrelKvChunkSpan {
                    id: "2".into(),
                    start: 15,
                    end: 30,
                },
                MongrelKvChunkSpan {
                    id: "1".into(),
                    start: 10,
                    end: 16,
                },
            ],
            40
        )
        .is_err());
        // Fail closed on > 64 spans.
        let too_many: Vec<MongrelKvChunkSpan> = (0..65u32)
            .map(|i| MongrelKvChunkSpan {
                id: (i + 1).to_string(),
                start: i * 2,
                end: i * 2 + 1,
            })
            .collect();
        assert!(validate_mongrel_kv_chunk_spans(&too_many, 200).is_err());
        // Fail closed on non-digit / empty / >32-char IDs.
        assert!(validate_mongrel_kv_chunk_id("").is_err());
        assert!(validate_mongrel_kv_chunk_id("mem1").is_err());
        assert!(validate_mongrel_kv_chunk_id(&"9".repeat(33)).is_err());
        // Fail closed when rank0_id is absent from chunk_spans.
        assert!(MongrelKvAttnSculptRequest::from_config_and_spans(
            &p10b,
            Some("99999".into()),
            spans.clone(),
            160
        )
        .is_err());
        // Fail closed when rank0_id is None but rank0_attn_bias / rank0_head_ramp is non-zero (#398 item 6).
        assert!(
            MongrelKvAttnSculptRequest::from_config_and_spans(&p10b, None, spans.clone(), 160)
                .is_err()
        );
        // Allowed when rank0_id is None and only decode_pos_shift / cite-lock is active.
        let rope_only = MongrelKvAttnSculptConfig {
            decode_pos_shift: 1024,
            cite_lock_head_ramp: 1.5,
            cite_lock_noncite_damp: -1.0,
            ..MongrelKvAttnSculptConfig::off()
        };
        let req_no_r0 =
            MongrelKvAttnSculptRequest::from_config_and_spans(&rope_only, None, spans, 160)
                .unwrap();
        assert!(serde_json::to_value(&req_no_r0)
            .unwrap()
            .get("rank0_id")
            .is_none());
    }

    #[test]
    fn extract_and_compute_mem_chunk_token_spans_and_parsers() {
        let prefix = "<|turn>user\nContext:\n";
        let doc =
            "[mem:10001 kind=\"code\"]alpha[/mem:10001]\n[mem:59520 kind=\"code\"]beta[/mem:59520]";
        let full = format!("{prefix}{doc}\n");
        let bspans = extract_mem_chunk_byte_spans(doc);
        assert_eq!(bspans.len(), 2);
        assert_eq!(bspans[0].2, "10001");
        assert_eq!(bspans[1].2, "59520");
        assert_eq!(
            &doc[bspans[0].0..bspans[0].1],
            "[mem:10001 kind=\"code\"]alpha[/mem:10001]"
        );

        // Tokenize 1 byte per token plus leading (0, 0) BOS token.
        let mut offsets = vec![(0usize, 0usize)];
        for i in 0..full.len() {
            offsets.push((i, i + 1));
        }
        let n_doc_tokens = offsets.len() as u32;
        let tspans =
            compute_mem_chunk_token_spans_from_offsets(doc, prefix.len(), &offsets, n_doc_tokens)
                .unwrap();
        assert_eq!(tspans.len(), 2);
        assert_eq!(tspans[0].id, "10001");
        assert_eq!(tspans[0].start as usize, 1 + prefix.len() + bspans[0].0);
        assert_eq!(tspans[0].end as usize, 1 + prefix.len() + bspans[0].1);
        assert_eq!(tspans[1].id, "59520");
        assert_eq!(tspans[1].start as usize, 1 + prefix.len() + bspans[1].0);
        assert_eq!(tspans[1].end as usize, 1 + prefix.len() + bspans[1].1);

        // Plain [mem:ID] fallback without closing tags.
        let plain_doc = "[mem:7] hello world [mem:8] goodbye";
        let pb = extract_mem_chunk_byte_spans(plain_doc);
        assert_eq!(pb.len(), 2);
        assert_eq!(pb[0].2, "7");
        assert_eq!(pb[1].2, "8");
        assert_eq!(pb[0].1, pb[1].0);
        assert_eq!(pb[1].1, plain_doc.len());

        // CSV & JSON parsers.
        let csv_spans = parse_mongrel_kv_chunk_spans_csv("10001:45:557, 59520:3598:4110").unwrap();
        assert_eq!(csv_spans.len(), 2);
        assert_eq!(csv_spans[1].id, "59520");
        assert_eq!((csv_spans[1].start, csv_spans[1].end), (3598, 4110));
        assert!(parse_mongrel_kv_chunk_spans_csv("10001:10:10").is_err());

        let (js_spans, js_r0) = parse_mongrel_kv_chunk_spans_json(
            r#"{"chunk_spans":[{"id":"10001","start":45,"end":557},{"id":"59520","start":3598,"end":4110}],"rank0_id":"59520"}"#,
        )
        .unwrap();
        assert_eq!(js_spans, csv_spans);
        assert_eq!(js_r0.as_deref(), Some("59520"));
        assert!(parse_mongrel_kv_chunk_spans_json(r#"{"chunk_spans":[],"bogus":1}"#).is_err());
    }

    #[test]
    fn superpage_propagates_chunk_spans_and_u_shape_rank0_span() {
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(dir.path()).unwrap();
        let scope = MongrelKvScope::Fa5To23GlobalOnly;
        let geom = BoltKvGeometry::nemotron_bolt_e4b();
        let n_tokens = 4u32;

        let make_page = |mem_id: i64, pref: &str, seed: f32| {
            let mut layers = Vec::new();
            for &lid in scope.layer_ids() {
                let n_el = n_tokens as usize * geom.global_nkv * geom.global_head_dim;
                let k: Vec<f32> = (0..n_el).map(|i| ((i % 7) as f32 - 3.0) * seed).collect();
                let v: Vec<f32> = (0..n_el).map(|i| ((i % 5) as f32 - 2.0) * seed).collect();
                let q = if lid == 23 {
                    KvQuantKind::Int8Group32
                } else {
                    KvQuantKind::Int4Group32
                };
                let (k_data, k_scales_f16) = quantize_tensor_to_mongrel_kv(&k, q).unwrap();
                let (v_data, v_scales_f16) = quantize_tensor_to_mongrel_kv(&v, q).unwrap();
                layers.push(MongrelKvLayerBlob {
                    layer_id: lid,
                    head_dim: geom.global_head_dim as u16,
                    is_global: true,
                    quant: Some(q),
                    k_data,
                    v_data,
                    k_scales_f16,
                    v_scales_f16,
                });
            }
            let wire = encode_mongrel_kv_blob_v2(&MongrelKvPageBlob {
                scope,
                quant: KvQuantKind::Bf16,
                group_size: 0,
                n_tokens,
                n_kv_heads: geom.global_nkv as u16,
                is_mixed_v2: true,
                layers,
            })
            .unwrap();
            let raw = format!("[mem:{mem_id}] content {mem_id} [/mem:{mem_id}]").into_bytes();
            let manifest = MemoryPageManifest {
                memory_id: mem_id,
                revision_id: 1,
                parent_id: None,
                lineage_id: mem_id,
                principal_scope: (1, 1),
                policy_generation: 1,
                transaction_generation: 1,
                valid_from_ts: 1,
                valid_to_ts: 1_000_000,
                content_hash: sha256_bytes_hex(&raw),
                source_byte_ranges: vec![(0, raw.len())],
                tokenizer_fingerprint: "tok-sp".into(),
                token_ids: vec![1, 2, 3, 4],
                byte_token_map: vec![],
                embedder_fingerprint: "emb-sp".into(),
                representation_kind: "mongrel_kv".into(),
                model_fingerprint: "bolt-sp".into(),
                adapter_fingerprint: None,
                layer_set: scope.layer_ids().to_vec(),
                shape: vec![4, n_tokens as usize, geom.global_nkv],
                dtype: "mixed_v2".into(),
                quantization: "mixed_v2".into(),
                position_contract: "abs_rope_sw512".into(),
                payload_reference: pref.into(),
                checksum: compute_combined_checksum(&raw, Some(&wire)),
                manifest_hmac_hex: None,
                ..Default::default()
            };
            store
                .stage_and_publish(
                    &manifest,
                    &PagePayload {
                        raw_bytes: raw,
                        latent_blob: Some(wire),
                    },
                )
                .unwrap();
        };

        make_page(10, "sp_m10", 0.05);
        make_page(20, "sp_m20", 0.06);
        make_page(30, "sp_m30", 0.07);

        let mut sess = MongrelKvPageSession::new(
            WorkingSetBudget {
                max_bytes: 32 * 1024 * 1024,
                max_entries: 16,
            },
            128,
            1_000_000.0,
        );
        let prep = |s: &mut MongrelKvPageSession, pref: &str| {
            s.prepare_page(
                &store,
                pref,
                1,
                1,
                1,
                1,
                100,
                "tok-sp",
                "bolt-sp",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                0,
            )
            .unwrap()
        };
        let p10 = prep(&mut sess, "sp_m10");
        let p20 = prep(&mut sess, "sp_m20");
        let p30 = prep(&mut sess, "sp_m30");

        // U-shape ordering for [p10 (rank0), p20 (rank1), p30 (rank2)] -> [p20, p30, p10].
        let ordered =
            crate::protocol::reorder_hits(&[p10, p20, p30], crate::protocol::HitPackOrder::UShape);
        let superpage = sess
            .compose_superpage(&ordered, 64)
            .unwrap()
            .with_rank0_chunk_id(Some("10".into()))
            .unwrap();
        let spans = superpage.resolved_chunk_spans().unwrap();
        assert_eq!(
            spans,
            vec![
                MongrelKvChunkSpan {
                    id: "20".into(),
                    start: 0,
                    end: 4
                },
                MongrelKvChunkSpan {
                    id: "30".into(),
                    start: 4,
                    end: 8
                },
                MongrelKvChunkSpan {
                    id: "10".into(),
                    start: 8,
                    end: 12
                },
            ]
        );
        assert_eq!(superpage.resolved_rank0_id().as_deref(), Some("10"));
        assert_eq!(superpage.rank0_span(), Some((8, 12)));
    }

    #[test]
    fn prepare_page_invalidates_warm_cache_on_span_or_byte_token_map_change() {
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(dir.path()).unwrap();
        let scope = MongrelKvScope::Fa5To23GlobalOnly;
        let geom = BoltKvGeometry::nemotron_bolt_e4b();
        let n_tokens = 8u32;

        let mut layers = Vec::new();
        for &lid in scope.layer_ids() {
            let n_el = n_tokens as usize * geom.global_nkv * geom.global_head_dim;
            let k: Vec<f32> = vec![0.05; n_el];
            let v: Vec<f32> = vec![0.05; n_el];
            let (k_data, k_scales_f16) =
                quantize_tensor_to_mongrel_kv(&k, KvQuantKind::Int8Group32).unwrap();
            let (v_data, v_scales_f16) =
                quantize_tensor_to_mongrel_kv(&v, KvQuantKind::Int8Group32).unwrap();
            layers.push(MongrelKvLayerBlob {
                layer_id: lid,
                head_dim: geom.global_head_dim as u16,
                is_global: true,
                quant: Some(KvQuantKind::Int8Group32),
                k_data,
                v_data,
                k_scales_f16,
                v_scales_f16,
            });
        }
        let wire = encode_mongrel_kv_blob_v2(&MongrelKvPageBlob {
            scope,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens,
            n_kv_heads: geom.global_nkv as u16,
            is_mixed_v2: true,
            layers,
        })
        .unwrap();
        let raw_text = "[mem:10]aaaa[/mem:10][mem:20]bbbb[/mem:20]";
        let raw = raw_text.as_bytes().to_vec();
        let mid = raw_text.find("[mem:20]").unwrap();

        let mut manifest = MemoryPageManifest {
            memory_id: 10,
            revision_id: 1,
            parent_id: None,
            lineage_id: 10,
            principal_scope: (1, 1),
            policy_generation: 1,
            transaction_generation: 1,
            valid_from_ts: 1,
            valid_to_ts: 1_000_000,
            content_hash: sha256_bytes_hex(&raw),
            source_byte_ranges: vec![(0, raw.len())],
            tokenizer_fingerprint: "tok-span-cache".into(),
            token_ids: vec![1, 2, 3, 4, 5, 6, 7, 8],
            // 4 tokens for chunk 10, 4 tokens for chunk 20.
            byte_token_map: vec![
                (0, 5),
                (5, 10),
                (10, 15),
                (15, mid),
                (mid, mid + 5),
                (mid + 5, mid + 10),
                (mid + 10, mid + 15),
                (mid + 15, raw.len()),
            ],
            embedder_fingerprint: "emb-span-cache".into(),
            representation_kind: "mongrel_kv".into(),
            model_fingerprint: "bolt-span-cache".into(),
            adapter_fingerprint: None,
            layer_set: scope.layer_ids().to_vec(),
            shape: vec![4, n_tokens as usize, geom.global_nkv],
            dtype: "mixed_v2".into(),
            quantization: "mixed_v2".into(),
            position_contract: "abs_rope_sw512".into(),
            payload_reference: "span_cache_p1".into(),
            checksum: compute_combined_checksum(&raw, Some(&wire)),
            manifest_hmac_hex: None,
            ..Default::default()
        };
        store
            .stage_and_publish(
                &manifest,
                &PagePayload {
                    raw_bytes: raw.clone(),
                    latent_blob: Some(wire.clone()),
                },
            )
            .unwrap();

        let mut sess = MongrelKvPageSession::new(
            WorkingSetBudget {
                max_bytes: 32 * 1024 * 1024,
                max_entries: 16,
            },
            128,
            1_000_000.0,
        );
        let prep = |s: &mut MongrelKvPageSession, mode: CacheVerificationMode| {
            s.set_verification_mode(mode);
            s.prepare_page(
                &store,
                "span_cache_p1",
                1,
                1,
                1,
                1,
                100,
                "tok-span-cache",
                "bolt-span-cache",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                0,
            )
            .unwrap()
        };

        let p1 = prep(&mut sess, CacheVerificationMode::StrictDiskHash);
        assert!(!p1.cache_hit);
        assert_eq!(
            p1.resolved_chunk_spans().unwrap(),
            vec![
                MongrelKvChunkSpan {
                    id: "10".into(),
                    start: 0,
                    end: 4
                },
                MongrelKvChunkSpan {
                    id: "20".into(),
                    start: 4,
                    end: 8
                },
            ]
        );
        // Identical manifest hits warm cache in SessionPinnedTrusted.
        let p2 = prep(&mut sess, CacheVerificationMode::SessionPinnedTrusted);
        assert!(p2.cache_hit);
        assert_eq!(p2.chunk_spans(), p1.chunk_spans());

        // Mutate byte_token_map on disk (2 tokens for chunk 10, 6 tokens for chunk 20)
        // WITHOUT changing .raw/.lat files -> BOTH SessionPinnedTrusted & StrictDiskHash must miss & re-extract!
        manifest.byte_token_map = vec![
            (0, 10),
            (10, mid),
            (mid, mid + 3),
            (mid + 3, mid + 6),
            (mid + 6, mid + 9),
            (mid + 9, mid + 12),
            (mid + 12, mid + 15),
            (mid + 15, raw.len()),
        ];
        let man_path = dir.path().join("span_cache_p1.manifest.json");
        fs::write(&man_path, serde_json::to_vec(&manifest).unwrap()).unwrap();

        let p3 = prep(&mut sess, CacheVerificationMode::SessionPinnedTrusted);
        assert!(
            !p3.cache_hit,
            "SessionPinnedTrusted must miss on byte_token_map edit"
        );
        assert_eq!(
            p3.resolved_chunk_spans().unwrap(),
            vec![
                MongrelKvChunkSpan {
                    id: "10".into(),
                    start: 0,
                    end: 2
                },
                MongrelKvChunkSpan {
                    id: "20".into(),
                    start: 2,
                    end: 8
                },
            ]
        );

        // Mutate explicit chunk_spans & rank0_chunk_id -> StrictDiskHash must miss & reflect new spans!
        manifest.chunk_spans = vec![
            MongrelKvChunkSpan {
                id: "10".into(),
                start: 1,
                end: 5,
            },
            MongrelKvChunkSpan {
                id: "20".into(),
                start: 5,
                end: 8,
            },
        ];
        manifest.rank0_chunk_id = Some("20".into());
        fs::write(&man_path, serde_json::to_vec(&manifest).unwrap()).unwrap();

        let p4 = prep(&mut sess, CacheVerificationMode::StrictDiskHash);
        assert!(
            !p4.cache_hit,
            "StrictDiskHash must miss on chunk_spans/rank0 edit"
        );
        assert_eq!(p4.resolved_chunk_spans().unwrap(), manifest.chunk_spans);
        assert_eq!(p4.resolved_rank0_id().as_deref(), Some("20"));
        assert_eq!(p4.rank0_span(), Some((5, 8)));
    }

    #[test]
    fn chunk_token_spans_rejects_oversized_token_offsets_and_unknown_layout_for_sculpt() {
        // P2-RS-4: oversized token_offsets (> n_doc_tokens) must fail closed instead of clamping.
        let doc = "[mem:10]alpha[/mem:10]\n[mem:20]beta[/mem:20]";
        let offsets: Vec<(usize, usize)> = (0..doc.len()).map(|i| (i, i + 1)).collect();
        let n_exact = offsets.len() as u32;
        assert!(compute_mem_chunk_token_spans_from_offsets(doc, 0, &offsets, n_exact).is_ok());
        assert!(
            compute_mem_chunk_token_spans_from_offsets(doc, 0, &offsets, n_exact + 1).is_ok(),
            "BOS shift (+1) must be accepted"
        );
        let err_over = compute_mem_chunk_token_spans_from_offsets(doc, 0, &offsets, n_exact - 1)
            .expect_err("token_offsets longer than n_doc_tokens must fail closed");
        assert!(
            err_over.to_string().contains("does not match"),
            "{err_over}"
        );
        let err_under = compute_mem_chunk_token_spans_from_offsets(doc, 0, &offsets, n_exact + 2)
            .expect_err("token_offsets shorter than n_doc_tokens - 1 must fail closed");
        assert!(
            err_under.to_string().contains("does not match"),
            "{err_under}"
        );

        // P1-RS-1: unknown layout / packed multi-chunk pages without spans fail resolved_chunk_spans_for_sculpt.
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(dir.path()).unwrap();
        let scope = MongrelKvScope::Fa5To23GlobalOnly;
        let geom = BoltKvGeometry::nemotron_bolt_e4b();
        let n_tokens = 8u32;
        let mut layers = Vec::new();
        for &lid in scope.layer_ids() {
            let elem = n_tokens as usize * geom.global_nkv * geom.global_head_dim;
            let k_f32 = vec![0.1f32; elem];
            let v_f32 = vec![0.2f32; elem];
            let (k_data, k_scales_f16) =
                quantize_tensor_to_mongrel_kv(&k_f32, KvQuantKind::Int8Group32).unwrap();
            let (v_data, v_scales_f16) =
                quantize_tensor_to_mongrel_kv(&v_f32, KvQuantKind::Int8Group32).unwrap();
            layers.push(MongrelKvLayerBlob {
                layer_id: lid,
                head_dim: geom.global_head_dim as u16,
                is_global: true,
                quant: Some(KvQuantKind::Int8Group32),
                k_data,
                v_data,
                k_scales_f16,
                v_scales_f16,
            });
        }
        let wire = encode_mongrel_kv_blob_v2(&MongrelKvPageBlob {
            scope,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens,
            n_kv_heads: geom.global_nkv as u16,
            is_mixed_v2: true,
            layers,
        })
        .unwrap();

        let publish = |pref: &str, mem_id: i64, raw: &[u8], unknown: bool| {
            let man = MemoryPageManifest {
                memory_id: mem_id,
                revision_id: 1,
                parent_id: None,
                lineage_id: mem_id,
                principal_scope: (1, 1),
                policy_generation: 1,
                transaction_generation: 1,
                valid_from_ts: 1,
                valid_to_ts: i64::MAX / 2,
                content_hash: sha256_bytes_hex(raw),
                source_byte_ranges: vec![(0, raw.len())],
                tokenizer_fingerprint: "tok-ly".into(),
                token_ids: vec![1; n_tokens as usize],
                byte_token_map: vec![],
                embedder_fingerprint: "emb-ly".into(),
                representation_kind: "mongrel_kv".into(),
                model_fingerprint: "bolt-ly".into(),
                adapter_fingerprint: None,
                layer_set: scope.layer_ids().to_vec(),
                shape: vec![4, n_tokens as usize, geom.global_nkv],
                dtype: "mixed_v2".into(),
                quantization: "mixed_v2".into(),
                position_contract: "abs_rope_sw512".into(),
                payload_reference: pref.into(),
                checksum: compute_combined_checksum(raw, Some(&wire)),
                chunk_layout_unknown: unknown,
                ..Default::default()
            };
            store
                .stage_and_publish(
                    &man,
                    &PagePayload {
                        raw_bytes: raw.to_vec(),
                        latent_blob: Some(wire.clone()),
                    },
                )
                .unwrap();
        };

        publish("raw_unknown", 1, b"opaque raw page", true);
        publish(
            "packed_multi_no_map",
            2,
            b"[mem:10]alpha[/mem:10]\n[mem:20]beta[/mem:20]",
            false,
        );
        publish("mismatched_single_tag", 3, b"[mem:99]other[/mem:99]", false);
        publish("single_matching_tag", 4, b"[mem:4]self[/mem:4]", false);

        let mut sess = MongrelKvPageSession::new(
            WorkingSetBudget {
                max_bytes: 32 * 1024 * 1024,
                max_entries: 16,
            },
            128,
            1_000_000.0,
        );
        let prep = |s: &mut MongrelKvPageSession, pref: &str| {
            s.prepare_page(
                &store,
                pref,
                1,
                1,
                1,
                1,
                100,
                "tok-ly",
                "bolt-ly",
                None,
                scope,
                ExpectedPageQuant::MixedV2,
                0,
                0,
            )
            .unwrap()
        };

        let p_unk = prep(&mut sess, "raw_unknown");
        assert!(!p_unk.chunk_layout_known());
        assert!(p_unk.resolved_chunk_spans_for_sculpt().is_err());
        let p_unk_with_spans = p_unk
            .clone()
            .with_chunk_spans(
                vec![MongrelKvChunkSpan {
                    id: "1".into(),
                    start: 0,
                    end: 8,
                }],
                Some("1".into()),
            )
            .unwrap();
        assert!(p_unk_with_spans.chunk_layout_known());
        assert!(p_unk_with_spans.resolved_chunk_spans_for_sculpt().is_ok());

        let p_multi = prep(&mut sess, "packed_multi_no_map");
        assert!(!p_multi.chunk_layout_known());
        assert!(p_multi.resolved_chunk_spans_for_sculpt().is_err());

        let p_mis = prep(&mut sess, "mismatched_single_tag");
        assert!(!p_mis.chunk_layout_known());
        assert!(p_mis.resolved_chunk_spans_for_sculpt().is_err());

        let p_ok = prep(&mut sess, "single_matching_tag");
        assert!(p_ok.chunk_layout_known());
        assert_eq!(p_ok.resolved_chunk_spans_for_sculpt().unwrap().len(), 1);

        // Superpage inherits chunk_layout_known=false if any constituent has unknown layout.
        let sp = sess.compose_superpage(&[p_ok, p_unk], 32).unwrap();
        assert!(!sp.chunk_layout_known());
        assert!(sp.resolved_chunk_spans_for_sculpt().is_err());
    }

    #[test]
    fn mongrel_kv_generic_global_scope8_gemma4_30l_60l_and_negatives() {
        assert_eq!(scope_to_wire_id(MongrelKvScope::GenericGlobal), 8);
        assert_eq!(
            scope_from_wire_id(8).unwrap(),
            MongrelKvScope::GenericGlobal
        );
        assert_eq!(MongrelKvScope::GenericGlobal.as_str(), "generic_global");
        assert!(MongrelKvScope::GenericGlobal.is_dynamic_layer_set());
        assert!(!MongrelKvScope::GenericGlobal.has_local_layers());
        assert!(scope_from_wire_id(99).is_err());
        assert!(scope_from_wire_id(255).is_err());

        let build_layer = |lid: u16,
                           n_tokens: u32,
                           n_kv_heads: u16,
                           head_dim: u16,
                           is_global: bool,
                           quant: KvQuantKind,
                           v2: bool|
         -> MongrelKvLayerBlob {
            let n_el = (n_tokens as usize) * (n_kv_heads as usize) * (head_dim as usize);
            let k_vals: Vec<f32> = (0..n_el)
                .map(|i| (((i + lid as usize * 7) % 19) as f32 - 9.0) * 0.125)
                .collect();
            let v_vals: Vec<f32> = (0..n_el)
                .map(|i| (((i + lid as usize * 11) % 17) as f32 - 8.0) * 0.0625)
                .collect();
            let (k_data, k_scales_f16) = quantize_tensor_to_mongrel_kv(&k_vals, quant).unwrap();
            let (v_data, v_scales_f16) = quantize_tensor_to_mongrel_kv(&v_vals, quant).unwrap();
            MongrelKvLayerBlob {
                layer_id: lid,
                head_dim,
                is_global,
                quant: if v2 { Some(quant) } else { None },
                k_data,
                v_data,
                k_scales_f16,
                v_scales_f16,
            }
        };

        // 1. Gemma 4 30L (gemma-4-26B-A4B): [5,11,17,23,29], 2 KV heads, 512 dim (v1 + v2)
        let lids30 = [5u16, 11, 17, 23, 29];
        let blob30_v1 = MongrelKvPageBlob {
            scope: MongrelKvScope::GenericGlobal,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens: 2,
            n_kv_heads: 2,
            is_mixed_v2: false,
            layers: lids30
                .iter()
                .map(|&lid| build_layer(lid, 2, 2, 512, true, KvQuantKind::Bf16, false))
                .collect(),
        };
        let wire30_v1 = encode_mongrel_kv_blob(&blob30_v1).unwrap();
        assert_eq!(wire30_v1[6], 8);
        assert_eq!(decode_mongrel_kv_blob(&wire30_v1).unwrap(), blob30_v1);
        let meta30_v1 = inspect_mongrel_kv_metadata(&wire30_v1).unwrap();
        assert_eq!(meta30_v1.scope, MongrelKvScope::GenericGlobal);
        assert!(!meta30_v1.has_local_layers());
        assert_eq!(meta30_v1.layer_head_dims, vec![512u16; 5]);
        assert_eq!(
            meta30_v1.estimate_decoded_cache_bytes(wire30_v1.len()),
            5 * 2 * 2 * 512 * 2 * 4 + wire30_v1.len()
        );
        validate_mongrel_kv_wire_finite(&wire30_v1).unwrap();

        let blob30_v2 = MongrelKvPageBlob {
            scope: MongrelKvScope::GenericGlobal,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens: 4,
            n_kv_heads: 2,
            is_mixed_v2: true,
            layers: lids30
                .iter()
                .map(|&lid| {
                    let q = if lid == 29 {
                        KvQuantKind::Int8Group32
                    } else {
                        KvQuantKind::Int4Group32
                    };
                    build_layer(lid, 4, 2, 512, true, q, true)
                })
                .collect(),
        };
        let wire30_v2 = encode_mongrel_kv_blob_v2(&blob30_v2).unwrap();
        assert_eq!(wire30_v2[6], 8);
        assert_eq!(decode_mongrel_kv_blob(&wire30_v2).unwrap(), blob30_v2);
        let (meta30_v2, (ks30, vs30)) = dequantize_mongrel_kv_bytes_to_f32(&wire30_v2).unwrap();
        assert_eq!(meta30_v2.layer_head_dims, vec![512u16; 5]);
        assert_eq!(ks30.len(), 5);
        assert_eq!(vs30.len(), 5);
        assert_eq!(ks30[4].len(), 4 * 2 * 512);

        // 2. Gemma 4 60L (gemma-4-31B): [5,11,17,23,29,35,41,47,53,59], 4 KV heads, 512 dim
        let lids60 = [5u16, 11, 17, 23, 29, 35, 41, 47, 53, 59];
        let blob60_v2 = MongrelKvPageBlob {
            scope: MongrelKvScope::GenericGlobal,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens: 2,
            n_kv_heads: 4,
            is_mixed_v2: true,
            layers: lids60
                .iter()
                .map(|&lid| {
                    let q = if lid == 59 {
                        KvQuantKind::Int8Group32
                    } else {
                        KvQuantKind::Int4Group32
                    };
                    build_layer(lid, 2, 4, 512, true, q, true)
                })
                .collect(),
        };
        let wire60_v2 = encode_mongrel_kv_blob_v2(&blob60_v2).unwrap();
        assert_eq!(decode_mongrel_kv_blob(&wire60_v2).unwrap(), blob60_v2);
        let meta60 = inspect_mongrel_kv_metadata(&wire60_v2).unwrap();
        assert_eq!(meta60.n_kv_heads, 4);
        assert_eq!(meta60.n_layers, 10);
        assert_eq!(
            meta60.estimate_decoded_cache_bytes(wire60_v2.len()),
            10 * 2 * 4 * 512 * 2 * 4 + wire60_v2.len()
        );

        // 3. Pure-GQA custom head_dim=128 (non-Bolt!) & Gemma 4 E2B ([4,9,14])
        let blob_gqa = MongrelKvPageBlob {
            scope: MongrelKvScope::GenericGlobal,
            quant: KvQuantKind::Int8Group32,
            group_size: 32,
            n_tokens: 3,
            n_kv_heads: 8,
            is_mixed_v2: false,
            layers: [0u16, 1, 2, 3]
                .iter()
                .map(|&lid| build_layer(lid, 3, 8, 128, true, KvQuantKind::Int8Group32, false))
                .collect(),
        };
        let wire_gqa = encode_mongrel_kv_blob(&blob_gqa).unwrap();
        let (meta_gqa, (ks_gqa, _)) = dequantize_mongrel_kv_bytes_to_f32(&wire_gqa).unwrap();
        assert_eq!(meta_gqa.layer_head_dims, vec![128u16; 4]);
        assert_eq!(ks_gqa[0].len(), 3 * 8 * 128);
        assert_eq!(
            meta_gqa.estimate_decoded_cache_bytes(wire_gqa.len()),
            4 * 3 * 8 * 128 * 2 * 4 + wire_gqa.len()
        );

        // 4. End-to-end MemoryPageStore + MongrelKvPageSession (with RoPE rebase!) on Gemma 4 30L
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(tmp.path()).unwrap();
        let raw = b"[mem:1]gemma4 30l global evidence[/mem:1]".to_vec();
        let man = MemoryPageManifest {
            memory_id: 1,
            revision_id: 1,
            parent_id: None,
            lineage_id: 1,
            principal_scope: (1, 1),
            policy_generation: 1,
            transaction_generation: 1,
            valid_from_ts: 1,
            valid_to_ts: i64::MAX,
            content_hash: sha256_bytes_hex(&raw),
            source_byte_ranges: vec![(0, raw.len())],
            tokenizer_fingerprint: "tok-g4".into(),
            token_ids: vec![1, 2, 3, 4],
            byte_token_map: vec![],
            embedder_fingerprint: "emb-g4".into(),
            representation_kind: "mongrel_kv".into(),
            model_fingerprint: "gemma4-26b".into(),
            adapter_fingerprint: None,
            layer_set: lids30.to_vec(),
            shape: vec![5, 4, 2],
            dtype: "mixed_v2".into(),
            quantization: "mixed_v2".into(),
            position_contract: "abs_rope_sw512".into(),
            payload_reference: "gemma4_30l_p1".into(),
            checksum: compute_combined_checksum(&raw, Some(&wire30_v2)),
            ..Default::default()
        };
        man.validate_mongrel_kv_scope(MongrelKvScope::GenericGlobal)
            .unwrap();
        store
            .stage_and_publish(
                &man,
                &PagePayload {
                    raw_bytes: raw,
                    latent_blob: Some(wire30_v2.clone()),
                },
            )
            .unwrap();
        let (insp_meta, insp_len) = store
            .inspect_latent_metadata_with_len("gemma4_30l_p1")
            .unwrap();
        assert_eq!(insp_len, wire30_v2.len());
        assert_eq!(insp_meta.scope, MongrelKvScope::GenericGlobal);
        assert_eq!(insp_meta.layer_head_dims, vec![512u16; 5]);

        let mut sess = MongrelKvPageSession::new(
            WorkingSetBudget {
                max_bytes: 32 * 1024 * 1024,
                max_entries: 16,
            },
            128,
            1_000_000.0,
        );
        let prep = sess
            .prepare_page_with_mode(
                &store,
                "gemma4_30l_p1",
                1,
                1,
                1,
                1,
                100,
                "tok-g4",
                "gemma4-26b",
                None,
                MongrelKvScope::GenericGlobal,
                ExpectedPageQuant::MixedV2,
                0,
                16,
                PagePrepareMode::EagerF32,
            )
            .unwrap();
        assert_eq!(prep.scope, MongrelKvScope::GenericGlobal);
        assert!(prep.rebased);
        assert_eq!(prep.layers_k_f32.len(), 5);
        assert_eq!(prep.layers_v_f32.len(), 5);

        // 5. Negatives: unsorted, duplicate, v1 is_global=0/2, n_layers=0, n_layers=65, scope=99/255
        let mut bad_unsorted = blob30_v1.clone();
        bad_unsorted.layers.swap(1, 2);
        assert!(encode_mongrel_kv_blob(&bad_unsorted).is_err());

        let mut bad_dup = blob30_v1.clone();
        bad_dup.layers[2].layer_id = bad_dup.layers[1].layer_id;
        assert!(encode_mongrel_kv_blob(&bad_dup).is_err());

        let mut bad_local = blob30_v1.clone();
        bad_local.layers[0].is_global = false;
        assert!(encode_mongrel_kv_blob(&bad_local).is_err());

        let mut bad_empty = blob30_v1.clone();
        bad_empty.layers.clear();
        assert!(encode_mongrel_kv_blob(&bad_empty).is_err());

        let bad_65 = MongrelKvPageBlob {
            scope: MongrelKvScope::GenericGlobal,
            quant: KvQuantKind::Int4Group32,
            group_size: 32,
            n_tokens: 1,
            n_kv_heads: 1,
            is_mixed_v2: false,
            layers: (0u16..65)
                .map(|lid| build_layer(lid, 1, 1, 32, true, KvQuantKind::Int4Group32, false))
                .collect(),
        };
        assert!(encode_mongrel_kv_blob(&bad_65).is_err());

        // Wire decode & inspect negatives
        let mut mut_v1 = wire30_v1.clone();
        mut_v1[MONGREL_KV_HEADER_BYTES + 4] = 0;
        assert!(decode_mongrel_kv_blob(&mut_v1).is_err());
        assert!(inspect_mongrel_kv_metadata(&mut_v1).is_err());
        mut_v1[MONGREL_KV_HEADER_BYTES + 4] = 2;
        assert!(decode_mongrel_kv_blob(&mut_v1).is_err());
        assert!(inspect_mongrel_kv_metadata(&mut_v1).is_err());

        let l1_v1_off =
            MONGREL_KV_HEADER_BYTES + MONGREL_KV_LAYER_DESC_BYTES + 2 * (2 * 2 * 512 * 2);
        let mut mut_dup_v1 = wire30_v1.clone();
        mut_dup_v1[l1_v1_off..l1_v1_off + 2].copy_from_slice(&5u16.to_le_bytes());
        assert!(decode_mongrel_kv_blob(&mut_dup_v1).is_err());
        assert!(inspect_mongrel_kv_metadata(&mut_dup_v1).is_err());

        let mut mut_unsorted_v1 = wire30_v1.clone();
        mut_unsorted_v1[l1_v1_off..l1_v1_off + 2].copy_from_slice(&3u16.to_le_bytes());
        assert!(decode_mongrel_kv_blob(&mut_unsorted_v1).is_err());
        assert!(inspect_mongrel_kv_metadata(&mut_unsorted_v1).is_err());

        for bad_n in [0u16, 65u16] {
            let mut mut_n = wire30_v2.clone();
            mut_n[16..18].copy_from_slice(&bad_n.to_le_bytes());
            assert!(decode_mongrel_kv_blob(&mut_n).is_err());
            assert!(inspect_mongrel_kv_metadata(&mut_n).is_err());
        }
        for bad_s in [99u8, 255u8] {
            let mut mut_s = wire30_v2.clone();
            mut_s[6] = bad_s;
            assert!(decode_mongrel_kv_blob(&mut_s).is_err());
            assert!(inspect_mongrel_kv_metadata(&mut_s).is_err());
        }
    }

    #[test]
    fn generic_mla_scope9_k_only_policy_and_session_roundtrip() {
        assert_eq!(scope_to_wire_id(MongrelKvScope::GenericMla), 9);
        assert_eq!(scope_from_wire_id(9).unwrap(), MongrelKvScope::GenericMla);
        assert_eq!(MongrelKvScope::GenericMla.as_str(), "generic_mla");
        assert!(MongrelKvScope::GenericMla.is_dynamic_layer_set());
        assert!(MongrelKvScope::GenericMla.is_k_only_mla());
        assert!(!MongrelKvScope::GenericMla.has_local_layers());
        assert_eq!(DEFAULT_MLA_QUANT, KvQuantKind::Int8Group32);
        assert!(scope_from_wire_id(10).is_err());

        // DeepSeek-V2-Lite geometry: 27 layers [0..26], 1 compressed KV head, head_dim = 576 (K-only).
        let n_layers = 27u16;
        let n_tokens = 2u32;
        let n_kv_heads = 1u16;
        let head_dim = 576u16;
        let n_el = (n_tokens as usize) * (n_kv_heads as usize) * (head_dim as usize);

        let build_mla_layer = |lid: u16, quant: KvQuantKind, v2: bool| -> MongrelKvLayerBlob {
            let k_vals: Vec<f32> = (0..n_el)
                .map(|i| (((i + lid as usize * 13) % 23) as f32 - 11.0) * 0.0625)
                .collect();
            let (k_data, k_scales_f16) = quantize_tensor_to_mongrel_kv(&k_vals, quant).unwrap();
            MongrelKvLayerBlob {
                layer_id: lid,
                head_dim,
                is_global: true,
                quant: if v2 { Some(quant) } else { None },
                k_data,
                v_data: Vec::new(),
                k_scales_f16,
                v_scales_f16: Vec::new(),
            }
        };

        // 1. Canonical INT8_G32 v2 roundtrip + 1-plane byte accounting + production policy check.
        let blob_v2_i8 = MongrelKvPageBlob {
            scope: MongrelKvScope::GenericMla,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens,
            n_kv_heads,
            is_mixed_v2: true,
            layers: (0..n_layers)
                .map(|lid| build_mla_layer(lid, KvQuantKind::Int8Group32, true))
                .collect(),
        };
        validate_mla_production_page(&blob_v2_i8).unwrap();
        let wire_v2_i8 = encode_mongrel_kv_blob_v2(&blob_v2_i8).unwrap();
        assert_eq!(wire_v2_i8[6], 9);
        assert_eq!(
            wire_v2_i8.len(),
            MONGREL_KV_HEADER_BYTES
                + (n_layers as usize) * (MONGREL_KV_V2_LAYER_DESC_BYTES + n_el + (n_el / 32) * 2)
        );
        let dec_v2_i8 = decode_mongrel_kv_blob(&wire_v2_i8).unwrap();
        assert_eq!(dec_v2_i8, blob_v2_i8);

        let meta_i8 = inspect_mongrel_kv_metadata(&wire_v2_i8).unwrap();
        assert_eq!(meta_i8.scope, MongrelKvScope::GenericMla);
        validate_mla_production_metadata(&meta_i8).unwrap();
        assert_eq!(
            meta_i8.estimate_decoded_cache_bytes(wire_v2_i8.len()),
            (n_layers as usize) * n_el * 4 + wire_v2_i8.len()
        );
        validate_mongrel_kv_wire_finite(&wire_v2_i8).unwrap();

        let (ks, vs) = dequantize_mongrel_kv_page_to_f32(&dec_v2_i8).unwrap();
        let (meta_b, (ks_b, vs_b)) = dequantize_mongrel_kv_bytes_to_f32(&wire_v2_i8).unwrap();
        assert_eq!(meta_b, meta_i8);
        assert_eq!(ks, ks_b);
        assert_eq!(vs, vs_b);
        for (k, v) in ks.iter().zip(vs.iter()) {
            assert_eq!(k.len(), n_el);
            assert!(v.is_empty());
        }

        // 2. BF16 allowed in production; historical INT4_G32 decodes cleanly but fails production policy.
        let blob_v1_bf16 = MongrelKvPageBlob {
            scope: MongrelKvScope::GenericMla,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens,
            n_kv_heads,
            is_mixed_v2: false,
            layers: (0..4u16)
                .map(|lid| build_mla_layer(lid, KvQuantKind::Bf16, false))
                .collect(),
        };
        validate_mla_production_page(&blob_v1_bf16).unwrap();
        let wire_v1_bf16 = encode_mongrel_kv_blob(&blob_v1_bf16).unwrap();
        assert_eq!(decode_mongrel_kv_blob(&wire_v1_bf16).unwrap(), blob_v1_bf16);

        let blob_v2_i4 = MongrelKvPageBlob {
            scope: MongrelKvScope::GenericMla,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens,
            n_kv_heads,
            is_mixed_v2: true,
            layers: (0..4u16)
                .map(|lid| build_mla_layer(lid, KvQuantKind::Int4Group32, true))
                .collect(),
        };
        assert!(validate_mla_production_page(&blob_v2_i4).is_err());
        let wire_v2_i4 = encode_mongrel_kv_blob_v2(&blob_v2_i4).unwrap();
        // Historical decode MUST succeed for reproducibility.
        let dec_v2_i4 = decode_mongrel_kv_blob(&wire_v2_i4).unwrap();
        assert_eq!(dec_v2_i4, blob_v2_i4);
        assert!(validate_mla_production_metadata(
            &inspect_mongrel_kv_metadata(&wire_v2_i4).unwrap()
        )
        .is_err());

        // 3. MemoryPageStore + MongrelKvPageSession: INT8 passes at offset 0, nonzero RoPE fails closed,
        //    INT4 fails closed unless session.set_allow_mla_int4(true), and zero-delta superpage works.
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(tmp.path()).unwrap();
        let publish_mla = |pref: &str, mem_id: i64, wire: &[u8], l_ids: Vec<u16>| {
            let raw = format!("[mem:{mem_id}] mla evidence body").into_bytes();
            let man = MemoryPageManifest {
                memory_id: mem_id,
                revision_id: mem_id,
                lineage_id: mem_id,
                principal_scope: (1, 1),
                policy_generation: 1,
                transaction_generation: 1,
                valid_from_ts: 1,
                valid_to_ts: i64::MAX,
                content_hash: sha256_bytes_hex(&raw),
                source_byte_ranges: vec![(0, raw.len())],
                tokenizer_fingerprint: "tok-mla".into(),
                token_ids: vec![1, 2],
                embedder_fingerprint: "emb-mla".into(),
                representation_kind: "mongrel_kv".into(),
                model_fingerprint: "deepseek-v2-lite".into(),
                layer_set: l_ids,
                shape: vec![n_layers as usize, n_tokens as usize, n_kv_heads as usize],
                dtype: "mixed_v2".into(),
                quantization: "mixed_v2".into(),
                position_contract: "abs_rope_sw512".into(),
                payload_reference: pref.into(),
                checksum: compute_combined_checksum(&raw, Some(wire)),
                ..Default::default()
            };
            man.validate_mongrel_kv_scope(MongrelKvScope::GenericMla)
                .unwrap();
            store
                .stage_and_publish(
                    &man,
                    &PagePayload {
                        raw_bytes: raw,
                        latent_blob: Some(wire.to_vec()),
                    },
                )
                .unwrap();
        };
        publish_mla("mla_i8_p1", 101, &wire_v2_i8, (0..n_layers).collect());

        let (insp_meta, insp_len) = store.inspect_latent_metadata_with_len("mla_i8_p1").unwrap();
        assert_eq!(insp_len, wire_v2_i8.len());
        assert_eq!(insp_meta.scope, MongrelKvScope::GenericMla);

        let mut sess = MongrelKvPageSession::new(
            WorkingSetBudget {
                max_bytes: 32 * 1024 * 1024,
                max_entries: 16,
            },
            128,
            1_000_000.0,
        );
        let prep_i8 = sess
            .prepare_page_with_mode(
                &store,
                "mla_i8_p1",
                1,
                1,
                1,
                1,
                100,
                "tok-mla",
                "deepseek-v2-lite",
                None,
                MongrelKvScope::GenericMla,
                ExpectedPageQuant::MixedV2,
                0,
                0,
                PagePrepareMode::EagerF32,
            )
            .unwrap();
        assert_eq!(prep_i8.scope, MongrelKvScope::GenericMla);
        assert!(!prep_i8.rebased);
        assert_eq!(prep_i8.layers_k_f32.len(), n_layers as usize);
        assert!(prep_i8.layers_v_f32.iter().all(|v| v.is_empty()));

        // Nonzero RoPE rebase on MLA MUST fail closed.
        assert!(sess
            .prepare_page_with_mode(
                &store,
                "mla_i8_p1",
                1,
                1,
                1,
                1,
                100,
                "tok-mla",
                "deepseek-v2-lite",
                None,
                MongrelKvScope::GenericMla,
                ExpectedPageQuant::MixedV2,
                0,
                16,
                PagePrepareMode::EagerF32,
            )
            .is_err());

        // Zero-delta singleton superpage preserves K-only 1-plane framing.
        let sp = sess.compose_superpage(&[prep_i8], 16).unwrap();
        let sp_meta = inspect_mongrel_kv_metadata(sp.raw_mongrel_kv_bytes()).unwrap();
        assert_eq!(sp_meta.scope, MongrelKvScope::GenericMla);
        assert_eq!(sp.raw_mongrel_kv_bytes().len(), wire_v2_i8.len());

        // Historical 4-bit MLA page rejected by session by default, allowed with explicit override.
        let raw_i4 = b"[mem:102] legacy mla i4".to_vec();
        let man_i4 = MemoryPageManifest {
            memory_id: 102,
            revision_id: 102,
            lineage_id: 102,
            principal_scope: (1, 1),
            policy_generation: 1,
            transaction_generation: 1,
            valid_from_ts: 1,
            valid_to_ts: i64::MAX,
            content_hash: sha256_bytes_hex(&raw_i4),
            source_byte_ranges: vec![(0, raw_i4.len())],
            tokenizer_fingerprint: "tok-mla".into(),
            token_ids: vec![1, 2],
            embedder_fingerprint: "emb-mla".into(),
            representation_kind: "mongrel_kv".into(),
            model_fingerprint: "deepseek-v2-lite".into(),
            layer_set: vec![0, 1, 2, 3],
            shape: vec![4, n_tokens as usize, n_kv_heads as usize],
            dtype: "mixed_v2".into(),
            quantization: "mixed_v2".into(),
            position_contract: "abs_rope_sw512".into(),
            payload_reference: "mla_i4_legacy".into(),
            checksum: compute_combined_checksum(&raw_i4, Some(&wire_v2_i4)),
            ..Default::default()
        };
        store
            .stage_and_publish(
                &man_i4,
                &PagePayload {
                    raw_bytes: raw_i4,
                    latent_blob: Some(wire_v2_i4.clone()),
                },
            )
            .unwrap();
        assert!(sess
            .prepare_page_with_mode(
                &store,
                "mla_i4_legacy",
                1,
                1,
                1,
                1,
                100,
                "tok-mla",
                "deepseek-v2-lite",
                None,
                MongrelKvScope::GenericMla,
                ExpectedPageQuant::MixedV2,
                0,
                0,
                PagePrepareMode::WireOnly,
            )
            .is_err());
        sess.set_allow_mla_int4(true);
        sess.prepare_page_with_mode(
            &store,
            "mla_i4_legacy",
            1,
            1,
            1,
            1,
            100,
            "tok-mla",
            "deepseek-v2-lite",
            None,
            MongrelKvScope::GenericMla,
            ExpectedPageQuant::MixedV2,
            0,
            0,
            PagePrepareMode::WireOnly,
        )
        .unwrap();
        // Toggling policy back off MUST NOT allow a stale warm hit!
        sess.set_allow_mla_int4(false);
        assert!(sess
            .prepare_page_with_mode(
                &store,
                "mla_i4_legacy",
                1,
                1,
                1,
                1,
                100,
                "tok-mla",
                "deepseek-v2-lite",
                None,
                MongrelKvScope::GenericMla,
                ExpectedPageQuant::MixedV2,
                0,
                0,
                PagePrepareMode::WireOnly,
            )
            .is_err());

        // 4. Negatives: non-empty v_data/v_scales on encode, non-zero v_bytes on wire, invalid max_blob_bytes.
        let mut bad_v = blob_v2_i8.clone();
        bad_v.layers[0].v_data = bad_v.layers[0].k_data.clone();
        assert!(encode_mongrel_kv_blob_v2(&bad_v).is_err());
        let mut bad_vlen = wire_v2_i8.clone();
        bad_vlen[MONGREL_KV_HEADER_BYTES + 12..MONGREL_KV_HEADER_BYTES + 16]
            .copy_from_slice(&4u32.to_le_bytes());
        assert!(decode_mongrel_kv_blob(&bad_vlen).is_err());
        assert!(inspect_mongrel_kv_metadata(&bad_vlen).is_err());
        assert!(decode_mongrel_kv_blob_with_max_bytes(&wire_v2_i8, 0).is_err());
        assert!(decode_mongrel_kv_blob_with_max_bytes(
            &wire_v2_i8,
            MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES + 1
        )
        .is_err());
        assert_eq!(
            decode_mongrel_kv_blob_with_max_bytes(
                &wire_v2_i8,
                MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES
            )
            .unwrap(),
            blob_v2_i8
        );
    }

    #[test]
    fn mongrel_kv_caps_1gib_blob_4gib_decoded_and_fail_closed_parser() {
        assert_eq!(MAX_MONGREL_KV_BLOB_BYTES, 1024 * 1024 * 1024);
        assert_eq!(
            resolve_max_mongrel_kv_blob_bytes().unwrap(),
            MAX_MONGREL_KV_BLOB_BYTES
        );
        assert_eq!(
            resolve_max_mongrel_kv_decoded_bytes().unwrap(),
            MAX_MONGREL_KV_DECODED_BYTES
        );
        assert_eq!(
            parse_mkkv_limit_str(
                "MONGRELKV_MAX_BLOB_BYTES",
                "2147483648",
                MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES
            )
            .unwrap(),
            2 * 1024 * 1024 * 1024
        );
        for bad in ["", "0", "-1", "+1024", " 1024", "1024 ", "1GiB", "abc"] {
            assert!(
                parse_mkkv_limit_str(
                    "MONGRELKV_MAX_BLOB_BYTES",
                    bad,
                    MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES
                )
                .is_err(),
                "expected rejection for '{bad}'"
            );
        }
        assert!(parse_mkkv_limit_str(
            "MONGRELKV_MAX_BLOB_BYTES",
            &(MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES + 1).to_string(),
            MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES
        )
        .is_err());

        // Gemma-4-31B 4,004-token mixed v2 page (10 global layers, n_kv_heads=4, head_dim=512,
        // 9x int4_g32 + 1x int8_g32): ~95.8 MiB wire, ~625 MiB expanded FP32 (> 256 MiB!).
        let n_tokens = 4_004u32;
        let n_kv_heads = 4u16;
        let head_dim = 512u16;
        let n_el = (n_tokens as usize) * (n_kv_heads as usize) * (head_dim as usize);
        let scales_len = (n_el / 32) * 2;
        let global_lids: [u16; 10] = [5, 11, 17, 23, 29, 35, 41, 47, 53, 59];
        let mut layers = Vec::with_capacity(global_lids.len());
        for (i, &lid) in global_lids.iter().enumerate() {
            let lq = if i + 1 == global_lids.len() {
                KvQuantKind::Int8Group32
            } else {
                KvQuantKind::Int4Group32
            };
            let data_len = if lq == KvQuantKind::Int8Group32 {
                n_el
            } else {
                n_el / 2
            };
            layers.push(MongrelKvLayerBlob {
                layer_id: lid,
                head_dim,
                is_global: true,
                quant: Some(lq),
                k_data: vec![0u8; data_len],
                v_data: vec![0u8; data_len],
                k_scales_f16: vec![0u8; scales_len],
                v_scales_f16: vec![0u8; scales_len],
            });
        }
        let g4_blob = MongrelKvPageBlob {
            scope: MongrelKvScope::GenericGlobal,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens,
            n_kv_heads,
            is_mixed_v2: true,
            layers,
        };
        let wire = encode_mongrel_kv_blob_v2(&g4_blob).expect("4K Gemma-4-31B blob must encode");
        assert!(wire.len() > 95 * 1024 * 1024 && wire.len() < 105 * 1024 * 1024);
        let meta = inspect_mongrel_kv_metadata(&wire).expect("4K Gemma-4-31B blob must inspect");
        assert_eq!(meta.n_tokens, n_tokens);
        assert_eq!(meta.n_layers, 10);
        // Tighter explicit cap fails closed
        assert!(decode_mongrel_kv_blob_with_max_bytes(&wire, wire.len() - 1).is_err());
    }

    #[test]
    fn catalog_compacts_at_max_bytes_on_append_without_unbounded_growth() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = MemoryPageStore::open(dir.path().join("pages")).unwrap();
        store.max_catalog_bytes = 900;
        let raw = b"compact test".to_vec();
        let raw_hash = sha256_bytes_hex(&raw);
        let checksum = compute_combined_checksum(&raw, None);

        let mk_manifest = |pref: &str, mid: i64| MemoryPageManifest {
            memory_id: mid,
            principal_scope: (1, 1),
            content_hash: raw_hash.clone(),
            representation_kind: "mongrel_kv".into(),
            quantization: "mixed_v2".into(),
            dtype: "mixed_v2".into(),
            payload_reference: pref.into(),
            checksum: checksum.clone(),
            ..Default::default()
        };

        // Seed catalog file via initial rebuild after first publish.
        store
            .stage_and_publish(
                &mk_manifest("page_live_0", 1),
                &PagePayload {
                    raw_bytes: raw.clone(),
                    latent_blob: None,
                },
            )
            .unwrap();
        assert_eq!(store.rebuild_page_catalog().unwrap(), 1);
        store.reset_metrics();

        // Publish and quarantine pages so append log crosses 900 bytes and triggers compaction.
        for i in 1..=6i64 {
            let pref = format!("page_ephemeral_{i}");
            store
                .stage_and_publish(
                    &mk_manifest(&pref, i + 10),
                    &PagePayload {
                        raw_bytes: raw.clone(),
                        latent_blob: None,
                    },
                )
                .unwrap();
            store.quarantine_raced_page(&pref).unwrap();
        }
        let metrics = store.metrics_snapshot();
        assert!(
            metrics.catalog_rebuilds >= 1,
            "append exceeding max_catalog_bytes must trigger compaction rebuild"
        );
        let cat_len = fs::metadata(store.catalog_path()).unwrap().len() as usize;
        assert!(
            cat_len < store.max_catalog_bytes,
            "compacted catalog ({cat_len} B) must shrink below max_catalog_bytes ({})",
            store.max_catalog_bytes
        );
        assert_eq!(
            store.candidate_mkkv_refs_for_memories(1, &[1]).unwrap(),
            vec!["page_live_0".to_string()]
        );
    }

    #[test]
    fn prefix_index_persist_enforces_max_bytes_before_write_atomic() {
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(dir.path().join("pages")).unwrap();
        let mut idx = PrefixKvCacheIndex::new();
        let inp1 = MongrelKvPrefixKeyInput {
            tenant_id: 1,
            repo_id: 1,
            snapshot_epoch: 1,
            policy_generation: 1,
            ordered_revisions: vec![(1, 1, "h1".into())],
            tokenizer_fingerprint: "tok".into(),
            model_fingerprint: "mod".into(),
            adapter_fingerprint: None,
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: KvQuantKind::Bf16,
            position_contract: "abs_rope_sw512".into(),
            format_version: None,
            layer_quants: None,
            system_prompt_sha256: None,
        };
        idx.insert(&inp1, "p_valid_1", 64, 4, None).unwrap();
        idx.save_to_store(&store).unwrap();

        let inp2 = MongrelKvPrefixKeyInput {
            ordered_revisions: vec![(2, 1, "h2".into())],
            ..inp1
        };
        idx.insert(&inp2, "p_valid_2", 64, 4, None).unwrap();
        let snap = idx.snapshot_for_persist();

        // Enforce tight cap BEFORE write_atomic: must fail closed and leave prior valid file intact!
        let _lock = store.acquire_page_store_lock().unwrap();
        let err = PrefixKvCacheIndex::persist_snapshot_locked(
            &snap,
            &store,
            false,
            64,
            MAX_PREFIX_INDEX_TOMBSTONES,
        )
        .expect_err("oversized prefix index must fail closed before write_atomic");
        assert!(
            err.to_string().contains("exceeds limit 64 bytes"),
            "unexpected error: {err}"
        );
        drop(_lock);

        let reloaded = PrefixKvCacheIndex::load_from_store(&store).unwrap();
        assert_eq!(
            reloaded.stats().entries,
            1,
            "previous valid persisted prefix index must remain intact and loadable"
        );
    }

    #[test]
    fn tombstone_horizon_prevents_resurrection_after_tombstone_pruning() {
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(dir.path().join("pages")).unwrap();
        let mk_inp = |mid: i64| MongrelKvPrefixKeyInput {
            tenant_id: 1,
            repo_id: 1,
            snapshot_epoch: 1,
            policy_generation: 1,
            ordered_revisions: vec![(mid, 1, format!("h_{mid}"))],
            tokenizer_fingerprint: "tok".into(),
            model_fingerprint: "mod".into(),
            adapter_fingerprint: None,
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: KvQuantKind::Bf16,
            position_contract: "abs_rope_sw512".into(),
            format_version: None,
            layer_quants: None,
            system_prompt_sha256: None,
        };

        // 1. Seed A(mem=1) on disk at disk_revision = 1; writer1 captures stale snap_g1={A, B}.
        let mut seed = PrefixKvCacheIndex::new();
        let key_a = seed.insert(&mk_inp(1), "page_a", 64, 2, None).unwrap();
        seed.save_to_store(&store).unwrap();

        let mut writer1 = PrefixKvCacheIndex::load_from_store(&store).unwrap();
        writer1.insert(&mk_inp(2), "page_b", 64, 2, None).unwrap();
        let stale_snap_g1 = writer1.snapshot_for_persist();

        // 2. External watcher invalidates A(mem=1), then invalidates mem=10, 11, 12 with tight
        //    max_tombstones = 2 so A's tombstone ages out and advances `tombstone_horizon_disk_revision`!
        let _ = invalidate_sync_report_kv_cache(&store, 1, &[1]).unwrap();
        for mid in [10i64, 11, 12] {
            let mut w = PrefixKvCacheIndex::load_from_store(&store).unwrap();
            w.record_memory_invalidation_tombstone(1, mid);
            let s = w.snapshot_for_persist();
            let _lock = store.acquire_page_store_lock().unwrap();
            PrefixKvCacheIndex::persist_snapshot_locked(
                &s,
                &store,
                true,
                MAX_PREFIX_INDEX_BYTES,
                2,
            )
            .unwrap();
        }
        let disk_before_g1 = PrefixKvCacheIndex::load_from_store(&store).unwrap();
        assert!(
            disk_before_g1.state.tombstone_horizon_disk_revision >= 2,
            "pruning oldest tombstones must advance tombstone_horizon_disk_revision"
        );
        assert!(
            !disk_before_g1.state.revoked_memories.contains_key("1:1"),
            "A's explicit tombstone must have been pruned past max_tombstones=2"
        );

        // 3. Flushing stale_snap_g1 (observed_disk_rev = 1 <= horizon) MUST fail closed and NEVER
        //    resurrect A even though A's explicit tombstone was pruned!
        PrefixKvCacheIndex::save_snapshot_to_store(&stale_snap_g1, &store).unwrap();
        let after_g1 = PrefixKvCacheIndex::load_from_store(&store).unwrap();
        assert!(
            after_g1.get_entry(&key_a).is_none(),
            "tombstone_horizon_disk_revision must prevent stale snapshot from resurrecting pruned tombstone A"
        );

        // 4. After reconciling past the horizon, a fresh entry inserted at `reconciled_disk_revision`
        //    persists cleanly!
        writer1.reconcile_from_store(&store).unwrap();
        let key_fresh = writer1
            .insert(&mk_inp(99), "page_fresh_99", 64, 2, None)
            .unwrap();
        let fresh_snap = writer1.snapshot_for_persist();
        PrefixKvCacheIndex::save_snapshot_to_store(&fresh_snap, &store).unwrap();
        let after_fresh = PrefixKvCacheIndex::load_from_store(&store).unwrap();
        assert_eq!(
            after_fresh
                .get_entry(&key_fresh)
                .map(|e| e.page_ref.as_str()),
            Some("page_fresh_99"),
            "fresh entry inserted after tombstone horizon must persist cleanly"
        );
    }

    #[test]
    fn milestone_b_v4_horizon_equality_clone_writer_id_local_prune_and_cross_process_evict_lock() {
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(dir.path().join("pages")).unwrap();
        let mk_inp = |mid: i64| MongrelKvPrefixKeyInput {
            tenant_id: 1,
            repo_id: 1,
            snapshot_epoch: 1,
            policy_generation: 1,
            ordered_revisions: vec![(mid, 1, format!("v4_h_{mid}"))],
            tokenizer_fingerprint: "tok".into(),
            model_fingerprint: "mod".into(),
            adapter_fingerprint: None,
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: KvQuantKind::Bf16,
            position_contract: "abs_rope_sw512".into(),
            format_version: None,
            layer_quants: None,
            system_prompt_sha256: None,
        };

        // 1. Clone allocates a fresh distinct writer_id so stale clones cannot spoof exemptions.
        let mut w1 = PrefixKvCacheIndex::new();
        let key_x = w1.insert(&mk_inp(1), "page_x", 64, 2, None).unwrap();
        let key_a = w1.insert(&mk_inp(2), "page_a", 64, 2, None).unwrap();
        let w1_stale_clone = w1.clone();
        assert_ne!(
            w1.writer_id(),
            w1_stale_clone.writer_id(),
            "PrefixKvCacheIndex::clone must allocate a fresh writer_id"
        );
        w1.save_to_store(&store).unwrap();

        // 2. W1 evicts A + 3 other keys with tight max_tombstones = 1 -> horizon advances with W1's writer_id & gen.
        w1.invalidate_memory_revision(1, 2, None);
        for mid in [10i64, 11, 12] {
            w1.record_memory_invalidation_tombstone(1, mid);
        }
        {
            let snap = w1.snapshot_for_persist();
            let _lock = store.acquire_page_store_lock().unwrap();
            PrefixKvCacheIndex::persist_snapshot_locked(
                &snap,
                &store,
                true,
                MAX_PREFIX_INDEX_BYTES,
                1,
            )
            .unwrap();
        }
        // Harmless unrelated W2 write must NOT break W1's same-writer horizon exemption for X!
        let mut w2 = PrefixKvCacheIndex::load_from_store(&store).unwrap();
        let key_w2 = w2.insert(&mk_inp(50), "page_w2", 64, 2, None).unwrap();
        w2.save_to_store(&store).unwrap();

        // Stale clone (fresh writer_id, obs < horizon) MUST NOT resurrect pruned A!
        w1_stale_clone.save_to_store(&store).unwrap();
        let after_stale = PrefixKvCacheIndex::load_from_store(&store).unwrap();
        assert!(
            after_stale.get_entry(&key_a).is_none(),
            "stale clone must not resurrect pruned tombstone A"
        );
        assert!(
            after_stale.get_entry(&key_w2).is_some(),
            "W2's entry must survive stale clone save"
        );

        // W1's own un-evicted X survives because W1 matches horizon_writer_id & gen >= horizon_writer_generation!
        let key_w1_new = w1.insert(&mk_inp(51), "page_w1_new", 64, 2, None).unwrap();
        w1.save_to_store(&store).unwrap();
        let after_w1 = PrefixKvCacheIndex::load_from_store(&store).unwrap();
        assert!(
            after_w1.get_entry(&key_x).is_some(),
            "W1's own un-evicted X must survive same-writer horizon after harmless W2 write"
        );
        assert!(after_w1.get_entry(&key_w1_new).is_some());
        assert!(after_w1.get_entry(&key_w2).is_some());

        // 3. Horizon equality (`horizon == state.disk_revision`): freshly loaded/inserted entry
        //    at obs == horizon MUST survive save (strict `<`, NOT `<=`)!
        let ps_eq = MemoryPageStore::open(dir.path().join("pages_horizon_eq")).unwrap();
        let mut w_eq = PrefixKvCacheIndex::new();
        w_eq.record_memory_invalidation_tombstone(1, 200);
        w_eq.record_memory_invalidation_tombstone(1, 201);
        {
            let snap = w_eq.snapshot_for_persist();
            let _lock = ps_eq.acquire_page_store_lock().unwrap();
            PrefixKvCacheIndex::persist_snapshot_locked(
                &snap,
                &ps_eq,
                true,
                MAX_PREFIX_INDEX_BYTES,
                1,
            )
            .unwrap();
        }
        let mut loaded_eq = PrefixKvCacheIndex::load_from_store(&ps_eq).unwrap();
        assert_eq!(
            loaded_eq.state.tombstone_horizon_disk_revision, loaded_eq.state.disk_revision,
            "horizon must equal disk_revision on single-save prune"
        );
        let key_at_eq = loaded_eq
            .insert(&mk_inp(205), "page_at_eq", 64, 2, None)
            .unwrap();
        assert!(
            !loaded_eq.has_external_tombstone_for_revisions_after(
                next_prefix_writer_id(),
                0,
                loaded_eq.base_disk_revision(),
                1,
                &key_at_eq,
                &[205]
            ),
            "headless job enqueued AT horizon == disk_revision must NOT be falsely rejected"
        );
        // Same-writer tombstone pruning with live `writer_generation` is exempted for unrelated
        // in-flight headless jobs, while an external writer with `enqueued_disk_rev < horizon` is rejected!
        assert!(
            !loaded_eq.has_external_tombstone_for_revisions_after(
                w_eq.writer_id(),
                w_eq.persist_generation(),
                0,
                1,
                &key_at_eq,
                &[205]
            ),
            "same-writer horizon with live persist_generation must not reject own unrelated headless job"
        );
        assert!(
            loaded_eq.has_external_tombstone_for_revisions_after(
                next_prefix_writer_id(),
                10,
                0,
                1,
                &key_at_eq,
                &[205]
            ),
            "external writer with enqueued_disk_rev < horizon must fail closed"
        );
        loaded_eq.save_to_store(&ps_eq).unwrap();
        let reloaded_eq = PrefixKvCacheIndex::load_from_store(&ps_eq).unwrap();
        assert_eq!(
            reloaded_eq
                .get_entry(&key_at_eq)
                .map(|e| e.page_ref.as_str()),
            Some("page_at_eq"),
            "fresh entry at observed_disk_rev == horizon must persist cleanly"
        );

        // 4. `local_revocations_pruned_gen` fails closed instead of merging back pruned local revocations.
        let ps_lp = MemoryPageStore::open(dir.path().join("pages_local_prune")).unwrap();
        let mut wl1 = PrefixKvCacheIndex::new();
        let key_evicted = wl1.insert(&mk_inp(301), "page_301", 64, 2, None).unwrap();
        let key_kept = wl1.insert(&mk_inp(302), "page_302", 64, 2, None).unwrap();
        wl1.save_to_store(&ps_lp).unwrap();
        let mut wl2 = PrefixKvCacheIndex::load_from_store(&ps_lp).unwrap();
        wl2.insert(&mk_inp(303), "page_303", 64, 2, None).unwrap();
        wl2.save_to_store(&ps_lp).unwrap();
        // Simulate wl1 evicting key_evicted and then pruning its local revocation map.
        wl1.invalidate_memory_revision(1, 301, None);
        wl1.local_revoked_prefix_keys.clear();
        wl1.local_revoked_memories.clear();
        wl1.local_revocations_pruned_gen = wl1.persist_generation;
        wl1.save_to_store(&ps_lp).unwrap();
        let reloaded_lp = PrefixKvCacheIndex::load_from_store(&ps_lp).unwrap();
        assert!(
            reloaded_lp.get_entry(&key_evicted).is_none(),
            "pruned local revocation must fail closed and NEVER resurrect key_evicted from on_disk.entries"
        );
        assert!(reloaded_lp.get_entry(&key_kept).is_some());
        assert!(reloaded_lp.state.tombstone_horizon_disk_revision >= 3);

        // 5. Cross-process store lock prevents `evict_missing_catalog_ref` while publisher holds `_mindfall_pages.lock`.
        let ps_ev = MemoryPageStore::open(dir.path().join("pages_evict_lock")).unwrap();
        {
            let mut cat = ps_ev.catalog.lock().unwrap();
            cat.loaded = true;
            cat.insert_entry(PageCatalogEntry {
                page_ref: "in_flight_cross_proc".into(),
                tenant_id: 1,
                repo_id: 1,
                memory_id: 777,
                constituent_memory_ids: vec![777],
                representation_kind: "mongrel_kv".into(),
                quantization: "mixed_v2".into(),
                hybrid_family: None,
                is_composite: false,
                policy_generation: 1,
                revision_id: 1,
                valid_from_ts: 1,
                constituents_valid: true,
                exact_bundle_hash: Some(hash_mkkv_exact_bundle(1, &[777])),
                hybrid_revisions_digest: None,
                media_digest: None,
                mmproj_fingerprint: None,
            });
        }
        // Hold exclusive OS lock on `_mindfall_pages.lock` as a separate handle/process would.
        let lock_file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(ps_ev.root().join("_mindfall_pages.lock"))
            .unwrap();
        lock_file.try_lock().unwrap();
        ps_ev.evict_missing_catalog_ref("in_flight_cross_proc");
        assert!(
            ps_ev
                .catalog
                .lock()
                .unwrap()
                .entries
                .contains_key("in_flight_cross_proc"),
            "evict_missing_catalog_ref must skip eviction while cross-process store lock is held"
        );
        drop(lock_file);
        // Once store lock is released and manifest is truly absent, eviction proceeds cleanly.
        ps_ev.evict_missing_catalog_ref("in_flight_cross_proc");
        assert!(
            !ps_ev
                .catalog
                .lock()
                .unwrap()
                .entries
                .contains_key("in_flight_cross_proc"),
            "evict_missing_catalog_ref must evict missing entry once store lock is free"
        );

        // 6. P1 #3 (`#3350`): `insert_with_class` preserves `local_revoked_memories` so a foreign
        //    stale entry on disk referencing the same memory_id is NOT merged back, and the memory
        //    tombstone persists while our fresh entry survives!
        let ps_keep_tomb = MemoryPageStore::open(dir.path().join("pages_keep_mem_tomb")).unwrap();
        let mut wk1 = PrefixKvCacheIndex::new();
        let key_old_1 = wk1.insert(&mk_inp(401), "p_401_old", 64, 2, None).unwrap();
        wk1.save_to_store(&ps_keep_tomb).unwrap();

        // Peer writes a DIFFERENT prefix key `key_foreign_stale` also referencing memory 401.
        let mut wk2 = PrefixKvCacheIndex::load_from_store(&ps_keep_tomb).unwrap();
        let inp_foreign_401 = MongrelKvPrefixKeyInput {
            ordered_revisions: vec![(401, 1, "foreign_stale_401".into())],
            ..mk_inp(401)
        };
        let key_foreign_stale = wk2
            .insert(&inp_foreign_401, "p_401_foreign_stale", 64, 2, None)
            .unwrap();
        wk2.save_to_store(&ps_keep_tomb).unwrap();

        // wk1 invalidates memory 401 AND immediately inserts fresh C(mem=401, new hash) BEFORE saving!
        assert_eq!(wk1.invalidate_memory_revision(1, 401, None), 1);
        let inp_fresh_401 = MongrelKvPrefixKeyInput {
            ordered_revisions: vec![(401, 2, "fresh_c_401".into())],
            ..mk_inp(401)
        };
        let key_fresh_401 = wk1
            .insert(&inp_fresh_401, "p_401_fresh_c", 64, 2, None)
            .unwrap();
        wk1.save_to_store(&ps_keep_tomb).unwrap();

        let reloaded_keep = PrefixKvCacheIndex::load_from_store(&ps_keep_tomb).unwrap();
        assert!(reloaded_keep.get_entry(&key_old_1).is_none());
        assert!(
            reloaded_keep.get_entry(&key_foreign_stale).is_none(),
            "preserving local_revoked_memories on insert must suppress foreign stale entry referencing memory 401"
        );
        assert_eq!(
            reloaded_keep
                .get_entry(&key_fresh_401)
                .map(|e| e.page_ref.as_str()),
            Some("p_401_fresh_c"),
            "fresh C inserted after local memory invalidation must persist cleanly"
        );
        assert!(
            reloaded_keep.state.revoked_memories.contains_key("1:401"),
            "memory tombstone 1:401 must still be durably persisted on disk"
        );
    }

    #[test]
    fn milestone_b_v6_persisted_local_revocations_never_replay_after_external_write() {
        let dir = tempfile::tempdir().unwrap();
        let mk_inp = |mid: i64, rev: i64, tag: &str| MongrelKvPrefixKeyInput {
            tenant_id: 1,
            repo_id: 1,
            snapshot_epoch: 1,
            policy_generation: 1,
            ordered_revisions: vec![(mid, rev, tag.into())],
            tokenizer_fingerprint: "tok_fp".into(),
            model_fingerprint: "model_fp".into(),
            adapter_fingerprint: None,
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: KvQuantKind::Bf16,
            position_contract: "zero_based_v1".into(),
            format_version: Some(MONGREL_KV_VERSION_V2),
            layer_quants: None,
            system_prompt_sha256: None,
        };

        // 1. P1-1 (`#3356`): W2's legitimate post-tombstone readmission D MUST survive W1's
        //    subsequent unrelated save even though W2 reset on_disk.last_writer_id!
        let ps1 = MemoryPageStore::open(dir.path().join("pages_p1_1")).unwrap();
        let mut w1 = PrefixKvCacheIndex::new();
        let key_a = w1
            .insert(&mk_inp(501, 1, "a_old"), "p_501_a", 64, 2, None)
            .unwrap();
        w1.save_to_store(&ps1).unwrap();
        assert_eq!(w1.invalidate_memory_revision(1, 501, None), 1);
        w1.save_to_store(&ps1).unwrap();
        let tomb_after_w1 = PrefixKvCacheIndex::load_from_store(&ps1)
            .unwrap()
            .state
            .revoked_memories
            .get("1:501")
            .copied()
            .expect("W1 tombstone persisted");
        assert_eq!(tomb_after_w1.disk_revision, 2);

        // W2 loads disk_rev = 2 and legitimately readmits D(mem=501, rev=2).
        let mut w2 = PrefixKvCacheIndex::load_from_store(&ps1).unwrap();
        let key_d = w2
            .insert(&mk_inp(501, 2, "d_readmit"), "p_501_d", 64, 2, None)
            .unwrap();
        w2.save_to_store(&ps1).unwrap();

        // W1 inserts unrelated E(mem=502) and saves; already-persisted local revocation of 501
        // MUST NOT drop W2's D or re-stamp tombstone 1:501 to disk_rev = 4!
        let key_e = w1
            .insert(&mk_inp(502, 1, "e_other"), "p_502_e", 64, 2, None)
            .unwrap();
        w1.save_to_store(&ps1).unwrap();

        let disk1 = PrefixKvCacheIndex::load_from_store(&ps1).unwrap();
        assert!(disk1.get_entry(&key_a).is_none());
        assert_eq!(
            disk1.get_entry(&key_d).map(|e| e.page_ref.as_str()),
            Some("p_501_d"),
            "W2's post-tombstone readmission D must survive W1's subsequent unrelated save"
        );
        assert_eq!(
            disk1.get_entry(&key_e).map(|e| e.page_ref.as_str()),
            Some("p_502_e")
        );
        assert_eq!(
            disk1
                .state
                .revoked_memories
                .get("1:501")
                .map(|t| t.disk_revision),
            Some(2),
            "already-persisted tombstone 1:501 must NOT be re-stamped to a newer disk_revision"
        );

        // 2. P1-2 (`#3356`): Newer external watcher tombstone MUST survive W1's already-persisted
        //    local revocation so a 2nd unreconciled save by W1 NEVER resurrects watcher-revoked C!
        let ps2 = MemoryPageStore::open(dir.path().join("pages_p1_2")).unwrap();
        let mut w1b = PrefixKvCacheIndex::new();
        w1b.insert(&mk_inp(601, 1, "old_601"), "p_601_old", 64, 2, None)
            .unwrap();
        w1b.save_to_store(&ps2).unwrap();
        assert_eq!(w1b.invalidate_memory_revision(1, 601, None), 1);
        let key_c = w1b
            .insert(&mk_inp(601, 2, "c_601"), "p_601_c", 64, 2, None)
            .unwrap();
        w1b.save_to_store(&ps2).unwrap();

        // External watcher revokes memory 601 on disk.
        assert_eq!(invalidate_sync_report_kv_cache(&ps2, 1, &[601]).unwrap(), 1);
        let watcher_tomb = PrefixKvCacheIndex::load_from_store(&ps2)
            .unwrap()
            .state
            .revoked_memories
            .get("1:601")
            .copied()
            .expect("watcher tombstone");
        assert_ne!(watcher_tomb.writer_id, w1b.writer_id());

        // W1 (unreconciled!) performs save #1 and save #2 with unrelated entries F and G.
        let key_f = w1b
            .insert(&mk_inp(602, 1, "f_602"), "p_602_f", 64, 2, None)
            .unwrap();
        w1b.save_to_store(&ps2).unwrap();
        let after_save1 = PrefixKvCacheIndex::load_from_store(&ps2).unwrap();
        assert!(after_save1.get_entry(&key_c).is_none());
        assert_eq!(
            after_save1.state.revoked_memories.get("1:601").copied(),
            Some(watcher_tomb),
            "W1 save #1 must preserve the newer watcher tombstone verbatim"
        );

        let key_g = w1b
            .insert(&mk_inp(603, 1, "g_603"), "p_603_g", 64, 2, None)
            .unwrap();
        w1b.save_to_store(&ps2).unwrap();
        let after_save2 = PrefixKvCacheIndex::load_from_store(&ps2).unwrap();
        assert!(
            after_save2.get_entry(&key_c).is_none(),
            "W1 save #2 must NEVER resurrect watcher-revoked entry C"
        );
        assert!(after_save2.get_entry(&key_f).is_some());
        assert!(after_save2.get_entry(&key_g).is_some());

        // 3. Unpersisted local revocation + local reinsert H racing with a concurrent watcher
        //    tombstone must preserve foreign barrier (writer_id=0) so W1 save #2 cannot resurrect H.
        let ps3 = MemoryPageStore::open(dir.path().join("pages_p1_2_concurrent")).unwrap();
        let mut w1c = PrefixKvCacheIndex::new();
        w1c.insert(&mk_inp(701, 1, "old_701"), "p_701_old", 64, 2, None)
            .unwrap();
        w1c.save_to_store(&ps3).unwrap();
        // Watcher revokes 701 on disk while W1 is unreconciled.
        assert_eq!(invalidate_sync_report_kv_cache(&ps3, 1, &[701]).unwrap(), 1);
        // W1 locally revokes 701 (unpersisted!) AND reinserts H(701) before saving.
        assert_eq!(w1c.invalidate_memory_revision(1, 701, None), 1);
        let key_h = w1c
            .insert(&mk_inp(701, 2, "h_701"), "p_701_h", 64, 2, None)
            .unwrap();
        w1c.save_to_store(&ps3).unwrap();
        let key_j = w1c
            .insert(&mk_inp(702, 1, "j_702"), "p_702_j", 64, 2, None)
            .unwrap();
        w1c.save_to_store(&ps3).unwrap();
        let after_c2 = PrefixKvCacheIndex::load_from_store(&ps3).unwrap();
        assert!(
            after_c2.get_entry(&key_h).is_none(),
            "concurrent unpersisted local revocation + reinsert must never defeat watcher tombstone on save #2"
        );
        assert!(after_c2.get_entry(&key_j).is_some());
    }

    #[test]
    fn milestone_b_v7_stale_snapshot_across_foreign_write_and_per_store_persisted_gen() {
        let dir = tempfile::tempdir().unwrap();
        let mk_inp = |mid: i64, rev: i64, tag: &str| MongrelKvPrefixKeyInput {
            tenant_id: 1,
            repo_id: 1,
            snapshot_epoch: 1,
            policy_generation: 1,
            ordered_revisions: vec![(mid, rev, tag.into())],
            tokenizer_fingerprint: "tok_fp".into(),
            model_fingerprint: "model_fp".into(),
            adapter_fingerprint: None,
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: KvQuantKind::Bf16,
            position_contract: "zero_based_v1".into(),
            format_version: Some(MONGREL_KV_VERSION_V2),
            layer_quants: None,
            system_prompt_sha256: None,
        };

        // 1. P1-1 (`#3360`): Stale snapshot S5 captured before persisted S6 MUST be rejected even
        //    after an intervening foreign write W2 overwrites `on_disk.last_writer_id`!
        let ps1 = MemoryPageStore::open(dir.path().join("pages_v7_stale_foreign")).unwrap();
        let inp_k = mk_inp(801, 1, "same_k");
        let mut w1 = PrefixKvCacheIndex::new();
        let key_k = w1.insert(&inp_k, "page_k_old_a", 64, 2, None).unwrap();
        let stale_snap_s5 = w1.snapshot_for_persist();
        // Advance W1 to K -> B and persist S6.
        w1.insert(&inp_k, "page_k_new_b", 64, 2, None).unwrap();
        let fresh_snap_s6 = w1.snapshot_for_persist();
        PrefixKvCacheIndex::save_snapshot_to_store(&fresh_snap_s6, &ps1).unwrap();
        // Intervening foreign write W2 saves unrelated U (resetting on_disk.last_writer_id = W2).
        let mut w2 = PrefixKvCacheIndex::load_from_store(&ps1).unwrap();
        let key_u = w2
            .insert(&mk_inp(802, 1, "u_foreign"), "page_u", 64, 2, None)
            .unwrap();
        w2.save_to_store(&ps1).unwrap();
        // Out-of-order stale S5 MUST be rejected and NEVER overwrite K -> B with obsolete K -> A!
        let err = PrefixKvCacheIndex::save_snapshot_to_store(&stale_snap_s5, &ps1).expect_err(
            "stale W1 snapshot S5 must be rejected even after intervening foreign write W2",
        );
        assert!(matches!(err, MindfallError::Validation(_)));
        let disk1 = PrefixKvCacheIndex::load_from_store(&ps1).unwrap();
        assert_eq!(
            disk1.get_entry(&key_k).map(|e| e.page_ref.as_str()),
            Some("page_k_new_b"),
            "K -> B must survive rejected stale snapshot S5"
        );
        assert_eq!(
            disk1.get_entry(&key_u).map(|e| e.page_ref.as_str()),
            Some("page_u")
        );

        // 2. P1-2 (`#3360` + `#3361`): Per-store persisted-gen tracking isolates distinct stores X
        //    and Y while `Clone` preserves X's persisted-gen so already-persisted revocations do
        //    NOT replay onto X.
        let ps_x = MemoryPageStore::open(dir.path().join("pages_v7_store_x")).unwrap();
        let ps_y = MemoryPageStore::open(dir.path().join("pages_v7_store_y")).unwrap();
        let inp_m = mk_inp(810, 1, "m_old");
        let mut wm = PrefixKvCacheIndex::new();
        let key_m = wm.insert(&inp_m, "page_m_old", 64, 2, None).unwrap();
        wm.save_to_store(&ps_x).unwrap();
        wm.save_to_store(&ps_y).unwrap();

        // Invalidate 810 on `wm` and persist ONLY to store X first.
        assert_eq!(wm.invalidate_memory_revision(1, 810, None), 1);
        wm.save_to_store(&ps_x).unwrap();
        assert!(PrefixKvCacheIndex::load_from_store(&ps_x)
            .unwrap()
            .get_entry(&key_m)
            .is_none());

        // Saving `wm` to DIFFERENT store Y MUST NOT treat X's persist as covering Y:
        // stale `page_m_old` on Y MUST be evicted and tombstoned!
        wm.save_to_store(&ps_y).unwrap();
        let disk_y = PrefixKvCacheIndex::load_from_store(&ps_y).unwrap();
        assert!(
            disk_y.get_entry(&key_m).is_none(),
            "persisting invalidation to store X must NOT mask invalidating stale entry on store Y"
        );
        assert!(
            disk_y.state.revoked_memories.contains_key("1:810"),
            "store Y must receive durable tombstone 1:810"
        );

        // Meanwhile on X, peer W2 legitimately readmits D(810), and a clone of `wm` saves
        // unrelated Z to X -> `Clone` preserves per-store persisted-gen for X, so D survives!
        let mut wx2 = PrefixKvCacheIndex::load_from_store(&ps_x).unwrap();
        let key_d = wx2
            .insert(&mk_inp(810, 2, "d_readmit"), "page_m_readmit", 64, 2, None)
            .unwrap();
        wx2.save_to_store(&ps_x).unwrap();

        let mut wm_clone = wm.clone();
        let key_z = wm_clone
            .insert(&mk_inp(811, 1, "z_other"), "page_z", 64, 2, None)
            .unwrap();
        wm_clone.save_to_store(&ps_x).unwrap();

        let disk_x = PrefixKvCacheIndex::load_from_store(&ps_x).unwrap();
        assert_eq!(
            disk_x.get_entry(&key_d).map(|e| e.page_ref.as_str()),
            Some("page_m_readmit"),
            "cloned handle must NOT replay already-persisted local revocation onto store X"
        );
        assert_eq!(
            disk_x.get_entry(&key_z).map(|e| e.page_ref.as_str()),
            Some("page_z")
        );
    }

    #[test]
    fn milestone_b_v8_gen0_replay_cross_store_obs_rev_seq_guarded_rollback_and_same_store_warm_eviction(
    ) {
        let dir = tempfile::tempdir().unwrap();
        let mk_inp = |mid: i64, rev: i64, tag: &str| MongrelKvPrefixKeyInput {
            tenant_id: 1,
            repo_id: 1,
            snapshot_epoch: 1,
            policy_generation: 1,
            ordered_revisions: vec![(mid, rev, tag.into())],
            tokenizer_fingerprint: "tok_fp".into(),
            model_fingerprint: "model_fp".into(),
            adapter_fingerprint: None,
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: KvQuantKind::Bf16,
            position_contract: "zero_based_v1".into(),
            format_version: Some(MONGREL_KV_VERSION_V2),
            layer_quants: None,
            system_prompt_sha256: None,
        };

        // 1. P1-1 (`#3364`): Persisted generation 0 (`Some(0)`) MUST NOT conflate with absent
        //    destination (`None`) — replaying S0 after W2 updates K -> B MUST fail closed!
        let ps0 = MemoryPageStore::open(dir.path().join("pages_v8_gen0")).unwrap();
        let inp_k = mk_inp(900, 1, "gen0_k");
        let mut seed0 = PrefixKvCacheIndex::new();
        let key_k = seed0.insert(&inp_k, "page_k_a", 64, 2, None).unwrap();
        seed0.save_to_store(&ps0).unwrap();

        let w1 = PrefixKvCacheIndex::load_from_store(&ps0).unwrap();
        assert_eq!(w1.persist_generation(), 0);
        let snap_s0 = w1.snapshot_for_persist();
        PrefixKvCacheIndex::save_snapshot_to_store(&snap_s0, &ps0).unwrap();

        let mut w2 = PrefixKvCacheIndex::load_from_store(&ps0).unwrap();
        w2.insert(&inp_k, "page_k_b", 64, 2, None).unwrap();
        w2.save_to_store(&ps0).unwrap();

        let replay_err = PrefixKvCacheIndex::save_snapshot_to_store(&snap_s0, &ps0)
            .expect_err("replaying gen-0 snapshot S0 after W2 updated K -> B must fail closed");
        assert!(matches!(replay_err, MindfallError::Validation(_)));
        assert_eq!(
            PrefixKvCacheIndex::load_from_store(&ps0)
                .unwrap()
                .get_entry(&key_k)
                .map(|e| e.page_ref.as_str()),
            Some("page_k_b"),
            "K -> B must survive rejected gen-0 replay S0"
        );

        // 2. P1-2 (`#3364`): Loading from store X at disk_rev = 10 and saving to store Y where
        //    watcher invalidated A at disk_rev = 2 MUST treat observed_disk_rev as 0 fail-closed!
        let ps_x = MemoryPageStore::open(dir.path().join("pages_v8_cross_x")).unwrap();
        let ps_y = MemoryPageStore::open(dir.path().join("pages_v8_cross_y")).unwrap();
        let inp_a = mk_inp(901, 1, "cross_a");
        let mut wx_seed = PrefixKvCacheIndex::new();
        let key_a = wx_seed.insert(&inp_a, "page_a_901", 64, 2, None).unwrap();
        wx_seed.save_to_store(&ps_x).unwrap();
        for step in 2..=10i64 {
            wx_seed
                .insert(
                    &mk_inp(9000 + step, 1, "pad"),
                    format!("page_pad_{step}"),
                    64,
                    2,
                    None,
                )
                .unwrap();
            wx_seed.save_to_store(&ps_x).unwrap();
        }
        let wx_loaded = PrefixKvCacheIndex::load_from_store(&ps_x).unwrap();
        assert_eq!(wx_loaded.reconciled_disk_revision(), 10);
        assert_eq!(wx_loaded.entry_observed_disk_rev(&key_a), Some(10));

        let mut wy_seed = PrefixKvCacheIndex::new();
        wy_seed.insert(&inp_a, "page_a_901", 64, 2, None).unwrap();
        wy_seed.save_to_store(&ps_y).unwrap(); // disk_rev = 1
        assert_eq!(
            invalidate_sync_report_kv_cache(&ps_y, 1, &[901]).unwrap(),
            1
        ); // disk_rev = 2!

        wx_loaded.save_to_store(&ps_y).unwrap();
        assert!(
            PrefixKvCacheIndex::load_from_store(&ps_y)
                .unwrap()
                .get_entry(&key_a)
                .is_none(),
            "cross-store save from X(rev=10) to Y(tombstone rev=2) must NOT resurrect A on Y"
        );

        // 3. P1-3 (`#3364`): `apply_entry_rollback` guarded by `inserted_seq` must NOT undo a
        //    concurrent invalidation or clear its local revocation!
        let inp_rb = mk_inp(902, 1, "seq_rb");
        let mut idx_rb = PrefixKvCacheIndex::new();
        let key_rb = idx_rb
            .insert(&inp_rb, "page_prior_902", 64, 2, None)
            .unwrap();
        let mut tok = idx_rb.capture_entry_rollback(&key_rb);
        idx_rb.insert(&inp_rb, "page_new_902", 64, 2, None).unwrap();
        tok.set_inserted_state(
            idx_rb.entry_inserted_seq(&key_rb).unwrap(),
            idx_rb.origin_store_root(),
        );
        // Concurrent invalidation evicts key_rb and records local revocation before rollback runs.
        assert_eq!(idx_rb.invalidate_memory_revision(1, 902, None), 1);
        assert!(
            !idx_rb.apply_entry_rollback(tok),
            "stale rollback must return false after concurrent invalidation"
        );
        assert!(
            idx_rb.get_entry(&key_rb).is_none(),
            "stale rollback must NOT resurrect concurrently invalidated entry"
        );
        assert!(
            idx_rb.local_revoked_prefix_keys.contains_key(&key_rb),
            "stale rollback must NOT erase concurrent local revocation"
        );

        // 3b. P1-1 / P1-2 / P1-3 / P1-4 (`#3369`): Cross-store origin binding, no foreign
        //     tombstone namespace import into empty/existing Y, eff_reconciled_rev == 0 cross-store,
        //     and origin_store_root guard on apply_entry_rollback.
        let ps_v9_x = MemoryPageStore::open(dir.path().join("pages_v9_x")).unwrap();
        let ps_v9_y_empty = MemoryPageStore::open(dir.path().join("pages_v9_y_empty")).unwrap();
        let ps_v9_y_tomb = MemoryPageStore::open(dir.path().join("pages_v9_y_tomb")).unwrap();
        let mut vx = PrefixKvCacheIndex::new();
        assert_eq!(vx.effective_stamp_rev_for_store(&ps_v9_x, 0), 0);
        assert_eq!(
            vx.origin_store_root().as_deref(),
            Some(ps_v9_x.canonical_root()),
            "effective_stamp_rev_for_store must bind origin_store_root even when rev == 0"
        );
        let inp_v9 = mk_inp(950, 1, "v9_950");
        let key_v9 = vx.insert(&inp_v9, "p_v9_950", 64, 2, None).unwrap();
        vx.save_to_store(&ps_v9_x).unwrap();
        // Record memory tombstone (`1:950`), prefix-key tombstone (`key_v9`), AND a nonzero
        // `tombstone_horizon_disk_revision` on X so X has high-revision tombstones/horizon in its
        // own namespace.
        let inp_v9_pk = mk_inp(949, 1, "v9_949");
        let key_v9_pk = vx.insert(&inp_v9_pk, "p_v9_949", 64, 2, None).unwrap();
        vx.save_to_store(&ps_v9_x).unwrap();
        for step in 2..=8i64 {
            vx.insert(
                &mk_inp(9500 + step, 1, "p"),
                format!("p_pad_{step}"),
                64,
                2,
                None,
            )
            .unwrap();
            vx.save_to_store(&ps_v9_x).unwrap();
        }
        assert_eq!(
            invalidate_sync_report_kv_cache(&ps_v9_x, 1, &[950]).unwrap(),
            1
        ); // X disk_rev = 10!
        let mut vx_loaded = PrefixKvCacheIndex::load_from_store(&ps_v9_x).unwrap();
        // Also simulate a pruned horizon + prefix-key tombstone in X's loaded state.
        vx_loaded.state.tombstone_horizon_disk_revision = 9;
        vx_loaded.state.revoked_prefix_keys.insert(
            key_v9_pk.clone(),
            PrefixTombstone {
                disk_revision: 10,
                writer_id: vx_loaded.writer_id(),
                writer_generation: 1,
            },
        );
        assert_eq!(vx_loaded.reconciled_disk_revision(), 10);
        assert!(vx_loaded.state.revoked_memories.contains_key("1:950"));

        // P1-3 (empty Y): saving X-loaded index to empty Y MUST NOT import X's rev-10 memory
        // tombstone, prefix-key tombstone, or nonzero horizon!
        vx_loaded.save_to_store(&ps_v9_y_empty).unwrap();
        let disk_y_empty = PrefixKvCacheIndex::load_from_store(&ps_v9_y_empty).unwrap();
        assert!(
            disk_y_empty.state.revoked_memories.is_empty(),
            "cross-store save to empty Y must NOT import X's rev-10 memory tombstones"
        );
        assert!(
            disk_y_empty.state.revoked_prefix_keys.is_empty(),
            "cross-store save to empty Y must NOT import X's rev-10 prefix-key tombstones"
        );
        assert_eq!(
            disk_y_empty.state.tombstone_horizon_disk_revision, 0,
            "cross-store save to empty Y must NOT import X's nonzero tombstone horizon"
        );

        // P1-2 + P1-3 (existing Y with watcher rev-2 tombstone): X (reconciled_disk_rev = 10)
        // with an unpersisted local revocation + reinsert of 951 MUST NOT overwrite Y's rev-2
        // watcher tombstone with X's own writer_id AND must NOT import X's `1:950` / `key_v9_pk`
        // tombstones or nonzero horizon into existing Y!
        let inp_951 = mk_inp(951, 1, "v9_951");
        let mut vy = PrefixKvCacheIndex::new();
        vy.insert(&inp_951, "p_y_951", 64, 2, None).unwrap();
        vy.save_to_store(&ps_v9_y_tomb).unwrap(); // Y disk_rev = 1
        assert_eq!(
            invalidate_sync_report_kv_cache(&ps_v9_y_tomb, 1, &[951]).unwrap(),
            1
        ); // Y disk_rev = 2

        vx_loaded
            .insert(&inp_951, "p_x_951_old", 64, 2, None)
            .unwrap();
        assert_eq!(vx_loaded.invalidate_memory_revision(1, 951, None), 1);
        let key_951_new = vx_loaded
            .insert(&mk_inp(951, 2, "v9_951_new"), "p_x_951_new", 64, 2, None)
            .unwrap();
        vx_loaded.save_to_store(&ps_v9_y_tomb).unwrap(); // Save #1 onto Y
        let y_after_s1 = PrefixKvCacheIndex::load_from_store(&ps_v9_y_tomb).unwrap();
        assert!(
            !y_after_s1.state.revoked_memories.contains_key("1:950"),
            "cross-store save to existing Y must NOT import X's rev-10 memory tombstone 1:950"
        );
        assert!(
            !y_after_s1
                .state
                .revoked_prefix_keys
                .contains_key(&key_v9_pk),
            "cross-store save to existing Y must NOT import X's rev-10 prefix-key tombstone"
        );
        assert_eq!(
            y_after_s1.state.tombstone_horizon_disk_revision, 0,
            "cross-store save to existing Y must NOT import X's nonzero tombstone horizon"
        );
        let y_tomb = y_after_s1
            .state
            .revoked_memories
            .get("1:951")
            .copied()
            .expect("Y tombstone 1:951");
        assert_eq!(
            y_tomb.writer_id, 0,
            "cross-store save with foreign reconciled_disk_rev=10 must preserve writer_id=0 over Y's rev-2 watcher tombstone"
        );
        // Save #2 onto Y must NOT resurrect p_x_951_new!
        vx_loaded
            .insert(&mk_inp(952, 1, "v9_952"), "p_x_952", 64, 2, None)
            .unwrap();
        vx_loaded.save_to_store(&ps_v9_y_tomb).unwrap();
        assert!(
            PrefixKvCacheIndex::load_from_store(&ps_v9_y_tomb)
                .unwrap()
                .get_entry(&key_951_new)
                .is_none(),
            "cross-store save #2 must NEVER resurrect entry defeated by Y's watcher tombstone"
        );

        // `#3372` P1: Cross-store `reconcile_from_store(&Y)` -> `save_to_store(&Y)` MUST replace
        // X's `state.revoked_*` and `tombstone_horizon_*` with Y's state so saving after rebinding
        // `origin_store_root` to Y NEVER imports X's `1:950` / `key_v9_pk` / horizon into Y!
        let ps_v9_y_rec = MemoryPageStore::open(dir.path().join("pages_v9_y_rec")).unwrap();
        let mut vy_rec_seed = PrefixKvCacheIndex::new();
        vy_rec_seed
            .insert(&mk_inp(953, 1, "y_rec_953"), "p_y_rec_953", 64, 2, None)
            .unwrap();
        vy_rec_seed.save_to_store(&ps_v9_y_rec).unwrap(); // Y disk_rev = 1, 0 tombstones
        let mut vx_reconcile = PrefixKvCacheIndex::load_from_store(&ps_v9_x).unwrap();
        vx_reconcile.state.tombstone_horizon_disk_revision = 9;
        vx_reconcile.state.revoked_prefix_keys.insert(
            key_v9_pk.clone(),
            PrefixTombstone {
                disk_revision: 10,
                writer_id: vx_reconcile.writer_id(),
                writer_generation: 1,
            },
        );
        vx_reconcile.reconcile_from_store(&ps_v9_y_rec).unwrap();
        assert_eq!(
            vx_reconcile.origin_store_root().as_deref(),
            Some(ps_v9_y_rec.canonical_root())
        );
        assert!(!vx_reconcile.state.revoked_memories.contains_key("1:950"));
        assert!(!vx_reconcile
            .state
            .revoked_prefix_keys
            .contains_key(&key_v9_pk));
        assert_eq!(vx_reconcile.state.tombstone_horizon_disk_revision, 0);
        vx_reconcile
            .insert(&mk_inp(954, 1, "after_rec"), "p_after_rec", 64, 2, None)
            .unwrap();
        vx_reconcile.save_to_store(&ps_v9_y_rec).unwrap();
        let y_rec_disk = PrefixKvCacheIndex::load_from_store(&ps_v9_y_rec).unwrap();
        assert!(
            !y_rec_disk.state.revoked_memories.contains_key("1:950"),
            "reconcile_from_store(&Y) -> save_to_store(&Y) must NEVER import X's rev-10 tombstone 1:950"
        );
        assert!(!y_rec_disk
            .state
            .revoked_prefix_keys
            .contains_key(&key_v9_pk));
        assert_eq!(y_rec_disk.state.tombstone_horizon_disk_revision, 0);

        // `#3372` P2: Warm-hit binding from `None` in `evict_key_if_superseded_by_disk` binds
        // `origin_store_root` before promoting `observed_disk_rev` and refuses cross-store promotion!
        let mut idx_bind = PrefixKvCacheIndex::new();
        assert!(idx_bind.origin_store_root().is_none());
        let key_bind = idx_bind
            .insert(&mk_inp(955, 1, "bind_955"), "p_bind_955", 64, 2, None)
            .unwrap();
        let disk_x_10 = PrefixKvCacheIndex::load_from_store(&ps_v9_x).unwrap();
        assert!(!idx_bind.evict_key_if_superseded_by_disk(&key_bind, &disk_x_10, None));
        assert_eq!(
            idx_bind.origin_store_root().as_deref(),
            Some(ps_v9_x.canonical_root()),
            "warm check from None must bind origin_store_root to X before promoting observed_disk_rev"
        );
        assert_eq!(idx_bind.entry_observed_disk_rev(&key_bind), Some(10));
        // Now check against a DIFFERENT store Y (disk_rev = 12) -> cross-store must NOT promote!
        let mut disk_y_12 = PrefixKvCacheIndex::load_from_store(&ps_v9_y_rec).unwrap();
        disk_y_12.state.disk_revision = 12;
        assert!(!idx_bind.evict_key_if_superseded_by_disk(&key_bind, &disk_y_12, None));
        assert_eq!(
            idx_bind.entry_observed_disk_rev(&key_bind),
            Some(10),
            "cross-store warm check must NOT promote observed_disk_rev from foreign store Y"
        );

        // `#3372` P2 / P1-4: `apply_entry_rollback` refuses restoring an actual prior entry when
        // `origin_store_root` changed!
        let mut idx_root_rb = PrefixKvCacheIndex::new();
        idx_root_rb.origin_store_root = Some(ps_v9_x.canonical_root().to_path_buf());
        idx_root_rb
            .insert_with_class_and_disk_rev(
                &inp_v9,
                "p_v9_prior_foreign",
                64,
                2,
                PrefixObservationClass::PersistentWorkspace,
                None,
                10,
            )
            .unwrap();
        let mut tok_orig = idx_root_rb.capture_entry_rollback(&key_v9);
        idx_root_rb.insert(&inp_v9, "p_v9_re", 64, 2, None).unwrap();
        tok_orig.set_inserted_state(
            idx_root_rb.entry_inserted_seq(&key_v9).unwrap(),
            idx_root_rb.origin_store_root(),
        );
        idx_root_rb.origin_store_root = Some(ps_v9_y_tomb.canonical_root().to_path_buf());
        assert!(
            !idx_root_rb.apply_entry_rollback(tok_orig),
            "apply_entry_rollback must reject rollback when origin_store_root changed"
        );
        assert_eq!(
            idx_root_rb.get_entry(&key_v9).map(|e| e.page_ref.as_str()),
            Some("p_v9_re"),
            "changed-root rollback must NOT restore prior foreign-observed entry p_v9_prior_foreign"
        );

        // 4. P1-4 (`#3364`): Same-store verified warm hit (`cache_hit == true` + populated
        //    `decoded_cache`) with `observed_disk_rev = 1` and live `reconciled_disk_revision = 2`
        //    MUST be evicted fail-closed on a rev-2 watcher tombstone!
        let ps_same = MemoryPageStore::open(dir.path().join("pages_v8_same_warm")).unwrap();
        let raw_903 = b"same store warm hit payload 903".to_vec();
        let geom = BoltKvGeometry::nemotron_bolt_e4b();
        let n_el = 2usize * geom.global_nkv * geom.global_head_dim;
        let mut layers_903 = Vec::new();
        for (lid, q) in [
            (5u16, KvQuantKind::Int4Group32),
            (11, KvQuantKind::Int4Group32),
            (17, KvQuantKind::Int4Group32),
            (23, KvQuantKind::Int8Group32),
        ] {
            let kv = vec![0.25f32; n_el];
            let (k_data, k_scales_f16) = quantize_tensor_to_mongrel_kv(&kv, q).unwrap();
            let (v_data, v_scales_f16) = quantize_tensor_to_mongrel_kv(&kv, q).unwrap();
            layers_903.push(MongrelKvLayerBlob {
                layer_id: lid,
                head_dim: geom.global_head_dim as u16,
                is_global: true,
                quant: Some(q),
                k_data,
                v_data,
                k_scales_f16,
                v_scales_f16,
            });
        }
        let lat_903 = encode_mongrel_kv_blob_v2(&MongrelKvPageBlob {
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens: 2,
            n_kv_heads: geom.global_nkv as u16,
            is_mixed_v2: true,
            layers: layers_903,
        })
        .unwrap();
        let man_903 = MemoryPageManifest {
            memory_id: 903,
            revision_id: 1_000,
            parent_id: None,
            lineage_id: 903,
            principal_scope: (1, 1),
            policy_generation: 1,
            transaction_generation: 1,
            valid_from_ts: 1_000,
            valid_to_ts: crate::schema::VALID_OPEN_END,
            content_hash: sha256_bytes_hex(&raw_903),
            source_byte_ranges: vec![(0, raw_903.len())],
            tokenizer_fingerprint: "tok_fp".into(),
            token_ids: Vec::new(),
            byte_token_map: Vec::new(),
            embedder_fingerprint: String::new(),
            representation_kind: "mongrel_kv".into(),
            model_fingerprint: "model_fp".into(),
            adapter_fingerprint: None,
            layer_set: vec![5, 11, 17, 23],
            shape: vec![4, 2, geom.global_nkv],
            dtype: "mixed_v2".into(),
            quantization: "mixed_v2".into(),
            position_contract: "zero_based_v1".into(),
            payload_reference: "page_warm_903".into(),
            checksum: compute_combined_checksum(&raw_903, Some(&lat_903)),
            manifest_hmac_hex: None,
            manifest_schema: None,
            ordered_revisions: Vec::new(),
            prefix_token_sha256: None,
            n_pos: None,
            tmax: None,
            enable_thinking: None,
            separator: None,
            family: None,
            question_sha256: None,
            system_prompt_sha256: None,
            chunk_spans: Vec::new(),
            rank0_chunk_id: None,
            chunk_layout_unknown: false,
            constituent_memory_ids: Vec::new(),
            captured_token_origin: None,
            media_digest: None,
            mrope_delta: None,
            mrope_sec: None,
            next_image_idx: None,
            mmproj_fingerprint: None,
        };
        ps_same
            .stage_and_publish(
                &man_903,
                &PagePayload {
                    raw_bytes: raw_903,
                    latent_blob: Some(lat_903),
                },
            )
            .unwrap();
        let mut s_seed = PrefixKvCacheIndex::new();
        s_seed
            .insert(&mk_inp(903, 1_000, "seed903"), "page_warm_903", 64, 2, None)
            .unwrap();
        s_seed.save_to_store(&ps_same).unwrap(); // disk_rev = 1

        let mut sess_same =
            MongrelKvPageSession::new(WorkingSetBudget::default(), 128, 1_000_000.0);
        // Call 1 (cold): populates exact prefix_key at observed_disk_rev = 1 + decoded_cache.
        let p1 = sess_same
            .prepare_page_with_mode(
                &ps_same,
                "page_warm_903",
                1,
                1,
                1,
                1,
                1_500,
                "tok_fp",
                "model_fp",
                None,
                MongrelKvScope::Fa5To23GlobalOnly,
                ExpectedPageQuant::MixedV2,
                0,
                0,
                PagePrepareMode::WireOnly,
            )
            .unwrap();
        assert!(!p1.cache_hit);
        let exact_pk = p1.prefix_key.clone();
        assert_eq!(
            sess_same.prefix_index.entry_observed_disk_rev(&exact_pk),
            Some(1)
        );
        // Call 2 (warm): proves cache_hit == true on exact_pk + populated decoded_cache!
        let p2 = sess_same
            .prepare_page_with_mode(
                &ps_same,
                "page_warm_903",
                1,
                1,
                1,
                1,
                1_500,
                "tok_fp",
                "model_fp",
                None,
                MongrelKvScope::Fa5To23GlobalOnly,
                ExpectedPageQuant::MixedV2,
                0,
                0,
                PagePrepareMode::WireOnly,
            )
            .unwrap();
        assert!(
            p2.cache_hit,
            "second prepare on same store must be a verified warm cache_hit"
        );
        assert!(sess_same.decoded_cache.contains_key(&exact_pk));

        // Simulate concurrent reconcile advancing live `reconciled_disk_revision` to 2 on the SAME
        // store while `exact_pk` remains stamped at `observed_disk_rev = 1`, and apply a rev-2
        // watcher tombstone on `ps_same`.
        sess_same.prefix_index.reconciled_disk_revision = 2;
        assert_eq!(
            invalidate_sync_report_kv_cache(&ps_same, 1, &[903]).unwrap(),
            1
        ); // disk_rev = 2!

        // Direct eviction assertion: proves BOTH exact prefix_key eviction AND decoded_cache drop!
        assert!(
            sess_same
                .evict_warm_key_if_externally_revoked(&ps_same, &exact_pk)
                .unwrap(),
            "evict_warm_key_if_externally_revoked must catch observed_disk_rev (1) < tombstone (2) even when reconciled_disk_revision == 2"
        );
        assert!(
            sess_same.prefix_index.get_entry(&exact_pk).is_none(),
            "revoked exact_pk must be removed from prefix_index"
        );
        assert!(
            !sess_same.decoded_cache.contains_key(&exact_pk),
            "revoked exact_pk must be removed from decoded_cache"
        );

        // Also verify end-to-end `prepare_page_with_mode` returns `!cache_hit` on the exact same
        // populated warm state when rev-2 tombstone is present!
        let ps_same2 = MemoryPageStore::open(dir.path().join("pages_v8_same_warm2")).unwrap();
        for ext in ["manifest.json", "raw", "lat"] {
            fs::copy(
                ps_same.root().join(format!("page_warm_903.{ext}")),
                ps_same2.root().join(format!("page_warm_903.{ext}")),
            )
            .unwrap();
        }
        s_seed.save_to_store(&ps_same2).unwrap(); // disk_rev = 1
        let mut sess_same2 =
            MongrelKvPageSession::new(WorkingSetBudget::default(), 128, 1_000_000.0);
        let _ = sess_same2
            .prepare_page_with_mode(
                &ps_same2,
                "page_warm_903",
                1,
                1,
                1,
                1,
                1_500,
                "tok_fp",
                "model_fp",
                None,
                MongrelKvScope::Fa5To23GlobalOnly,
                ExpectedPageQuant::MixedV2,
                0,
                0,
                PagePrepareMode::WireOnly,
            )
            .unwrap();
        let warm_ok = sess_same2
            .prepare_page_with_mode(
                &ps_same2,
                "page_warm_903",
                1,
                1,
                1,
                1,
                1_500,
                "tok_fp",
                "model_fp",
                None,
                MongrelKvScope::Fa5To23GlobalOnly,
                ExpectedPageQuant::MixedV2,
                0,
                0,
                PagePrepareMode::WireOnly,
            )
            .unwrap();
        assert!(warm_ok.cache_hit);
        sess_same2.prefix_index.reconciled_disk_revision = 2;
        assert_eq!(
            invalidate_sync_report_kv_cache(&ps_same2, 1, &[903]).unwrap(),
            1
        ); // disk_rev = 2!
        let p3 = sess_same2
            .prepare_page_with_mode(
                &ps_same2,
                "page_warm_903",
                1,
                1,
                1,
                1,
                1_500,
                "tok_fp",
                "model_fp",
                None,
                MongrelKvScope::Fa5To23GlobalOnly,
                ExpectedPageQuant::MixedV2,
                0,
                0,
                PagePrepareMode::WireOnly,
            )
            .unwrap();
        assert!(
            !p3.cache_hit,
            "prepare_page_with_mode must deny warm cache_hit against rev-2 tombstone even when reconciled_disk_revision == 2"
        );
    }

    #[test]
    fn prefix_entry_json_bytes_and_header_upper_bound_exact_parity() {
        let cases = [
            (
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                PrefixKvCacheEntry {
                    prefix_key: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                        .into(),
                    page_ref: "page_exact_001".into(),
                    tenant_id: 1,
                    repo_id: 7,
                    policy_generation: 42,
                    revisions: vec![(1, 1), (2, 1), (999_999, 123)],
                    blob_bytes: 16_384,
                    n_tokens: 512,
                    inserted_seq: 1,
                    last_hit_seq: 100,
                    hit_count: 9,
                    observation_class: PrefixObservationClass::PersistentWorkspace,
                },
            ),
            (
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                PrefixKvCacheEntry {
                    prefix_key: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
                        .into(),
                    page_ref: "hs_qwen4_deadbeef".into(),
                    tenant_id: i64::MAX,
                    repo_id: i64::MIN,
                    policy_generation: u64::MAX,
                    revisions: vec![],
                    blob_bytes: 0,
                    n_tokens: u32::MAX,
                    inserted_seq: 0,
                    last_hit_seq: u64::MAX,
                    hit_count: u64::MAX,
                    observation_class: PrefixObservationClass::EphemeralObservation,
                },
            ),
            (
                "escaped\"key\\unicode_\u{03bb}",
                PrefixKvCacheEntry {
                    prefix_key: "escaped\"key\\unicode_\u{03bb}".into(),
                    page_ref: "page_fallback".into(),
                    tenant_id: 1,
                    repo_id: 1,
                    policy_generation: 1,
                    revisions: vec![(-5, -10)],
                    blob_bytes: 1,
                    n_tokens: 1,
                    inserted_seq: 1,
                    last_hit_seq: 1,
                    hit_count: 0,
                    observation_class: PrefixObservationClass::PersistentWorkspace,
                },
            ),
        ];

        for (key, entry) in cases {
            let exact = json_serialized_len(&key) + 1 + json_serialized_len(&entry) + 1;
            assert_eq!(
                prefix_map_entry_json_bytes(key, &entry),
                exact,
                "prefix_map_entry_json_bytes must match serde_json byte-for-byte for key={key}"
            );
        }

        // Verify PREFIX_STATE_HEADER_UPPER_BYTES strictly covers worst-case max-width integer header
        // plus non-empty revoked map wrappers.
        let mut max_header = PrefixKvCacheIndexState {
            version: u32::MAX,
            seq: u64::MAX,
            hits: u64::MAX,
            misses: u64::MAX,
            invalidations: u64::MAX,
            disk_revision: u64::MAX,
            last_writer_id: u64::MAX,
            last_writer_generation: u64::MAX,
            tombstone_horizon_disk_revision: u64::MAX,
            tombstone_horizon_writer_id: u64::MAX,
            tombstone_horizon_writer_generation: u64::MAX,
            revoked_prefix_keys: BTreeMap::new(),
            revoked_memories: BTreeMap::new(),
            entries: TrackedPrefixEntries::default(),
        };
        let empty_header_bytes = serde_json::to_vec(&max_header).unwrap().len() as u64;
        // Include `"revoked_prefix_keys":{},` (25 B) + `"revoked_memories":{},` (22 B).
        assert!(
            empty_header_bytes + 47 <= PREFIX_STATE_HEADER_UPPER_BYTES,
            "max header {} + 47 exceeds PREFIX_STATE_HEADER_UPPER_BYTES ({PREFIX_STATE_HEADER_UPPER_BYTES})",
            empty_header_bytes
        );

        // Verify TrackedPrefixEntries upper bound stays sound and tight across insert/overwrite/hit/remove.
        let mut idx = PrefixKvCacheIndex::new();
        let mk = |n: usize| MongrelKvPrefixKeyInput {
            tenant_id: 1,
            repo_id: 1,
            snapshot_epoch: 1,
            policy_generation: 1,
            ordered_revisions: vec![(n as i64, 1, format!("h_{n}"))],
            tokenizer_fingerprint: "tok".into(),
            model_fingerprint: "mod".into(),
            adapter_fingerprint: None,
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: KvQuantKind::Int4Group32,
            position_contract: "zero_based_v1".into(),
            format_version: Some(MONGREL_KV_VERSION_V2),
            layer_quants: None,
            system_prompt_sha256: None,
        };
        let k1 = idx.insert(&mk(1), "p1", 1024, 16, None).unwrap();
        let k2 = idx.insert(&mk(2), "p2", 2048, 32, None).unwrap();
        let _ = idx.lookup_by_key(&k1, None);
        let _ = idx
            .insert(&mk(1), "p1_longer_ref_name", 4096, 64, None)
            .unwrap();
        idx.set_observation_class(&k2, PrefixObservationClass::EphemeralObservation)
            .unwrap();
        let exact_full = serde_json::to_vec(&idx.state).unwrap().len() as u64;
        let upper = PREFIX_STATE_HEADER_UPPER_BYTES + idx.state.entries.json_bytes();
        assert!(
            upper >= exact_full && upper - exact_full <= PREFIX_STATE_HEADER_UPPER_BYTES,
            "upper={upper} exact={exact_full}"
        );
        max_header.entries = idx.state.entries.clone();
        let roundtrip: PrefixKvCacheIndexState =
            serde_json::from_slice(&serde_json::to_vec(&max_header).unwrap()).unwrap();
        assert_eq!(
            roundtrip.entries.json_bytes(),
            idx.state.entries.json_bytes()
        );
        assert_eq!(idx.invalidate_memory_revision(1, 2, None), 1);
        let exact_after_rm = serde_json::to_vec(&idx.state).unwrap().len() as u64;
        let upper_after_rm = PREFIX_STATE_HEADER_UPPER_BYTES + idx.state.entries.json_bytes();
        assert!(
            upper_after_rm >= exact_after_rm
                && upper_after_rm - exact_after_rm <= PREFIX_STATE_HEADER_UPPER_BYTES,
            "after remove: upper={upper_after_rm} exact={exact_after_rm}"
        );
    }

    #[test]
    fn prefix_wal_near_cap_avoids_quadratic_compaction_and_still_rejects_true_overflow() {
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(dir.path().join("pages")).unwrap();
        let mut idx = PrefixKvCacheIndex::new();
        let mk = |n: usize| MongrelKvPrefixKeyInput {
            tenant_id: 1,
            repo_id: 1,
            snapshot_epoch: 1,
            policy_generation: 1,
            ordered_revisions: vec![
                (n as i64, 1, format!("h_{n:04}")),
                (999, 1, "shared".into()),
            ],
            tokenizer_fingerprint: "tok".into(),
            model_fingerprint: "mod".into(),
            adapter_fingerprint: None,
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: KvQuantKind::Int4Group32,
            position_contract: "zero_based_v1".into(),
            format_version: Some(MONGREL_KV_VERSION_V2),
            layer_quants: None,
            system_prompt_sha256: None,
        };
        for n in 1..=90usize {
            idx.insert(&mk(n), format!("page_{n:04}"), 4096, 64, None)
                .unwrap();
        }
        // Persist base checkpoint (~35 KiB) with tight cap leaving only ~2 KiB headroom.
        let base_bytes = serde_json::to_vec(&idx.state).unwrap().len();
        let tight_cap = base_bytes + 2_048;
        {
            let snap = idx.snapshot_for_persist();
            let _lock = store.acquire_page_store_lock().unwrap();
            PrefixKvCacheIndex::persist_snapshot_locked(
                &snap,
                &store,
                false,
                tight_cap,
                MAX_PREFIX_INDEX_TOMBSTONES,
            )
            .unwrap();
        }

        // Perform 40 in-place updates (~20 KiB of WAL >> 2 KiB headroom, but live state stays
        // constant <= tight_cap!): must append O(1) WAL without triggering premature rewrites!
        let mut compactions = 0usize;
        let mut prev_wal_len = 0u64;
        for u in 1..=40usize {
            let k = (u % 90) + 1;
            idx.insert(&mk(k), format!("page_{k:04}"), 4096, 64, None)
                .unwrap();
            let snap = idx.snapshot_for_persist();
            let _lock = store.acquire_page_store_lock().unwrap();
            let (_p, written, _rev) = PrefixKvCacheIndex::persist_snapshot_locked(
                &snap,
                &store,
                false,
                tight_cap,
                MAX_PREFIX_INDEX_TOMBSTONES,
            )
            .unwrap();
            let wal_len = fs::metadata(store.root().join(PREFIX_KV_INDEX_WAL_FILENAME))
                .map(|m| m.len())
                .unwrap_or(0);
            if wal_len < prev_wal_len || written > 4_096 {
                compactions += 1;
            }
            prev_wal_len = wal_len;
        }
        assert_eq!(
            compactions, 0,
            "in-place updates near cap must stay on O(1) WAL path without premature full rewrites"
        );
        assert!(
            prev_wal_len > 10_000,
            "WAL should have grown cleanly past the 2 KiB headroom (got {prev_wal_len} B)"
        );

        // Cold reload recovers all 90 entries cleanly.
        let reloaded = PrefixKvCacheIndex::load_from_store(&store).unwrap();
        assert_eq!(reloaded.len(), 90);

        // Now add genuinely NEW entries pushing live serialized state past `tight_cap`:
        // MUST fail closed before persisting an unloadable checkpoint!
        let mut rejected = false;
        for extra in 91..=110usize {
            idx.insert(&mk(extra), format!("page_{extra:04}"), 4096, 64, None)
                .unwrap();
            let snap = idx.snapshot_for_persist();
            let _lock = store.acquire_page_store_lock().unwrap();
            if PrefixKvCacheIndex::persist_snapshot_locked(
                &snap,
                &store,
                false,
                tight_cap,
                MAX_PREFIX_INDEX_TOMBSTONES,
            )
            .is_err()
            {
                rejected = true;
                break;
            }
        }
        assert!(
            rejected,
            "true live-state growth past tight_cap must still fail closed"
        );
        // On-disk store remains 100% loadable and within tight_cap.
        let after_reject = PrefixKvCacheIndex::load_from_store(&store).unwrap();
        assert!(after_reject.len() >= 90);
        let ckpt_disk = fs::metadata(store.root().join(PREFIX_KV_INDEX_FILENAME))
            .unwrap()
            .len() as usize;
        let wal_disk = fs::metadata(store.root().join(PREFIX_KV_INDEX_WAL_FILENAME))
            .map(|m| m.len() as usize)
            .unwrap_or(0);
        assert!(ckpt_disk <= tight_cap);
        assert!(wal_disk <= tight_cap);
    }

    #[test]
    fn prefix_wal_multi_writer_merged_batched_insert_enforces_max_bytes_fail_closed() {
        // Exact repro for P1-01: Writer A persists 1 entry -> Writer B persists 1 entry
        // (merged checkpoint on disk, `has_external_merged_entries == true`) -> Writer B
        // inserts 9 new entries in a single batch at `max_bytes = 4096`. Because WAL upserts
        // omit the JSON map key `"<prefix_key>":` (+67 B/entry), `cur_ckpt_len + next_wal_len`
        // would under-bound the reconstructed checkpoint (~4,110 B > 4,096 B).
        // `merged_disk_entries_json_bytes` must catch the map-key overhead and fail closed!
        let dir = tempfile::tempdir().unwrap();
        let store = MemoryPageStore::open(dir.path().join("pages")).unwrap();
        let mk = |n: usize| MongrelKvPrefixKeyInput {
            tenant_id: 1,
            repo_id: 1,
            snapshot_epoch: 1,
            policy_generation: 1,
            ordered_revisions: vec![(n as i64, 1, format!("h_{n:04}"))],
            tokenizer_fingerprint: "tok".into(),
            model_fingerprint: "mod".into(),
            adapter_fingerprint: None,
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: KvQuantKind::Int4Group32,
            position_contract: "zero_based_v1".into(),
            format_version: Some(MONGREL_KV_VERSION_V2),
            layer_quants: None,
            system_prompt_sha256: None,
        };

        let cap = 4_096usize;
        let mut writer_a = PrefixKvCacheIndex::new();
        writer_a.insert(&mk(1), "page_a_1", 1024, 16, None).unwrap();
        {
            let snap_a = writer_a.snapshot_for_persist();
            let _lock = store.acquire_page_store_lock().unwrap();
            PrefixKvCacheIndex::persist_snapshot_locked(
                &snap_a,
                &store,
                false,
                cap,
                MAX_PREFIX_INDEX_TOMBSTONES,
            )
            .unwrap();
        }

        // Writer B starts independently, inserts its own entry, and persists -> merges A's entry,
        // setting `has_external_merged_entries == true` in PrefixIndexDiskCache.
        let mut writer_b = PrefixKvCacheIndex::new();
        writer_b.insert(&mk(2), "page_b_2", 1024, 16, None).unwrap();
        {
            let snap_b1 = writer_b.snapshot_for_persist();
            let _lock = store.acquire_page_store_lock().unwrap();
            PrefixKvCacheIndex::persist_snapshot_locked(
                &snap_b1,
                &store,
                false,
                cap,
                MAX_PREFIX_INDEX_TOMBSTONES,
            )
            .unwrap();
        }
        assert!(
            store
                .prefix_index_cache
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|c| c.has_external_merged_entries),
            "expected merged checkpoint cache flag to be true after Writer B merged Writer A"
        );

        // Writer B now inserts 9 new entries in a single batch (11 total entries on disk once
        // merged with Writer A's entry -> reconstructed JSON > 4,096 B).
        for n in 3..=11usize {
            writer_b
                .insert(&mk(n), format!("page_b_{n:02}"), 1024, 16, None)
                .unwrap();
        }
        let snap_b2 = writer_b.snapshot_for_persist();
        let err = {
            let _lock = store.acquire_page_store_lock().unwrap();
            PrefixKvCacheIndex::persist_snapshot_locked(
                &snap_b2,
                &store,
                false,
                cap,
                MAX_PREFIX_INDEX_TOMBSTONES,
            )
            .expect_err("multi-writer batched insert exceeding max_bytes must fail closed")
        };
        assert!(
            err.to_string().contains("exceeds limit"),
            "unexpected error: {err}"
        );

        // Prior 2-entry committed state remains intact and loadable (no oversized WAL written).
        let recovered = PrefixKvCacheIndex::load_from_store(&store).unwrap();
        assert_eq!(recovered.len(), 2);
        assert!(
            !store.root().join(PREFIX_KV_INDEX_WAL_FILENAME).exists(),
            "rejected batch must not leave an unpersistable WAL behind"
        );
    }
}
