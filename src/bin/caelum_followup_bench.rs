//! Caelum Milestone B Follow-Up Profiler & Benchmark Harness:
//! - Bottleneck 1: Hot-Key Index Degeneration (`N = 1, 10, 100, 1_000, 10_000` pages all sharing
//!   primary evidence `A`, across exact-bundle and partial-coverage queries, plus hybrid exact).
//! - Bottleneck 2: Cumulative `PrefixKvCacheIndex` Write Amplification (`1 -> 10_000` incremental
//!   publications, OS `/proc/self/io` byte accounting, serialize vs fsync breakdown, concurrent
//!   foreground interference, and cold restart + simulated torn-tail/crash recovery at 10K).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use mindfall::adaptive_router::ExecutionRoute;
use mindfall::hybrid_state_page::{HybridEnvelope, HybridFamily, HybridRecurrentQuant};
use mindfall::kv_economics::{BoltKvGeometry, MongrelKvScope};
use mindfall::memory_page::{
    compute_combined_checksum, encode_mongrel_kv_blob_v2, quantize_tensor_to_mongrel_kv,
    sha256_bytes_hex, KvQuantKind, MemoryPageManifest, MemoryPageStore, MongrelKvLayerBlob,
    MongrelKvPageBlob, MongrelKvPageSession, MongrelKvPrefixKeyInput, OrderedRevision,
    PrefixKvCacheIndex, PreparedKvPage, PREFIX_KV_INDEX_FILENAME,
};
use mindfall::model_family::FamilyContract;
use mindfall::qwen4_state_page::{
    compute_mhsp_prefix_token_sha256, Qwen4GdnState, Qwen4Header, Qwen4IndexerState, Qwen4KvType,
    Qwen4LayerRow, Qwen4LayerState, Qwen4StatePage, MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_QSA,
    MHSP_PRESENCE_CONV, MHSP_PRESENCE_GDN, MHSP_PRESENCE_INDEXER, MHSP_PRESENCE_KV,
};
use mindfall::runtime::{
    LlamaBackend, LlamaToken, MindfallRuntime, PackedHybridPrefix, RuntimeConfig,
};
use mindfall::schema::VALID_OPEN_END;
use mindfall::store::{MemoryInput, MindfallSearch, MindfallStore};
use mindfall::tokenizer::{encode_boosted_sparse_terms, encode_query_sparse_terms};
use mindfall::working_set::WorkingSetBudget;
use serde::{Deserialize, Serialize};

const TOK_FP: &str = "tok_fp_caelum_followup_v1";
const MODEL_FP: &str = "model_fp_caelum_followup_v1";
const HYBRID_TOK_FP_HEX: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const HYBRID_MODEL_FP_HEX: &str =
    "2222222222222222222222222222222222222222222222222222222222222222";
const HYBRID_ZERO_ADAPTER_HEX: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

const HOT_A_ID: i64 = 1;
const HOT_B_ID: i64 = 2;
const NOVEL_Z_ID: i64 = 3;
const NOVEL_Y_ID: i64 = 4;

const B1_SCALES: &[usize] = &[1, 10, 100, 1_000, 10_000];
const B2_MILESTONES: &[usize] = &[1, 10, 100, 1_000, 5_000, 10_000];

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct ProcIoSnapshot {
    rchar: u64,
    wchar: u64,
    syscr: u64,
    syscw: u64,
    read_bytes: u64,
    write_bytes: u64,
}

impl ProcIoSnapshot {
    fn read_self() -> Self {
        let Ok(text) = fs::read_to_string("/proc/self/io") else {
            return Self::default();
        };
        let mut s = Self::default();
        for line in text.lines() {
            let Some((k, v)) = line.split_once(':') else {
                continue;
            };
            let val = v.trim().parse::<u64>().unwrap_or(0);
            match k.trim() {
                "rchar" => s.rchar = val,
                "wchar" => s.wchar = val,
                "syscr" => s.syscr = val,
                "syscw" => s.syscw = val,
                "read_bytes" => s.read_bytes = val,
                "write_bytes" => s.write_bytes = val,
                _ => {}
            }
        }
        s
    }

    fn delta_since(&self, start: &Self) -> Self {
        Self {
            rchar: self.rchar.saturating_sub(start.rchar),
            wchar: self.wchar.saturating_sub(start.wchar),
            syscr: self.syscr.saturating_sub(start.syscr),
            syscw: self.syscw.saturating_sub(start.syscw),
            read_bytes: self.read_bytes.saturating_sub(start.read_bytes),
            write_bytes: self.write_bytes.saturating_sub(start.write_bytes),
        }
    }

    fn sub(&self, rhs: &Self) -> Self {
        self.delta_since(rhs)
    }

    fn add_assign(&mut self, rhs: &Self) {
        self.rchar = self.rchar.saturating_add(rhs.rchar);
        self.wchar = self.wchar.saturating_add(rhs.wchar);
        self.syscr = self.syscr.saturating_add(rhs.syscr);
        self.syscw = self.syscw.saturating_add(rhs.syscw);
        self.read_bytes = self.read_bytes.saturating_add(rhs.read_bytes);
        self.write_bytes = self.write_bytes.saturating_add(rhs.write_bytes);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LatencyStats {
    n: usize,
    min_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    max_ms: f64,
    mean_ms: f64,
}

fn compute_latency_stats(samples: &[f64]) -> LatencyStats {
    if samples.is_empty() {
        return LatencyStats {
            n: 0,
            min_ms: 0.0,
            p50_ms: 0.0,
            p95_ms: 0.0,
            p99_ms: 0.0,
            max_ms: 0.0,
            mean_ms: 0.0,
        };
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let pct = |p: f64| -> f64 {
        let idx = ((p / 100.0) * ((n - 1) as f64)).round() as usize;
        sorted[idx.min(n - 1)]
    };
    let mean = sorted.iter().sum::<f64>() / (n as f64);
    LatencyStats {
        n,
        min_ms: round4(sorted[0]),
        p50_ms: round4(pct(50.0)),
        p95_ms: round4(pct(95.0)),
        p99_ms: round4(pct(99.0)),
        max_ms: round4(sorted[n - 1]),
        mean_ms: round4(mean),
    }
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HotKeyQueryResult {
    query_type: String,
    desired_memory_ids: Vec<i64>,
    oracle_expected_page_ref: String,
    selected_page_ref: String,
    exact_selection_match: bool,
    all_iters_identical_page_ref: bool,
    execution_route: String,
    answer: String,
    catalog_candidate_refs_count: usize,
    #[serde(default)]
    catalog_candidates_examined_per_query: f64,
    manifest_opens_per_query: f64,
    json_parses_per_query: f64,
    dir_scans_per_query: f64,
    catalog_hits_per_query: f64,
    search_only: LatencyStats,
    resolver_total: LatencyStats,
    resolver_overhead_p50_ms: f64,
    direct_catalog_lookup: LatencyStats,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ranked_resolver_step: Option<LatencyStats>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HotKeyScalePoint {
    n_pages: usize,
    n_abc_pages: usize,
    n_ade_pages: usize,
    catalog_file_bytes: u64,
    queries: Vec<HotKeyQueryResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HybridHotKeyScalePoint {
    n_pages: usize,
    candidates_returned: usize,
    manifest_opens_per_scan: f64,
    json_parses_per_scan: f64,
    scan_and_match_latency: LatencyStats,
    matched_page_ref: String,
    exact_match: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PrefixWalMilestone {
    n_entries: usize,
    cumulative_reported_bytes: u64,
    cumulative_os_wchar_bytes: u64,
    cumulative_os_write_bytes: u64,
    cumulative_os_syscw: u64,
    on_disk_checkpoint_bytes: u64,
    on_disk_wal_bytes: u64,
    on_disk_total_index_bytes: u64,
    write_amplification_vs_index: f64,
    window_publish_latency: LatencyStats,
    snapshot_capture_p50_ms: f64,
    probe_checkpoint_serialize_ms: f64,
    probe_checkpoint_write_ms: f64,
    probe_checkpoint_fsync_ms: f64,
    probe_delta_serialize_ms: f64,
    probe_delta_append_fsync_ms: f64,
    elapsed_cumulative_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ConcurrentInterferenceReport {
    base_entries: usize,
    duration_ms: f64,
    concurrent_publications_completed: u64,
    concurrent_publish_failures: u64,
    concurrent_publish_latency: LatencyStats,
    concurrent_os_wchar_bytes: u64,
    concurrent_reported_bytes: u64,
    foreground_session_lock_wait: LatencyStats,
    foreground_session_lookup: LatencyStats,
    foreground_lookup_hits: u64,
    foreground_run_turn_latency: LatencyStats,
    foreground_run_turn_count: u64,
    foreground_run_turn_manifest_opens_per_query: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ColdRecoveryReport {
    n_entries: usize,
    cold_load_latency: LatencyStats,
    recovered_entries: usize,
    spot_checks_passed: usize,
    spot_checks_total: usize,
    on_disk_checkpoint_bytes: u64,
    on_disk_wal_bytes: u64,
    corrupt_checkpoint_fails_closed: bool,
    leftover_tmp_recovery_entries: usize,
    torn_tail_wal_tested: bool,
    torn_tail_wal_recovered_entries: usize,
    mid_file_corrupt_wal_fails_closed: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Bottleneck2Report {
    total_publications: usize,
    total_wall_ms: f64,
    final_cumulative_reported_bytes: u64,
    final_cumulative_os_wchar_bytes: u64,
    final_cumulative_os_write_bytes: u64,
    final_cumulative_os_syscw: u64,
    final_on_disk_checkpoint_bytes: u64,
    final_on_disk_wal_bytes: u64,
    final_on_disk_total_index_bytes: u64,
    final_write_amplification_ratio: f64,
    all_publish_latency: LatencyStats,
    milestones: Vec<PrefixWalMilestone>,
    concurrent_interference: ConcurrentInterferenceReport,
    cold_recovery: ColdRecoveryReport,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BenchReport {
    phase: String,
    git_commit: String,
    git_dirty: bool,
    filesystem_root: String,
    bottleneck1_mkkv_hotkey: Vec<HotKeyScalePoint>,
    bottleneck1_hybrid_exact: Vec<HybridHotKeyScalePoint>,
    bottleneck2_prefix_index_wal: Bottleneck2Report,
}

struct RecordingKvBackend {
    current: Vec<LlamaToken>,
    cursor: usize,
    kv_pos: usize,
    pending_ref: Option<String>,
    injected_refs: Vec<String>,
    family_contract: Option<FamilyContract>,
}

impl RecordingKvBackend {
    fn new(answer: &str) -> Self {
        Self {
            current: answer.chars().map(|c| c as i32).collect(),
            cursor: 0,
            kv_pos: 0,
            pending_ref: None,
            injected_refs: Vec::new(),
            family_contract: None,
        }
    }

    fn with_family_contract(mut self, contract: FamilyContract) -> Self {
        self.family_contract = Some(contract);
        self
    }

    fn reset(&mut self, answer: &str) {
        self.current = answer.chars().map(|c| c as i32).collect();
        self.cursor = 0;
        self.kv_pos = 0;
        self.pending_ref = None;
    }
}

impl LlamaBackend for RecordingKvBackend {
    fn tokenize(&self, text: &str, _add_special: bool) -> mindfall::Result<Vec<LlamaToken>> {
        Ok(text.chars().map(|c| c as i32).collect())
    }

    fn detokenize(&self, token: LlamaToken) -> mindfall::Result<String> {
        Ok(char::from_u32(token as u32)
            .map(|c| c.to_string())
            .unwrap_or_default())
    }

    fn ingest_tokens(&mut self, tokens: &[LlamaToken]) -> mindfall::Result<()> {
        self.kv_pos += tokens.len();
        Ok(())
    }

    fn sample_next_token(&mut self) -> mindfall::Result<Option<LlamaToken>> {
        if self.cursor >= self.current.len() {
            return Ok(None);
        }
        let t = self.current[self.cursor];
        self.cursor += 1;
        self.kv_pos += 1;
        Ok(Some(t))
    }

    fn kv_position(&self) -> usize {
        self.kv_pos
    }

    fn reset_kv(&mut self) -> mindfall::Result<()> {
        self.cursor = 0;
        self.kv_pos = 0;
        self.pending_ref = None;
        Ok(())
    }

    fn supports_mongrel_kv_v2(&self) -> bool {
        true
    }

    fn inject_mongrel_kv_page(&mut self, page: &PreparedKvPage) -> mindfall::Result<bool> {
        self.pending_ref = Some(page.page_ref.clone());
        self.injected_refs.push(page.page_ref.clone());
        Ok(true)
    }

    fn confirmed_mongrel_kv_injection(&self) -> Option<bool> {
        Some(self.pending_ref.is_some())
    }

    fn clear_pending_mongrel_kv_state(&mut self) {
        self.pending_ref = None;
    }

    fn hybrid_serving_contract(&self) -> Option<&FamilyContract> {
        self.family_contract.as_ref()
    }
}

fn make_mkkv_v2_blob(n_tokens: u32) -> Vec<u8> {
    let scope = MongrelKvScope::Fa5To23GlobalOnly;
    let geom = BoltKvGeometry::nemotron_bolt_e4b();
    let mut layers = Vec::new();
    for &lid in scope.layer_ids() {
        let q = if lid == 23 {
            KvQuantKind::Int8Group32
        } else {
            KvQuantKind::Int4Group32
        };
        let n_el = (n_tokens as usize) * geom.global_nkv * geom.global_head_dim;
        let k_vals: Vec<f32> = (0..n_el)
            .map(|i| (((i + lid as usize) % 13) as f32 - 6.0) * 0.0625)
            .collect();
        let v_vals: Vec<f32> = (0..n_el)
            .map(|i| (((i * 3 + lid as usize) % 11) as f32 - 5.0) * 0.0625)
            .collect();
        let (k_data, k_scales_f16) = quantize_tensor_to_mongrel_kv(&k_vals, q).unwrap();
        let (v_data, v_scales_f16) = quantize_tensor_to_mongrel_kv(&v_vals, q).unwrap();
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
    encode_mongrel_kv_blob_v2(&MongrelKvPageBlob {
        scope,
        quant: KvQuantKind::Bf16,
        group_size: 0,
        n_tokens,
        n_kv_heads: geom.global_nkv as u16,
        is_mixed_v2: true,
        layers,
    })
    .unwrap()
}

fn make_valid_mhsp_v2_bytes(n_pos: u32, tmax: u32) -> Vec<u8> {
    let header = Qwen4Header {
        hidden: 4,
        n_layers: 2,
        n_qsa: 1,
        n_gdn: 1,
        n_kv_heads: 2,
        head_dim: 64,
        idx_hd: 2,
        idx_kpool: 2,
        ple_index: 0,
        hc: 2,
        gdn_nk: 1,
        gdn_nv: 1,
        gdn_dk: 2,
        gdn_dv: 2,
        gdn_dconv: 3,
        ple_conv_k: 2,
        ple_ngram: 2,
        vocab: 100,
        kv_type: Qwen4KvType::F16,
        has_mtp: 0,
        enable_thinking: 0,
        reserved: 0,
    };
    let kv_bytes = header.kv_tensor_bytes(n_pos).unwrap();
    let ring_el = header.indexer_ring_elements().unwrap();
    let conv_el = header.gdn_conv_elements().unwrap();
    let state_el = header.gdn_state_elements().unwrap();
    let pool_stride = 2u32;
    let n_pool = n_pos / pool_stride;
    let pooled_el = (n_pool as usize) * (header.idx_hd as usize);
    let tok_hist: Vec<i32> = (0..n_pos as i32).collect();
    let prefix_sha = compute_mhsp_prefix_token_sha256(&tok_hist);
    let env = HybridEnvelope::new_with_quant(
        HybridFamily::Qwen4,
        n_pos,
        tmax,
        [0x22u8; 32],
        [0x11u8; 32],
        [0x00u8; 32],
        prefix_sha,
        HybridRecurrentQuant::Int8Group32,
    );
    let qsa_layer = Qwen4LayerState {
        row: Qwen4LayerRow {
            layer_id: 0,
            layer_type: MHSP_LAYER_TYPE_QSA,
            presence: MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
            pool_stride,
            n_pool,
            reserved: 0,
        },
        k_bytes: Some(vec![0xAAu8; kv_bytes]),
        v_bytes: Some(vec![0xBBu8; kv_bytes]),
        indexer: Some(Qwen4IndexerState {
            ring: vec![0.125f32; ring_el],
            pooled_keys: vec![0.25f32; pooled_el],
        }),
        gdn: None,
    };
    let gdn_layer = Qwen4LayerState {
        row: Qwen4LayerRow {
            layer_id: 1,
            layer_type: MHSP_LAYER_TYPE_GDN,
            presence: MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV,
            pool_stride: 1,
            n_pool: n_pos,
            reserved: 0,
        },
        k_bytes: None,
        v_bytes: None,
        indexer: None,
        gdn: Some(Qwen4GdnState {
            conv_state: Some(vec![0.5f32; conv_el]),
            state: Some(vec![0.25f32; state_el]),
        }),
    };
    let ple_el = header.ple_conv_elements().unwrap();
    let nextn_el = header.nextn_elements().unwrap();
    let page = Qwen4StatePage {
        envelope: env,
        header,
        multimodal_ext: None,
        layers: vec![qsa_layer, gdn_layer],
        ple_conv: vec![0.0f32; ple_el],
        tok_hist,
        last_h_nextn: vec![0.0f32; nextn_el],
    };
    page.encode_with_quant(HybridRecurrentQuant::Int8Group32)
        .unwrap()
}

fn mem_input(id: i64, symbol: &str, content: &str) -> MemoryInput {
    MemoryInput {
        id,
        tenant_id: 1,
        repo_id: 1,
        state: "active".into(),
        memory_kind: "code_chunk".into(),
        origin_lineage_id: id,
        symbol_path: symbol.into(),
        content: content.into(),
        dense_vec: None,
        sparse_terms: encode_boosted_sparse_terms(content, 2.5),
        valid_from_ts: 1_000,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: 1_000,
        superseded_by: None,
        trust_ring: mindfall::store::MemoryTrustRing::UserAsserted,
    }
}

#[derive(Debug, Clone)]
struct OraclePage {
    page_ref: String,
    memory_id: i64,
    constituents: Vec<i64>,
    policy_generation: u64,
    revision_id: i64,
    valid_from_ts: i64,
}

fn oracle_select_best(pages: &[OraclePage], desired: &[i64]) -> String {
    let rank_map: HashMap<i64, usize> =
        desired.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let mut scored: Vec<_> = pages
        .iter()
        .filter_map(|p| {
            let mut seen = HashSet::new();
            let mut matched = 0usize;
            let mut weighted = 0u64;
            for &cid in &p.constituents {
                if seen.insert(cid) {
                    if let Some(&rank) = rank_map.get(&cid) {
                        matched += 1;
                        weighted += 1_000_000u64 / ((rank as u64) + 1);
                    }
                }
            }
            if matched == 0 {
                return None;
            }
            let unwanted = p.constituents.len().saturating_sub(matched);
            let ordered_prefix_len = p
                .constituents
                .iter()
                .zip(desired.iter())
                .take_while(|(a, b)| a == b)
                .count();
            let exact_ordered_match = !desired.is_empty()
                && p.constituents.as_slice() == desired
                && p.valid_from_ts == 1_000;
            let exact_prefix_match = !p.constituents.is_empty()
                && p.constituents.len() <= desired.len()
                && ordered_prefix_len == p.constituents.len();
            let primary_rank = rank_map.get(&p.memory_id).copied().unwrap_or(usize::MAX);
            Some((
                p,
                exact_ordered_match,
                weighted,
                matched,
                unwanted,
                exact_prefix_match,
                ordered_prefix_len,
                primary_rank,
            ))
        })
        .collect();
    scored.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| b.3.cmp(&a.3))
            .then_with(|| a.4.cmp(&b.4))
            .then_with(|| b.5.cmp(&a.5))
            .then_with(|| b.6.cmp(&a.6))
            .then_with(|| a.7.cmp(&b.7))
            .then_with(|| b.0.policy_generation.cmp(&a.0.policy_generation))
            .then_with(|| b.0.revision_id.cmp(&a.0.revision_id))
            .then_with(|| b.0.valid_from_ts.cmp(&a.0.valid_from_ts))
            .then_with(|| a.0.page_ref.cmp(&b.0.page_ref))
    });
    scored
        .first()
        .expect("oracle must find at least one candidate")
        .0
        .page_ref
        .clone()
}

#[allow(clippy::too_many_arguments)]
fn write_mkkv_page_fast(
    root: &Path,
    page_ref: &str,
    constituents: &[i64],
    policy_generation: u64,
    revision_id: i64,
    raw_bytes: &[u8],
    content_hash: &str,
    checksum: &str,
    blob: &[u8],
) {
    let manifest = MemoryPageManifest {
        memory_id: constituents[0],
        revision_id,
        parent_id: None,
        lineage_id: constituents[0],
        principal_scope: (1, 1),
        policy_generation,
        transaction_generation: 1,
        valid_from_ts: 1_000,
        valid_to_ts: VALID_OPEN_END,
        content_hash: content_hash.to_string(),
        source_byte_ranges: vec![(0, raw_bytes.len())],
        tokenizer_fingerprint: TOK_FP.into(),
        token_ids: Vec::new(),
        byte_token_map: Vec::new(),
        embedder_fingerprint: String::new(),
        representation_kind: "mongrel_kv".into(),
        model_fingerprint: MODEL_FP.into(),
        adapter_fingerprint: None,
        layer_set: MongrelKvScope::Fa5To23GlobalOnly.layer_ids().to_vec(),
        shape: vec![4, 2, 2],
        dtype: "mixed_v2".into(),
        quantization: "mixed_v2".into(),
        position_contract: "zero_based_v1".into(),
        payload_reference: page_ref.into(),
        checksum: checksum.to_string(),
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
        constituent_memory_ids: constituents.to_vec(),
        captured_token_origin: None,
        media_digest: None,
        mrope_delta: None,
        mrope_sec: None,
        next_image_idx: None,
        mmproj_fingerprint: None,
    };
    let json = serde_json::to_vec(&manifest).unwrap();
    fs::write(root.join(format!("{page_ref}.raw")), raw_bytes).unwrap();
    fs::write(root.join(format!("{page_ref}.lat")), blob).unwrap();
    fs::write(root.join(format!("{page_ref}.manifest.json")), json).unwrap();
}

fn run_search_verify(store: &MindfallStore, query: &str, expected_ids: &[i64]) -> Vec<i64> {
    let sparse = encode_query_sparse_terms(query, 2.5);
    let req = MindfallSearch {
        tenant_id: 1,
        repo_id: Some(1),
        as_of_ts: Some(2_000),
        symbol_prefix: None,
        use_fm_for_symbol_prefix: false,
        content_contains: None,
        dense_query: None,
        sparse_query: Some(sparse),
        bm25_query: Some(query.to_string()),
        minhash_members: None,
        rerank_exact_vector: false,
        rerank_metric: mongreldb_core::query::VectorMetric::Cosine,
        rerank_weight: 1.0,
        fusion_constant: 60,
        limit: 3,
        candidate_k: 64,
    };
    let cfg = RuntimeConfig::default();
    let weights = cfg.hybrid_search.resolve_weights(true, query, &[]).unwrap();
    let hits = store
        .search_with_records_weighted_at(&req, weights, None)
        .unwrap();
    let ids: Vec<i64> = hits.into_iter().map(|(r, _, _)| r.id).collect();
    assert_eq!(
        ids, expected_ids,
        "MindfallStore retrieval order mismatch for query '{query}'"
    );
    ids
}

fn run_bottleneck1_mkkv(work_root: &Path) -> Vec<HotKeyScalePoint> {
    eprintln!("[B1-MKKV] Setting up hot-key index benchmark (N up to 10,000)...");
    let b1_dir = work_root.join("b1_mkkv");
    let db_dir = b1_dir.join("db");
    let pages_dir = b1_dir.join("pages");
    fs::create_dir_all(&pages_dir).unwrap();

    let store = Arc::new(MindfallStore::create(&db_dir, 32).unwrap());
    let page_store = Arc::new(MemoryPageStore::open(&pages_dir).unwrap());
    let blob = make_mkkv_v2_blob(2);
    let raw_bytes = b"hot_key_benchmark_shared_payload_bytes".to_vec();
    let content_hash = sha256_bytes_hex(&raw_bytes);
    let checksum = compute_combined_checksum(&raw_bytes, Some(&blob));

    // Seed shared primary A, shared secondary B, and uncompiled novel Z_new / Y_new.
    let base_inputs = vec![
        mem_input(
            HOT_A_ID,
            "hotkey::a",
            "hotprimarya1 hotprimarya2 hotprimarya3",
        ),
        mem_input(
            HOT_B_ID,
            "hotkey::b",
            "hotsecondaryb1 hotsecondaryb2 fillerbeta",
        ),
        mem_input(
            NOVEL_Z_ID,
            "hotkey::z_new",
            "noveluncompiledzeta fillerz1 fillerz2",
        ),
        mem_input(
            NOVEL_Y_ID,
            "hotkey::y_new",
            "noveluncompiledypsilon fillery1 fillery2",
        ),
    ];
    store.insert_memory_batch(&base_inputs).unwrap();

    let sess = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget {
            max_bytes: 512 * 1024 * 1024,
            max_entries: 65_536,
        },
        64,
        1_000_000.0,
    )));
    let cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 2_000,
        default_query_limit: 3,
        kv_max_superpage_pages: 1,
        use_bm25: true,
        ..Default::default()
    };
    let mut rt = MindfallRuntime::new(
        Arc::clone(&store),
        RecordingKvBackend::new("OK"),
        None,
        cfg.clone(),
    )
    .with_kv_page_store(Some(Arc::clone(&page_store)))
    .with_kv_page_session(Some(Arc::clone(&sess)))
    .with_kv_expected_fingerprints(Some(TOK_FP.into()), Some(MODEL_FP.into()), None);

    let mut oracle_pages: Vec<OraclePage> = Vec::with_capacity(10_000);
    let mut published_count = 0usize;
    let mut abc_count = 0usize;
    let mut ade_count = 0usize;
    let mut results = Vec::new();

    for &target_n in B1_SCALES {
        // Incrementally insert memories & publish pages up to target_n.
        let mut mem_batch: Vec<MemoryInput> = Vec::new();
        while published_count < target_n {
            let idx = published_count;
            if idx == 0 || idx.is_multiple_of(2) {
                let k = abc_count;
                let c_id = 1_000 + k as i64;
                mem_batch.push(mem_input(
                    c_id,
                    &format!("hotkey::c_{k:05}"),
                    &format!("bundlecharlie{k:05} fillercharlie1 fillercharlie2"),
                ));
                let page_ref = format!("page_abc_{k:05}");
                let policy_gen = 1 + ((k * 37 + 13) % 17) as u64;
                let rev_id = 1_000 + (k % 5) as i64;
                let constituents = vec![HOT_A_ID, HOT_B_ID, c_id];
                write_mkkv_page_fast(
                    page_store.root(),
                    &page_ref,
                    &constituents,
                    policy_gen,
                    rev_id,
                    &raw_bytes,
                    &content_hash,
                    &checksum,
                    &blob,
                );
                oracle_pages.push(OraclePage {
                    page_ref,
                    memory_id: HOT_A_ID,
                    constituents,
                    policy_generation: policy_gen,
                    revision_id: rev_id,
                    valid_from_ts: 1_000,
                });
                abc_count += 1;
            } else {
                let k = ade_count;
                let d_id = 100_000 + (k as i64) * 2;
                let e_id = d_id + 1;
                mem_batch.push(mem_input(
                    d_id,
                    &format!("hotkey::d_{k:05}"),
                    &format!("diversedeltaa{k:05} diversedeltab{k:05} fillerdelta"),
                ));
                mem_batch.push(mem_input(
                    e_id,
                    &format!("hotkey::e_{k:05}"),
                    &format!("diverseecho{k:05} fillerecho1 fillerecho2"),
                ));
                let page_ref = format!("page_ade_{k:05}");
                let policy_gen = 1 + ((k * 29 + 7) % 17) as u64;
                let rev_id = 1_000 + (k % 5) as i64;
                let constituents = vec![HOT_A_ID, d_id, e_id];
                write_mkkv_page_fast(
                    page_store.root(),
                    &page_ref,
                    &constituents,
                    policy_gen,
                    rev_id,
                    &raw_bytes,
                    &content_hash,
                    &checksum,
                    &blob,
                );
                oracle_pages.push(OraclePage {
                    page_ref,
                    memory_id: HOT_A_ID,
                    constituents,
                    policy_generation: policy_gen,
                    revision_id: rev_id,
                    valid_from_ts: 1_000,
                });
                ade_count += 1;
            }
            published_count += 1;
            if mem_batch.len() >= 1_000 {
                store.insert_memory_batch(&mem_batch).unwrap();
                mem_batch.clear();
            }
        }
        if !mem_batch.is_empty() {
            store.insert_memory_batch(&mem_batch).unwrap();
        }
        let indexed = page_store.rebuild_page_catalog().unwrap();
        assert_eq!(indexed, target_n);
        let cat_bytes = fs::metadata(page_store.root().join(mindfall::PAGE_CATALOG_FILENAME))
            .map(|m| m.len())
            .unwrap_or(0);

        // Build query specs for this N:
        let target_abc_k = abc_count - 1;
        let target_c_id = 1_000 + target_abc_k as i64;
        let mut query_specs: Vec<(&str, String, Vec<i64>)> = vec![
            (
                "exact_abc",
                format!(
                    "hotprimarya1 hotprimarya2 hotprimarya3 hotsecondaryb1 hotsecondaryb2 bundlecharlie{target_abc_k:05}"
                ),
                vec![HOT_A_ID, HOT_B_ID, target_c_id],
            ),
            (
                "partial_ab_znew",
                "hotprimarya1 hotprimarya2 hotprimarya3 hotsecondaryb1 hotsecondaryb2 noveluncompiledzeta"
                    .to_string(),
                vec![HOT_A_ID, HOT_B_ID, NOVEL_Z_ID],
            ),
        ];
        if ade_count > 0 {
            let target_ade_k = ade_count - 1;
            let target_d_id = 100_000 + (target_ade_k as i64) * 2;
            let target_e_id = target_d_id + 1;
            query_specs.push((
                "exact_ade",
                format!(
                    "hotprimarya1 hotprimarya2 hotprimarya3 diversedeltaa{target_ade_k:05} diversedeltab{target_ade_k:05} diverseecho{target_ade_k:05}"
                ),
                vec![HOT_A_ID, target_d_id, target_e_id],
            ));
            query_specs.push((
                "partial_a_d_ynew",
                format!(
                    "hotprimarya1 hotprimarya2 hotprimarya3 diversedeltaa{target_ade_k:05} diversedeltab{target_ade_k:05} noveluncompiledypsilon"
                ),
                vec![HOT_A_ID, target_d_id, NOVEL_Y_ID],
            ));
        }

        let warmup = 2usize;
        let iters = if target_n >= 10_000 { 15usize } else { 25usize };
        let mut query_results = Vec::new();

        for (qtype, prompt, expected_desired) in query_specs {
            let verified_desired = run_search_verify(&store, &prompt, &expected_desired);
            let oracle_winner = oracle_select_best(&oracle_pages, &verified_desired);

            // Warmup runs (also warms prefix_index/session cache for winning page).
            for _ in 0..warmup {
                rt.backend_mut().reset(&format!("ANS_{qtype}"));
                let out = rt.run_turn(&prompt).unwrap();
                assert_eq!(out.execution_route, Some(ExecutionRoute::LatentKvInjection));
            }

            // Measure search-only latency.
            let sparse = encode_query_sparse_terms(&prompt, 2.5);
            let weights = cfg
                .hybrid_search
                .resolve_weights(true, &prompt, &[])
                .unwrap();
            let search_req = MindfallSearch {
                tenant_id: 1,
                repo_id: Some(1),
                as_of_ts: Some(2_000),
                symbol_prefix: None,
                use_fm_for_symbol_prefix: false,
                content_contains: None,
                dense_query: None,
                sparse_query: Some(sparse),
                bm25_query: Some(prompt.clone()),
                minhash_members: None,
                rerank_exact_vector: false,
                rerank_metric: mongreldb_core::query::VectorMetric::Cosine,
                rerank_weight: 1.0,
                fusion_constant: 60,
                limit: 3,
                candidate_k: 64,
            };
            let mut search_samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                let _ = store
                    .search_with_records_weighted_at(&search_req, weights, None)
                    .unwrap();
                search_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            }

            // Measure direct catalog candidate lookup latency & count.
            let mut cat_lookup_samples = Vec::with_capacity(iters);
            let mut catalog_cand_count = 0usize;
            for _ in 0..iters {
                let t0 = Instant::now();
                let cands = page_store
                    .candidate_mkkv_refs_for_memories(1, &verified_desired)
                    .unwrap();
                cat_lookup_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
                catalog_cand_count = cands.len();
            }

            // Measure isolated ranked cursor + top-1 manifest open/parse (pure resolver step
            // decoupled from MongrelDB BM25 retrieval jitter).
            let mut ranked_step_samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                let mut cursor = page_store
                    .open_mkkv_candidate_cursor(
                        1,
                        verified_desired.clone(),
                        None,
                        std::collections::HashSet::new(),
                    )
                    .unwrap();
                let batch = page_store
                    .next_ranked_mkkv_candidates(&mut cursor, 1)
                    .unwrap();
                assert_eq!(batch.len(), 1);
                let _manifest = page_store.try_read_manifest(&batch[0]).unwrap().unwrap();
                ranked_step_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            let ranked_step_stats = compute_latency_stats(&ranked_step_samples);

            // Measure full resolver (`run_turn`) latency & exact `PageStoreMetricsSnapshot`.
            page_store.reset_metrics();
            let mut resolver_samples = Vec::with_capacity(iters);
            let mut selected_refs: Vec<String> = Vec::with_capacity(iters);
            let mut last_route = String::new();
            let mut last_answer = String::new();
            for _ in 0..iters {
                rt.backend_mut().reset(&format!("ANS_{qtype}"));
                let before_inj = rt.backend().injected_refs.len();
                let t0 = Instant::now();
                let out = rt.run_turn(&prompt).unwrap();
                resolver_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
                assert_eq!(rt.backend().injected_refs.len(), before_inj + 1);
                selected_refs.push(rt.backend().injected_refs.last().unwrap().clone());
                last_route = format!("{:?}", out.execution_route);
                last_answer = out.final_answer;
            }
            let m = page_store.metrics_snapshot();
            let first_sel = selected_refs[0].clone();
            let all_same = selected_refs.iter().all(|r| r == &first_sel);
            let search_stats = compute_latency_stats(&search_samples);
            let resolver_stats = compute_latency_stats(&resolver_samples);
            let cat_stats = compute_latency_stats(&cat_lookup_samples);

            eprintln!(
                "  [B1-MKKV] N={target_n:>5} {qtype:<17} cand={catalog_cand_count:>5} exam/q={:>6.1} opens/q={:>7.1} rank_step_p50={:>7.4}ms p50={:>8.3}ms p95={:>8.3}ms sel={first_sel} match={}",
                m.catalog_candidates_examined as f64 / iters as f64,
                m.manifest_opens as f64 / iters as f64,
                ranked_step_stats.p50_ms,
                resolver_stats.p50_ms,
                resolver_stats.p95_ms,
                first_sel == oracle_winner
            );

            query_results.push(HotKeyQueryResult {
                query_type: qtype.to_string(),
                desired_memory_ids: verified_desired,
                oracle_expected_page_ref: oracle_winner.clone(),
                selected_page_ref: first_sel.clone(),
                exact_selection_match: first_sel == oracle_winner,
                all_iters_identical_page_ref: all_same,
                execution_route: last_route,
                answer: last_answer,
                catalog_candidate_refs_count: catalog_cand_count,
                catalog_candidates_examined_per_query: round4(
                    m.catalog_candidates_examined as f64 / iters as f64,
                ),
                manifest_opens_per_query: round4(m.manifest_opens as f64 / iters as f64),
                json_parses_per_query: round4(m.json_parses as f64 / iters as f64),
                dir_scans_per_query: round4(m.dir_scans as f64 / iters as f64),
                catalog_hits_per_query: round4(m.catalog_hits as f64 / iters as f64),
                resolver_overhead_p50_ms: round4(
                    (resolver_stats.p50_ms - search_stats.p50_ms).max(0.0),
                ),
                search_only: search_stats,
                resolver_total: resolver_stats,
                direct_catalog_lookup: cat_stats,
                ranked_resolver_step: Some(ranked_step_stats),
            });
        }

        results.push(HotKeyScalePoint {
            n_pages: target_n,
            n_abc_pages: abc_count,
            n_ade_pages: ade_count,
            catalog_file_bytes: cat_bytes,
            queries: query_results,
        });
    }
    results
}

fn run_bottleneck1_hybrid_exact(work_root: &Path) -> Vec<HybridHotKeyScalePoint> {
    eprintln!("[B1-Hybrid] Benchmarking production select_hybrid_page exact-bundle lookup (N up to 10,000)...");
    let dir = work_root.join("b1_hybrid");
    let pages_dir = dir.join("pages");
    let db_dir = dir.join("db");
    fs::create_dir_all(&pages_dir).unwrap();
    let page_store = Arc::new(MemoryPageStore::open(&pages_dir).unwrap());
    let db = Arc::new(MindfallStore::create(&db_dir, 16).unwrap());
    let lat_blob = make_valid_mhsp_v2_bytes(4, 4096);
    let env = HybridEnvelope::decode(&lat_blob).unwrap();
    let psha: String = env
        .prefix_token_sha256
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let raw_bytes = b"hybrid_composite_payload".to_vec();
    let content_hash = sha256_bytes_hex(&raw_bytes);
    let checksum = compute_combined_checksum(&raw_bytes, Some(&lat_blob));
    let sep = "\u{241f}MINDFALL-SPLIT\u{241f}";
    let sys_sha = sha256_bytes_hex(b"sys_hyb_bench");

    let contract_json = serde_json::json!({
        "family": "qwen4",
        "arch": "qwen4exp",
        "tripi_version": "1.16.2",
        "gguf_sha256": HYBRID_MODEL_FP_HEX,
        "tokenizer_sha256": HYBRID_TOK_FP_HEX,
        "renderer": "qwen4-builtin",
        "use_jinja": false,
        "enable_thinking": false,
        "reasoning_effort": null,
        "separator": sep,
        "model_fingerprint": HYBRID_MODEL_FP_HEX,
        "tokenizer_fingerprint": HYBRID_TOK_FP_HEX,
        "tripi_model_fp": HYBRID_MODEL_FP_HEX,
        "max_hybrid_page_bytes": 0,
        "renderer_digest": "renderer-digest-1",
        "user_content_verbatim": true,
        "add_special": false,
        "add_generation_prompt": true,
        "system_prompt": null,
        "stop": ["</mem_query>", "<|im_end|>"],
        "assistant_prefix_utf8": "<|im_start|>assistant\n",
        "assistant_prefix_sha256": "prefix-sha",
        "continuation_sha256": "continuation-sha",
        "prompt_matrix": [
            {"name": "user_thinking_off", "sha256": "a", "utf8_path": "/tmp/a.txt"},
            {"name": "assistant_prefill", "sha256": "b", "utf8_path": "/tmp/b.txt"}
        ]
    })
    .to_string();
    let contract = FamilyContract::from_json_str(&contract_json).unwrap();
    let rt = MindfallRuntime::new(
        db,
        RecordingKvBackend::new("HYB").with_family_contract(contract),
        None,
        RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 1_000,
            ..Default::default()
        },
    )
    .with_kv_page_store(Some(Arc::clone(&page_store)));

    let mut published = 0usize;
    let mut out = Vec::new();
    for &target_n in B1_SCALES {
        while published < target_n {
            let k = published;
            let page_ref = format!("hs_qwen4_{k:05}");
            let c_id = 1_000 + k as i64;
            let ordered_revs = vec![
                OrderedRevision {
                    memory_id: HOT_A_ID,
                    revision_id: HOT_A_ID,
                    lineage_id: HOT_A_ID,
                    content_hash: "ha".into(),
                    valid_from_ts: 1_000,
                    valid_to_ts: VALID_OPEN_END,
                    repo_id: 1,
                },
                OrderedRevision {
                    memory_id: HOT_B_ID,
                    revision_id: HOT_B_ID,
                    lineage_id: HOT_B_ID,
                    content_hash: "hb".into(),
                    valid_from_ts: 1_000,
                    valid_to_ts: VALID_OPEN_END,
                    repo_id: 1,
                },
                OrderedRevision {
                    memory_id: c_id,
                    revision_id: c_id,
                    lineage_id: c_id,
                    content_hash: format!("hc_{k:05}"),
                    valid_from_ts: 1_000,
                    valid_to_ts: VALID_OPEN_END,
                    repo_id: 1,
                },
            ];
            let manifest = MemoryPageManifest {
                memory_id: HOT_A_ID,
                revision_id: 1,
                parent_id: None,
                lineage_id: HOT_A_ID,
                principal_scope: (1, 1),
                policy_generation: 1 + (k % 7) as u64,
                transaction_generation: 1,
                valid_from_ts: 1_000,
                valid_to_ts: VALID_OPEN_END,
                content_hash: content_hash.clone(),
                source_byte_ranges: vec![(0, raw_bytes.len())],
                tokenizer_fingerprint: HYBRID_TOK_FP_HEX.into(),
                token_ids: Vec::new(),
                byte_token_map: Vec::new(),
                embedder_fingerprint: String::new(),
                representation_kind: "qwen4_hybrid_state".into(),
                model_fingerprint: HYBRID_MODEL_FP_HEX.into(),
                adapter_fingerprint: Some(HYBRID_ZERO_ADAPTER_HEX.into()),
                layer_set: vec![0, 1],
                shape: vec![2, 4, 64],
                dtype: "f16".into(),
                quantization: "qwen4_hybrid_state_v2".into(),
                position_contract: "zero_based_v1".into(),
                payload_reference: page_ref.clone(),
                checksum: checksum.clone(),
                manifest_hmac_hex: None,
                manifest_schema: Some(2),
                ordered_revisions: ordered_revs,
                prefix_token_sha256: Some(psha.clone()),
                n_pos: Some(4),
                tmax: Some(4096),
                enable_thinking: Some(false),
                separator: Some(sep.into()),
                family: Some("qwen4".into()),
                question_sha256: None,
                system_prompt_sha256: Some(sys_sha.clone()),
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
            fs::write(
                page_store.root().join(format!("{page_ref}.raw")),
                &raw_bytes,
            )
            .unwrap();
            fs::write(page_store.root().join(format!("{page_ref}.lat")), &lat_blob).unwrap();
            fs::write(
                page_store.root().join(format!("{page_ref}.manifest.json")),
                serde_json::to_vec(&manifest).unwrap(),
            )
            .unwrap();
            published += 1;
        }
        assert_eq!(page_store.rebuild_page_catalog().unwrap(), target_n);
        let target_k = target_n - 1;
        let expected_ref = format!("hs_qwen4_{target_k:05}");
        let target_c_id = 1_000 + target_k as i64;
        let packed = PackedHybridPrefix {
            packed_evidence: "hybrid".into(),
            ordered_revisions: vec![
                OrderedRevision {
                    memory_id: HOT_A_ID,
                    revision_id: HOT_A_ID,
                    lineage_id: HOT_A_ID,
                    content_hash: "ha".into(),
                    valid_from_ts: 1_000,
                    valid_to_ts: VALID_OPEN_END,
                    repo_id: 1,
                },
                OrderedRevision {
                    memory_id: HOT_B_ID,
                    revision_id: HOT_B_ID,
                    lineage_id: HOT_B_ID,
                    content_hash: "hb".into(),
                    valid_from_ts: 1_000,
                    valid_to_ts: VALID_OPEN_END,
                    repo_id: 1,
                },
                OrderedRevision {
                    memory_id: target_c_id,
                    revision_id: target_c_id,
                    lineage_id: target_c_id,
                    content_hash: format!("hc_{target_k:05}"),
                    valid_from_ts: 1_000,
                    valid_to_ts: VALID_OPEN_END,
                    repo_id: 1,
                },
            ],
            raw_bytes: raw_bytes.clone(),
            question: "q".into(),
            system_prompt: Some("sys_hyb_bench".into()),
            system_prompt_sha256: sys_sha.clone(),
            question_sha256: sha256_bytes_hex(b"q"),
            messages: Vec::new(),
            separator: sep.into(),
        };

        let iters = if target_n >= 10_000 { 5usize } else { 15usize };
        let mut samples = Vec::with_capacity(iters);
        page_store.reset_metrics();
        let mut last_cands = 0usize;
        let mut matched_ref = String::new();
        for _ in 0..iters {
            let t0 = Instant::now();
            let sel = rt
                .select_hybrid_page(HybridFamily::Qwen4, &packed, &page_store)
                .unwrap()
                .expect("hybrid exact match must succeed");
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            last_cands = sel.scan.candidates;
            matched_ref = sel.page_ref;
        }
        let m = page_store.metrics_snapshot();
        let stats = compute_latency_stats(&samples);
        eprintln!(
            "  [B1-Hybrid] N={target_n:>5} cands={last_cands:>5} opens/q={:>7.1} p50={:>8.3}ms matched={matched_ref}",
            m.manifest_opens as f64 / iters as f64,
            stats.p50_ms
        );
        out.push(HybridHotKeyScalePoint {
            n_pages: target_n,
            candidates_returned: last_cands,
            manifest_opens_per_scan: round4(m.manifest_opens as f64 / iters as f64),
            json_parses_per_scan: round4(m.json_parses as f64 / iters as f64),
            scan_and_match_latency: stats,
            exact_match: matched_ref == expected_ref,
            matched_page_ref: matched_ref,
        });
    }
    out
}

fn make_prefix_key_input(n: usize) -> MongrelKvPrefixKeyInput {
    MongrelKvPrefixKeyInput {
        tenant_id: 1,
        repo_id: 1,
        snapshot_epoch: 1,
        policy_generation: 1,
        ordered_revisions: vec![
            (HOT_A_ID, 1, "hash_shared_primary_a_000001".into()),
            (HOT_B_ID, 1, "hash_shared_secondary_b_0002".into()),
            (1_000 + n as i64, 1, format!("hash_leaf_c_{n:05}_rev1")),
        ],
        tokenizer_fingerprint: TOK_FP.into(),
        model_fingerprint: MODEL_FP.into(),
        adapter_fingerprint: None,
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int4Group32,
        position_contract: "zero_based_v1".into(),
        format_version: Some(mindfall::memory_page::MONGREL_KV_VERSION_V2),
        layer_quants: None,
        system_prompt_sha256: Some("aa".repeat(32)),
    }
}

fn find_wal_file_size(root: &Path) -> (Option<PathBuf>, u64) {
    // Check common delta journal filenames if present in AFTER.
    for candidate in [
        "_mindfall_prefix_kv_index.wal",
        "_mindfall_prefix_kv_index.wal.jsonl",
        "_mindfall_prefix_kv_index.delta.jsonl",
        "_mindfall_prefix_kv_index.jsonl",
    ] {
        let p = root.join(candidate);
        if p.is_file() {
            let sz = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            return (Some(p), sz);
        }
    }
    (None, 0)
}

fn probe_serialize_and_fsync(
    scratch_dir: &Path,
    checkpoint_path: &Path,
) -> (f64, f64, f64, f64, f64) {
    let Ok(bytes) = fs::read(checkpoint_path) else {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    };
    let parsed: serde_json::Value =
        serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
    let trials = 5usize;
    let mut ser_ms = Vec::with_capacity(trials);
    let mut write_ms = Vec::with_capacity(trials);
    let mut fsync_ms = Vec::with_capacity(trials);

    let probe_target = scratch_dir.join("probe_checkpoint.json");
    let probe_tmp = scratch_dir.join("probe_checkpoint.json.tmp");
    for _ in 0..trials {
        let t0 = Instant::now();
        let out = serde_json::to_vec(&parsed).unwrap();
        ser_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let tw = Instant::now();
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&probe_tmp)
            .unwrap();
        f.write_all(&out).unwrap();
        write_ms.push(tw.elapsed().as_secs_f64() * 1000.0);

        let tf = Instant::now();
        f.sync_all().unwrap();
        drop(f);
        fs::rename(&probe_tmp, &probe_target).unwrap();
        let dir_f = fs::File::open(scratch_dir).unwrap();
        dir_f.sync_all().unwrap();
        fsync_ms.push(tf.elapsed().as_secs_f64() * 1000.0);
    }

    // Probe a single ~420-byte delta record serialize + append + sync_data.
    let delta_sample = serde_json::json!({
        "op": "put",
        "disk_revision": 12345u64,
        "writer_id": 99u64,
        "writer_generation": 12345u64,
        "entry": {
            "prefix_key": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "page_ref": "page_w_09999",
            "tenant_id": 1,
            "repo_id": 1,
            "policy_generation": 1,
            "revisions": [[1, 1], [2, 1], [10999, 1]],
            "blob_bytes": 16384,
            "n_tokens": 512,
            "inserted_seq": 9999,
            "last_hit_seq": 9999,
            "hit_count": 0
        }
    });
    let mut delta_ser_ms = Vec::with_capacity(trials);
    let mut delta_fsync_ms = Vec::with_capacity(trials);
    let delta_path = scratch_dir.join("probe_delta.wal");
    let _ = fs::remove_file(&delta_path);
    for _ in 0..trials {
        let t0 = Instant::now();
        let mut line = serde_json::to_vec(&delta_sample).unwrap();
        line.push(b'\n');
        delta_ser_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let tf = Instant::now();
        let mut f = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&delta_path)
            .unwrap();
        f.write_all(&line).unwrap();
        f.sync_data().unwrap();
        delta_fsync_ms.push(tf.elapsed().as_secs_f64() * 1000.0);
    }

    (
        compute_latency_stats(&ser_ms).p50_ms,
        compute_latency_stats(&write_ms).p50_ms,
        compute_latency_stats(&fsync_ms).p50_ms,
        compute_latency_stats(&delta_ser_ms).p50_ms,
        compute_latency_stats(&delta_fsync_ms).p50_ms,
    )
}

fn run_bottleneck2_prefix_wal(work_root: &Path) -> Bottleneck2Report {
    eprintln!(
        "[B2-PrefixWAL] Benchmarking incremental PrefixKvCacheIndex persistence 1 -> 10,000..."
    );
    let b2_dir = work_root.join("b2_prefix_wal");
    let store_dir = b2_dir.join("pages");
    let scratch_dir = b2_dir.join("probe_scratch");
    fs::create_dir_all(&store_dir).unwrap();
    fs::create_dir_all(&scratch_dir).unwrap();

    let page_store = Arc::new(MemoryPageStore::open(&store_dir).unwrap());
    let mut idx = PrefixKvCacheIndex::new();
    let total_pubs = 10_000usize;
    let mut all_pub_ms = Vec::with_capacity(total_pubs);
    let mut snap_cap_ms = Vec::with_capacity(total_pubs);
    let mut milestones = Vec::new();
    let mut inserted_keys: Vec<(String, String)> = Vec::with_capacity(total_pubs);

    let mut cumulative_reported_bytes: u64 = 0;
    let mut excluded_probe_io = ProcIoSnapshot::default();
    let io_start = ProcIoSnapshot::read_self();
    let wall_start = Instant::now();
    let mut excluded_probe_duration = Duration::ZERO;

    let milestone_set: HashSet<usize> = B2_MILESTONES.iter().copied().collect();

    for n in 1..=total_pubs {
        let inp = make_prefix_key_input(n);
        let page_ref = format!("page_w_{n:05}");
        let key = idx
            .insert(&inp, page_ref.clone(), 16_384, 512, None)
            .unwrap();
        inserted_keys.push((key, page_ref));

        let ts = Instant::now();
        let snap = idx.snapshot_for_persist();
        snap_cap_ms.push(ts.elapsed().as_secs_f64() * 1000.0);

        let tp = Instant::now();
        let (_path, reported_bytes) =
            PrefixKvCacheIndex::save_snapshot_to_store(&snap, &page_store).unwrap();
        all_pub_ms.push(tp.elapsed().as_secs_f64() * 1000.0);
        cumulative_reported_bytes = cumulative_reported_bytes.saturating_add(reported_bytes as u64);

        if milestone_set.contains(&n) {
            let io_now = ProcIoSnapshot::read_self();
            let net_io = io_now.delta_since(&io_start).sub(&excluded_probe_io);
            let elapsed_net_ms = (wall_start.elapsed().saturating_sub(excluded_probe_duration))
                .as_secs_f64()
                * 1000.0;

            let ckpt_path = page_store.root().join(PREFIX_KV_INDEX_FILENAME);
            let ckpt_bytes = fs::metadata(&ckpt_path).map(|m| m.len()).unwrap_or(0);
            let (_wal_opt, wal_bytes) = find_wal_file_size(page_store.root());
            let total_index_bytes = ckpt_bytes.saturating_add(wal_bytes);
            let write_amp = if total_index_bytes > 0 {
                net_io.wchar as f64 / total_index_bytes as f64
            } else {
                0.0
            };

            let win_start = n.saturating_sub(20);
            let win_stats = compute_latency_stats(&all_pub_ms[win_start..n]);
            let snap_p50 = compute_latency_stats(&snap_cap_ms[win_start..n]).p50_ms;

            // Measure serialize/fsync breakdown cleanly outside cumulative I/O accounting.
            let probe_io_before = ProcIoSnapshot::read_self();
            let probe_t0 = Instant::now();
            let (p_ser, p_wr, p_fsync, p_dser, p_dfsync) =
                probe_serialize_and_fsync(&scratch_dir, &ckpt_path);
            excluded_probe_duration += probe_t0.elapsed();
            let probe_io_after = ProcIoSnapshot::read_self();
            excluded_probe_io.add_assign(&probe_io_after.delta_since(&probe_io_before));

            eprintln!(
                "  [B2-PrefixWAL] N={n:>5} cum_wchar={:>8.2} MiB idx_disk={:>6.2} MiB WA={:>8.1}x win_p50={:>7.3}ms ser={:>6.3}ms fsync={:>6.3}ms",
                net_io.wchar as f64 / (1024.0 * 1024.0),
                total_index_bytes as f64 / (1024.0 * 1024.0),
                write_amp,
                win_stats.p50_ms,
                p_ser,
                p_fsync,
            );

            milestones.push(PrefixWalMilestone {
                n_entries: n,
                cumulative_reported_bytes,
                cumulative_os_wchar_bytes: net_io.wchar,
                cumulative_os_write_bytes: net_io.write_bytes,
                cumulative_os_syscw: net_io.syscw,
                on_disk_checkpoint_bytes: ckpt_bytes,
                on_disk_wal_bytes: wal_bytes,
                on_disk_total_index_bytes: total_index_bytes,
                write_amplification_vs_index: round4(write_amp),
                window_publish_latency: win_stats,
                snapshot_capture_p50_ms: snap_p50,
                probe_checkpoint_serialize_ms: p_ser,
                probe_checkpoint_write_ms: p_wr,
                probe_checkpoint_fsync_ms: p_fsync,
                probe_delta_serialize_ms: p_dser,
                probe_delta_append_fsync_ms: p_dfsync,
                elapsed_cumulative_ms: round4(elapsed_net_ms),
            });
        }
    }

    let final_io = ProcIoSnapshot::read_self()
        .delta_since(&io_start)
        .sub(&excluded_probe_io);
    let total_wall_ms =
        (wall_start.elapsed().saturating_sub(excluded_probe_duration)).as_secs_f64() * 1000.0;
    let final_ckpt_bytes = fs::metadata(page_store.root().join(PREFIX_KV_INDEX_FILENAME))
        .map(|m| m.len())
        .unwrap_or(0);
    let (_final_wal_path, final_wal_bytes) = find_wal_file_size(page_store.root());
    let final_total_index_bytes = final_ckpt_bytes.saturating_add(final_wal_bytes);
    let final_wa = if final_total_index_bytes > 0 {
        final_io.wchar as f64 / final_total_index_bytes as f64
    } else {
        0.0
    };

    // Cold restart recovery + torn-tail / crash validation at 10,000 pages (BEFORE modifying
    // the 10,000-entry store with concurrent writes).
    let cold_recovery = run_cold_recovery_and_crash_checks(&b2_dir, &store_dir, &inserted_keys);

    // Sustained concurrent publication vs foreground query interference at N = 10,000.
    let concurrent_interference = run_concurrent_interference(&b2_dir, &store_dir, &inserted_keys);

    Bottleneck2Report {
        total_publications: total_pubs,
        total_wall_ms: round4(total_wall_ms),
        final_cumulative_reported_bytes: cumulative_reported_bytes,
        final_cumulative_os_wchar_bytes: final_io.wchar,
        final_cumulative_os_write_bytes: final_io.write_bytes,
        final_cumulative_os_syscw: final_io.syscw,
        final_on_disk_checkpoint_bytes: final_ckpt_bytes,
        final_on_disk_wal_bytes: final_wal_bytes,
        final_on_disk_total_index_bytes: final_total_index_bytes,
        final_write_amplification_ratio: round4(final_wa),
        all_publish_latency: compute_latency_stats(&all_pub_ms),
        milestones,
        concurrent_interference,
        cold_recovery,
    }
}

fn copy_dir_files(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let e = entry.unwrap();
        let p = e.path();
        if p.is_file() {
            fs::copy(&p, dst.join(e.file_name())).unwrap();
        }
    }
}

fn run_cold_recovery_and_crash_checks(
    b2_dir: &Path,
    store_dir: &Path,
    inserted_keys: &[(String, String)],
) -> ColdRecoveryReport {
    eprintln!("[B2-Recovery] Measuring cold restart load & crash recovery at N=10,000...");
    let trials = 5usize;
    let mut load_samples = Vec::with_capacity(trials);
    let mut recovered_entries = 0usize;
    let mut spot_passed = 0usize;
    let spot_indices: Vec<usize> = (0..100)
        .map(|i| (i * (inserted_keys.len() - 1)) / 99)
        .collect();

    for t in 0..trials {
        let cold_store = MemoryPageStore::open(store_dir).unwrap();
        let t0 = Instant::now();
        let loaded = PrefixKvCacheIndex::load_from_store(&cold_store).unwrap();
        load_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        recovered_entries = loaded.len();
        assert_eq!(recovered_entries, inserted_keys.len());
        if t == 0 {
            for &idx in &spot_indices {
                let (ref k, ref expected_ref) = inserted_keys[idx];
                if loaded.get_entry(k).map(|e| e.page_ref.as_str()) == Some(expected_ref.as_str()) {
                    spot_passed += 1;
                }
            }
        }
    }

    let ckpt_bytes = fs::metadata(store_dir.join(PREFIX_KV_INDEX_FILENAME))
        .map(|m| m.len())
        .unwrap_or(0);
    let (wal_path_opt, wal_bytes) = find_wal_file_size(store_dir);

    // Crash test 1: truncated/corrupt checkpoint file MUST fail closed.
    let corrupt_dir = b2_dir.join("crash_corrupt_ckpt");
    copy_dir_files(store_dir, &corrupt_dir);
    let corrupt_ckpt = corrupt_dir.join(PREFIX_KV_INDEX_FILENAME);
    let orig = fs::read(&corrupt_ckpt).unwrap();
    fs::write(&corrupt_ckpt, &orig[..orig.len().saturating_sub(37)]).unwrap();
    let corrupt_store = MemoryPageStore::open(&corrupt_dir).unwrap();
    let corrupt_checkpoint_fails_closed =
        PrefixKvCacheIndex::load_from_store(&corrupt_store).is_err();

    // Crash test 2: leftover `.tmp` from mid-write crash leaves all committed entries intact.
    let tmp_dir = b2_dir.join("crash_leftover_tmp");
    copy_dir_files(store_dir, &tmp_dir);
    fs::write(
        tmp_dir.join(format!("{PREFIX_KV_INDEX_FILENAME}.tmp")),
        b"{\"version\":1,\"truncated_tmp",
    )
    .unwrap();
    let tmp_store = MemoryPageStore::open(&tmp_dir).unwrap();
    let leftover_tmp_recovery_entries = PrefixKvCacheIndex::load_from_store(&tmp_store)
        .map(|i| i.len())
        .unwrap_or(0);

    // Crash test 3: simulated torn-tail WAL record + mid-file WAL corruption (applicable when WAL exists).
    let mut torn_tail_wal_tested = false;
    let mut torn_tail_wal_recovered_entries = 0usize;
    let mut mid_file_corrupt_wal_fails_closed = None;
    if let Some(ref wal_src) = wal_path_opt {
        torn_tail_wal_tested = true;
        let wal_name = wal_src.file_name().unwrap().to_os_string();

        // 3a: Torn tail (truncated final record with no newline) -> recover all 10,000 committed entries!
        let torn_dir = b2_dir.join("crash_torn_tail_wal");
        copy_dir_files(store_dir, &torn_dir);
        {
            let mut f = fs::OpenOptions::new()
                .append(true)
                .open(torn_dir.join(&wal_name))
                .unwrap();
            f.write_all(b"{\"op\":\"put\",\"disk_revision\":999999,\"entry\":{\"prefix_key\":\"half_written")
                .unwrap();
        }
        let torn_store = MemoryPageStore::open(&torn_dir).unwrap();
        torn_tail_wal_recovered_entries = PrefixKvCacheIndex::load_from_store(&torn_store)
            .map(|i| i.len())
            .unwrap_or(0);

        // 3b: Mid-file corruption (corrupted line followed by a valid newline-terminated line) -> fail closed!
        let mid_dir = b2_dir.join("crash_mid_corrupt_wal");
        copy_dir_files(store_dir, &mid_dir);
        let wal_bytes_raw = fs::read(mid_dir.join(&wal_name)).unwrap();
        let mut corrupted = Vec::new();
        corrupted.extend_from_slice(b"{\"corrupted_mid_record\":true}\n");
        corrupted.extend_from_slice(&wal_bytes_raw);
        fs::write(mid_dir.join(&wal_name), &corrupted).unwrap();
        let mid_store = MemoryPageStore::open(&mid_dir).unwrap();
        mid_file_corrupt_wal_fails_closed =
            Some(PrefixKvCacheIndex::load_from_store(&mid_store).is_err());
    }

    let load_stats = compute_latency_stats(&load_samples);
    eprintln!(
        "  [B2-Recovery] cold_load p50={:.3}ms entries={recovered_entries} spots={spot_passed}/{} corrupt_closed={corrupt_checkpoint_fails_closed} torn_wal={torn_tail_wal_tested}({torn_tail_wal_recovered_entries})",
        load_stats.p50_ms,
        spot_indices.len()
    );

    ColdRecoveryReport {
        n_entries: inserted_keys.len(),
        cold_load_latency: load_stats,
        recovered_entries,
        spot_checks_passed: spot_passed,
        spot_checks_total: spot_indices.len(),
        on_disk_checkpoint_bytes: ckpt_bytes,
        on_disk_wal_bytes: wal_bytes,
        corrupt_checkpoint_fails_closed,
        leftover_tmp_recovery_entries,
        torn_tail_wal_tested,
        torn_tail_wal_recovered_entries,
        mid_file_corrupt_wal_fails_closed,
    }
}

fn run_concurrent_interference(
    b2_dir: &Path,
    store_dir: &Path,
    inserted_keys: &[(String, String)],
) -> ConcurrentInterferenceReport {
    eprintln!("[B2-Concurrent] Measuring foreground query interference during sustained concurrent publication at N=10,000...");
    let conc_dir = b2_dir.join("concurrent_run");
    let conc_pages = conc_dir.join("pages");
    let conc_db = conc_dir.join("db");
    copy_dir_files(store_dir, &conc_pages);

    let page_store = Arc::new(MemoryPageStore::open(&conc_pages).unwrap());
    let store = Arc::new(MindfallStore::create(&conc_db, 32).unwrap());
    store
        .insert_memory(&mem_input(
            HOT_A_ID,
            "conc::a",
            "concurrentfgquerytoken concurrentfgquerytoken",
        ))
        .unwrap();
    let blob = make_mkkv_v2_blob(2);
    let raw_bytes = b"concurrent_fg_page_payload".to_vec();
    let content_hash = sha256_bytes_hex(&raw_bytes);
    let checksum = compute_combined_checksum(&raw_bytes, Some(&blob));
    write_mkkv_page_fast(
        page_store.root(),
        "page_fg_hot",
        &[HOT_A_ID],
        1,
        1_000,
        &raw_bytes,
        &content_hash,
        &checksum,
        &blob,
    );
    page_store.rebuild_page_catalog().unwrap();

    let sess = Arc::new(Mutex::new(
        MongrelKvPageSession::open_with_store(
            &page_store,
            WorkingSetBudget {
                max_bytes: 512 * 1024 * 1024,
                max_entries: 65_536,
            },
            64,
            1_000_000.0,
        )
        .unwrap(),
    ));
    let base_entries = sess.lock().unwrap().prefix_index.len();
    assert_eq!(base_entries, inserted_keys.len());

    let cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 2_000,
        default_query_limit: 1,
        kv_max_superpage_pages: 1,
        use_bm25: true,
        ..Default::default()
    };
    let mut rt = MindfallRuntime::new(
        Arc::clone(&store),
        RecordingKvBackend::new("FG_OK"),
        None,
        cfg,
    )
    .with_kv_page_store(Some(Arc::clone(&page_store)))
    .with_kv_page_session(Some(Arc::clone(&sess)))
    .with_kv_expected_fingerprints(Some(TOK_FP.into()), Some(MODEL_FP.into()), None);
    // Warmup foreground turn so catalog & session entry are warm.
    let w = rt.run_turn("concurrentfgquerytoken").unwrap();
    assert_eq!(w.execution_route, Some(ExecutionRoute::LatentKvInjection));
    page_store.reset_metrics();

    let stop = Arc::new(AtomicBool::new(false));
    let pub_done = Arc::new(AtomicU64::new(0));
    let pub_fail = Arc::new(AtomicU64::new(0));
    let pub_reported = Arc::new(AtomicU64::new(0));
    let pub_latencies = Arc::new(Mutex::new(Vec::<f64>::new()));

    let sess_pub = Arc::clone(&sess);
    let ps_pub = Arc::clone(&page_store);
    let stop_pub = Arc::clone(&stop);
    let done_pub = Arc::clone(&pub_done);
    let fail_pub = Arc::clone(&pub_fail);
    let rep_pub = Arc::clone(&pub_reported);
    let lat_pub = Arc::clone(&pub_latencies);

    let io_before = ProcIoSnapshot::read_self();
    let t_start = Instant::now();
    let target_duration = Duration::from_secs(2);

    let pub_thread = thread::spawn(move || {
        let mut seq = 20_000usize;
        while !stop_pub.load(Ordering::Acquire) {
            seq += 1;
            let inp = make_prefix_key_input(seq);
            let snap = {
                let mut guard = sess_pub.lock().unwrap();
                guard
                    .prefix_index
                    .insert(&inp, format!("page_conc_{seq}"), 16_384, 512, None)
                    .unwrap();
                guard.prefix_index.snapshot_for_persist()
            };
            let t0 = Instant::now();
            match PrefixKvCacheIndex::save_snapshot_to_store(&snap, &ps_pub) {
                Ok((_p, nb)) => {
                    lat_pub
                        .lock()
                        .unwrap()
                        .push(t0.elapsed().as_secs_f64() * 1000.0);
                    done_pub.fetch_add(1, Ordering::AcqRel);
                    rep_pub.fetch_add(nb as u64, Ordering::AcqRel);
                }
                Err(_) => {
                    fail_pub.fetch_add(1, Ordering::AcqRel);
                }
            }
        }
    });

    let probe_keys: Vec<String> = inserted_keys
        .iter()
        .step_by(97)
        .map(|(k, _)| k.clone())
        .collect();
    let mut lock_wait_ms = Vec::new();
    let mut lookup_ms = Vec::new();
    let mut fg_hits = 0u64;
    let mut turn_ms = Vec::new();
    let mut turn_count = 0u64;
    let mut step = 0usize;

    while t_start.elapsed() < target_duration || pub_done.load(Ordering::Acquire) < 25 {
        if t_start.elapsed() > Duration::from_secs(10) {
            break;
        }
        // Interleave fast session prefix lookups (measuring lock wait) and full run_turn queries.
        for _ in 0..5 {
            let key = &probe_keys[step % probe_keys.len()];
            step += 1;
            let tl0 = Instant::now();
            let mut guard = sess.lock().unwrap();
            let wait = tl0.elapsed().as_secs_f64() * 1000.0;
            let hit = guard.prefix_index.lookup_by_key(key, None).is_some();
            drop(guard);
            let total = tl0.elapsed().as_secs_f64() * 1000.0;
            lock_wait_ms.push(wait);
            lookup_ms.push(total);
            if hit {
                fg_hits += 1;
            }
        }
        rt.backend_mut().reset("FG_OK");
        let tt0 = Instant::now();
        let out = rt.run_turn("concurrentfgquerytoken").unwrap();
        turn_ms.push(tt0.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(out.execution_route, Some(ExecutionRoute::LatentKvInjection));
        turn_count += 1;
    }

    stop.store(true, Ordering::Release);
    pub_thread.join().unwrap();
    let dur_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let io_delta = ProcIoSnapshot::read_self().delta_since(&io_before);
    let m = page_store.metrics_snapshot();

    let pub_stats = compute_latency_stats(&pub_latencies.lock().unwrap());
    let wait_stats = compute_latency_stats(&lock_wait_ms);
    let lookup_stats = compute_latency_stats(&lookup_ms);
    let turn_stats = compute_latency_stats(&turn_ms);
    let completed = pub_done.load(Ordering::Acquire);

    eprintln!(
        "  [B2-Concurrent] pubs={completed} pub_p50={:.3}ms fg_lock_p99={:.4}ms fg_turn_p50={:.3}ms fg_turn_p99={:.3}ms wchar={:.2} MiB",
        pub_stats.p50_ms,
        wait_stats.p99_ms,
        turn_stats.p50_ms,
        turn_stats.p99_ms,
        io_delta.wchar as f64 / (1024.0 * 1024.0),
    );

    ConcurrentInterferenceReport {
        base_entries,
        duration_ms: round4(dur_ms),
        concurrent_publications_completed: completed,
        concurrent_publish_failures: pub_fail.load(Ordering::Acquire),
        concurrent_publish_latency: pub_stats,
        concurrent_os_wchar_bytes: io_delta.wchar,
        concurrent_reported_bytes: pub_reported.load(Ordering::Acquire),
        foreground_session_lock_wait: wait_stats,
        foreground_session_lookup: lookup_stats,
        foreground_lookup_hits: fg_hits,
        foreground_run_turn_latency: turn_stats,
        foreground_run_turn_count: turn_count,
        foreground_run_turn_manifest_opens_per_query: if turn_count > 0 {
            round4(m.manifest_opens as f64 / turn_count as f64)
        } else {
            0.0
        },
    }
}

fn git_info() -> (String, bool) {
    let sha = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into());
    let dirty = Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .map(|o| !o.stdout.is_empty())
        .unwrap_or(false);
    (sha, dirty)
}

fn verify_identical_outputs(before: &BenchReport, after: &BenchReport) {
    assert_eq!(
        before.bottleneck1_mkkv_hotkey.len(),
        after.bottleneck1_mkkv_hotkey.len(),
        "B1 scale point count mismatch"
    );
    let mut b1_checked = 0usize;
    for (bp, ap) in before
        .bottleneck1_mkkv_hotkey
        .iter()
        .zip(after.bottleneck1_mkkv_hotkey.iter())
    {
        assert_eq!(bp.n_pages, ap.n_pages);
        assert_eq!(bp.queries.len(), ap.queries.len());
        for (bq, aq) in bp.queries.iter().zip(ap.queries.iter()) {
            assert_eq!(bq.query_type, aq.query_type);
            assert_eq!(
                bq.desired_memory_ids, aq.desired_memory_ids,
                "desired_memory_ids mismatch at N={} {}",
                bp.n_pages, bq.query_type
            );
            assert_eq!(
                bq.selected_page_ref, aq.selected_page_ref,
                "selected_page_ref mismatch at N={} {}: before={} after={}",
                bp.n_pages, bq.query_type, bq.selected_page_ref, aq.selected_page_ref
            );
            assert_eq!(bq.execution_route, aq.execution_route);
            assert_eq!(bq.answer, aq.answer);
            assert!(
                aq.exact_selection_match,
                "after did not match oracle at N={} {}",
                bp.n_pages, bq.query_type
            );
            assert!(
                aq.all_iters_identical_page_ref,
                "after had non-deterministic page selection across iterations at N={} {}",
                bp.n_pages, bq.query_type
            );
            b1_checked += 1;
        }
    }
    assert_eq!(
        before.bottleneck1_hybrid_exact.len(),
        after.bottleneck1_hybrid_exact.len()
    );
    for (bh, ah) in before
        .bottleneck1_hybrid_exact
        .iter()
        .zip(after.bottleneck1_hybrid_exact.iter())
    {
        assert_eq!(bh.n_pages, ah.n_pages);
        assert_eq!(bh.matched_page_ref, ah.matched_page_ref);
        assert!(ah.exact_match);
    }
    let after_rec = &after.bottleneck2_prefix_index_wal.cold_recovery;
    assert_eq!(
        before
            .bottleneck2_prefix_index_wal
            .cold_recovery
            .recovered_entries,
        after_rec.recovered_entries
    );
    assert_eq!(after_rec.spot_checks_passed, after_rec.spot_checks_total);
    assert!(
        after_rec.corrupt_checkpoint_fails_closed,
        "after corrupt checkpoint must fail closed"
    );
    assert_eq!(
        after_rec.leftover_tmp_recovery_entries, after_rec.n_entries,
        "after leftover .tmp recovery must preserve all entries"
    );
    if after_rec.on_disk_wal_bytes > 0 {
        assert!(
            after_rec.torn_tail_wal_tested,
            "after WAL torn-tail crash recovery must be exercised"
        );
        assert_eq!(
            after_rec.torn_tail_wal_recovered_entries, after_rec.n_entries,
            "after torn-tail WAL recovery must preserve all entries"
        );
        assert_eq!(
            after_rec.mid_file_corrupt_wal_fails_closed,
            Some(true),
            "after mid-file corrupt WAL must fail closed"
        );
    }
    eprintln!(
        "[COMPARE] 100% IDENTICAL outputs verified across {b1_checked} MKKV hot-key cases, {} hybrid exact cases, and {} recovered prefix index entries!",
        after.bottleneck1_hybrid_exact.len(),
        after_rec.recovered_entries
    );
}

fn verify_after_invariants(report: &BenchReport) {
    for pt in &report.bottleneck1_mkkv_hotkey {
        for q in &pt.queries {
            assert!(
                q.exact_selection_match,
                "--phase after failed exact_selection_match at N={} {}: selected={} expected={}",
                pt.n_pages, q.query_type, q.selected_page_ref, q.oracle_expected_page_ref
            );
            assert!(
                q.all_iters_identical_page_ref,
                "--phase after had non-deterministic page selection at N={} {}",
                pt.n_pages, q.query_type
            );
        }
    }
    for h in &report.bottleneck1_hybrid_exact {
        assert!(
            h.exact_match,
            "--phase after failed hybrid exact_match at N={}: matched={}",
            h.n_pages, h.matched_page_ref
        );
    }
    let rec = &report.bottleneck2_prefix_index_wal.cold_recovery;
    assert_eq!(rec.recovered_entries, rec.n_entries);
    assert_eq!(rec.spot_checks_passed, rec.spot_checks_total);
    assert!(rec.corrupt_checkpoint_fails_closed);
    assert_eq!(rec.leftover_tmp_recovery_entries, rec.n_entries);
    if rec.on_disk_wal_bytes > 0 {
        assert!(rec.torn_tail_wal_tested);
        assert_eq!(rec.torn_tail_wal_recovered_entries, rec.n_entries);
        assert_eq!(rec.mid_file_corrupt_wal_fails_closed, Some(true));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut output_path: Option<PathBuf> = None;
    let mut phase = "before".to_string();
    let mut compare_before: Option<PathBuf> = None;
    let mut work_dir_opt: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--output" => {
                i += 1;
                output_path = Some(PathBuf::from(&args[i]));
            }
            "--phase" => {
                i += 1;
                phase = args[i].clone();
            }
            "--compare-before" => {
                i += 1;
                compare_before = Some(PathBuf::from(&args[i]));
            }
            "--work-dir" => {
                i += 1;
                work_dir_opt = Some(PathBuf::from(&args[i]));
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let tmp_guard = if work_dir_opt.is_none() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = PathBuf::from(format!(
            "/var/tmp/caelum_followup_bench_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        Some(TempDirGuard(dir))
    } else {
        None
    };
    let work_root = work_dir_opt.unwrap_or_else(|| tmp_guard.as_ref().unwrap().0.clone());
    fs::create_dir_all(&work_root).unwrap();

    let (git_commit, git_dirty) = git_info();
    eprintln!(
        "=== Caelum Follow-Up Bench (phase={phase}, commit={git_commit}, work_root={}) ===",
        work_root.display()
    );

    let b1_mkkv = run_bottleneck1_mkkv(&work_root);
    let b1_hybrid = run_bottleneck1_hybrid_exact(&work_root);
    let b2 = run_bottleneck2_prefix_wal(&work_root);

    let report = BenchReport {
        phase,
        git_commit,
        git_dirty,
        filesystem_root: work_root.display().to_string(),
        bottleneck1_mkkv_hotkey: b1_mkkv,
        bottleneck1_hybrid_exact: b1_hybrid,
        bottleneck2_prefix_index_wal: b2,
    };

    if report.phase == "after" {
        verify_after_invariants(&report);
    }

    if let Some(ref before_path) = compare_before {
        let before_bytes = fs::read(before_path).expect("read before.json");
        let before_report: BenchReport =
            serde_json::from_slice(&before_bytes).expect("parse before.json");
        verify_identical_outputs(&before_report, &report);
    }

    let json = serde_json::to_string_pretty(&report).unwrap();
    if let Some(ref out) = output_path {
        if let Some(parent) = out.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(out, &json).unwrap();
        eprintln!("Wrote benchmark report to {}", out.display());
    } else {
        println!("{json}");
    }
}
