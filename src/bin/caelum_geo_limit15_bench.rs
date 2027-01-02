//! Caelum Follow-Up #2 Profiler & Benchmark Harness:
//! - Part 1: Geometric Checkpoint Compaction Scaling (`1 -> 50,000` incremental durable
//!   publications, OS `/proc/self/io` `wchar`/`write_bytes` + file-level WAL/checkpoint byte
//!   breakdown + WA ratio + worst-case cold restart replay latency right before compaction
//!   triggers + near-cap 64 MiB overwrite audit).
//! - Part 2: Hardcoded `limit: 15` Boundary Sweep (`1-indexed ranks 14, 15, 16, 17`) across
//!   MKKV automatic resolution, Hybrid MHSP (Qwen4), and Hybrid CHSP (Cascade), plus large-chunk
//!   `MAX_HYBRID_PAGE_BYTES = 256 MiB` safety test reproducing the `db_4m.db` live catch.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use mindfall::cascade_state_page::{
    CascadeAttnLayer, CascadeHeader, CascadeKvType, CascadeMambaLayer, CascadeStatePage,
    CHSP_FIXED_HEADER_BYTES,
};
use mindfall::hybrid_state_page::{
    HybridEnvelope, HybridFamily, HybridRecurrentQuant, HYBRID_ENVELOPE_BYTES,
    HYBRID_FINGERPRINT_BYTES, MAX_HYBRID_PAGE_BYTES,
};
use mindfall::kv_economics::{BoltKvGeometry, MongrelKvScope};
use mindfall::memory_page::{
    compute_combined_checksum, encode_mongrel_kv_blob_v2, quantize_tensor_to_mongrel_kv,
    sha256_bytes_hex, KvQuantKind, MemoryPageManifest, MemoryPageStore, MongrelKvChunkSpan,
    MongrelKvLayerBlob, MongrelKvPageBlob, MongrelKvPageSession, MongrelKvPrefixKeyInput,
    PagePayload, PrefixKvCacheIndex, PreparedKvPage, MAX_PREFIX_INDEX_BYTES,
    PREFIX_KV_INDEX_FILENAME,
};
use mindfall::model_family::FamilyContract;
use mindfall::protocol::estimate_model_tokens;
use mindfall::qwen4_state_page::{
    compute_mhsp_prefix_token_sha256, estimate_mhsp_budget_geometry, estimate_mhsp_page_sizes,
    Qwen4GdnState, Qwen4Header, Qwen4IndexerState, Qwen4KvType, Qwen4LayerRow, Qwen4LayerState,
    Qwen4StatePage, MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_QSA, MHSP_PRESENCE_CONV,
    MHSP_PRESENCE_GDN, MHSP_PRESENCE_INDEXER, MHSP_PRESENCE_KV,
};
use mindfall::runtime::{
    pack_ordered_hybrid_prefix, pack_ordered_hybrid_prefix_with_options, CapturedHybridPage,
    HybridCaptureOutcome, HybridCaptureRequest, HybridLoadOutcome, LlamaBackend, LlamaToken,
    MindfallRuntime, RuntimeConfig,
};
use mindfall::schema::VALID_OPEN_END;
use mindfall::store::{MemoryInput, MemoryTrustRing, MindfallSearch, MindfallStore};
use mindfall::tokenizer::encode_boosted_sparse_terms;
use mindfall::working_set::WorkingSetBudget;
use mongreldb_core::query::VectorMetric;
use mongreldb_core::{
    EmbeddingError, EmbeddingNormalization, EmbeddingProvider, EmbeddingRequest, EmbeddingResponse,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

const PART1_MILESTONES: &[usize] = &[100, 1_000, 5_000, 10_000, 25_000, 50_000];
const PART1_TOTAL_PUBS: usize = 50_000;
const PART2_RANKS: &[usize] = &[14, 15, 16, 17];

const TOK_FP: &str = "tok_fp_caelum_geo_limit15_v1";
const MODEL_FP: &str = "model_fp_caelum_geo_limit15_v1";
const HYBRID_TOK_FP_HEX: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const HYBRID_MODEL_FP_HEX: &str =
    "2222222222222222222222222222222222222222222222222222222222222222";
const HYBRID_SEP: &str = "\n---MINDFALL_HYBRID_SEP---\n";
const NEEDLE_ANSWER_CODE: &str = "NEEDLE_CODE_9472_OMEGA";
const BOUNDARY_QUERY: &str = "albatross calibration protocol verification";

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

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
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

#[derive(Debug, Clone, Default)]
struct IndexDiskInventory {
    ckpt_bytes: u64,
    wal_bytes: u64,
    wal_file_count: usize,
    segment_bytes: u64,
    segment_file_count: usize,
    ckpt_file_count: usize,
    total_bytes: u64,
    ckpt_ino: u64,
}

fn inspect_prefix_index_files(root: &Path) -> IndexDiskInventory {
    let mut inv = IndexDiskInventory::default();
    let Ok(rd) = fs::read_dir(root) else {
        return inv;
    };
    for entry in rd.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with("_mindfall_prefix_kv_index") || name.ends_with(".tmp") {
            continue;
        }
        let Ok(md) = entry.metadata() else {
            continue;
        };
        if !md.is_file() {
            continue;
        }
        let len = md.len();
        inv.total_bytes = inv.total_bytes.saturating_add(len);
        if name == PREFIX_KV_INDEX_FILENAME {
            inv.ckpt_bytes = inv.ckpt_bytes.saturating_add(len);
            inv.ckpt_file_count += 1;
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt as _;
                inv.ckpt_ino = md.ino();
            }
        } else if name.contains(".seg") || name.contains("shard") || name.contains("chunk") {
            inv.segment_bytes = inv.segment_bytes.saturating_add(len);
            inv.segment_file_count += 1;
        } else if name.contains(".wal") || name.ends_with(".jsonl") {
            inv.wal_bytes = inv.wal_bytes.saturating_add(len);
            inv.wal_file_count += 1;
        } else {
            inv.ckpt_bytes = inv.ckpt_bytes.saturating_add(len);
            inv.ckpt_file_count += 1;
        }
    }
    inv
}

fn copy_prefix_index_files(src: &Path, dst: &Path, include_wal: bool) {
    let _ = fs::remove_dir_all(dst);
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap().flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with("_mindfall_prefix_kv_index") || name.ends_with(".tmp") {
            continue;
        }
        if !include_wal && (name.contains(".wal") || name.ends_with(".jsonl")) {
            continue;
        }
        let p = entry.path();
        if p.is_file() {
            fs::copy(&p, dst.join(&name)).unwrap();
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ColdLoadMeasurement {
    n_entries: usize,
    ckpt_bytes: u64,
    wal_bytes: u64,
    wal_file_count: usize,
    segment_bytes: u64,
    segment_file_count: usize,
    total_index_bytes: u64,
    wal_line_count: usize,
    cold_load_latency: LatencyStats,
    ckpt_only_load_p50_ms: f64,
    wal_replay_est_p50_ms: f64,
    recovered_entries: usize,
    spot_checks_passed: usize,
    spot_checks_total: usize,
}

fn count_wal_lines(root: &Path) -> usize {
    let mut lines = 0usize;
    let Ok(rd) = fs::read_dir(root) else {
        return 0;
    };
    for entry in rd.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with("_mindfall_prefix_kv_index") || name.ends_with(".tmp") {
            continue;
        }
        if name.contains(".wal") || name.ends_with(".jsonl") {
            if let Ok(bytes) = fs::read(entry.path()) {
                lines += bytes.iter().filter(|&&b| b == b'\n').count();
            }
        }
    }
    lines
}

fn measure_cold_load_snapshot(
    snap_dir: &Path,
    ckpt_only_dir: &Path,
    expected_entries: usize,
    inserted_keys: &[(String, String)],
    trials: usize,
) -> ColdLoadMeasurement {
    let inv = inspect_prefix_index_files(snap_dir);
    let wal_lines = count_wal_lines(snap_dir);
    let mut samples = Vec::with_capacity(trials);
    let mut recovered = 0usize;
    let mut spot_passed = 0usize;
    let spot_total = expected_entries.min(50);
    let spot_indices: Vec<usize> = if spot_total == 0 {
        Vec::new()
    } else if spot_total == 1 {
        vec![0]
    } else {
        (0..spot_total)
            .map(|i| (i * (expected_entries - 1)) / (spot_total - 1))
            .collect()
    };

    for t in 0..trials {
        let cold_store = MemoryPageStore::open(snap_dir).unwrap();
        let t0 = Instant::now();
        let loaded = PrefixKvCacheIndex::load_from_store(&cold_store).unwrap();
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        recovered = loaded.len();
        assert_eq!(
            recovered, expected_entries,
            "cold load recovered {recovered} != expected {expected_entries}"
        );
        if t == 0 {
            for &idx in &spot_indices {
                let (ref k, ref expected_ref) = inserted_keys[idx];
                if loaded.get_entry(k).map(|e| e.page_ref.as_str()) == Some(expected_ref.as_str()) {
                    spot_passed += 1;
                }
            }
        }
    }

    let mut ckpt_samples = Vec::with_capacity(trials);
    if ckpt_only_dir.join(PREFIX_KV_INDEX_FILENAME).is_file() {
        for _ in 0..trials {
            let cs = MemoryPageStore::open(ckpt_only_dir).unwrap();
            let t0 = Instant::now();
            let _ = PrefixKvCacheIndex::load_from_store(&cs).unwrap();
            ckpt_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
    }
    let full_stats = compute_latency_stats(&samples);
    let ckpt_p50 = compute_latency_stats(&ckpt_samples).p50_ms;
    let wal_est = (full_stats.p50_ms - ckpt_p50).max(0.0);

    ColdLoadMeasurement {
        n_entries: expected_entries,
        ckpt_bytes: inv.ckpt_bytes,
        wal_bytes: inv.wal_bytes,
        wal_file_count: inv.wal_file_count,
        segment_bytes: inv.segment_bytes,
        segment_file_count: inv.segment_file_count,
        total_index_bytes: inv.total_bytes,
        wal_line_count: wal_lines,
        cold_load_latency: full_stats,
        ckpt_only_load_p50_ms: round4(ckpt_p50),
        wal_replay_est_p50_ms: round4(wal_est),
        recovered_entries: recovered,
        spot_checks_passed: spot_passed,
        spot_checks_total: spot_total,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CompactionEvent {
    n_entries: usize,
    pre_ckpt_bytes: u64,
    pre_wal_bytes: u64,
    pre_segment_bytes: u64,
    post_ckpt_bytes: u64,
    post_wal_bytes: u64,
    post_segment_bytes: u64,
    pause_ms: f64,
    pre_compact_cold_load: Option<ColdLoadMeasurement>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Part1Milestone {
    n_entries: usize,
    cumulative_os_wchar_bytes: u64,
    cumulative_os_write_bytes: u64,
    cumulative_os_syscw: u64,
    cumulative_wal_bytes_written: u64,
    cumulative_checkpoint_bytes_written: u64,
    cumulative_segment_bytes_written: u64,
    compaction_count: usize,
    on_disk_checkpoint_bytes: u64,
    on_disk_wal_bytes: u64,
    on_disk_segment_bytes: u64,
    on_disk_total_index_bytes: u64,
    wa_total_wchar_vs_final_index: f64,
    wa_file_bytes_vs_final_index: f64,
    window_publish_latency: LatencyStats,
    max_compaction_pause_ms: f64,
    elapsed_cumulative_ms: f64,
    milestone_cold_load: ColdLoadMeasurement,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct NearCeilingProbeReport {
    base_entries: usize,
    base_ckpt_bytes: u64,
    updates_published: usize,
    compactions_triggered: usize,
    cumulative_os_wchar_bytes: u64,
    cumulative_wal_bytes_written: u64,
    cumulative_checkpoint_bytes_written: u64,
    final_on_disk_bytes: u64,
    bytes_written_per_update: f64,
    publish_latency: LatencyStats,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Part1Report {
    total_publications: usize,
    total_wall_ms: f64,
    final_cumulative_os_wchar_bytes: u64,
    final_cumulative_os_write_bytes: u64,
    final_cumulative_os_syscw: u64,
    final_cumulative_wal_bytes_written: u64,
    final_cumulative_checkpoint_bytes_written: u64,
    final_cumulative_segment_bytes_written: u64,
    final_compaction_count: usize,
    final_on_disk_checkpoint_bytes: u64,
    final_on_disk_wal_bytes: u64,
    final_on_disk_segment_bytes: u64,
    final_on_disk_total_index_bytes: u64,
    final_wa_total_wchar_vs_final_index: f64,
    final_wa_file_bytes_vs_final_index: f64,
    all_publish_latency: LatencyStats,
    max_compaction_pause_ms: f64,
    worst_case_pre_compact_cold_load_p50_ms: f64,
    milestones: Vec<Part1Milestone>,
    compaction_events: Vec<CompactionEvent>,
    near_ceiling_probe: NearCeilingProbeReport,
}

fn make_prefix_key_input(n: usize) -> MongrelKvPrefixKeyInput {
    MongrelKvPrefixKeyInput {
        tenant_id: 1,
        repo_id: 1,
        snapshot_epoch: 1,
        policy_generation: 1,
        ordered_revisions: vec![
            (1, 1, "hash_shared_primary_a_000001".into()),
            (2, 1, "hash_shared_secondary_b_0002".into()),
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

fn run_near_ceiling_probe(work_root: &Path) -> NearCeilingProbeReport {
    eprintln!("[Part1B-NearCeiling] Testing 100 incremental updates near MAX_PREFIX_INDEX_BYTES (64 MiB)...");
    let dir = work_root.join("part1b_near_ceiling");
    let store_dir = dir.join("pages");
    fs::create_dir_all(&store_dir).unwrap();
    let page_store = MemoryPageStore::open(&store_dir).unwrap();

    // Build a single base checkpoint near 62.5 MiB (~97.7% of MAX_PREFIX_INDEX_BYTES = 64 MiB)
    // using realistic 16-revision entries (~520 B each -> ~122k entries would take time to build
    // incrementally, so construct in-memory and persist once as the base checkpoint!).
    let mut idx = PrefixKvCacheIndex::new();
    let long_revs: Vec<(i64, i64, String)> = (1..=32)
        .map(|j| (j as i64, 1, format!("rev_hash_{j:03}")))
        .collect();
    // Target ~62.5 MiB checkpoint (~730 B per entry -> ~89,000 entries; stop right at ~62.5 MiB).
    let target_entries = 85_000usize;
    for n in 1..=target_entries {
        let mut revs = long_revs.clone();
        revs[0].0 = 100_000 + n as i64;
        let inp = MongrelKvPrefixKeyInput {
            tenant_id: 1,
            repo_id: 1,
            snapshot_epoch: 1,
            policy_generation: 1,
            ordered_revisions: revs,
            tokenizer_fingerprint: TOK_FP.into(),
            model_fingerprint: MODEL_FP.into(),
            adapter_fingerprint: None,
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: KvQuantKind::Int4Group32,
            position_contract: "zero_based_v1".into(),
            format_version: Some(mindfall::memory_page::MONGREL_KV_VERSION_V2),
            layer_quants: None,
            system_prompt_sha256: Some("bb".repeat(32)),
        };
        let _ = idx
            .insert(&inp, format!("page_nc_{n:06}"), 16_384, 512, None)
            .unwrap();
    }
    let base_snap = idx.snapshot_for_persist();
    let (_p, base_len) =
        PrefixKvCacheIndex::save_snapshot_to_store(&base_snap, &page_store).unwrap();
    assert!(
        base_len < MAX_PREFIX_INDEX_BYTES,
        "base_len {base_len} must be < MAX_PREFIX_INDEX_BYTES"
    );
    let base_inv = inspect_prefix_index_files(page_store.root());
    eprintln!(
        "  [Part1B] Base checkpoint: {} entries, {:.2} MiB (headroom to 64 MiB: {:.2} MiB)",
        idx.len(),
        base_inv.ckpt_bytes as f64 / (1024.0 * 1024.0),
        (MAX_PREFIX_INDEX_BYTES as u64).saturating_sub(base_inv.ckpt_bytes) as f64
            / (1024.0 * 1024.0)
    );

    // Now perform 250 in-place updates (updating existing keys -> net index size stays constant,
    // well below 64 MiB, but WAL grows by ~220 KiB and crosses `ckpt + wal > 64 MiB` if unchecked!).
    // Wait: adjust target if headroom > 1 MiB by topping up entries until headroom is ~128 KiB!
    let mut extra_n = target_entries;
    loop {
        let cur = inspect_prefix_index_files(page_store.root()).ckpt_bytes as usize;
        let headroom = MAX_PREFIX_INDEX_BYTES.saturating_sub(cur);
        if headroom <= 192 * 1024 {
            break;
        }
        let est_per_entry = (cur / idx.len().max(1)).max(500);
        let add_count = ((headroom - 128 * 1024) / est_per_entry).clamp(1, 5_000);
        for _ in 0..add_count {
            extra_n += 1;
            let mut revs = long_revs.clone();
            revs[0].0 = 100_000 + extra_n as i64;
            let inp = MongrelKvPrefixKeyInput {
                tenant_id: 1,
                repo_id: 1,
                snapshot_epoch: 1,
                policy_generation: 1,
                ordered_revisions: revs,
                tokenizer_fingerprint: TOK_FP.into(),
                model_fingerprint: MODEL_FP.into(),
                adapter_fingerprint: None,
                scope: MongrelKvScope::Fa5To23GlobalOnly,
                quant: KvQuantKind::Int4Group32,
                position_contract: "zero_based_v1".into(),
                format_version: Some(mindfall::memory_page::MONGREL_KV_VERSION_V2),
                layer_quants: None,
                system_prompt_sha256: Some("bb".repeat(32)),
            };
            let _ = idx
                .insert(&inp, format!("page_nc_{extra_n:06}"), 16_384, 512, None)
                .unwrap();
        }
        let s = idx.snapshot_for_persist();
        let _ = PrefixKvCacheIndex::save_snapshot_to_store(&s, &page_store).unwrap();
    }

    let base_inv = inspect_prefix_index_files(page_store.root());
    eprintln!(
        "  [Part1B] Tuned near-ceiling base: {} entries, {:.2} MiB (headroom: {:.1} KiB)",
        idx.len(),
        base_inv.ckpt_bytes as f64 / (1024.0 * 1024.0),
        (MAX_PREFIX_INDEX_BYTES as u64).saturating_sub(base_inv.ckpt_bytes) as f64 / 1024.0
    );

    // Measure 500 in-place updates of existing keys (index stays ~63.88 MiB < 64 MiB).
    let updates = 500usize;
    let mut pub_ms = Vec::with_capacity(updates);
    let mut compactions = 0usize;
    let mut wal_written = 0u64;
    let mut ckpt_written = 0u64;
    let io_start = ProcIoSnapshot::read_self();
    let mut prev_inv = base_inv.clone();

    for u in 1..=updates {
        let k_idx = (u % 1_000) + 1;
        let mut revs = long_revs.clone();
        revs[0].0 = 100_000 + k_idx as i64;
        let inp = MongrelKvPrefixKeyInput {
            tenant_id: 1,
            repo_id: 1,
            snapshot_epoch: 1,
            policy_generation: 1,
            ordered_revisions: revs,
            tokenizer_fingerprint: TOK_FP.into(),
            model_fingerprint: MODEL_FP.into(),
            adapter_fingerprint: None,
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: KvQuantKind::Int4Group32,
            position_contract: "zero_based_v1".into(),
            format_version: Some(mindfall::memory_page::MONGREL_KV_VERSION_V2),
            layer_quants: None,
            system_prompt_sha256: Some("bb".repeat(32)),
        };
        let _ = idx
            .insert(&inp, format!("page_nc_{k_idx:06}"), 16_384, 512, None)
            .unwrap();
        let snap = idx.snapshot_for_persist();
        let t0 = Instant::now();
        let (_p, reported) =
            PrefixKvCacheIndex::save_snapshot_to_store(&snap, &page_store).unwrap();
        pub_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let cur_inv = inspect_prefix_index_files(page_store.root());
        let compacted = cur_inv.ckpt_ino != prev_inv.ckpt_ino
            || cur_inv.ckpt_bytes != prev_inv.ckpt_bytes
            || cur_inv.wal_bytes < prev_inv.wal_bytes;
        if compacted {
            compactions += 1;
            ckpt_written = ckpt_written.saturating_add(cur_inv.ckpt_bytes);
        } else {
            let delta = cur_inv
                .wal_bytes
                .saturating_sub(prev_inv.wal_bytes)
                .max(reported as u64);
            wal_written = wal_written.saturating_add(delta);
        }
        prev_inv = cur_inv;
    }

    let io_delta = ProcIoSnapshot::read_self().delta_since(&io_start);
    let final_inv = inspect_prefix_index_files(page_store.root());
    let stats = compute_latency_stats(&pub_ms);
    let per_update = io_delta.wchar as f64 / updates as f64;
    eprintln!(
        "  [Part1B] {updates} updates near 64 MiB: compactions={compactions} wchar={:.2} MiB ({:.1} KiB/upd) p50={:.3}ms max={:.3}ms",
        io_delta.wchar as f64 / (1024.0 * 1024.0),
        per_update / 1024.0,
        stats.p50_ms,
        stats.max_ms
    );

    NearCeilingProbeReport {
        base_entries: idx.len(),
        base_ckpt_bytes: base_inv.ckpt_bytes,
        updates_published: updates,
        compactions_triggered: compactions,
        cumulative_os_wchar_bytes: io_delta.wchar,
        cumulative_wal_bytes_written: wal_written,
        cumulative_checkpoint_bytes_written: ckpt_written,
        final_on_disk_bytes: final_inv.total_bytes,
        bytes_written_per_update: round4(per_update),
        publish_latency: stats,
    }
}

fn run_part1_geometric_scaling(work_root: &Path) -> Part1Report {
    eprintln!(
        "[Part1-GeoWAL] Benchmarking PrefixKvCacheIndex incremental persistence 1 -> 50,000..."
    );
    let p1_dir = work_root.join("part1_geo_wal");
    let store_dir = p1_dir.join("pages");
    let snap_dir = p1_dir.join("cold_snap");
    let ckpt_only_dir = p1_dir.join("cold_ckpt_only");
    let pre_compact_snap_dir = p1_dir.join("pre_compact_snap");
    let pre_compact_ckpt_dir = p1_dir.join("pre_compact_ckpt_only");
    fs::create_dir_all(&store_dir).unwrap();

    let page_store = MemoryPageStore::open(&store_dir).unwrap();
    let mut idx = PrefixKvCacheIndex::new();
    let mut all_pub_ms = Vec::with_capacity(PART1_TOTAL_PUBS);
    let mut inserted_keys: Vec<(String, String)> = Vec::with_capacity(PART1_TOTAL_PUBS);
    let mut milestones = Vec::new();
    let mut compaction_events = Vec::new();

    let milestone_set: HashSet<usize> = PART1_MILESTONES.iter().copied().collect();

    let mut cumulative_wal_bytes = 0u64;
    let mut cumulative_ckpt_bytes = 0u64;
    let mut cumulative_seg_bytes = 0u64;
    let mut compaction_count = 0usize;
    let mut max_compaction_pause_ms = 0.0f64;

    let mut excluded_io = ProcIoSnapshot::default();
    let mut excluded_dur = Duration::ZERO;
    let io_start = ProcIoSnapshot::read_self();
    let wall_start = Instant::now();

    let mut prev_inv = inspect_prefix_index_files(page_store.root());
    let mut pre_compact_captured_for_cycle = false;
    let mut pre_compact_captured_n = 0usize;
    let mut prev_wal_line_est = 500u64;

    for n in 1..=PART1_TOTAL_PUBS {
        let inp = make_prefix_key_input(n);
        let page_ref = format!("page_g_{n:06}");
        let key = idx
            .insert(&inp, page_ref.clone(), 16_384, 512, None)
            .unwrap();
        inserted_keys.push((key, page_ref));

        // Capture right-before-compaction snapshot when approaching compaction trigger
        // (works for both 1x geometric threshold and any smaller segment/WAL threshold).
        let geo_limit = prev_inv.ckpt_bytes.max(256 * 1024);
        let near_geo = prev_inv.wal_bytes > 0
            && prev_inv.wal_bytes.saturating_add(prev_wal_line_est * 3) >= geo_limit;
        if near_geo && !pre_compact_captured_for_cycle {
            let ex_io0 = ProcIoSnapshot::read_self();
            let ex_t0 = Instant::now();
            copy_prefix_index_files(page_store.root(), &pre_compact_snap_dir, true);
            copy_prefix_index_files(page_store.root(), &pre_compact_ckpt_dir, false);
            excluded_dur += ex_t0.elapsed();
            excluded_io.add_assign(&ProcIoSnapshot::read_self().delta_since(&ex_io0));
            pre_compact_captured_for_cycle = true;
            pre_compact_captured_n = n - 1;
        }

        let snap = idx.snapshot_for_persist();
        let tp = Instant::now();
        let (_path, reported_bytes) =
            PrefixKvCacheIndex::save_snapshot_to_store(&snap, &page_store).unwrap();
        let pub_ms = tp.elapsed().as_secs_f64() * 1000.0;
        all_pub_ms.push(pub_ms);

        let cur_inv = inspect_prefix_index_files(page_store.root());
        let ckpt_replaced =
            cur_inv.ckpt_ino != prev_inv.ckpt_ino || cur_inv.ckpt_bytes != prev_inv.ckpt_bytes;
        let seg_grew = cur_inv.segment_bytes > prev_inv.segment_bytes
            || cur_inv.segment_file_count != prev_inv.segment_file_count;
        let wal_reset = cur_inv.wal_bytes < prev_inv.wal_bytes;

        if n == 1 {
            cumulative_ckpt_bytes = cumulative_ckpt_bytes.saturating_add(cur_inv.ckpt_bytes);
        } else if ckpt_replaced || wal_reset {
            compaction_count += 1;
            if pub_ms > max_compaction_pause_ms {
                max_compaction_pause_ms = pub_ms;
            }
            if ckpt_replaced {
                cumulative_ckpt_bytes = cumulative_ckpt_bytes.saturating_add(cur_inv.ckpt_bytes);
            }
            if seg_grew {
                let seg_delta = cur_inv.segment_bytes.saturating_sub(prev_inv.segment_bytes);
                cumulative_seg_bytes =
                    cumulative_seg_bytes.saturating_add(seg_delta.max(reported_bytes as u64));
            }

            let pre_cold = if pre_compact_captured_for_cycle && pre_compact_captured_n > 0 {
                let ex_io0 = ProcIoSnapshot::read_self();
                let ex_t0 = Instant::now();
                let m = measure_cold_load_snapshot(
                    &pre_compact_snap_dir,
                    &pre_compact_ckpt_dir,
                    pre_compact_captured_n,
                    &inserted_keys,
                    5,
                );
                excluded_dur += ex_t0.elapsed();
                excluded_io.add_assign(&ProcIoSnapshot::read_self().delta_since(&ex_io0));
                Some(m)
            } else {
                None
            };
            eprintln!(
                "  [Part1-Compact #{compaction_count:>2}] N={n:>5} pre_ckpt={:.2}MiB pre_wal={:.2}MiB -> post_ckpt={:.2}MiB post_seg={:.2}MiB pause={:.2}ms pre_cold_p50={}",
                prev_inv.ckpt_bytes as f64 / (1024.0 * 1024.0),
                prev_inv.wal_bytes as f64 / (1024.0 * 1024.0),
                cur_inv.ckpt_bytes as f64 / (1024.0 * 1024.0),
                cur_inv.segment_bytes as f64 / (1024.0 * 1024.0),
                pub_ms,
                pre_cold
                    .as_ref()
                    .map(|c| format!("{:.2}ms (wal_est={:.2}ms, lines={})", c.cold_load_latency.p50_ms, c.wal_replay_est_p50_ms, c.wal_line_count))
                    .unwrap_or_else(|| "n/a".into()),
            );
            compaction_events.push(CompactionEvent {
                n_entries: n,
                pre_ckpt_bytes: prev_inv.ckpt_bytes,
                pre_wal_bytes: prev_inv.wal_bytes,
                pre_segment_bytes: prev_inv.segment_bytes,
                post_ckpt_bytes: cur_inv.ckpt_bytes,
                post_wal_bytes: cur_inv.wal_bytes,
                post_segment_bytes: cur_inv.segment_bytes,
                pause_ms: round4(pub_ms),
                pre_compact_cold_load: pre_cold,
            });
            pre_compact_captured_for_cycle = false;
            pre_compact_captured_n = 0;
        } else {
            let wal_delta = cur_inv
                .wal_bytes
                .saturating_sub(prev_inv.wal_bytes)
                .max(reported_bytes as u64);
            prev_wal_line_est = wal_delta.max(128);
            cumulative_wal_bytes = cumulative_wal_bytes.saturating_add(wal_delta);
            if seg_grew {
                cumulative_seg_bytes = cumulative_seg_bytes
                    .saturating_add(cur_inv.segment_bytes.saturating_sub(prev_inv.segment_bytes));
            }
        }
        prev_inv = cur_inv;

        if milestone_set.contains(&n) {
            let net_io = ProcIoSnapshot::read_self()
                .delta_since(&io_start)
                .sub(&excluded_io);
            let elapsed_ms =
                (wall_start.elapsed().saturating_sub(excluded_dur)).as_secs_f64() * 1000.0;

            let ex_io0 = ProcIoSnapshot::read_self();
            let ex_t0 = Instant::now();
            copy_prefix_index_files(page_store.root(), &snap_dir, true);
            copy_prefix_index_files(page_store.root(), &ckpt_only_dir, false);
            let milestone_cold =
                measure_cold_load_snapshot(&snap_dir, &ckpt_only_dir, n, &inserted_keys, 5);
            excluded_dur += ex_t0.elapsed();
            excluded_io.add_assign(&ProcIoSnapshot::read_self().delta_since(&ex_io0));

            let on_disk_total = prev_inv.total_bytes;
            let file_bytes_total = cumulative_wal_bytes
                .saturating_add(cumulative_ckpt_bytes)
                .saturating_add(cumulative_seg_bytes);
            let wa_wchar = if on_disk_total > 0 {
                net_io.wchar as f64 / on_disk_total as f64
            } else {
                0.0
            };
            let wa_file = if on_disk_total > 0 {
                file_bytes_total as f64 / on_disk_total as f64
            } else {
                0.0
            };
            let win_start = n.saturating_sub(50);
            let win_stats = compute_latency_stats(&all_pub_ms[win_start..n]);

            eprintln!(
                "  [Part1-Milestone] N={n:>5} wchar={:>7.2}MiB (wal={:.2} ckpt={:.2} seg={:.2}) disk={:>6.2}MiB WA={:>5.2}x compactions={compaction_count:>2} pub_p50={:.3}ms cold_p50={:.2}ms",
                net_io.wchar as f64 / (1024.0 * 1024.0),
                cumulative_wal_bytes as f64 / (1024.0 * 1024.0),
                cumulative_ckpt_bytes as f64 / (1024.0 * 1024.0),
                cumulative_seg_bytes as f64 / (1024.0 * 1024.0),
                on_disk_total as f64 / (1024.0 * 1024.0),
                wa_wchar,
                win_stats.p50_ms,
                milestone_cold.cold_load_latency.p50_ms,
            );

            milestones.push(Part1Milestone {
                n_entries: n,
                cumulative_os_wchar_bytes: net_io.wchar,
                cumulative_os_write_bytes: net_io.write_bytes,
                cumulative_os_syscw: net_io.syscw,
                cumulative_wal_bytes_written: cumulative_wal_bytes,
                cumulative_checkpoint_bytes_written: cumulative_ckpt_bytes,
                cumulative_segment_bytes_written: cumulative_seg_bytes,
                compaction_count,
                on_disk_checkpoint_bytes: prev_inv.ckpt_bytes,
                on_disk_wal_bytes: prev_inv.wal_bytes,
                on_disk_segment_bytes: prev_inv.segment_bytes,
                on_disk_total_index_bytes: on_disk_total,
                wa_total_wchar_vs_final_index: round4(wa_wchar),
                wa_file_bytes_vs_final_index: round4(wa_file),
                window_publish_latency: win_stats,
                max_compaction_pause_ms: round4(max_compaction_pause_ms),
                elapsed_cumulative_ms: round4(elapsed_ms),
                milestone_cold_load: milestone_cold,
            });
        }
    }

    let final_io = ProcIoSnapshot::read_self()
        .delta_since(&io_start)
        .sub(&excluded_io);
    let total_wall_ms = (wall_start.elapsed().saturating_sub(excluded_dur)).as_secs_f64() * 1000.0;
    let final_file_bytes = cumulative_wal_bytes
        .saturating_add(cumulative_ckpt_bytes)
        .saturating_add(cumulative_seg_bytes);
    let final_wa_wchar = if prev_inv.total_bytes > 0 {
        final_io.wchar as f64 / prev_inv.total_bytes as f64
    } else {
        0.0
    };
    let final_wa_file = if prev_inv.total_bytes > 0 {
        final_file_bytes as f64 / prev_inv.total_bytes as f64
    } else {
        0.0
    };
    let worst_pre_cold = compaction_events
        .iter()
        .filter_map(|e| e.pre_compact_cold_load.as_ref())
        .map(|c| c.cold_load_latency.p50_ms)
        .fold(0.0f64, f64::max);

    let near_ceiling_probe = run_near_ceiling_probe(work_root);

    Part1Report {
        total_publications: PART1_TOTAL_PUBS,
        total_wall_ms: round4(total_wall_ms),
        final_cumulative_os_wchar_bytes: final_io.wchar,
        final_cumulative_os_write_bytes: final_io.write_bytes,
        final_cumulative_os_syscw: final_io.syscw,
        final_cumulative_wal_bytes_written: cumulative_wal_bytes,
        final_cumulative_checkpoint_bytes_written: cumulative_ckpt_bytes,
        final_cumulative_segment_bytes_written: cumulative_seg_bytes,
        final_compaction_count: compaction_count,
        final_on_disk_checkpoint_bytes: prev_inv.ckpt_bytes,
        final_on_disk_wal_bytes: prev_inv.wal_bytes,
        final_on_disk_segment_bytes: prev_inv.segment_bytes,
        final_on_disk_total_index_bytes: prev_inv.total_bytes,
        final_wa_total_wchar_vs_final_index: round4(final_wa_wchar),
        final_wa_file_bytes_vs_final_index: round4(final_wa_file),
        all_publish_latency: compute_latency_stats(&all_pub_ms),
        max_compaction_pause_ms: round4(max_compaction_pause_ms),
        worst_case_pre_compact_cold_load_p50_ms: round4(worst_pre_cold),
        milestones,
        compaction_events,
        near_ceiling_probe,
    }
}

// ============================================================================================
// Part 2: Hardcoded `limit: 15` Boundary Sweep (Ranks 14, 15, 16, 17) & 256 MiB Safety
// ============================================================================================

/// Deterministic 16-dim unit-vector embedder that maps the query to `e_0` so cosine similarity
/// controls exact retrieval ranking reproducibly while holding all decoy chunks constant.
struct ConstantQueryEmbedder;

impl EmbeddingProvider for ConstantQueryEmbedder {
    fn provider_id(&self) -> &str {
        "det-rank-embedder"
    }
    fn model_id(&self) -> &str {
        "det-rank-16d"
    }
    fn model_version(&self) -> &str {
        "1"
    }
    fn dimension(&self) -> u32 {
        16
    }
    fn normalization(&self) -> EmbeddingNormalization {
        EmbeddingNormalization::L2
    }
    fn preprocessing_version(&self) -> &str {
        "v1"
    }
    fn embed(
        &self,
        request: EmbeddingRequest<'_>,
    ) -> std::result::Result<EmbeddingResponse, EmbeddingError> {
        let mut vectors = Vec::with_capacity(request.texts.len());
        for _ in request.texts {
            let mut v = vec![0.0f32; 16];
            v[0] = 1.0;
            vectors.push(v);
        }
        Ok(EmbeddingResponse { vectors })
    }
}

fn unit_vec_for_cosine(cos_sim: f32) -> Vec<f32> {
    let c = cos_sim.clamp(-1.0, 1.0);
    let s = (1.0 - c * c).max(0.0).sqrt();
    let mut v = vec![0.0f32; 16];
    v[0] = c;
    v[1] = s;
    v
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

fn qwen4_35b_geometry(
    kv_type: Qwen4KvType,
    n_pos: u32,
    idx_hd: u32,
) -> (Qwen4Header, Vec<Qwen4LayerRow>) {
    let idx_kpool = 4u32;
    let h = Qwen4Header {
        hidden: 2048,
        n_layers: 40,
        n_qsa: 10,
        n_gdn: 30,
        n_kv_heads: 2,
        head_dim: 256,
        idx_hd,
        idx_kpool,
        ple_index: 0,
        hc: 1,
        gdn_nk: 16,
        gdn_nv: 32,
        gdn_dk: 128,
        gdn_dv: 128,
        gdn_dconv: 4,
        ple_conv_k: 1,
        ple_ngram: 1,
        vocab: 248_320,
        kv_type,
        has_mtp: 0,
        enable_thinking: 0,
        reserved: 0,
    };
    let mut rows = Vec::with_capacity(40);
    let qsa_presence = if idx_hd > 0 {
        MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER
    } else {
        MHSP_PRESENCE_KV
    };
    let n_pool = if idx_hd > 0 { n_pos / idx_kpool } else { 0 };
    for lid in 0..40u16 {
        if lid % 4 == 3 {
            rows.push(Qwen4LayerRow {
                layer_id: lid,
                layer_type: MHSP_LAYER_TYPE_QSA,
                presence: qsa_presence,
                pool_stride: idx_kpool,
                n_pool,
                reserved: 0,
            });
        } else {
            rows.push(Qwen4LayerRow {
                layer_id: lid,
                layer_type: MHSP_LAYER_TYPE_GDN,
                presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                pool_stride: 1,
                n_pool: n_pos,
                reserved: 0,
            });
        }
    }
    (h, rows)
}

fn cascade_large_geometry(kv_type: CascadeKvType) -> CascadeHeader {
    // Realistic Cascade-style hybrid (16 attention layers * 8 KV heads * 128 head_dim -> 128 KiB/tok FP32
    // + 24 Mamba-2 layers -> ~16 MiB recurrent state -> hits 256 MiB ceiling around ~1,900 tokens).
    let mut pattern = Vec::with_capacity(40);
    for i in 0..40 {
        if i % 5 == 0 || i % 5 == 3 {
            pattern.push(b'A'); // attn (16 layers)
        } else {
            pattern.push(b'M'); // mamba (24 layers)
        }
    }
    CascadeHeader {
        hidden: 2048,
        n_mamba: 24,
        n_attn: 16,
        n_heads: 32,
        n_kv_heads: 8,
        head_dim: 128,
        rope_dim: 128,
        ssm_conv_kernel: 4,
        ssm_inner_size: 2048,
        ssm_n_groups: 8,
        ssm_state_size: 64,
        ssm_n_heads: 32,
        ssm_head_dim: 64,
        kv_type,
        last_hidden_valid: 1,
        position_contract: b"zero_based_v1".to_vec(),
        layer_pattern: pattern,
    }
}

fn estimate_chsp_page_sizes(
    header: &CascadeHeader,
    n_pos: u32,
    quant: HybridRecurrentQuant,
) -> (u64, u64) {
    let header_bytes = (HYBRID_ENVELOPE_BYTES + CHSP_FIXED_HEADER_BYTES) as u64
        + header.position_contract.len() as u64
        + header.layer_pattern.len() as u64;
    let conv_el = header.conv_elements().unwrap() as u64;
    let ssm_el = header.ssm_elements().unwrap() as u64;
    let ssm_wire = match quant {
        HybridRecurrentQuant::Fp32 => ssm_el * 4,
        HybridRecurrentQuant::Bf16 => ssm_el * 2,
        HybridRecurrentQuant::Int8Group32 => ssm_el.div_ceil(32) * 2 + ssm_el,
    };
    let mamba_wire = (header.n_mamba as u64) * (conv_el * 4 + ssm_wire);
    let mamba_exp = (header.n_mamba as u64) * (conv_el + ssm_el) * 4;
    let kv_head_wire = header.kv_type.head_bytes(header.head_dim).unwrap() as u64;
    let attn_wire =
        (header.n_attn as u64) * 2 * (n_pos as u64) * (header.n_kv_heads as u64) * kv_head_wire;
    let attn_exp = (header.n_attn as u64)
        * 2
        * (n_pos as u64)
        * (header.n_kv_heads as u64)
        * (header.head_dim as u64)
        * 4;
    let last_h = (header.hidden as u64) * 4;
    (
        header_bytes + mamba_wire + attn_wire + last_h,
        header_bytes + mamba_exp + attn_exp + last_h,
    )
}

fn make_compact_mhsp_bytes(
    n_pos: u32,
    tmax: u32,
    evidence_bytes: &[u8],
) -> (Vec<u8>, HybridEnvelope, String) {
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
    let pool_stride = header.idx_kpool;
    let n_pool = n_pos / pool_stride;
    let pooled_el = (n_pool as usize) * (header.idx_hd as usize);
    let qsa_row = Qwen4LayerRow {
        layer_id: 0,
        layer_type: MHSP_LAYER_TYPE_QSA,
        presence: MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
        pool_stride,
        n_pool,
        reserved: 0,
    };
    let gdn_row = Qwen4LayerRow {
        layer_id: 1,
        layer_type: MHSP_LAYER_TYPE_GDN,
        presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
        pool_stride: 1,
        n_pool: n_pos,
        reserved: 0,
    };
    let kv_len = header.kv_tensor_bytes(n_pos).unwrap();
    // Derive tok_hist deterministically from SHA-256(evidence_bytes) so distinct evidence
    // produces distinct prefix_token_sha256, distinct .lat bytes, and distinct page_refs.
    let ev_digest: [u8; 32] = Sha256::digest(evidence_bytes).into();
    let tok_hist: Vec<i32> = (0..n_pos as usize)
        .map(|i| {
            let b0 = ev_digest[i % 32] as i32;
            let b1 = ev_digest[(i * 7 + 3) % 32] as i32;
            ((b0 * 13 + b1 + (i as i32)) % 97).abs() + 1
        })
        .collect();
    let prefix_sha = compute_mhsp_prefix_token_sha256(&tok_hist);
    let env = HybridEnvelope::new_with_quant(
        HybridFamily::Qwen4,
        n_pos,
        tmax,
        [0x22u8; HYBRID_FINGERPRINT_BYTES],
        [0x11u8; HYBRID_FINGERPRINT_BYTES],
        [0u8; HYBRID_FINGERPRINT_BYTES],
        prefix_sha,
        HybridRecurrentQuant::Int8Group32,
    );
    let page = Qwen4StatePage {
        envelope: env,
        header: header.clone(),
        multimodal_ext: None,
        layers: vec![
            Qwen4LayerState {
                row: qsa_row,
                k_bytes: Some(vec![0u8; kv_len]),
                v_bytes: Some(vec![0u8; kv_len]),
                indexer: Some(Qwen4IndexerState {
                    ring: vec![0.0; header.indexer_ring_elements().unwrap()],
                    pooled_keys: vec![0.0; pooled_el],
                }),
                gdn: None,
            },
            Qwen4LayerState {
                row: gdn_row,
                k_bytes: None,
                v_bytes: None,
                indexer: None,
                gdn: Some(Qwen4GdnState {
                    conv_state: Some(vec![0.0; header.gdn_conv_elements().unwrap()]),
                    state: Some(vec![0.1; header.gdn_state_elements().unwrap()]),
                }),
            },
        ],
        ple_conv: vec![0.0; header.ple_conv_elements().unwrap()],
        tok_hist,
        last_h_nextn: vec![0.0; header.nextn_elements().unwrap()],
    };
    let bytes = page
        .encode_with_quant(HybridRecurrentQuant::Int8Group32)
        .unwrap();
    let psha_hex: String = prefix_sha.iter().map(|b| format!("{b:02x}")).collect();
    (bytes, env, psha_hex)
}

fn make_compact_chsp_bytes(
    n_pos: u32,
    tmax: u32,
    evidence_bytes: &[u8],
) -> (Vec<u8>, HybridEnvelope, String) {
    let header = CascadeHeader {
        hidden: 4,
        n_mamba: 1,
        n_attn: 1,
        n_heads: 2,
        n_kv_heads: 2,
        head_dim: 32,
        rope_dim: 32,
        ssm_conv_kernel: 3,
        ssm_inner_size: 4,
        ssm_n_groups: 1,
        ssm_state_size: 2,
        ssm_n_heads: 1,
        ssm_head_dim: 4,
        kv_type: CascadeKvType::F16,
        last_hidden_valid: 1,
        position_contract: b"zero_based_v1".to_vec(),
        layer_pattern: b"MA".to_vec(),
    };
    let mut hasher = Sha256::new();
    hasher.update(b"chsp-prefix-");
    hasher.update(n_pos.to_le_bytes());
    hasher.update(evidence_bytes);
    let prefix_sha: [u8; 32] = hasher.finalize().into();
    let env = HybridEnvelope::new_with_quant(
        HybridFamily::Cascade,
        n_pos,
        tmax,
        [0x22u8; HYBRID_FINGERPRINT_BYTES],
        [0x11u8; HYBRID_FINGERPRINT_BYTES],
        [0u8; HYBRID_FINGERPRINT_BYTES],
        prefix_sha,
        HybridRecurrentQuant::Int8Group32,
    );
    let attn_len = header.attn_tensor_bytes(n_pos).unwrap();
    let page = CascadeStatePage {
        envelope: env,
        header: header.clone(),
        mamba_layers: vec![CascadeMambaLayer {
            conv_state: vec![0.0; header.conv_elements().unwrap()],
            ssm_state: vec![0.1; header.ssm_elements().unwrap()],
        }],
        attn_layers: vec![CascadeAttnLayer {
            k_bytes: vec![0u8; attn_len],
            v_bytes: vec![0u8; attn_len],
        }],
        last_hidden: vec![0.0; header.hidden as usize],
    };
    let bytes = page
        .encode_with_quant(HybridRecurrentQuant::Int8Group32)
        .unwrap();
    let psha_hex: String = prefix_sha.iter().map(|b| format!("{b:02x}")).collect();
    (bytes, env, psha_hex)
}

fn make_family_contract(family: HybridFamily) -> FamilyContract {
    let (fam_str, arch_str) = match family {
        HybridFamily::Qwen4 => ("qwen4", "qwen4exp"),
        HybridFamily::Cascade => ("cascade3", "nemotron_h_moe"),
    };
    let geom = match family {
        HybridFamily::Qwen4 => {
            let (h, rows) = qwen4_35b_geometry(Qwen4KvType::Q8_0, 1, 128);
            estimate_mhsp_budget_geometry(&h, &rows).unwrap()
        }
        HybridFamily::Cascade => cascade_large_geometry(CascadeKvType::Q8_0)
            .expanded_budget_geometry()
            .unwrap(),
    };
    serde_json::from_value(serde_json::json!({
        "family": fam_str,
        "arch": arch_str,
        "tripi_version": "0.1.0-test",
        "gguf_sha256": HYBRID_MODEL_FP_HEX,
        "tokenizer_sha256": HYBRID_TOK_FP_HEX,
        "renderer": "test",
        "use_jinja": false,
        "enable_thinking": false,
        "separator": HYBRID_SEP,
        "model_fingerprint": HYBRID_MODEL_FP_HEX,
        "tokenizer_fingerprint": HYBRID_TOK_FP_HEX,
        "tripi_model_fp": HYBRID_MODEL_FP_HEX,
        "max_hybrid_page_bytes": MAX_HYBRID_PAGE_BYTES as u64,
        "hybrid_fixed_expanded_bytes": geom.fixed_expanded_bytes,
        "hybrid_expanded_bytes_per_token": geom.expanded_bytes_per_token,
        "renderer_digest": "rd",
        "user_content_verbatim": true,
        "add_special": false,
        "add_generation_prompt": true,
        "system_prompt": "You answer strictly from injected memory evidence.",
        "stop": ["</mem_query>"],
        "assistant_prefix_utf8": "<|im_start|>assistant\n",
        "assistant_prefix_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "continuation_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "prompt_matrix": [{"name": "user_thinking_off", "sha256": "aa", "utf8_path": "a"}]
    }))
    .unwrap()
}

/// Deterministic, 100% inference-engine-independent recording backend that:
/// - For hybrid capture: validates real 35B/Cascade 256 MiB expanded-byte ceiling when
///   `enforce_realistic_256mib` is enabled, otherwise emits a valid compact MHSP/CHSP v2 page.
/// - For hybrid restore / MKKV injection: inspects ONLY the evidence genuinely present inside
///   the injected/restored page and emits `NEEDLE_ANSWER_CODE` iff that evidence contains it!
struct DeterministicEvidenceBackend {
    family: Option<HybridFamily>,
    contract: Option<FamilyContract>,
    enforce_realistic_256mib: bool,
    page_raw_lookup: HashMap<String, String>,
    captured_evidence_by_prefix_sha: HashMap<[u8; HYBRID_FINGERPRINT_BYTES], String>,
    loaded_prefix_sha: Option<[u8; HYBRID_FINGERPRINT_BYTES]>,
    injected_kv_ref: Option<String>,
    hybrid_restored: bool,
    output_tokens: Vec<LlamaToken>,
    cursor: usize,
    kv_pos: usize,
}

impl DeterministicEvidenceBackend {
    fn for_hybrid(family: HybridFamily, enforce_realistic_256mib: bool) -> Self {
        Self {
            family: Some(family),
            contract: Some(make_family_contract(family)),
            enforce_realistic_256mib,
            page_raw_lookup: HashMap::new(),
            captured_evidence_by_prefix_sha: HashMap::new(),
            loaded_prefix_sha: None,
            injected_kv_ref: None,
            hybrid_restored: false,
            output_tokens: Vec::new(),
            cursor: 0,
            kv_pos: 0,
        }
    }

    fn for_mkkv(page_raw_lookup: HashMap<String, String>) -> Self {
        Self {
            family: None,
            contract: None,
            enforce_realistic_256mib: false,
            page_raw_lookup,
            captured_evidence_by_prefix_sha: HashMap::new(),
            loaded_prefix_sha: None,
            injected_kv_ref: None,
            hybrid_restored: false,
            output_tokens: Vec::new(),
            cursor: 0,
            kv_pos: 0,
        }
    }

    fn prepare_deterministic_answer(&mut self, evidence_text: &str) {
        let answer = if evidence_text.contains(NEEDLE_ANSWER_CODE) {
            format!("Verified code: {NEEDLE_ANSWER_CODE}")
        } else {
            "UNKNOWN_NEEDLE_NOT_IN_EVIDENCE".to_string()
        };
        self.output_tokens = answer.chars().map(|c| c as i32).collect();
        self.cursor = 0;
    }
}

impl LlamaBackend for DeterministicEvidenceBackend {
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
        if self.output_tokens.is_empty() {
            // If an MKKV page was injected, answer strictly from its raw evidence; otherwise no evidence.
            let text = self
                .injected_kv_ref
                .as_deref()
                .and_then(|r| self.page_raw_lookup.get(r))
                .cloned()
                .unwrap_or_default();
            self.prepare_deterministic_answer(&text);
        }
        Ok(())
    }

    fn sample_next_token(&mut self) -> mindfall::Result<Option<LlamaToken>> {
        if self.cursor >= self.output_tokens.len() {
            return Ok(None);
        }
        let t = self.output_tokens[self.cursor];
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
        self.output_tokens.clear();
        self.injected_kv_ref = None;
        self.hybrid_restored = false;
        self.loaded_prefix_sha = None;
        Ok(())
    }

    fn supports_mongrel_kv_v2(&self) -> bool {
        self.family.is_none()
    }

    fn inject_mongrel_kv_page(&mut self, page: &PreparedKvPage) -> mindfall::Result<bool> {
        self.injected_kv_ref = Some(page.page_ref.clone());
        let text = self
            .page_raw_lookup
            .get(&page.page_ref)
            .cloned()
            .unwrap_or_default();
        self.prepare_deterministic_answer(&text);
        Ok(true)
    }

    fn confirmed_mongrel_kv_injection(&self) -> Option<bool> {
        Some(self.injected_kv_ref.is_some())
    }

    fn clear_pending_mongrel_kv_state(&mut self) {
        self.injected_kv_ref = None;
    }

    fn supports_cascade_hybrid_state(&self) -> bool {
        self.family == Some(HybridFamily::Cascade)
    }

    fn supports_qwen4_hybrid_state(&self) -> bool {
        self.family == Some(HybridFamily::Qwen4)
    }

    fn supports_hybrid_state(&self) -> bool {
        self.family.is_some()
    }

    fn hybrid_state_family(&self) -> Option<HybridFamily> {
        self.family
    }

    fn hybrid_serving_contract(&self) -> Option<&FamilyContract> {
        self.contract.as_ref()
    }

    fn capture_hybrid_state(
        &mut self,
        request: &HybridCaptureRequest<'_>,
        max_page_bytes: usize,
    ) -> mindfall::Result<CapturedHybridPage> {
        let full_prompt = format!(
            "{}{}{}{}",
            request.system_prompt.unwrap_or(""),
            request.packed_evidence,
            request.separator,
            request.question
        );
        let n_pos = estimate_model_tokens(&full_prompt).clamp(4, u32::MAX as usize) as u32;
        if self.enforce_realistic_256mib {
            let cap = max_page_bytes.min(MAX_HYBRID_PAGE_BYTES) as u64;
            match request.family {
                HybridFamily::Qwen4 => {
                    let (h, rows) = qwen4_35b_geometry(Qwen4KvType::Q8_0, n_pos, 128);
                    let est = estimate_mhsp_page_sizes(
                        &h,
                        &rows,
                        n_pos,
                        HybridRecurrentQuant::Int8Group32,
                    )?;
                    if est.expanded_total_bytes > cap || est.wire_total_bytes > cap {
                        return Err(mindfall::MindfallError::Validation(format!(
                            "MHSP expanded FP32 size {} bytes (n_pos={n_pos}) exceeds {cap} byte ceiling",
                            est.expanded_total_bytes
                        )));
                    }
                }
                HybridFamily::Cascade => {
                    let h = cascade_large_geometry(CascadeKvType::Q8_0);
                    let (wire, exp) =
                        estimate_chsp_page_sizes(&h, n_pos, HybridRecurrentQuant::Int8Group32);
                    if exp > cap || wire > cap {
                        return Err(mindfall::MindfallError::Validation(format!(
                            "CHSP expanded FP32 size {exp} bytes (n_pos={n_pos}) exceeds {cap} byte ceiling"
                        )));
                    }
                }
            }
        }
        let (bytes, envelope, prefix_sha) = match request.family {
            HybridFamily::Qwen4 => make_compact_mhsp_bytes(
                n_pos.min(256),
                request.tmax,
                request.packed_evidence.as_bytes(),
            ),
            HybridFamily::Cascade => make_compact_chsp_bytes(
                n_pos.min(256),
                request.tmax,
                request.packed_evidence.as_bytes(),
            ),
        };
        if bytes.len() > max_page_bytes {
            return Err(mindfall::MindfallError::Validation(format!(
                "captured hybrid page {} bytes exceeds cap {max_page_bytes}",
                bytes.len()
            )));
        }
        self.captured_evidence_by_prefix_sha.insert(
            envelope.prefix_token_sha256,
            request.packed_evidence.to_string(),
        );
        let sha256 = sha256_bytes_hex(&bytes);
        Ok(CapturedHybridPage {
            family: request.family,
            model: request.model.unwrap_or("det-model").to_string(),
            sha256,
            n_pos: envelope.n_pos,
            prefix_token_sha256: prefix_sha,
            envelope,
            multimodal_ext: None,
            bytes,
        })
    }

    fn load_hybrid_state(
        &mut self,
        _family: HybridFamily,
        page_bytes: &[u8],
        _tenant_id: &str,
        _model: Option<&str>,
    ) -> mindfall::Result<HybridLoadOutcome> {
        let env = HybridEnvelope::decode(page_bytes)?;
        self.loaded_prefix_sha = Some(env.prefix_token_sha256);
        Ok(HybridLoadOutcome::Stored { n_pos: env.n_pos })
    }

    fn stage_hybrid_restore(
        &mut self,
        _tenant_id: &str,
        _messages: Vec<serde_json::Value>,
    ) -> mindfall::Result<()> {
        self.hybrid_restored = self.loaded_prefix_sha.is_some();
        Ok(())
    }

    fn begin_hybrid_generation(&mut self) -> mindfall::Result<()> {
        // Answer strictly from the captured latent state keyed by loaded envelope prefix_sha,
        // never from newly supplied restore messages.
        let captured_text = self
            .loaded_prefix_sha
            .and_then(|sha| self.captured_evidence_by_prefix_sha.get(&sha))
            .cloned()
            .unwrap_or_default();
        self.prepare_deterministic_answer(&captured_text);
        Ok(())
    }

    fn confirmed_hybrid_state_restore(&self) -> Option<bool> {
        Some(self.hybrid_restored)
    }

    fn clear_hybrid_state(&mut self) {
        self.hybrid_restored = false;
        self.loaded_prefix_sha = None;
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RankBoundaryHybridResult {
    family: String,
    target_rank_1_indexed: usize,
    configured_query_limit: usize,
    verified_raw_retrieval_rank: usize,
    needle_memory_id: i64,
    packed_chunk_count: usize,
    packed_evidence_bytes: usize,
    packed_est_tokens: usize,
    needle_in_packed_prefix: bool,
    compiled_ok: bool,
    compiled_page_ref: Option<String>,
    compiled_chunks: usize,
    selected_ok: bool,
    selected_page_ref: Option<String>,
    selected_chunks: usize,
    needle_in_selected_page: bool,
    execution_route: String,
    answer: String,
    answer_exact_match: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RankBoundaryMkkvResult {
    target_rank_1_indexed: usize,
    configured_query_limit: usize,
    verified_raw_retrieval_rank: usize,
    needle_memory_id: i64,
    desired_evidence_count: usize,
    needle_in_desired_ids: bool,
    selected_page_ref: Option<String>,
    selected_evidence_count: usize,
    needle_in_selected_page: bool,
    needle_only_page_matched: bool,
    execution_route: String,
    answer: String,
    answer_exact_match: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LargeChunk256MibCase {
    family: String,
    configured_query_limit: usize,
    total_available_chunks: usize,
    per_chunk_est_tokens: usize,
    packed_chunk_count: usize,
    packed_evidence_bytes: usize,
    packed_est_tokens: usize,
    estimated_wire_bytes: u64,
    estimated_expanded_fp32_bytes: u64,
    exceeds_256mib_cap: bool,
    capture_succeeded: bool,
    capture_error: Option<String>,
    selected_ok: bool,
    execution_route: String,
    rank1_needle_preserved: bool,
    answer_exact_match: bool,
    strict_retrieval_order_preserved: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Part2Report {
    default_limit_baseline_packed_chunks: usize,
    mhsp_rank_boundary: Vec<RankBoundaryHybridResult>,
    chsp_rank_boundary: Vec<RankBoundaryHybridResult>,
    mkkv_rank_boundary: Vec<RankBoundaryMkkvResult>,
    large_chunk_256mib_safety: Vec<LargeChunk256MibCase>,
}

/// Populate 24 constant decoys + 1 needle placed at exact 1-indexed rank `target_rank`.
/// Returns `(store, needle_id, ranked_ids_1_to_25)`.
fn build_rank_controlled_store(
    db_dir: &Path,
    target_rank: usize,
    chunk_padding_words: usize,
) -> (Arc<MindfallStore>, i64, Vec<i64>) {
    let _ = fs::remove_dir_all(db_dir);
    let store = Arc::new(MindfallStore::create(db_dir, 16).unwrap());
    let embedder = ConstantQueryEmbedder;
    let pad = if chunk_padding_words > 0 {
        let mut s = String::with_capacity(chunk_padding_words * 10);
        for w in 0..chunk_padding_words {
            s.push_str(&format!(" payload_field_{w:04}"));
        }
        s
    } else {
        String::new()
    };

    // 24 constant decoy chunks (IDs 1..=24) with fixed descending dense cosine AND sparse term
    // weight so both retrievers agree strictly on exact retrieval rank 1..=25 (zero RowId tie drift).
    let decoy_cos = |k: usize| -> f32 { 0.99 - 0.02 * ((k - 1) as f32) };
    let base_sparse = encode_boosted_sparse_terms(BOUNDARY_QUERY, 2.5);
    let scaled_sparse = |scale: f32| -> Vec<(u32, f32)> {
        base_sparse
            .iter()
            .map(|&(tid, w)| (tid, w * scale))
            .collect()
    };
    for k in 1..=24usize {
        let id = k as i64;
        let body = format!(
            "albatross calibration protocol verification decoy_record_{k:02} status=nominal{pad}"
        );
        let c = decoy_cos(k);
        store
            .insert_memory(&MemoryInput {
                id,
                tenant_id: 1,
                repo_id: 1,
                state: "active".into(),
                memory_kind: "doc".into(),
                origin_lineage_id: id,
                symbol_path: format!("svc/decoy_{k:02}"),
                content: body,
                dense_vec: Some(unit_vec_for_cosine(c)),
                sparse_terms: scaled_sparse(c),
                valid_from_ts: 1,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 1,
                superseded_by: None,
                trust_ring: MemoryTrustRing::UserAsserted,
            })
            .unwrap();
    }

    // Place the single needle (ID 100) strictly between decoy (target_rank - 1) and decoy (target_rank).
    let needle_id = 100i64;
    let needle_cos = if target_rank <= 1 {
        0.998
    } else {
        0.5 * (decoy_cos(target_rank - 1) + decoy_cos(target_rank))
    };
    let needle_body = format!(
        "albatross calibration protocol verification secret_key={NEEDLE_ANSWER_CODE} status=verified{pad}"
    );
    store
        .insert_memory(&MemoryInput {
            id: needle_id,
            tenant_id: 1,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "doc".into(),
            origin_lineage_id: needle_id,
            symbol_path: "svc/needle_target".into(),
            content: needle_body,
            dense_vec: Some(unit_vec_for_cosine(needle_cos)),
            sparse_terms: scaled_sparse(needle_cos),
            valid_from_ts: 1,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 1,
            superseded_by: None,
            trust_ring: MemoryTrustRing::UserAsserted,
        })
        .unwrap();

    // Verify exact uncapped retrieval ranking (`limit = 25`).
    let snap = store.begin_turn_snapshot();
    let qvec = embedder
        .embed(EmbeddingRequest {
            texts: &[BOUNDARY_QUERY],
            control: &mongreldb_core::ExecutionControl::new(None),
            trace_id: "verify-rank",
        })
        .unwrap()
        .vectors
        .into_iter()
        .next()
        .unwrap();
    let weights = mindfall::protocol::HybridSearchOptions::default()
        .resolve_weights(false, BOUNDARY_QUERY, &[])
        .unwrap();
    let req = MindfallSearch {
        tenant_id: 1,
        repo_id: Some(1),
        as_of_ts: Some(1_000),
        symbol_prefix: None,
        use_fm_for_symbol_prefix: false,
        content_contains: None,
        dense_query: Some(qvec),
        sparse_query: Some(mindfall::tokenizer::encode_query_sparse_terms(
            BOUNDARY_QUERY,
            2.5,
        )),
        bm25_query: None,
        minhash_members: None,
        rerank_exact_vector: true,
        rerank_metric: VectorMetric::Cosine,
        rerank_weight: 1.0,
        fusion_constant: 60,
        limit: 25,
        candidate_k: 64,
    };
    let hits = store
        .search_with_records_weighted_at(&req, weights, Some(snap.snapshot()))
        .unwrap();
    let ranked_ids: Vec<i64> = hits.iter().map(|(r, _, _)| r.id).collect();
    let actual_rank = ranked_ids
        .iter()
        .position(|&id| id == needle_id)
        .map(|i| i + 1)
        .expect("needle must appear in uncapped top-25 retrieval");
    assert_eq!(
        actual_rank, target_rank,
        "needle ranked at {actual_rank} != expected {target_rank}; order={ranked_ids:?}"
    );
    (store, needle_id, ranked_ids)
}

fn run_hybrid_boundary_for_family(
    work_root: &Path,
    family: HybridFamily,
) -> Vec<RankBoundaryHybridResult> {
    let mut results = Vec::new();
    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(ConstantQueryEmbedder);
    let configured_limit = 20usize;

    for &rank in PART2_RANKS {
        let case_dir = work_root.join(format!("part2_hybrid_{}_r{rank}", family.as_str()));
        let (store, needle_id, ranked_ids) =
            build_rank_controlled_store(&case_dir.join("db"), rank, 0);
        let verified_rank = ranked_ids.iter().position(|&id| id == needle_id).unwrap() + 1;
        let page_store = Arc::new(MemoryPageStore::open(case_dir.join("pages")).unwrap());

        let cfg = RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 1_000,
            default_query_limit: configured_limit,
            candidate_k: 64,
            hybrid_disk_recurrent_quant: HybridRecurrentQuant::Int8Group32,
            hybrid_separator: Some(HYBRID_SEP.into()),
            ..Default::default()
        };

        let contract = make_family_contract(family);
        let snap = store.begin_turn_snapshot();
        let packed = pack_ordered_hybrid_prefix_with_options(
            &store,
            &cfg,
            Some(&embedder),
            BOUNDARY_QUERY,
            Some("You answer strictly from injected memory evidence."),
            HYBRID_SEP,
            snap.snapshot(),
            1_000,
            Some(family),
            Some(MAX_HYBRID_PAGE_BYTES as u64),
            contract.hybrid_budget_geometry(),
            None,
        )
        .unwrap()
        .expect("packed prefix should exist");
        let packed_chunk_count = packed.ordered_revisions.len();
        let packed_evidence_bytes = packed.packed_evidence.len();
        let packed_est_tokens = estimate_model_tokens(&packed.packed_evidence);
        let needle_in_packed = packed
            .ordered_revisions
            .iter()
            .any(|r| r.memory_id == needle_id);

        let backend = DeterministicEvidenceBackend::for_hybrid(family, false);
        let mut rt = MindfallRuntime::new(
            Arc::clone(&store),
            backend,
            Some(Arc::clone(&embedder)),
            cfg,
        )
        .with_kv_page_store(Some(Arc::clone(&page_store)));

        let cap_out = rt.capture_hybrid_state_for_question(
            BOUNDARY_QUERY,
            Some("You answer strictly from injected memory evidence."),
            Some(HYBRID_SEP),
            8192,
            None,
            None,
            Some("det-model"),
            &page_store,
            None,
        );
        let (compiled_ok, compiled_page_ref, compiled_chunks) = match cap_out {
            Ok(HybridCaptureOutcome::Published {
                page_ref,
                ordered_revisions,
                ..
            }) => (true, Some(page_ref), ordered_revisions),
            _ => (false, None, 0),
        };

        let turn = rt.run_turn_with_hybrid_state(BOUNDARY_QUERY).unwrap();
        let selected_ok = turn.injected_page_ref.is_some();
        let selected_chunks = turn.selected_evidence_ids.len();
        let needle_in_selected = turn.selected_evidence_ids.contains(&needle_id);
        let answer_exact = turn.final_answer.contains(NEEDLE_ANSWER_CODE);
        let route_str = format!("{:?}", turn.execution_route);

        eprintln!(
            "  [Part2-{}] rank={rank:>2} (raw={verified_rank:>2}) limit={configured_limit} packed={packed_chunk_count:>2} needle_packed={needle_in_packed:<5} selected={selected_chunks:>2} needle_sel={needle_in_selected:<5} acc={}",
            family.as_str().to_uppercase(),
            if answer_exact { "1.0" } else { "0.0" }
        );

        results.push(RankBoundaryHybridResult {
            family: family.as_str().to_string(),
            target_rank_1_indexed: rank,
            configured_query_limit: configured_limit,
            verified_raw_retrieval_rank: verified_rank,
            needle_memory_id: needle_id,
            packed_chunk_count,
            packed_evidence_bytes,
            packed_est_tokens,
            needle_in_packed_prefix: needle_in_packed,
            compiled_ok,
            compiled_page_ref,
            compiled_chunks,
            selected_ok,
            selected_page_ref: turn.injected_page_ref,
            selected_chunks,
            needle_in_selected_page: needle_in_selected,
            execution_route: route_str,
            answer: turn.final_answer,
            answer_exact_match: answer_exact,
        });
    }
    results
}

fn publish_mkkv_bundle_page(
    page_store: &MemoryPageStore,
    page_ref: &str,
    constituent_ids: &[i64],
    raw_text: &str,
    blob: &[u8],
) {
    let scope = MongrelKvScope::Fa5To23GlobalOnly;
    let geom = BoltKvGeometry::nemotron_bolt_e4b();
    let raw_bytes = raw_text.as_bytes().to_vec();
    let n_chunks = constituent_ids.len() as u32;
    let spans: Vec<MongrelKvChunkSpan> = constituent_ids
        .iter()
        .enumerate()
        .map(|(i, cid)| MongrelKvChunkSpan {
            id: cid.to_string(),
            start: i as u32,
            end: (i + 1) as u32,
        })
        .collect();
    let manifest = MemoryPageManifest {
        memory_id: constituent_ids[0],
        revision_id: 1,
        parent_id: None,
        lineage_id: constituent_ids[0],
        principal_scope: (1, 1),
        policy_generation: 1,
        transaction_generation: 1,
        valid_from_ts: 1,
        valid_to_ts: VALID_OPEN_END,
        content_hash: sha256_bytes_hex(&raw_bytes),
        source_byte_ranges: vec![(0, raw_bytes.len())],
        tokenizer_fingerprint: TOK_FP.into(),
        token_ids: vec![1; n_chunks.max(2) as usize],
        byte_token_map: Vec::new(),
        embedder_fingerprint: "det-rank-16d".into(),
        representation_kind: "mongrel_kv".into(),
        model_fingerprint: MODEL_FP.into(),
        adapter_fingerprint: None,
        layer_set: scope.layer_ids().to_vec(),
        shape: vec![4, n_chunks.max(2) as usize, geom.global_nkv],
        dtype: "mixed_v2".into(),
        quantization: "mixed_v2".into(),
        position_contract: "abs_rope_sw512".into(),
        payload_reference: page_ref.into(),
        checksum: compute_combined_checksum(&raw_bytes, Some(blob)),
        chunk_spans: spans,
        rank0_chunk_id: Some(constituent_ids[0].to_string()),
        constituent_memory_ids: constituent_ids.to_vec(),
        ..Default::default()
    };
    page_store
        .stage_and_publish(
            &manifest,
            &PagePayload {
                raw_bytes,
                latent_blob: Some(blob.to_vec()),
            },
        )
        .unwrap();
}

fn run_mkkv_boundary(work_root: &Path) -> Vec<RankBoundaryMkkvResult> {
    let mut results = Vec::new();
    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(ConstantQueryEmbedder);
    let configured_limit = 20usize;
    let blob20 = make_mkkv_v2_blob(20);
    let blob15 = make_mkkv_v2_blob(15);
    let blob2 = make_mkkv_v2_blob(2);

    for &rank in PART2_RANKS {
        let case_dir = work_root.join(format!("part2_mkkv_r{rank}"));
        let (store, needle_id, ranked_ids) =
            build_rank_controlled_store(&case_dir.join("db"), rank, 0);
        let verified_rank = ranked_ids.iter().position(|&id| id == needle_id).unwrap() + 1;

        let top15_ids: Vec<i64> = ranked_ids.iter().take(15).copied().collect();
        let top20_ids: Vec<i64> = ranked_ids.iter().take(20).copied().collect();
        let build_raw = |ids: &[i64]| -> String {
            ids.iter()
                .map(|&id| {
                    let rec = store.get_memory(id).unwrap().unwrap();
                    format!("[mem:{id}] {} [/mem:{id}]", rec.content)
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        let raw15 = build_raw(&top15_ids);
        let raw20 = build_raw(&top20_ids);
        let raw_needle = build_raw(&[needle_id]);

        // Store A: both `page_top15` (exact 15-chunk bundle) and `page_top20` (exact 20-chunk bundle).
        let ps_dual = Arc::new(MemoryPageStore::open(case_dir.join("pages_dual")).unwrap());
        publish_mkkv_bundle_page(&ps_dual, "page_top15", &top15_ids, &raw15, &blob15);
        publish_mkkv_bundle_page(&ps_dual, "page_top20", &top20_ids, &raw20, &blob20);

        let mut lookup = HashMap::new();
        lookup.insert("page_top15".to_string(), raw15);
        lookup.insert("page_top20".to_string(), raw20);

        let sess = Arc::new(std::sync::Mutex::new(MongrelKvPageSession::new(
            WorkingSetBudget {
                max_bytes: 256 * 1024 * 1024,
                max_entries: 64,
            },
            4096,
            1_000_000.0,
        )));
        let cfg = RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 1_000,
            default_query_limit: configured_limit,
            candidate_k: 64,
            ..Default::default()
        };
        let backend = DeterministicEvidenceBackend::for_mkkv(lookup);
        let mut rt = MindfallRuntime::new(
            Arc::clone(&store),
            backend,
            Some(Arc::clone(&embedder)),
            cfg.clone(),
        )
        .with_kv_page_session(Some(Arc::clone(&sess)))
        .with_kv_page_store(Some(Arc::clone(&ps_dual)));

        let turn = rt.run_turn(BOUNDARY_QUERY).unwrap();

        // Store B: ONLY a single-chunk page covering the needle memory!
        let ps_single = Arc::new(MemoryPageStore::open(case_dir.join("pages_single")).unwrap());
        publish_mkkv_bundle_page(
            &ps_single,
            "page_needle_only",
            &[needle_id],
            &raw_needle,
            &blob2,
        );
        let mut lookup_single = HashMap::new();
        lookup_single.insert("page_needle_only".to_string(), raw_needle);
        let sess_single = Arc::new(std::sync::Mutex::new(MongrelKvPageSession::new(
            WorkingSetBudget {
                max_bytes: 256 * 1024 * 1024,
                max_entries: 64,
            },
            4096,
            1_000_000.0,
        )));
        let mut rt_single = MindfallRuntime::new(
            Arc::clone(&store),
            DeterministicEvidenceBackend::for_mkkv(lookup_single),
            Some(Arc::clone(&embedder)),
            cfg,
        )
        .with_kv_page_session(Some(sess_single))
        .with_kv_page_store(Some(ps_single));
        let turn_single = rt_single.run_turn(BOUNDARY_QUERY).unwrap();
        let needle_only_matched =
            turn_single.injected_page_ref.as_deref() == Some("page_needle_only");

        let desired_count = turn.desired_evidence_ids.len();
        let needle_in_desired = turn.desired_evidence_ids.contains(&needle_id);
        let selected_count = turn.selected_evidence_ids.len();
        let needle_in_selected = turn.selected_evidence_ids.contains(&needle_id);
        let answer_exact = turn.final_answer.contains(NEEDLE_ANSWER_CODE);

        eprintln!(
            "  [Part2-MKKV] rank={rank:>2} (raw={verified_rank:>2}) limit={configured_limit} desired={desired_count:>2} needle_des={needle_in_desired:<5} sel_ref={:?} needle_sel={needle_in_selected:<5} needle_only={needle_only_matched:<5} acc={}",
            turn.injected_page_ref,
            if answer_exact { "1.0" } else { "0.0" }
        );

        results.push(RankBoundaryMkkvResult {
            target_rank_1_indexed: rank,
            configured_query_limit: configured_limit,
            verified_raw_retrieval_rank: verified_rank,
            needle_memory_id: needle_id,
            desired_evidence_count: desired_count,
            needle_in_desired_ids: needle_in_desired,
            selected_page_ref: turn.injected_page_ref,
            selected_evidence_count: selected_count,
            needle_in_selected_page: needle_in_selected,
            needle_only_page_matched: needle_only_matched,
            execution_route: format!("{:?}", turn.execution_route),
            answer: turn.final_answer,
            answer_exact_match: answer_exact,
        });
    }
    results
}

fn run_large_chunk_256mib_safety(work_root: &Path) -> Vec<LargeChunk256MibCase> {
    eprintln!(
        "[Part2-256MiB] Testing large chunks (db_4m.db scale: ~500 tok/chunk * 15-20 chunks)..."
    );
    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(ConstantQueryEmbedder);
    let mut out = Vec::new();

    // 65 padding words -> ~450 estimated tokens per chunk -> 15 chunks = ~6,800 tokens (reproduces
    // db_4m.db's exact 6,783-token live catch where 15 chunks exceeded 256 MiB expanded FP32!).
    let padding_words = 65usize;
    for (family, configured_limit) in [
        (HybridFamily::Qwen4, 15usize),
        (HybridFamily::Qwen4, 20usize),
        (HybridFamily::Cascade, 15usize),
        (HybridFamily::Cascade, 20usize),
    ] {
        let case_dir = work_root.join(format!(
            "part2_256mib_{}_lim{configured_limit}",
            family.as_str()
        ));
        // Put the required needle at rank 1 so top-ranked packing MUST preserve it and answer accurately!
        let (store, needle_id, ranked_ids) =
            build_rank_controlled_store(&case_dir.join("db"), 1, padding_words);
        let page_store = Arc::new(MemoryPageStore::open(case_dir.join("pages")).unwrap());
        let sample_chunk = store.get_memory(needle_id).unwrap().unwrap().content;
        let per_chunk_toks = estimate_model_tokens(&sample_chunk);

        let cfg = RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 1_000,
            default_query_limit: configured_limit,
            candidate_k: 64,
            max_hybrid_page_bytes: Some(MAX_HYBRID_PAGE_BYTES),
            hybrid_disk_recurrent_quant: HybridRecurrentQuant::Int8Group32,
            hybrid_separator: Some(HYBRID_SEP.into()),
            ..Default::default()
        };

        let contract = make_family_contract(family);
        let snap = store.begin_turn_snapshot();
        let packed = pack_ordered_hybrid_prefix_with_options(
            &store,
            &cfg,
            Some(&embedder),
            BOUNDARY_QUERY,
            Some("You answer strictly from injected memory evidence."),
            HYBRID_SEP,
            snap.snapshot(),
            1_000,
            Some(family),
            Some(MAX_HYBRID_PAGE_BYTES as u64),
            contract.hybrid_budget_geometry(),
            None,
        )
        .unwrap()
        .expect("packed prefix should exist");

        let packed_ids: Vec<i64> = packed
            .ordered_revisions
            .iter()
            .map(|r| r.memory_id)
            .collect();
        let strict_order = packed_ids
            .iter()
            .zip(ranked_ids.iter())
            .all(|(a, b)| a == b);
        let full_prompt = format!(
            "You answer strictly from injected memory evidence.{}{HYBRID_SEP}{BOUNDARY_QUERY}",
            packed.packed_evidence
        );
        let n_pos = estimate_model_tokens(&full_prompt).max(4) as u32;
        let (wire_b, exp_b) = match family {
            HybridFamily::Qwen4 => {
                let (h, rows) = qwen4_35b_geometry(Qwen4KvType::Q8_0, n_pos, 128);
                let est =
                    estimate_mhsp_page_sizes(&h, &rows, n_pos, HybridRecurrentQuant::Int8Group32)
                        .unwrap();
                (est.wire_total_bytes, est.expanded_total_bytes)
            }
            HybridFamily::Cascade => {
                let h = cascade_large_geometry(CascadeKvType::Q8_0);
                estimate_chsp_page_sizes(&h, n_pos, HybridRecurrentQuant::Int8Group32)
            }
        };
        let exceeds = wire_b > MAX_HYBRID_PAGE_BYTES as u64 || exp_b > MAX_HYBRID_PAGE_BYTES as u64;

        let backend = DeterministicEvidenceBackend::for_hybrid(family, true);
        let mut rt = MindfallRuntime::new(
            Arc::clone(&store),
            backend,
            Some(Arc::clone(&embedder)),
            cfg,
        )
        .with_kv_page_store(Some(Arc::clone(&page_store)));

        let cap_res = rt.capture_hybrid_state_for_question(
            BOUNDARY_QUERY,
            Some("You answer strictly from injected memory evidence."),
            Some(HYBRID_SEP),
            8192,
            None,
            None,
            Some("det-model"),
            &page_store,
            None,
        );
        let (capture_ok, capture_err) = match cap_res {
            Ok(HybridCaptureOutcome::Published { .. }) => (true, None),
            Ok(HybridCaptureOutcome::NoHits) => (false, Some("NoHits".into())),
            Err(e) => (false, Some(e.to_string())),
        };
        let (selected_ok, route_str, answer_ok) = if capture_ok {
            let turn = rt.run_turn_with_hybrid_state(BOUNDARY_QUERY).unwrap();
            (
                turn.injected_page_ref.is_some(),
                format!("{:?}", turn.execution_route),
                turn.final_answer.contains(NEEDLE_ANSWER_CODE),
            )
        } else {
            (false, "CaptureFailedOverflow".into(), false)
        };

        eprintln!(
            "  [Part2-256MiB-{}] lim={configured_limit:>2} packed={} est_toks={n_pos} wire={:.2}MiB exp_fp32={:.2}MiB exceeds256={exceeds:<5} cap_ok={capture_ok:<5} sel_ok={selected_ok:<5} acc={}",
            family.as_str().to_uppercase(),
            packed.ordered_revisions.len(),
            wire_b as f64 / (1024.0 * 1024.0),
            exp_b as f64 / (1024.0 * 1024.0),
            if answer_ok { "1.0" } else { "0.0" }
        );

        out.push(LargeChunk256MibCase {
            family: family.as_str().to_string(),
            configured_query_limit: configured_limit,
            total_available_chunks: ranked_ids.len(),
            per_chunk_est_tokens: per_chunk_toks,
            packed_chunk_count: packed.ordered_revisions.len(),
            packed_evidence_bytes: packed.packed_evidence.len(),
            packed_est_tokens: n_pos as usize,
            estimated_wire_bytes: wire_b,
            estimated_expanded_fp32_bytes: exp_b,
            exceeds_256mib_cap: exceeds,
            capture_succeeded: capture_ok,
            capture_error: capture_err,
            selected_ok,
            execution_route: route_str,
            rank1_needle_preserved: packed_ids.first() == Some(&needle_id),
            answer_exact_match: answer_ok,
            strict_retrieval_order_preserved: strict_order,
        });
    }
    out
}

fn run_part2_limit15_boundary(work_root: &Path) -> Part2Report {
    eprintln!(
        "[Part2-Limit15] Running deterministic Ranks 14/15/16/17 boundary & 256 MiB tests..."
    );
    let p2_dir = work_root.join("part2_limit15");
    fs::create_dir_all(&p2_dir).unwrap();

    // Baseline check: `RuntimeConfig::default()` (`default_query_limit = 5`) on small chunks
    // verifies default packed chunk count is preserved (15).
    let (base_store, _nid, _rids) = build_rank_controlled_store(&p2_dir.join("default_db"), 14, 0);
    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(ConstantQueryEmbedder);
    let default_cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 1_000,
        ..Default::default()
    };
    let snap = base_store.begin_turn_snapshot();
    let default_packed = pack_ordered_hybrid_prefix(
        &base_store,
        &default_cfg,
        Some(&embedder),
        BOUNDARY_QUERY,
        None,
        HYBRID_SEP,
        snap.snapshot(),
        1_000,
    )
    .unwrap()
    .unwrap();
    let default_limit_baseline_packed_chunks = default_packed.ordered_revisions.len();

    let mhsp_rank_boundary = run_hybrid_boundary_for_family(&p2_dir, HybridFamily::Qwen4);
    let chsp_rank_boundary = run_hybrid_boundary_for_family(&p2_dir, HybridFamily::Cascade);
    let mkkv_rank_boundary = run_mkkv_boundary(&p2_dir);
    let large_chunk_256mib_safety = run_large_chunk_256mib_safety(&p2_dir);

    Part2Report {
        default_limit_baseline_packed_chunks,
        mhsp_rank_boundary,
        chsp_rank_boundary,
        mkkv_rank_boundary,
        large_chunk_256mib_safety,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FullBenchReport {
    phase: String,
    git_commit: String,
    git_dirty: bool,
    filesystem_root: String,
    part1_geometric_compaction: Part1Report,
    part2_limit15_boundary: Part2Report,
}

fn git_info() -> (String, bool) {
    let commit = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into());
    let dirty = Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| !o.stdout.is_empty())
        .unwrap_or(false);
    (commit, dirty)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut output_path: Option<PathBuf> = None;
    let mut phase = "before".to_string();
    let mut work_dir_opt: Option<PathBuf> = None;
    let mut part2_only = false;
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
            "--work-dir" => {
                i += 1;
                work_dir_opt = Some(PathBuf::from(&args[i]));
            }
            "--part2-only" => {
                part2_only = true;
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
            "/var/tmp/caelum_geo_limit15_{}_{}",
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
        "=== Caelum Follow-Up #2 Bench (phase={phase}, commit={git_commit}, dirty={git_dirty}, work_root={}) ===",
        work_root.display()
    );

    if part2_only {
        let part2 = run_part2_limit15_boundary(&work_root);
        let json = serde_json::to_string_pretty(&part2).unwrap();
        if let Some(ref out) = output_path {
            if let Some(parent) = out.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(out, &json).unwrap();
            eprintln!("Wrote Part 2 report to {}", out.display());
        } else {
            println!("{json}");
        }
        return;
    }

    let part1 = run_part1_geometric_scaling(&work_root);
    let part2 = run_part2_limit15_boundary(&work_root);

    let report = FullBenchReport {
        phase,
        git_commit,
        git_dirty,
        filesystem_root: work_root.display().to_string(),
        part1_geometric_compaction: part1,
        part2_limit15_boundary: part2,
    };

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
