//! Caelum Milestone B Follow-Up Regression Tests:
//! 1. Hot-key index degeneration elimination (MKKV O(1) exact-bundle + provably-exact
//!    branch-and-bound partial coverage + superpage exclusion + hybrid exact-bundle lookup).
//! 2. `PrefixKvCacheIndex` append-only checksummed delta WAL + periodic atomic checkpoint
//!    compaction (O(1) write amplification, torn-tail recovery, fail-closed corruption checks,
//!    multi-writer/watcher tombstone preservation, cross-store isolation, and concurrency).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use mindfall::adaptive_router::ExecutionRoute;
use mindfall::hybrid_state_page::{HybridEnvelope, HybridFamily, HybridRecurrentQuant};
use mindfall::kv_economics::{BoltKvGeometry, MongrelKvScope};
use mindfall::memory_page::{
    compute_combined_checksum, encode_mongrel_kv_blob_v2, invalidate_sync_report_kv_cache,
    quantize_tensor_to_mongrel_kv, sha256_bytes_hex, KvQuantKind, MemoryPageManifest,
    MemoryPageStore, MongrelKvLayerBlob, MongrelKvPageBlob, MongrelKvPageSession,
    MongrelKvPrefixKeyInput, OrderedRevision, PagePayload, PrefixKvCacheIndex,
    PrefixObservationClass, PreparedKvPage, MONGREL_KV_VERSION_V2, PAGE_CATALOG_FILENAME,
    PREFIX_KV_INDEX_FILENAME, PREFIX_KV_INDEX_WAL_FILENAME,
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
use mindfall::store::{MemoryInput, MindfallStore};
use mindfall::tokenizer::encode_boosted_sparse_terms;
use mindfall::working_set::WorkingSetBudget;

const TOK_FP: &str = "tok_fp_followup_v1";
const MODEL_FP: &str = "model_fp_followup_v1";
const HYBRID_TOK_FP_HEX: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const HYBRID_MODEL_FP_HEX: &str =
    "2222222222222222222222222222222222222222222222222222222222222222";
const HYBRID_ZERO_ADAPTER_HEX: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

struct RecordingKvBackend {
    current: Vec<LlamaToken>,
    cursor: usize,
    kv_pos: usize,
    pending_ref: Option<String>,
    injected_refs: Vec<String>,
    injected_superpages: Vec<bool>,
    injected_constituents: Vec<Vec<i64>>,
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
            injected_superpages: Vec::new(),
            injected_constituents: Vec::new(),
            family_contract: None,
        }
    }

    fn with_family_contract(mut self, c: FamilyContract) -> Self {
        self.family_contract = Some(c);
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
        self.injected_superpages.push(page.is_superpage());
        self.injected_constituents
            .push(page.constituent_memory_ids().to_vec());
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

#[allow(clippy::too_many_arguments)]
fn write_mkkv_page(
    root: &Path,
    page_ref: &str,
    tenant_id: i64,
    repo_id: i64,
    primary_memory_id: i64,
    constituents: &[i64],
    policy_generation: u64,
    revision_id: i64,
    valid_from_ts: i64,
    raw_bytes: &[u8],
    content_hash: &str,
    checksum: &str,
    blob: &[u8],
) -> MemoryPageManifest {
    let manifest = MemoryPageManifest {
        memory_id: primary_memory_id,
        revision_id,
        parent_id: None,
        lineage_id: primary_memory_id,
        principal_scope: (tenant_id, repo_id),
        policy_generation,
        transaction_generation: 1,
        valid_from_ts,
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
    fs::write(root.join(format!("{page_ref}.raw")), raw_bytes).unwrap();
    fs::write(root.join(format!("{page_ref}.lat")), blob).unwrap();
    fs::write(
        root.join(format!("{page_ref}.manifest.json")),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    manifest
}

fn mem_input(
    id: i64,
    repo_id: i64,
    symbol: &str,
    content: &str,
    valid_from_ts: i64,
) -> MemoryInput {
    MemoryInput {
        id,
        tenant_id: 1,
        repo_id,
        state: "active".into(),
        memory_kind: "code_chunk".into(),
        origin_lineage_id: id,
        symbol_path: symbol.into(),
        content: content.into(),
        dense_vec: None,
        sparse_terms: encode_boosted_sparse_terms(content, 2.5),
        valid_from_ts,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: valid_from_ts,
        superseded_by: None,
        trust_ring: mindfall::store::MemoryTrustRing::AssistantDerived,
    }
}

fn make_prefix_key_input(n: usize) -> MongrelKvPrefixKeyInput {
    MongrelKvPrefixKeyInput {
        tenant_id: 1,
        repo_id: 1,
        snapshot_epoch: 1,
        policy_generation: 1,
        ordered_revisions: vec![
            (1, 1, "h_a".into()),
            (2, 1, "h_b".into()),
            (1_000 + n as i64, 1, format!("h_leaf_{n:05}")),
        ],
        tokenizer_fingerprint: TOK_FP.into(),
        model_fingerprint: MODEL_FP.into(),
        adapter_fingerprint: None,
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int4Group32,
        position_contract: "zero_based_v1".into(),
        format_version: Some(MONGREL_KV_VERSION_V2),
        layer_quants: None,
        system_prompt_sha256: None,
    }
}

fn oracle_rank_all(
    manifests: &[MemoryPageManifest],
    tenant_id: i64,
    desired: &[i64],
    desired_first_valid_from: Option<i64>,
    inactive: &HashSet<i64>,
    excluded: &HashSet<i64>,
) -> Vec<String> {
    let rank_map: HashMap<i64, usize> =
        desired.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let lookup_set: HashSet<i64> = desired
        .iter()
        .copied()
        .chain(inactive.iter().copied())
        .collect();

    let mut tenant_m: Vec<(&MemoryPageManifest, Vec<i64>)> = Vec::new();
    let mut foreign_refs: Vec<String> = Vec::new();
    for m in manifests {
        if m.representation_kind != "mongrel_kv" || m.quantization != "mixed_v2" {
            continue;
        }
        let Ok(cids) = m.resolve_constituent_memory_ids(&[], &[]) else {
            continue;
        };
        if !cids.iter().any(|id| lookup_set.contains(id)) {
            continue;
        }
        if m.principal_scope.0 == tenant_id {
            tenant_m.push((m, cids));
        } else {
            foreign_refs.push(m.payload_reference.clone());
        }
    }
    if tenant_m.is_empty() {
        foreign_refs.sort();
        foreign_refs.dedup();
        return foreign_refs;
    }

    let mut scored = Vec::new();
    for (m, cids) in tenant_m {
        if !excluded.is_empty()
            && (excluded.contains(&m.memory_id) || cids.iter().any(|id| excluded.contains(id)))
        {
            continue;
        }
        let mut seen = HashSet::new();
        let mut matched = 0usize;
        let mut weighted = 0u64;
        let mut hits_inactive = false;
        for &cid in &cids {
            if seen.insert(cid) {
                if let Some(&rank) = rank_map.get(&cid) {
                    matched += 1;
                    weighted += 1_000_000u64 / ((rank as u64) + 1);
                } else if inactive.contains(&cid) {
                    hits_inactive = true;
                }
            }
        }
        let score = if matched == 0 {
            if !hits_inactive {
                continue;
            }
            (false, 0u64, 0usize, cids.len(), false, 0usize, usize::MAX)
        } else {
            let unwanted = cids.len().saturating_sub(matched);
            let ordered_prefix = cids
                .iter()
                .zip(desired.iter())
                .take_while(|(a, b)| a == b)
                .count();
            let exact_ordered = !desired.is_empty()
                && cids.as_slice() == desired
                && desired_first_valid_from.is_none_or(|ts| m.valid_from_ts == ts);
            let exact_prefix =
                !cids.is_empty() && cids.len() <= desired.len() && ordered_prefix == cids.len();
            let primary_rank = rank_map.get(&m.memory_id).copied().unwrap_or(usize::MAX);
            (
                exact_ordered,
                weighted,
                matched,
                unwanted,
                exact_prefix,
                ordered_prefix,
                primary_rank,
            )
        };
        scored.push((m, score));
    }
    scored.sort_by(|a, b| {
        b.1 .0
            .cmp(&a.1 .0)
            .then_with(|| b.1 .1.cmp(&a.1 .1))
            .then_with(|| b.1 .2.cmp(&a.1 .2))
            .then_with(|| a.1 .3.cmp(&b.1 .3))
            .then_with(|| b.1 .4.cmp(&a.1 .4))
            .then_with(|| b.1 .5.cmp(&a.1 .5))
            .then_with(|| a.1 .6.cmp(&b.1 .6))
            .then_with(|| b.0.policy_generation.cmp(&a.0.policy_generation))
            .then_with(|| b.0.revision_id.cmp(&a.0.revision_id))
            .then_with(|| b.0.valid_from_ts.cmp(&a.0.valid_from_ts))
            .then_with(|| a.0.payload_reference.cmp(&b.0.payload_reference))
    });
    scored
        .into_iter()
        .map(|(m, _)| m.payload_reference.clone())
        .collect()
}

struct XorShift64(u64);
impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn gen_range(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

#[test]
fn hotkey_exact_and_partial_oracle_equivalence_randomized_1000_queries() {
    let dir = tempfile::tempdir().unwrap();
    let page_store = MemoryPageStore::open(dir.path().join("pages")).unwrap();
    let blob = make_mkkv_v2_blob(2);
    let raw = b"oracle_equiv_payload".to_vec();
    let content_hash = sha256_bytes_hex(&raw);
    let checksum = compute_combined_checksum(&raw, Some(&blob));

    let mut rng = XorShift64(0xCAFE_BABE_1234_5678);
    let mut manifests = Vec::new();
    let pool: Vec<i64> = (1..=32).collect();

    // Seed adversarial hot-key / reversed / singleton / multi-length / tie-breaker pages.
    type FixedBundleSpec<'a> = (&'a str, i64, Vec<i64>, u64, i64, i64);
    let fixed_bundles: Vec<FixedBundleSpec<'_>> = vec![
        ("p_sing_a_1", 1, vec![1], 2, 100, 1_000),
        ("p_sing_a_2", 1, vec![1], 4, 100, 1_000),
        ("p_sing_b_1", 2, vec![2], 3, 100, 1_000),
        ("p_pair_ab_old", 1, vec![1, 2], 5, 100, 900),
        ("p_pair_ab_cur", 1, vec![1, 2], 5, 100, 1_000),
        ("p_pair_ba_rev", 2, vec![2, 1], 6, 101, 1_000),
        ("p_tri_abc_1", 1, vec![1, 2, 3], 3, 100, 1_000),
        ("p_tri_abc_2", 1, vec![1, 2, 3], 3, 100, 900),
        ("p_tri_bca", 2, vec![2, 3, 1], 5, 102, 1_000),
        ("p_foreign_only", 30, vec![30], 9, 999, 1_000),
    ];
    for (pref, prim, cids, pg, rev, vf) in fixed_bundles {
        let tid = if pref == "p_foreign_only" { 2 } else { 1 };
        let m = write_mkkv_page(
            page_store.root(),
            pref,
            tid,
            1,
            prim,
            &cids,
            pg,
            rev,
            vf,
            &raw,
            &content_hash,
            &checksum,
            &blob,
        );
        manifests.push(m);
    }

    for i in 0..380usize {
        let len = 1 + rng.gen_range(5);
        let mut cids = Vec::with_capacity(len);
        // 75% share hot key 1, 45% also share hot key 2!
        if rng.gen_range(100) < 75 {
            cids.push(1);
        }
        if cids.len() < len && rng.gen_range(100) < 45 {
            cids.push(2);
        }
        while cids.len() < len {
            let pick = pool[rng.gen_range(pool.len())];
            if !cids.contains(&pick) {
                cids.push(pick);
            }
        }
        // Randomly permute constituents so primary_rank & ordered_prefix_len vary widely!
        for j in (1..cids.len()).rev() {
            let swap = rng.gen_range(j + 1);
            cids.swap(j, swap);
        }
        let prim = cids[0];
        let pg = 1 + rng.gen_range(6) as u64;
        let rev = 100 + rng.gen_range(4) as i64;
        let vf = [900i64, 1_000, 1_100][rng.gen_range(3)];
        let pref = format!("p_rand_{i:04}");
        let m = write_mkkv_page(
            page_store.root(),
            &pref,
            1,
            1,
            prim,
            &cids,
            pg,
            rev,
            vf,
            &raw,
            &content_hash,
            &checksum,
            &blob,
        );
        manifests.push(m);
    }

    assert_eq!(page_store.rebuild_page_catalog().unwrap(), manifests.len());

    // Run 1,000 randomized queries comparing FULL ranked output sequence against brute-force oracle!
    for q in 0..1_000usize {
        let mut desired = Vec::new();
        if q % 31 == 0 {
            // Test foreign-only collision cleanly.
            desired.push(30);
        } else {
            let d_len = if q % 25 == 0 { 0 } else { 1 + rng.gen_range(5) };
            desired.reserve(d_len);
            if d_len > 0 && rng.gen_range(100) < 60 {
                desired.push(1);
            }
            while desired.len() < d_len {
                let id = 1 + rng.gen_range(34) as i64; // includes uncompiled 33, 34!
                if !desired.contains(&id) {
                    desired.push(id);
                }
            }
        }
        let mut inactive = HashSet::new();
        if q % 5 == 0 {
            let inact_count = 1 + rng.gen_range(3);
            for _ in 0..inact_count {
                let id = 1 + rng.gen_range(34) as i64;
                if !desired.contains(&id) {
                    inactive.insert(id);
                }
            }
        }
        let desired_vf = match q % 4 {
            0 => Some(1_000),
            1 => Some(900),
            2 => Some(1_100),
            _ => None,
        };
        let batch_size = [1usize, 2, 3, 7][q % 4];

        let expected = oracle_rank_all(
            &manifests,
            1,
            &desired,
            desired_vf,
            &inactive,
            &HashSet::new(),
        );
        let mut cursor = page_store
            .open_mkkv_candidate_cursor(1, desired.clone(), desired_vf, inactive.clone())
            .unwrap();
        let mut got = Vec::new();
        loop {
            let batch = page_store
                .next_ranked_mkkv_candidates(&mut cursor, batch_size)
                .unwrap();
            if batch.is_empty() {
                break;
            }
            got.extend(batch);
        }
        assert_eq!(
            got, expected,
            "full ranked sequence mismatch on randomized query #{q}: desired={desired:?} vf={desired_vf:?} inactive={inactive:?}"
        );

        // Also verify mid-stream superpage `exclude_memory_ids` equivalence on every 10th query!
        if q % 10 == 0 && !desired.is_empty() {
            let excl = HashSet::from([desired[0]]);
            let mut cursor_ex = page_store
                .open_mkkv_candidate_cursor(1, desired.clone(), desired_vf, inactive.clone())
                .unwrap();
            let first = page_store
                .next_ranked_mkkv_candidates(&mut cursor_ex, 1)
                .unwrap();
            cursor_ex.exclude_memory_ids(excl.iter().copied());
            let mut rest_got = Vec::new();
            loop {
                let b = page_store
                    .next_ranked_mkkv_candidates(&mut cursor_ex, 2)
                    .unwrap();
                if b.is_empty() {
                    break;
                }
                rest_got.extend(b);
            }
            let expected_after: Vec<String> =
                oracle_rank_all(&manifests, 1, &desired, desired_vf, &inactive, &excl)
                    .into_iter()
                    .filter(|r| !first.contains(r))
                    .collect();
            assert_eq!(
                rest_got, expected_after,
                "post-exclude_memory_ids sequence mismatch on query #{q}"
            );
        }
    }
    // Also verify large (>16) and duplicate desired_memory_ids match brute-force oracle!
    let large_desired: Vec<i64> = (1..=22).collect();
    let expected_large = oracle_rank_all(
        &manifests,
        1,
        &large_desired,
        Some(1_000),
        &HashSet::new(),
        &HashSet::new(),
    );
    let mut cur_large = page_store
        .open_mkkv_candidate_cursor(1, large_desired, Some(1_000), HashSet::new())
        .unwrap();
    let mut got_large = Vec::new();
    loop {
        let b = page_store
            .next_ranked_mkkv_candidates(&mut cur_large, 8)
            .unwrap();
        if b.is_empty() {
            break;
        }
        got_large.extend(b);
    }
    assert_eq!(got_large, expected_large);

    let dup_desired = vec![1, 1, 2, 2, 3];
    let dedup_desired = vec![1, 2, 3];
    let expected_dup = oracle_rank_all(
        &manifests,
        1,
        &dedup_desired,
        Some(1_000),
        &HashSet::new(),
        &HashSet::new(),
    );
    let mut cur_dup = page_store
        .open_mkkv_candidate_cursor(1, dup_desired, Some(1_000), HashSet::new())
        .unwrap();
    let mut got_dup = Vec::new();
    loop {
        let b = page_store
            .next_ranked_mkkv_candidates(&mut cur_dup, 8)
            .unwrap();
        if b.is_empty() {
            break;
        }
        got_dup.extend(b);
    }
    assert_eq!(got_dup, expected_dup);
}

#[test]
fn hotkey_o1_examined_and_manifest_opens_at_2000_pages_exact_and_partial_and_fallthrough() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(MindfallStore::create(dir.path().join("db"), 32).unwrap());
    let page_store = Arc::new(MemoryPageStore::open(dir.path().join("pages")).unwrap());
    let blob = make_mkkv_v2_blob(2);
    let raw = b"hotkey_2000_payload".to_vec();
    let content_hash = sha256_bytes_hex(&raw);
    let checksum = compute_combined_checksum(&raw, Some(&blob));

    let mut mems = vec![
        mem_input(1, 1, "hk::a", "hka1 hka2 hka3", 1_000),
        mem_input(2, 1, "hk::b", "hkb1 hkb2 padb", 1_000),
        mem_input(3, 1, "hk::z", "hkznovel padz1 padz2", 1_000),
        mem_input(4, 1, "hk::y", "hkynovel pady1 pady2", 1_000),
        mem_input(5, 1, "hk::fonly", "hkforeignonly padf1 padf2", 1_000),
        mem_input(6, 1, "hk::sup_b", "hksupb1 hksupb2 padsb", 1_000),
    ];
    let mut all_manifests = Vec::new();
    for k in 0..1_000usize {
        let c_id = 1_000 + k as i64;
        mems.push(mem_input(
            c_id,
            1,
            &format!("hk::c_{k:04}"),
            &format!("hkc{k:04} padc1 padc2"),
            1_000,
        ));
        let pg = 1 + ((k * 37 + 13) % 17) as u64;
        let rev = 1_000 + (k % 5) as i64;
        all_manifests.push(write_mkkv_page(
            page_store.root(),
            &format!("page_abc_{k:04}"),
            1,
            1,
            1,
            &[1, 2, c_id],
            pg,
            rev,
            1_000,
            &raw,
            &content_hash,
            &checksum,
            &blob,
        ));

        let d_id = 50_000 + (k as i64) * 2;
        let e_id = d_id + 1;
        mems.push(mem_input(
            d_id,
            1,
            &format!("hk::d_{k:04}"),
            &format!("hkda{k:04} hkdb{k:04} padd"),
            1_000,
        ));
        mems.push(mem_input(
            e_id,
            1,
            &format!("hk::e_{k:04}"),
            &format!("hke{k:04} pade1 pade2"),
            1_000,
        ));
        all_manifests.push(write_mkkv_page(
            page_store.root(),
            &format!("page_ade_{k:04}"),
            1,
            1,
            1,
            &[1, d_id, e_id],
            pg,
            rev,
            1_000,
            &raw,
            &content_hash,
            &checksum,
            &blob,
        ));
    }
    // Add an unauthorized repo-2 page with HIGHER policy_generation than every repo-1 [1,2,C] page
    // to prove lazy fallthrough rejects unauthorized top candidate and picks exact repo-1 #2!
    mems.push(mem_input(
        9_999,
        2,
        "hk::c_unauth",
        "hkcunauth padu1 padu2",
        1_000,
    ));
    all_manifests.push(write_mkkv_page(
        page_store.root(),
        "page_abc_0000_unauth_repo2",
        1,
        2,
        1,
        &[1, 2, 9_999],
        99,
        9_999,
        1_000,
        &raw,
        &content_hash,
        &checksum,
        &blob,
    ));
    // Foreign-tenant page referencing memory 5 (no tenant-1 page for 5).
    write_mkkv_page(
        page_store.root(),
        "page_foreign_t2",
        2,
        1,
        5,
        &[5],
        5,
        1_000,
        1_000,
        &raw,
        &content_hash,
        &checksum,
        &blob,
    );

    for chunk in mems.chunks(500) {
        store.insert_memory_batch(chunk).unwrap();
    }

    // Verify legacy v1 catalog header automatically triggers clean upgrade to v2!
    fs::write(
        page_store.root().join(PAGE_CATALOG_FILENAME),
        b"{\"op\":\"header\",\"version\":1}\n",
    )
    .unwrap();

    let sess = Arc::new(Mutex::new(MongrelKvPageSession::new(
        WorkingSetBudget::default(),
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

    // Warmup triggers v1 -> v2 catalog rebuild once.
    let q_exact_abc = "hka1 hka2 hka3 hkb1 hkb2 hkc0999";
    let w = rt.run_turn(q_exact_abc).unwrap();
    assert_eq!(w.execution_route, Some(ExecutionRoute::LatentKvInjection));
    assert_eq!(page_store.metrics_snapshot().catalog_rebuilds, 1);

    // 1. Exact bundle [A, B, C_999]: 1 catalog candidate examined, <=2 manifest opens!
    page_store.reset_metrics();
    rt.backend_mut().reset("EXACT_ABC");
    let out = rt.run_turn(q_exact_abc).unwrap();
    assert_eq!(out.execution_route, Some(ExecutionRoute::LatentKvInjection));
    assert_eq!(
        rt.backend().injected_refs.last().map(String::as_str),
        Some("page_abc_0999")
    );
    let m1 = page_store.metrics_snapshot();
    assert_eq!(m1.dir_scans, 0);
    assert_eq!(m1.catalog_candidates_examined, 1);
    assert!(m1.manifest_opens <= 2, "got {} opens", m1.manifest_opens);

    // 2. Partial [A, D_999, Y_new]: O(1) rarest-first hits page_ade_0999 directly!
    page_store.reset_metrics();
    rt.backend_mut().reset("PARTIAL_ADE");
    let out2 = rt
        .run_turn("hka1 hka2 hka3 hkda0999 hkdb0999 hkynovel")
        .unwrap();
    assert_eq!(
        out2.execution_route,
        Some(ExecutionRoute::LatentKvInjection)
    );
    assert_eq!(
        rt.backend().injected_refs.last().map(String::as_str),
        Some("page_ade_0999")
    );
    let m2 = page_store.metrics_snapshot();
    assert_eq!(m2.dir_scans, 0);
    assert!(
        m2.catalog_candidates_examined <= 2,
        "expected O(1) examined, got {}",
        m2.catalog_candidates_examined
    );
    assert!(m2.manifest_opens <= 2, "got {} opens", m2.manifest_opens);

    // 3. Partial [A, B, Z_new]: top repo-2 candidate is unauthorized -> falls through to exact
    //    authorized repo-1 winner with O(1) manifest opens (<=3 vs 2,000)!
    let repo1_only: Vec<MemoryPageManifest> = all_manifests
        .iter()
        .filter(|m| m.principal_scope == (1, 1))
        .cloned()
        .collect();
    let expected_repo1_ranked = oracle_rank_all(
        &repo1_only,
        1,
        &[1, 2, 3],
        Some(1_000),
        &HashSet::new(),
        &HashSet::new(),
    );
    let expected_first_repo1 = expected_repo1_ranked[0].clone();
    let expected_second_repo1 = expected_repo1_ranked[1].clone();

    page_store.reset_metrics();
    rt.backend_mut().reset("PARTIAL_AB");
    let out3 = rt.run_turn("hka1 hka2 hka3 hkb1 hkb2 hkznovel").unwrap();
    assert_eq!(
        out3.execution_route,
        Some(ExecutionRoute::LatentKvInjection)
    );
    assert_eq!(
        rt.backend().injected_refs.last().map(String::as_str),
        Some(expected_first_repo1.as_str())
    );
    let m3 = page_store.metrics_snapshot();
    assert!(
        m3.catalog_candidates_examined <= 4,
        "expected O(1) examined on fallthrough, got {}",
        m3.catalog_candidates_examined
    );
    assert!(
        m3.manifest_opens <= 4,
        "expected O(1) manifest opens on repo-2 fallthrough, got {}",
        m3.manifest_opens
    );

    // 4. Retire the unique constituent C_k of `expected_first_repo1` -> falls through cleanly to #2!
    let first_manifest = repo1_only
        .iter()
        .find(|m| m.payload_reference == expected_first_repo1)
        .unwrap();
    let retired_c = first_manifest.constituent_memory_ids[2];
    store.retire_memory(retired_c, 1_500).unwrap();

    page_store.reset_metrics();
    rt.backend_mut().reset("PARTIAL_AB_AFTER_RETIRE");
    let out4 = rt.run_turn("hka1 hka2 hka3 hkb1 hkb2 hkznovel").unwrap();
    assert_eq!(
        out4.execution_route,
        Some(ExecutionRoute::LatentKvInjection)
    );
    assert_eq!(
        rt.backend().injected_refs.last().map(String::as_str),
        Some(expected_second_repo1.as_str())
    );
    let m4 = page_store.metrics_snapshot();
    assert!(
        m4.manifest_opens <= 6,
        "expected O(1) manifest opens on retired-constituent fallthrough, got {}",
        m4.manifest_opens
    );

    // 5. Foreign-tenant collision still fails closed!
    let mut rt_single = MindfallRuntime::new(
        Arc::clone(&store),
        RecordingKvBackend::new("FOREIGN"),
        None,
        RuntimeConfig {
            default_query_limit: 1,
            ..cfg.clone()
        },
    )
    .with_kv_page_store(Some(Arc::clone(&page_store)))
    .with_kv_page_session(Some(Arc::clone(&sess)))
    .with_kv_expected_fingerprints(Some(TOK_FP.into()), Some(MODEL_FP.into()), None);
    let foreign_err = rt_single.run_turn("hkforeignonly");
    assert!(
        foreign_err.is_err(),
        "forged cross-tenant page must fail closed, got {foreign_err:?}"
    );

    // 6. Superpage mode (kv_max_superpage_pages = 2): selects singleton [1], excludes 1
    //    (skipping all 2,000 hot-key pages sharing 1!), and composes with singleton [6]!
    write_mkkv_page(
        page_store.root(),
        "page_sing_1",
        1,
        1,
        1,
        &[1],
        99,
        9_999,
        1_000,
        &raw,
        &content_hash,
        &checksum,
        &blob,
    );
    write_mkkv_page(
        page_store.root(),
        "page_sing_6",
        1,
        1,
        6,
        &[6],
        99,
        9_999,
        1_000,
        &raw,
        &content_hash,
        &checksum,
        &blob,
    );
    page_store.rebuild_page_catalog().unwrap();
    let mut rt_sup = MindfallRuntime::new(
        Arc::clone(&store),
        RecordingKvBackend::new("SUPER_OK"),
        None,
        RuntimeConfig {
            default_query_limit: 2,
            kv_max_superpage_pages: 2,
            ..cfg
        },
    )
    .with_kv_page_store(Some(Arc::clone(&page_store)))
    .with_kv_page_session(Some(Arc::clone(&sess)))
    .with_kv_expected_fingerprints(Some(TOK_FP.into()), Some(MODEL_FP.into()), None);
    page_store.reset_metrics();
    let out_sup = rt_sup.run_turn("hka1 hka2 hka3 hksupb1 hksupb2").unwrap();
    assert_eq!(
        out_sup.execution_route,
        Some(ExecutionRoute::LatentKvInjection)
    );
    let sup_ref = rt_sup.backend().injected_refs.last().unwrap();
    assert!(
        sup_ref.starts_with("superpage:2:"),
        "expected composed 2-page superpage, got {sup_ref}"
    );
    assert_eq!(
        rt_sup.backend().injected_superpages.last().copied(),
        Some(true),
        "superpage mode must actually compose a multi-page superpage"
    );
    assert_eq!(
        rt_sup.backend().injected_constituents.last().cloned(),
        Some(vec![1, 6]),
        "superpage must compose both non-overlapping pages [1] and [6]"
    );
    let m_sup = page_store.metrics_snapshot();
    assert!(
        m_sup.manifest_opens <= 6,
        "superpage mode must skip overlapping hot-key pages via exclude_memory_ids, got {} opens",
        m_sup.manifest_opens
    );
}

#[test]
fn hybrid_exact_bundle_select_o1_at_500_pages_with_stale_and_corrupt_skip() {
    let dir = tempfile::tempdir().unwrap();
    let page_dir = dir.path().join("pages");
    let page_store = Arc::new(MemoryPageStore::open(&page_dir).unwrap());
    let db = Arc::new(MindfallStore::create(dir.path().join("db"), 16).unwrap());

    let mhsp = make_valid_mhsp_v2_bytes(4, 4096);
    let env = HybridEnvelope::decode(&mhsp).unwrap();
    let psha: String = env
        .prefix_token_sha256
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let raw = b"hybrid exact bundle payload".to_vec();
    let raw_hash = sha256_bytes_hex(&raw);
    let sys_sha = sha256_bytes_hex(b"sys_hyb_exact");
    let sep = "\u{241f}MINDFALL-SPLIT\u{241f}";
    let checksum = compute_combined_checksum(&raw, Some(&mhsp));

    let write_hybrid = |pref: &str, c_id: i64, c_hash: &str, pg: u64| {
        let m = MemoryPageManifest {
            memory_id: 1,
            revision_id: 1,
            parent_id: None,
            lineage_id: 1,
            principal_scope: (1, 1),
            policy_generation: pg,
            transaction_generation: 1,
            valid_from_ts: 100,
            valid_to_ts: VALID_OPEN_END,
            content_hash: raw_hash.clone(),
            source_byte_ranges: vec![(0, raw.len())],
            tokenizer_fingerprint: HYBRID_TOK_FP_HEX.into(),
            token_ids: Vec::new(),
            byte_token_map: Vec::new(),
            embedder_fingerprint: String::new(),
            representation_kind: "qwen4_hybrid_state".into(),
            model_fingerprint: HYBRID_MODEL_FP_HEX.into(),
            adapter_fingerprint: Some(HYBRID_ZERO_ADAPTER_HEX.into()),
            layer_set: vec![0, 1],
            shape: vec![1, 4, 2],
            dtype: "f16".into(),
            quantization: "qwen4_hybrid_state_v2".into(),
            position_contract: "zero_based_v1".into(),
            payload_reference: pref.into(),
            checksum: checksum.clone(),
            manifest_hmac_hex: None,
            manifest_schema: Some(2),
            ordered_revisions: vec![
                OrderedRevision {
                    memory_id: 1,
                    lineage_id: 1,
                    revision_id: 1,
                    repo_id: 1,
                    valid_from_ts: 100,
                    valid_to_ts: VALID_OPEN_END,
                    content_hash: raw_hash.clone(),
                },
                OrderedRevision {
                    memory_id: c_id,
                    lineage_id: c_id,
                    revision_id: c_id,
                    repo_id: 1,
                    valid_from_ts: 100,
                    valid_to_ts: VALID_OPEN_END,
                    content_hash: c_hash.to_string(),
                },
            ],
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
        fs::write(page_dir.join(format!("{pref}.raw")), &raw).unwrap();
        fs::write(page_dir.join(format!("{pref}.lat")), &mhsp).unwrap();
        fs::write(
            page_dir.join(format!("{pref}.manifest.json")),
            serde_json::to_vec(&m).unwrap(),
        )
        .unwrap();
    };

    for k in 0..500usize {
        let c_id = 1_000 + k as i64;
        write_hybrid(&format!("hs_q_{k:04}"), c_id, &format!("h_c_{k:04}"), 1);
    }
    // Add a higher-policy duplicate for k=499 that we will corrupt on disk to verify skip!
    write_hybrid("hs_q_0499_corrupt", 1_499, "h_c_0499", 9);
    assert_eq!(page_store.rebuild_page_catalog().unwrap(), 501);
    fs::write(page_dir.join("hs_q_0499_corrupt.manifest.json"), b"{bad").unwrap();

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
    let packed = PackedHybridPrefix {
        packed_evidence: "hybrid".into(),
        ordered_revisions: vec![
            OrderedRevision {
                memory_id: 1,
                lineage_id: 1,
                revision_id: 1,
                repo_id: 1,
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                content_hash: raw_hash,
            },
            OrderedRevision {
                memory_id: 1_499,
                lineage_id: 1_499,
                revision_id: 1_499,
                repo_id: 1,
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                content_hash: "h_c_0499".into(),
            },
        ],
        raw_bytes: raw,
        question: "q".into(),
        system_prompt: Some("sys_hyb_exact".into()),
        system_prompt_sha256: sys_sha,
        question_sha256: sha256_bytes_hex(b"q"),
        messages: Vec::new(),
        separator: sep.into(),
    };
    let rt = MindfallRuntime::new(
        db,
        RecordingKvBackend::new("HYB").with_family_contract(contract),
        None,
        RuntimeConfig {
            tenant_id: 1,
            default_repo_id: 1,
            now_ns: 100,
            ..Default::default()
        },
    )
    .with_kv_page_store(Some(Arc::clone(&page_store)));

    page_store.reset_metrics();
    let sel = rt
        .select_hybrid_page(HybridFamily::Qwen4, &packed, &page_store)
        .unwrap()
        .expect("must select hs_q_0499 skipping corrupt peer");
    assert_eq!(sel.page_ref, "hs_q_0499");
    let m = page_store.metrics_snapshot();
    assert_eq!(m.dir_scans, 0);
    assert_eq!(m.catalog_candidates_examined, 2);
    assert!(
        m.manifest_opens <= 3,
        "hybrid exact-bundle selection must open O(1) manifests (<=3 vs 501), got {}",
        m.manifest_opens
    );

    // Marking memory 1_499 stale causes select_hybrid_page to skip it cleanly!
    page_store
        .mark_composite_pages_stale_for_memories(&[1_499])
        .unwrap();
    assert!(rt
        .select_hybrid_page(HybridFamily::Qwen4, &packed, &page_store)
        .unwrap()
        .is_none());
}

#[test]
fn prefix_wal_o1_write_amplification_and_periodic_compaction() {
    let dir = tempfile::tempdir().unwrap();
    let store = MemoryPageStore::open(dir.path().join("pages")).unwrap();
    let mut idx = PrefixKvCacheIndex::new();
    let mut keys = Vec::with_capacity(2_000);
    let mut cum_bytes: u64 = 0;
    let mut saw_wal_present = false;
    let mut saw_compaction = false;
    let mut prev_wal_len: u64 = 0;

    for n in 1..=2_000usize {
        let inp = make_prefix_key_input(n);
        let pref = format!("p_wal_{n:05}");
        let k = idx.insert(&inp, pref.clone(), 4096, 128, None).unwrap();
        keys.push((k, pref));
        let snap = idx.snapshot_for_persist();
        let (path, nb) = PrefixKvCacheIndex::save_snapshot_to_store(&snap, &store).unwrap();
        assert_eq!(
            path.file_name().and_then(|s| s.to_str()),
            Some(PREFIX_KV_INDEX_FILENAME)
        );
        cum_bytes += nb as u64;
        let wal_len = fs::metadata(store.root().join(PREFIX_KV_INDEX_WAL_FILENAME))
            .map(|m| m.len())
            .unwrap_or(0);
        if wal_len > 0 {
            saw_wal_present = true;
        }
        if prev_wal_len > 0 && wal_len == 0 {
            saw_compaction = true;
        }
        prev_wal_len = wal_len;
    }

    assert!(saw_wal_present, "WAL file must be used for O(1) appends");
    assert!(
        saw_compaction,
        "periodic atomic checkpoint compaction must trigger across 2,000 inserts"
    );

    let ckpt_len = fs::metadata(store.root().join(PREFIX_KV_INDEX_FILENAME))
        .unwrap()
        .len();
    let wal_len = fs::metadata(store.root().join(PREFIX_KV_INDEX_WAL_FILENAME))
        .map(|m| m.len())
        .unwrap_or(0);
    let disk_total = ckpt_len + wal_len;
    let wa = cum_bytes as f64 / disk_total as f64;
    assert!(
        wa < 10.0,
        "write amplification must be O(1) amortized (<10x, vs ~1000x quadratic), got {wa:.2}x (cum={cum_bytes}, disk={disk_total})"
    );

    // Cold reload verifies ALL 2,000 entries identically!
    let cold_store = MemoryPageStore::open(store.root()).unwrap();
    let mut reloaded = PrefixKvCacheIndex::load_from_store(&cold_store).unwrap();
    assert_eq!(reloaded.len(), 2_000);
    for (k, expected_ref) in &keys {
        assert_eq!(
            reloaded.get_entry(k).map(|e| e.page_ref.as_str()),
            Some(expected_ref.as_str())
        );
    }

    // First write after cold restart must ALSO append an O(1) WAL record (not rewrite full JSON)!
    let inp_2001 = make_prefix_key_input(2_001);
    let key_2001 = reloaded
        .insert(&inp_2001, "p_wal_02001", 4096, 128, None)
        .unwrap();
    let snap_2001 = reloaded.snapshot_for_persist();
    let (_p, nb_2001) =
        PrefixKvCacheIndex::save_snapshot_to_store(&snap_2001, &cold_store).unwrap();
    assert!(
        nb_2001 < 4_096,
        "first publish after restart should append O(1) WAL delta (<4 KiB), wrote {nb_2001} bytes"
    );
    let reloaded2 = PrefixKvCacheIndex::load_from_store(&cold_store).unwrap();
    assert_eq!(reloaded2.len(), 2_001);
    assert_eq!(
        reloaded2.get_entry(&key_2001).map(|e| e.page_ref.as_str()),
        Some("p_wal_02001")
    );
}

#[test]
fn prefix_wal_crash_recovery_torn_tail_mid_corruption_orphan_wal_and_compaction_crash() {
    let dir = tempfile::tempdir().unwrap();
    let store = MemoryPageStore::open(dir.path().join("base")).unwrap();
    let mut idx = PrefixKvCacheIndex::new();
    let mut keys = Vec::new();
    for n in 1..=20usize {
        let k = idx
            .insert(&make_prefix_key_input(n), format!("p_{n:03}"), 64, 4, None)
            .unwrap();
        keys.push(k);
        let snap = idx.snapshot_for_persist();
        PrefixKvCacheIndex::save_snapshot_to_store(&snap, &store).unwrap();
    }
    assert!(store.root().join(PREFIX_KV_INDEX_WAL_FILENAME).is_file());

    let clone_store = |name: &str| -> MemoryPageStore {
        let dst = dir.path().join(name);
        fs::create_dir_all(&dst).unwrap();
        for e in fs::read_dir(store.root()).unwrap() {
            let p = e.unwrap().path();
            if p.is_file() {
                fs::copy(&p, dst.join(p.file_name().unwrap())).unwrap();
            }
        }
        MemoryPageStore::open(&dst).unwrap()
    };

    // 1. Torn tail: incomplete final line without '\n' -> recovers all 20 committed entries,
    //    and subsequent write heals/compacts cleanly!
    let s_torn = clone_store("torn_tail");
    {
        let mut f = fs::OpenOptions::new()
            .append(true)
            .open(s_torn.root().join(PREFIX_KV_INDEX_WAL_FILENAME))
            .unwrap();
        f.write_all(b"0123456789abcdef\t{\"version\":1,\"disk_revision\":999,\"truncated")
            .unwrap();
    }
    let mut rec_torn = PrefixKvCacheIndex::load_from_store(&s_torn).unwrap();
    assert_eq!(rec_torn.len(), 20);
    let k21 = rec_torn
        .insert(&make_prefix_key_input(21), "p_021", 64, 4, None)
        .unwrap();
    rec_torn.save_to_store(&s_torn).unwrap();
    let after_heal = PrefixKvCacheIndex::load_from_store(&s_torn).unwrap();
    assert_eq!(after_heal.len(), 21);
    assert_eq!(
        after_heal.get_entry(&k21).map(|e| e.page_ref.as_str()),
        Some("p_021")
    );

    // 2. Torn tail: trailing NUL bytes from crashed pre-allocation -> recovers all 20 entries!
    let s_nul = clone_store("torn_nul");
    {
        let mut f = fs::OpenOptions::new()
            .append(true)
            .open(s_nul.root().join(PREFIX_KV_INDEX_WAL_FILENAME))
            .unwrap();
        f.write_all(&vec![0u8; 512]).unwrap();
    }
    assert_eq!(
        PrefixKvCacheIndex::load_from_store(&s_nul).unwrap().len(),
        20
    );

    // 3. Mid-file WAL corruption -> fails closed!
    let s_mid = clone_store("mid_corrupt");
    let orig_wal = fs::read(s_mid.root().join(PREFIX_KV_INDEX_WAL_FILENAME)).unwrap();
    let mut mid_bad = b"0000000000000000\t{\"corrupt\":true}\n".to_vec();
    mid_bad.extend_from_slice(&orig_wal);
    fs::write(s_mid.root().join(PREFIX_KV_INDEX_WAL_FILENAME), &mid_bad).unwrap();
    assert!(
        PrefixKvCacheIndex::load_from_store(&s_mid).is_err(),
        "mid-file WAL corruption must fail closed"
    );

    // 4. Bit-flip checksum mismatch inside final '\n'-terminated WAL line -> fails closed!
    let s_crc = clone_store("bad_crc_eol");
    let mut flipped = orig_wal.clone();
    let flip_pos = flipped.len() - 5;
    flipped[flip_pos] ^= 0x01;
    fs::write(s_crc.root().join(PREFIX_KV_INDEX_WAL_FILENAME), &flipped).unwrap();
    assert!(
        PrefixKvCacheIndex::load_from_store(&s_crc).is_err(),
        "checksum mismatch on newline-terminated WAL line must fail closed"
    );

    // 5. Non-monotonic disk_revision (duplicate WAL lines) -> fails closed!
    let s_dup = clone_store("non_monotonic");
    let mut dup_wal = orig_wal.clone();
    dup_wal.extend_from_slice(&orig_wal);
    fs::write(s_dup.root().join(PREFIX_KV_INDEX_WAL_FILENAME), &dup_wal).unwrap();
    assert!(
        PrefixKvCacheIndex::load_from_store(&s_dup).is_err(),
        "non-monotonic disk_revision in WAL must fail closed"
    );

    // 6. Orphan WAL without base checkpoint -> BOTH load and save fail closed!
    let s_orphan = clone_store("orphan_wal");
    fs::remove_file(s_orphan.root().join(PREFIX_KV_INDEX_FILENAME)).unwrap();
    assert!(PrefixKvCacheIndex::load_from_store(&s_orphan).is_err());
    let mut fresh_idx = PrefixKvCacheIndex::new();
    fresh_idx
        .insert(&make_prefix_key_input(99), "p_99", 64, 4, None)
        .unwrap();
    assert!(fresh_idx.save_to_store(&s_orphan).is_err());

    // 7. Simulated crash between compacted checkpoint rename and WAL unlink:
    //    old WAL contains key_1 (rev <= ckpt_rev), new checkpoint deleted key_1 at higher rev ->
    //    recovery MUST skip old WAL records <= ckpt_rev and NOT resurrect key_1!
    let s_crash_compact = clone_store("crash_post_ckpt_pre_unlink");
    let saved_old_wal =
        fs::read(s_crash_compact.root().join(PREFIX_KV_INDEX_WAL_FILENAME)).unwrap();
    // Delete key_1 and force a new checkpoint at higher disk_revision (via cross-writer/invalidation).
    let evicted = invalidate_sync_report_kv_cache(&s_crash_compact, 1, &[1_001]).unwrap();
    assert_eq!(evicted, 1);
    // Force compaction by writing via a fresh writer loaded + 100 inserts? Simpler: save_to_store
    // after invalidating with a clone forces authoritative checkpoint write at higher disk_rev!
    let loaded_post_inv = PrefixKvCacheIndex::load_from_store(&s_crash_compact).unwrap();
    assert!(loaded_post_inv.get_entry(&keys[0]).is_none());
    let mut forced_ckpt = loaded_post_inv.clone();
    // Re-insert unrelated key_50 to ensure a fresh checkpoint gets written, then re-plant old WAL!
    forced_ckpt
        .insert(&make_prefix_key_input(50), "p_050", 64, 4, None)
        .unwrap();
    // Trigger checkpoint via cross-store-free direct reload+overwrite: clone has fresh writer_id
    // and reconciled_disk_rev == disk_rev, so use another handle to bump disk_rev by 1 first so
    // forced_ckpt runs full compacted checkpoint!
    let _ = invalidate_sync_report_kv_cache(&s_crash_compact, 1, &[999_999]).unwrap();
    forced_ckpt.save_to_store(&s_crash_compact).unwrap();
    assert!(
        !s_crash_compact
            .root()
            .join(PREFIX_KV_INDEX_WAL_FILENAME)
            .exists(),
        "compacted checkpoint must unlink old WAL"
    );
    // Now re-plant the stale pre-compaction WAL (simulating crash BEFORE unlink)!
    fs::write(
        s_crash_compact.root().join(PREFIX_KV_INDEX_WAL_FILENAME),
        &saved_old_wal,
    )
    .unwrap();
    let recovered_post_crash = PrefixKvCacheIndex::load_from_store(&s_crash_compact).unwrap();
    assert!(
        recovered_post_crash.get_entry(&keys[0]).is_none(),
        "stale WAL records with disk_revision <= ckpt.disk_revision must be skipped idempotently"
    );
    assert_eq!(recovered_post_crash.len(), 20); // 19 surviving + p_050

    // 8. Read-only mount (`chmod 555`) containing checkpoint + WAL loads cleanly lock-free!
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let s_ro = clone_store("readonly_wal");
        // Drop lockfile if present and make directory read-only.
        let _ = fs::remove_file(s_ro.root().join("_mindfall_pages.lock"));
        fs::set_permissions(s_ro.root(), fs::Permissions::from_mode(0o555)).unwrap();
        let ro_res = PrefixKvCacheIndex::load_from_store(&s_ro);
        // Restore write bit so tempdir cleanup succeeds.
        fs::set_permissions(s_ro.root(), fs::Permissions::from_mode(0o755)).unwrap();
        let ro_idx = ro_res.expect("read-only checkpoint+WAL load must succeed lock-free");
        assert_eq!(ro_idx.len(), 20);
    }
}

#[test]
fn prefix_wal_invalidation_multi_writer_tombstones_cross_store_and_concurrency() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(MemoryPageStore::open(dir.path().join("pages")).unwrap());

    // 1. Seed 50 entries via WAL, then run watcher invalidation -> O(1) WAL durable invalidation,
    //    racing pre-invalidation snapshot MUST NOT resurrect revoked key!
    let mut w1 = PrefixKvCacheIndex::new();
    let mut keys = Vec::new();
    for n in 1..=50usize {
        let k = w1
            .insert(&make_prefix_key_input(n), format!("p_{n:03}"), 64, 4, None)
            .unwrap();
        keys.push(k);
        let snap = w1.snapshot_for_persist();
        PrefixKvCacheIndex::save_snapshot_to_store(&snap, &store).unwrap();
    }
    let k_new_race = w1
        .insert(&make_prefix_key_input(51), "p_051", 64, 4, None)
        .unwrap();
    let racing_snap = w1.snapshot_for_persist();

    // Watcher revokes memory 1_005 (entry #5):
    assert_eq!(
        invalidate_sync_report_kv_cache(&store, 1, &[1_005]).unwrap(),
        1
    );
    assert!(PrefixKvCacheIndex::load_from_store(&store)
        .unwrap()
        .get_entry(&keys[4])
        .is_none());

    // Racing snapshot flushes AFTER watcher -> entry #5 MUST NOT resurrect, entry #51 persists!
    PrefixKvCacheIndex::save_snapshot_to_store(&racing_snap, &store).unwrap();
    let after_race = PrefixKvCacheIndex::load_from_store(&store).unwrap();
    assert!(after_race.get_entry(&keys[4]).is_none());
    assert_eq!(
        after_race
            .get_entry(&k_new_race)
            .map(|e| e.page_ref.as_str()),
        Some("p_051")
    );
    assert_eq!(after_race.len(), 50);

    // 2. Same-writer invalidation followed by 100 inserts MUST stay on O(1) WAL fast path!
    let mut w_inv = PrefixKvCacheIndex::load_from_store(&store).unwrap();
    assert_eq!(w_inv.invalidate_memory_revision(1, 1_006, None), 1);
    let snap_inv = w_inv.snapshot_for_persist();
    PrefixKvCacheIndex::save_snapshot_to_store(&snap_inv, &store).unwrap();
    let mut post_inv_bytes = 0u64;
    for n in 100..200usize {
        w_inv
            .insert(&make_prefix_key_input(n), format!("p_{n:03}"), 64, 4, None)
            .unwrap();
        let s = w_inv.snapshot_for_persist();
        let (_, nb) = PrefixKvCacheIndex::save_snapshot_to_store(&s, &store).unwrap();
        post_inv_bytes += nb as u64;
    }
    assert!(
        post_inv_bytes < 100 * 1_500,
        "post-invalidation inserts must remain O(1) WAL appends, wrote {post_inv_bytes} bytes"
    );
    let reloaded_post = PrefixKvCacheIndex::load_from_store(&store).unwrap();
    assert!(reloaded_post.get_entry(&keys[5]).is_none());
    assert_eq!(reloaded_post.len(), 149);

    // 3. Stale persisted_gen snapshot rejected fail-closed across WAL!
    let stale_snap = w_inv.snapshot_for_persist();
    w_inv
        .insert(&make_prefix_key_input(201), "p_201", 64, 4, None)
        .unwrap();
    let fresh_snap = w_inv.snapshot_for_persist();
    PrefixKvCacheIndex::save_snapshot_to_store(&fresh_snap, &store).unwrap();
    assert!(
        PrefixKvCacheIndex::save_snapshot_to_store(&stale_snap, &store).is_err(),
        "out-of-order stale snapshot must fail closed on WAL path"
    );

    // 4. Cross-store isolation (`origin_store_root`): Store A's high disk_revision cannot defeat
    //    Store B's tombstones!
    let store_b = MemoryPageStore::open(dir.path().join("store_b")).unwrap();
    let mut wb = PrefixKvCacheIndex::new();
    let key_shared = wb
        .insert(&make_prefix_key_input(7), "p_b_7", 64, 4, None)
        .unwrap();
    wb.save_to_store(&store_b).unwrap();
    assert_eq!(
        invalidate_sync_report_kv_cache(&store_b, 1, &[1_007]).unwrap(),
        1
    );
    // `w_inv` originated from `store` (disk_rev > 150) and still contains key for 1_007!
    w_inv.save_to_store(&store_b).unwrap();
    assert!(
        PrefixKvCacheIndex::load_from_store(&store_b)
            .unwrap()
            .get_entry(&key_shared)
            .is_none(),
        "cross-store save must treat foreign observed_disk_rev as 0 and honor destination tombstones"
    );

    // 5. Concurrent multi-thread hammer: publisher appends + compacts while readers load!
    let conc_store = Arc::new(MemoryPageStore::open(dir.path().join("conc_hammer")).unwrap());
    let stop = Arc::new(AtomicBool::new(false));
    let reader_ok = Arc::new(AtomicUsize::new(0));
    let mut readers = Vec::new();
    for _ in 0..2 {
        let s = Arc::clone(&conc_store);
        let st = Arc::clone(&stop);
        let ok = Arc::clone(&reader_ok);
        readers.push(thread::spawn(move || {
            let mut last_len = 0usize;
            while !st.load(Ordering::Acquire) {
                let loaded = PrefixKvCacheIndex::load_from_store(&s)
                    .expect("concurrent load_from_store must never observe torn/corrupt state");
                assert!(
                    loaded.len() >= last_len,
                    "monotonic entry count violated: {} < {}",
                    loaded.len(),
                    last_len
                );
                last_len = loaded.len();
                ok.fetch_add(1, Ordering::Relaxed);
                thread::sleep(Duration::from_millis(2));
            }
        }));
    }

    let mut pub_idx = PrefixKvCacheIndex::new();
    for n in 1..=300usize {
        pub_idx
            .insert(
                &make_prefix_key_input(n),
                format!("p_c_{n:04}"),
                64,
                4,
                None,
            )
            .unwrap();
        let snap = pub_idx.snapshot_for_persist();
        PrefixKvCacheIndex::save_snapshot_to_store(&snap, &conc_store).unwrap();
    }
    stop.store(true, Ordering::Release);
    for r in readers {
        r.join().unwrap();
    }
    assert!(reader_ok.load(Ordering::Relaxed) > 0);
    assert_eq!(
        PrefixKvCacheIndex::load_from_store(&conc_store)
            .unwrap()
            .len(),
        300
    );

    // 6. Verify `MemoryPageStore::inspect_all_pages()` ignores WAL file cleanly!
    let insp = conc_store.inspect_all_pages().unwrap();
    assert!(
        insp.orphan_files.is_empty(),
        "inspect_all_pages must not flag WAL as orphan: {:?}",
        insp.orphan_files
    );
}

#[test]
fn prefix_wal_legacy_json_only_store_backwards_compatible() {
    let dir = tempfile::tempdir().unwrap();
    let store = MemoryPageStore::open(dir.path().join("legacy")).unwrap();
    // Write a pure Milestone B JSON-only checkpoint (no WAL file).
    let inp1 = make_prefix_key_input(1);
    let key1 = PrefixKvCacheIndex::compute_key(&inp1).unwrap();
    let legacy_json = serde_json::json!({
        "version": 1,
        "seq": 1,
        "hits": 3,
        "misses": 2,
        "invalidations": 0,
        "disk_revision": 1,
        "last_writer_id": 42,
        "last_writer_generation": 1,
        "entries": {
            key1.clone(): {
                "prefix_key": key1.clone(),
                "page_ref": "legacy_p1",
                "tenant_id": 1,
                "repo_id": 1,
                "policy_generation": 1,
                "revisions": [[1, 1], [2, 1], [1001, 1]],
                "blob_bytes": 64,
                "n_tokens": 4,
                "inserted_seq": 1,
                "last_hit_seq": 1,
                "hit_count": 3,
                "observation_class": "persistent_workspace"
            }
        }
    });
    fs::write(
        store.root().join(PREFIX_KV_INDEX_FILENAME),
        serde_json::to_vec(&legacy_json).unwrap(),
    )
    .unwrap();
    assert!(!store.root().join(PREFIX_KV_INDEX_WAL_FILENAME).exists());

    let mut loaded = PrefixKvCacheIndex::load_from_store(&store).unwrap();
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded.stats().hits, 3);
    assert_eq!(loaded.stats().misses, 2);
    assert_eq!(
        loaded.get_entry(&key1).map(|e| e.page_ref.as_str()),
        Some("legacy_p1")
    );

    // Subsequent save seamlessly appends to WAL without breaking legacy entry!
    let key2 = loaded
        .insert(&make_prefix_key_input(2), "new_p2", 64, 4, None)
        .unwrap();
    let snap = loaded.snapshot_for_persist();
    let (_p, nb) = PrefixKvCacheIndex::save_snapshot_to_store(&snap, &store).unwrap();
    assert!(nb < 2_048);
    assert!(store.root().join(PREFIX_KV_INDEX_WAL_FILENAME).is_file());

    let reloaded = PrefixKvCacheIndex::load_from_store(&store).unwrap();
    assert_eq!(reloaded.len(), 2);
    assert_eq!(
        reloaded.get_entry(&key1).map(|e| e.page_ref.as_str()),
        Some("legacy_p1")
    );
    assert_eq!(
        reloaded.get_entry(&key2).map(|e| e.page_ref.as_str()),
        Some("new_p2")
    );
    assert_eq!(reloaded.stats().hits, 3);
    assert_eq!(reloaded.stats().misses, 2);
}

#[test]
fn stage_and_publish_works_with_v2_catalog_and_hotkey_cursor() {
    let dir = tempfile::tempdir().unwrap();
    let store = MemoryPageStore::open(dir.path().join("pages")).unwrap();
    let blob = make_mkkv_v2_blob(2);
    let raw = b"stage_publish_v2_payload".to_vec();
    let content_hash = sha256_bytes_hex(&raw);
    let checksum = compute_combined_checksum(&raw, Some(&blob));

    for k in 0..10usize {
        let pref = format!("sp_page_{k:02}");
        let m = MemoryPageManifest {
            memory_id: 1,
            revision_id: 1_000 + k as i64,
            parent_id: None,
            lineage_id: 1,
            principal_scope: (1, 1),
            policy_generation: 1 + (k % 3) as u64,
            transaction_generation: 1,
            valid_from_ts: 1_000,
            valid_to_ts: VALID_OPEN_END,
            content_hash: content_hash.clone(),
            source_byte_ranges: vec![(0, raw.len())],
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
            payload_reference: pref,
            checksum: checksum.clone(),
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
            constituent_memory_ids: vec![1, 2, 100 + k as i64],
            captured_token_origin: None,
            media_digest: None,
            mrope_delta: None,
            mrope_sec: None,
            next_image_idx: None,
            mmproj_fingerprint: None,
        };
        store
            .stage_and_publish(
                &m,
                &PagePayload {
                    raw_bytes: raw.clone(),
                    latent_blob: Some(blob.clone()),
                },
            )
            .unwrap();
    }

    // Cold handle #1 bootstraps v2 catalog once; cold handle #2 loads v2 catalog cleanly with
    // 0 dir scans and resolves exact bundle in O(1)!
    assert_eq!(store.rebuild_page_catalog().unwrap(), 10);
    let cold = MemoryPageStore::open(store.root()).unwrap();
    let mut cur = cold
        .open_mkkv_candidate_cursor(1, vec![1, 2, 107], Some(1_000), HashSet::new())
        .unwrap();
    let top = cold.next_ranked_mkkv_candidates(&mut cur, 1).unwrap();
    assert_eq!(top, vec!["sp_page_07".to_string()]);
    assert_eq!(cold.metrics_snapshot().dir_scans, 0);
    assert_eq!(cold.metrics_snapshot().catalog_candidates_examined, 1);
}

#[test]
fn prefix_wal_concurrent_same_writer_fast_reads_and_foreign_invalidation_isolation() {
    let dir = tempfile::tempdir().unwrap();
    let pages_dir = dir.path().join("pages");
    let db_dir = dir.path().join("db");
    let page_store = Arc::new(MemoryPageStore::open(&pages_dir).unwrap());
    let db = Arc::new(MindfallStore::create(&db_dir, 16).unwrap());
    db.insert_memory(&mem_input(
        1,
        1,
        "conc::a",
        "concurrentinvalidationprobe",
        1_000,
    ))
    .unwrap();
    let blob = make_mkkv_v2_blob(2);
    let raw = b"conc_fg_payload".to_vec();
    let ch = sha256_bytes_hex(&raw);
    let cs = compute_combined_checksum(&raw, Some(&blob));
    write_mkkv_page(
        page_store.root(),
        "page_conc_fg",
        1,
        1,
        1,
        &[1],
        1,
        10,
        1_000,
        &raw,
        &ch,
        &cs,
        &blob,
    );
    page_store.rebuild_page_catalog().unwrap();

    // Seed 200 WAL entries on disk, then open two independent sessions on fresh handles.
    {
        let mut seed = PrefixKvCacheIndex::new();
        for i in 1..=200usize {
            seed.insert(
                &make_prefix_key_input(i),
                format!("p_seed_{i}"),
                64,
                4,
                None,
            )
            .unwrap();
            let snap = seed.snapshot_for_persist();
            PrefixKvCacheIndex::save_snapshot_to_store(&snap, &page_store).unwrap();
        }
    }
    let hot_store = Arc::new(MemoryPageStore::open(&pages_dir).unwrap());
    let sess_a = Arc::new(Mutex::new(
        MongrelKvPageSession::open_with_store(
            &hot_store,
            WorkingSetBudget {
                max_bytes: 64 * 1024 * 1024,
                max_entries: 4_096,
            },
            64,
            1_000_000.0,
        )
        .unwrap(),
    ));
    let mut sess_b = MongrelKvPageSession::open_with_store(
        &hot_store,
        WorkingSetBudget {
            max_bytes: 64 * 1024 * 1024,
            max_entries: 4_096,
        },
        64,
        1_000_000.0,
    )
    .unwrap();
    let cfg = RuntimeConfig {
        tenant_id: 1,
        default_repo_id: 1,
        now_ns: 2_000,
        default_query_limit: 1,
        kv_max_superpage_pages: 1,
        use_bm25: true,
        ..Default::default()
    };
    let mut rt = MindfallRuntime::new(Arc::clone(&db), RecordingKvBackend::new("OK"), None, cfg)
        .with_kv_page_store(Some(Arc::clone(&hot_store)))
        .with_kv_page_session(Some(Arc::clone(&sess_a)))
        .with_kv_expected_fingerprints(Some(TOK_FP.into()), Some(MODEL_FP.into()), None);
    let warm = rt.run_turn("concurrentinvalidationprobe").unwrap();
    assert_eq!(
        warm.execution_route,
        Some(ExecutionRoute::LatentKvInjection)
    );

    // Concurrent WAL publications on `sess_a` while foreground `run_turn` executes on `sess_a`.
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_pub = Arc::clone(&stop);
    let sess_pub = Arc::clone(&sess_a);
    let store_pub = Arc::clone(&hot_store);
    let pub_handle = std::thread::spawn(move || {
        let mut published = 0usize;
        for seq in 300..340usize {
            if stop_pub.load(std::sync::atomic::Ordering::Acquire) {
                break;
            }
            let snap = {
                let mut g = sess_pub.lock().unwrap();
                g.prefix_index
                    .insert(
                        &make_prefix_key_input(seq),
                        format!("p_live_{seq}"),
                        64,
                        4,
                        None,
                    )
                    .unwrap();
                g.prefix_index.snapshot_for_persist()
            };
            PrefixKvCacheIndex::save_snapshot_to_store(&snap, &store_pub).unwrap();
            published += 1;
        }
        published
    });

    for _ in 0..40 {
        rt.backend_mut().reset("OK");
        let out = rt.run_turn("concurrentinvalidationprobe").unwrap();
        assert_eq!(out.execution_route, Some(ExecutionRoute::LatentKvInjection));
    }
    let published = pub_handle.join().unwrap();
    assert_eq!(published, 40);

    // Now writer A revokes memory_id 1001 via WAL; independent writer B MUST see the revocation
    // and drop its cached entry on reconciliation.
    let key_1 = PrefixKvCacheIndex::compute_key(&make_prefix_key_input(1)).unwrap();
    assert!(sess_b.prefix_index.get_entry(&key_1).is_some());
    {
        let snap = {
            let mut g = sess_a.lock().unwrap();
            let (evicted, _) = g
                .prefix_index
                .invalidate_memory_revision_logical(1, 1001, None)
                .unwrap();
            assert!(evicted >= 1);
            g.prefix_index.snapshot_for_persist()
        };
        let (_p, nb) = PrefixKvCacheIndex::save_snapshot_to_store(&snap, &hot_store).unwrap();
        assert!(
            nb < 4_096,
            "invalidation should append O(1) WAL delta (got {nb} bytes)"
        );
    }
    let disk_after_inv = PrefixKvCacheIndex::load_from_store(&hot_store).unwrap();
    assert!(disk_after_inv.get_entry(&key_1).is_none());
    let dropped_b = sess_b
        .prefix_index
        .reconcile_from_store(&hot_store)
        .unwrap();
    assert!(dropped_b >= 1);
    assert!(sess_b.prefix_index.get_entry(&key_1).is_none());
}

#[test]
fn prefix_wal_rejects_revision_gaps_divergent_checkpoint_and_mixed_superseded_wal() {
    let dir = tempfile::tempdir().unwrap();
    let store_a = MemoryPageStore::open(dir.path().join("store_a")).unwrap();
    let mut idx_a = PrefixKvCacheIndex::new();
    for i in 1..=5usize {
        idx_a
            .insert(&make_prefix_key_input(i), format!("pa_{i}"), 64, 4, None)
            .unwrap();
        let snap = idx_a.snapshot_for_persist();
        PrefixKvCacheIndex::save_snapshot_to_store(&snap, &store_a).unwrap();
    }
    let ckpt_a_bytes = fs::read(store_a.root().join(PREFIX_KV_INDEX_FILENAME)).unwrap();
    let wal_a_bytes = fs::read(store_a.root().join(PREFIX_KV_INDEX_WAL_FILENAME)).unwrap();
    let wal_lines: Vec<Vec<u8>> = wal_a_bytes
        .split(|&b| b == b'\n')
        .filter(|l| !l.is_empty())
        .map(|l| {
            let mut v = l.to_vec();
            v.push(b'\n');
            v
        })
        .collect();
    // Save #1 wrote checkpoint (rev 1); saves #2..#5 wrote 4 WAL lines (revs 2, 3, 4, 5).
    assert_eq!(wal_lines.len(), 4);

    // 1. Deleted middle WAL line (revs 2, 4, 5 with rev 3 missing) -> MUST fail closed!
    let gap_mid_dir = dir.path().join("gap_mid");
    fs::create_dir_all(&gap_mid_dir).unwrap();
    fs::write(gap_mid_dir.join(PREFIX_KV_INDEX_FILENAME), &ckpt_a_bytes).unwrap();
    let mut gap_mid_wal = Vec::new();
    gap_mid_wal.extend_from_slice(&wal_lines[0]); // rev 2
    gap_mid_wal.extend_from_slice(&wal_lines[2]); // rev 4 (gap!)
    gap_mid_wal.extend_from_slice(&wal_lines[3]); // rev 5
    fs::write(gap_mid_dir.join(PREFIX_KV_INDEX_WAL_FILENAME), &gap_mid_wal).unwrap();
    let gap_mid_store = MemoryPageStore::open(&gap_mid_dir).unwrap();
    let err_mid = PrefixKvCacheIndex::load_from_store(&gap_mid_store)
        .expect_err("deleted middle WAL record (revision gap) must fail closed");
    assert!(err_mid.to_string().contains("non-contiguous"), "{err_mid}");

    // 2. Deleted first WAL line (revs 3, 4, 5 with rev 2 == ckpt_rev + 1 missing) -> fail closed!
    let gap_first_dir = dir.path().join("gap_first");
    fs::create_dir_all(&gap_first_dir).unwrap();
    fs::write(gap_first_dir.join(PREFIX_KV_INDEX_FILENAME), &ckpt_a_bytes).unwrap();
    let mut gap_first_wal = Vec::new();
    gap_first_wal.extend_from_slice(&wal_lines[1]); // rev 3 (missing rev 2!)
    gap_first_wal.extend_from_slice(&wal_lines[2]); // rev 4
    fs::write(
        gap_first_dir.join(PREFIX_KV_INDEX_WAL_FILENAME),
        &gap_first_wal,
    )
    .unwrap();
    let gap_first_store = MemoryPageStore::open(&gap_first_dir).unwrap();
    let err_first = PrefixKvCacheIndex::load_from_store(&gap_first_store)
        .expect_err("missing ckpt_rev+1 WAL record must fail closed");
    assert!(
        err_first.to_string().contains("non-contiguous"),
        "{err_first}"
    );

    // 3. Divergent checkpoint at SAME disk_revision=1 paired with store_a's WAL -> fail closed!
    let store_b = MemoryPageStore::open(dir.path().join("store_b")).unwrap();
    let mut idx_b = PrefixKvCacheIndex::new();
    idx_b
        .insert(&make_prefix_key_input(999), "pb_divergent", 64, 4, None)
        .unwrap();
    idx_b.save_to_store(&store_b).unwrap(); // checkpoint at disk_revision = 1, different xxh3!
    fs::write(
        store_b.root().join(PREFIX_KV_INDEX_WAL_FILENAME),
        &wal_a_bytes,
    )
    .unwrap();
    let err_div = PrefixKvCacheIndex::load_from_store(&store_b)
        .expect_err("WAL from divergent checkpoint at same disk_revision must fail closed");
    assert!(
        err_div.to_string().contains("lineage mismatch"),
        "{err_div}"
    );

    // 4. Superseded pre-unlink WAL (all records <= ckpt_rev) recovers cleanly AND next write
    // heals & unlinks the superseded WAL cleanly without mixing lineages; mixing superseded
    // records with post-checkpoint records fails closed!
    let heal_dir = dir.path().join("superseded_heal");
    let heal_store = MemoryPageStore::open(&heal_dir).unwrap();
    let mut idx_h = PrefixKvCacheIndex::new();
    for i in 10..=19usize {
        idx_h
            .insert(&make_prefix_key_input(i), format!("ph_{i}"), 64, 4, None)
            .unwrap();
        idx_h.save_to_store(&heal_store).unwrap();
    }
    // Compact cleanly to checkpoint at rev 11.
    {
        let mut loaded = PrefixKvCacheIndex::load_from_store(&heal_store).unwrap();
        loaded
            .insert(&make_prefix_key_input(20), "ph_20", 64, 4, None)
            .unwrap();
        let mut wf = fs::OpenOptions::new()
            .append(true)
            .open(heal_store.root().join(PREFIX_KV_INDEX_WAL_FILENAME))
            .unwrap();
        wf.write_all(b"partial_tail").unwrap();
        drop(wf);
        loaded.save_to_store(&heal_store).unwrap();
    }
    assert!(!heal_store
        .root()
        .join(PREFIX_KV_INDEX_WAL_FILENAME)
        .exists());
    // Save one valid post-checkpoint WAL record (rev 12), grab its bytes, then test mixed WAL!
    {
        let mut post = PrefixKvCacheIndex::load_from_store(&heal_store).unwrap();
        post.insert(&make_prefix_key_input(21), "ph_21", 64, 4, None)
            .unwrap();
        post.save_to_store(&heal_store).unwrap();
    }
    let post_wal_bytes = fs::read(heal_store.root().join(PREFIX_KV_INDEX_WAL_FILENAME)).unwrap();
    let mut mixed_wal = Vec::new();
    mixed_wal.extend_from_slice(&wal_a_bytes); // revs 2..5 (<= ckpt_rev 11)
    mixed_wal.extend_from_slice(&post_wal_bytes); // rev 12 (> ckpt_rev 11)
    fs::write(
        heal_store.root().join(PREFIX_KV_INDEX_WAL_FILENAME),
        &mixed_wal,
    )
    .unwrap();
    let err_mixed = PrefixKvCacheIndex::load_from_store(&heal_store)
        .expect_err("WAL mixing superseded and post-checkpoint records must fail closed");
    assert!(
        err_mixed.to_string().contains("mixes superseded"),
        "{err_mixed}"
    );

    // Pure superseded pre-unlink WAL (revs 2..5 beside rev-11 checkpoint) recovers cleanly,
    // and next write compacts & unlinks the superseded WAL!
    fs::write(
        heal_store.root().join(PREFIX_KV_INDEX_WAL_FILENAME),
        &wal_a_bytes,
    )
    .unwrap();
    let mut after_crash = PrefixKvCacheIndex::load_from_store(&heal_store).unwrap();
    assert_eq!(after_crash.len(), 11);
    let k_after = after_crash
        .insert(&make_prefix_key_input(22), "ph_22", 64, 4, None)
        .unwrap();
    after_crash.save_to_store(&heal_store).unwrap();
    assert!(!heal_store
        .root()
        .join(PREFIX_KV_INDEX_WAL_FILENAME)
        .exists());
    let verified_heal = PrefixKvCacheIndex::load_from_store(&heal_store).unwrap();
    assert_eq!(verified_heal.len(), 12);
    assert_eq!(
        verified_heal
            .get_entry(&k_after)
            .map(|e| e.page_ref.as_str()),
        Some("ph_22")
    );
}

#[test]
fn v2_catalog_rejects_incomplete_and_inconsistent_put_for_mkkv_and_hybrid_and_auto_rebuilds() {
    let dir = tempfile::tempdir().unwrap();

    // Part A: MKKV tie-breaker test — two pages on disk for [1, 2, 10], p_high has policy_gen=99,
    // p_low has policy_gen=1. Tamper catalog Put to omit v2 fields on p_high (or forge hash) ->
    // parse_catalog_records MUST reject and auto-rebuild from manifests so p_high still wins!
    let mkkv_dir = dir.path().join("mkkv_pages");
    let mkkv_store = MemoryPageStore::open(&mkkv_dir).unwrap();
    let blob = make_mkkv_v2_blob(2);
    let raw = b"v2_cat_strict_payload".to_vec();
    let ch = sha256_bytes_hex(&raw);
    let cs = compute_combined_checksum(&raw, Some(&blob));
    write_mkkv_page(
        mkkv_store.root(),
        "p_low",
        1,
        1,
        1,
        &[1, 2, 10],
        1,
        10,
        1_000,
        &raw,
        &ch,
        &cs,
        &blob,
    );
    write_mkkv_page(
        mkkv_store.root(),
        "p_high",
        1,
        1,
        1,
        &[1, 2, 10],
        99,
        10,
        1_000,
        &raw,
        &ch,
        &cs,
        &blob,
    );
    mkkv_store.rebuild_page_catalog().unwrap();

    // Case A1: Missing v2 ranking fields in a v2 catalog -> cold handle MUST rebuild and pick p_high!
    let cat_path = mkkv_store.root().join(PAGE_CATALOG_FILENAME);
    let valid_cat = fs::read_to_string(&cat_path).unwrap();
    let incomplete_cat = "\
{\"op\":\"header\",\"version\":2}\n\
{\"op\":\"put\",\"entry\":{\"page_ref\":\"p_low\",\"tenant_id\":1,\"repo_id\":1,\"memory_id\":1,\"constituent_memory_ids\":[1,2,10],\"representation_kind\":\"mongrel_kv\",\"quantization\":\"mixed_v2\",\"is_composite\":false}}\n\
{\"op\":\"put\",\"entry\":{\"page_ref\":\"p_high\",\"tenant_id\":1,\"repo_id\":1,\"memory_id\":1,\"constituent_memory_ids\":[1,2,10],\"representation_kind\":\"mongrel_kv\",\"quantization\":\"mixed_v2\",\"is_composite\":false}}\n";
    fs::write(&cat_path, incomplete_cat).unwrap();
    let cold_a1 = MemoryPageStore::open(&mkkv_dir).unwrap();
    let mut cur_a1 = cold_a1
        .open_mkkv_candidate_cursor(1, vec![1, 2, 10], Some(1_000), HashSet::new())
        .unwrap();
    assert_eq!(
        cold_a1.next_ranked_mkkv_candidates(&mut cur_a1, 1).unwrap(),
        vec!["p_high".to_string()],
        "incomplete v2 Put must trigger rebuild so true policy_generation=99 winner is selected"
    );
    assert_eq!(cold_a1.metrics_snapshot().catalog_rebuilds, 1);

    // Case A2: Present v2 fields but tampered exact_bundle_hash -> MUST trigger rebuild!
    let mut tampered_lines = Vec::new();
    for line in valid_cat.lines() {
        let mut v: serde_json::Value = serde_json::from_str(line).unwrap();
        if v.get("entry")
            .and_then(|e| e.get("page_ref"))
            .and_then(|r| r.as_str())
            == Some("p_high")
        {
            v["entry"]["exact_bundle_hash"] = serde_json::json!(42u64);
        }
        tampered_lines.push(serde_json::to_string(&v).unwrap());
    }
    fs::write(&cat_path, format!("{}\n", tampered_lines.join("\n"))).unwrap();
    let cold_a2 = MemoryPageStore::open(&mkkv_dir).unwrap();
    let mut cur_a2 = cold_a2
        .open_mkkv_candidate_cursor(1, vec![1, 2, 10], Some(1_000), HashSet::new())
        .unwrap();
    assert_eq!(
        cold_a2.next_ranked_mkkv_candidates(&mut cur_a2, 1).unwrap(),
        vec!["p_high".to_string()],
        "inconsistent exact_bundle_hash must trigger rebuild"
    );
    assert_eq!(cold_a2.metrics_snapshot().catalog_rebuilds, 1);

    // Part B: Hybrid composite entry missing exact_bundle_hash or tampered digest in v2 catalog ->
    // MUST reject & auto-rebuild so scan_hybrid_exact_bundle_candidates finds it!
    let hyb_dir = dir.path().join("hyb_pages");
    let hyb_store = MemoryPageStore::open(&hyb_dir).unwrap();
    let mhsp = make_valid_mhsp_v2_bytes(4, 4096);
    let env = HybridEnvelope::decode(&mhsp).unwrap();
    let psha: String = env
        .prefix_token_sha256
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let hyb_raw = b"hyb_strict_v2_payload".to_vec();
    let hyb_ch = sha256_bytes_hex(&hyb_raw);
    let hyb_cs = compute_combined_checksum(&hyb_raw, Some(&mhsp));
    let rev = OrderedRevision {
        memory_id: 50,
        revision_id: 50,
        lineage_id: 50,
        content_hash: sha256_bytes_hex(b"hyb_rev_50"),
        valid_from_ts: 1_000,
        valid_to_ts: VALID_OPEN_END,
        repo_id: 1,
    };
    let hyb_manifest = MemoryPageManifest {
        memory_id: 50,
        revision_id: 50,
        parent_id: None,
        lineage_id: 50,
        principal_scope: (1, 1),
        policy_generation: 7,
        transaction_generation: 1,
        valid_from_ts: 1_000,
        valid_to_ts: VALID_OPEN_END,
        content_hash: hyb_ch,
        source_byte_ranges: vec![(0, hyb_raw.len())],
        tokenizer_fingerprint: HYBRID_TOK_FP_HEX.into(),
        token_ids: Vec::new(),
        byte_token_map: Vec::new(),
        embedder_fingerprint: String::new(),
        representation_kind: "qwen4_hybrid_state".into(),
        model_fingerprint: HYBRID_MODEL_FP_HEX.into(),
        adapter_fingerprint: None,
        layer_set: vec![0, 1],
        shape: vec![2, 4],
        dtype: "hybrid_q8".into(),
        quantization: "q8_0".into(),
        position_contract: "zero_based_v1".into(),
        payload_reference: "hyb_v2_page".into(),
        checksum: hyb_cs,
        manifest_hmac_hex: None,
        manifest_schema: Some(2),
        ordered_revisions: vec![rev.clone()],
        prefix_token_sha256: Some(psha),
        n_pos: Some(4),
        tmax: Some(4096),
        enable_thinking: Some(false),
        separator: Some("\u{241f}MINDFALL-SPLIT\u{241f}".into()),
        family: Some("qwen4".into()),
        question_sha256: None,
        system_prompt_sha256: Some(sha256_bytes_hex(b"sys")),
        chunk_spans: Vec::new(),
        rank0_chunk_id: None,
        chunk_layout_unknown: false,
        constituent_memory_ids: vec![50],
        captured_token_origin: None,
        media_digest: None,
        mrope_delta: None,
        mrope_sec: None,
        next_image_idx: None,
        mmproj_fingerprint: None,
    };
    fs::write(hyb_store.root().join("hyb_v2_page.raw"), &hyb_raw).unwrap();
    fs::write(hyb_store.root().join("hyb_v2_page.lat"), &mhsp).unwrap();
    fs::write(
        hyb_store.root().join("hyb_v2_page.manifest.json"),
        serde_json::to_vec(&hyb_manifest).unwrap(),
    )
    .unwrap();
    hyb_store.rebuild_page_catalog().unwrap();

    // Case B1: Strip exact_bundle_hash from the hybrid v2 Put record -> must rebuild and find it!
    let hyb_cat_path = hyb_store.root().join(PAGE_CATALOG_FILENAME);
    let hyb_cat_raw = fs::read_to_string(&hyb_cat_path).unwrap();
    let mut stripped_lines = Vec::new();
    for line in hyb_cat_raw.lines() {
        let mut v: serde_json::Value = serde_json::from_str(line).unwrap();
        if let Some(obj) = v.get_mut("entry").and_then(|e| e.as_object_mut()) {
            obj.remove("exact_bundle_hash");
        }
        stripped_lines.push(serde_json::to_string(&v).unwrap());
    }
    fs::write(&hyb_cat_path, format!("{}\n", stripped_lines.join("\n"))).unwrap();
    let cold_hyb = MemoryPageStore::open(&hyb_dir).unwrap();
    let scan = cold_hyb
        .scan_hybrid_exact_bundle_candidates(
            HybridFamily::Qwen4,
            1,
            std::slice::from_ref(&rev),
            &HashSet::new(),
        )
        .unwrap();
    assert_eq!(
        scan.candidates,
        vec!["hyb_v2_page".to_string()],
        "hybrid composite Put missing exact_bundle_hash must trigger rebuild instead of silently returning empty"
    );
    assert_eq!(cold_hyb.metrics_snapshot().catalog_rebuilds, 1);

    // Case B2: Tampered hybrid exact_bundle_hash -> must reject & rebuild!
    let mut tampered_hyb_lines = Vec::new();
    for line in hyb_cat_raw.lines() {
        let mut v: serde_json::Value = serde_json::from_str(line).unwrap();
        if let Some(obj) = v.get_mut("entry").and_then(|e| e.as_object_mut()) {
            obj.insert("exact_bundle_hash".into(), serde_json::json!(999u64));
        }
        tampered_hyb_lines.push(serde_json::to_string(&v).unwrap());
    }
    fs::write(
        &hyb_cat_path,
        format!("{}\n", tampered_hyb_lines.join("\n")),
    )
    .unwrap();
    let cold_hyb2 = MemoryPageStore::open(&hyb_dir).unwrap();
    let scan2 = cold_hyb2
        .scan_hybrid_exact_bundle_candidates(
            HybridFamily::Qwen4,
            1,
            std::slice::from_ref(&rev),
            &HashSet::new(),
        )
        .unwrap();
    assert_eq!(scan2.candidates, vec!["hyb_v2_page".to_string()]);
    assert_eq!(cold_hyb2.metrics_snapshot().catalog_rebuilds, 1);

    // Case B3: Tampered `constituents_valid = false` with non-empty `constituent_memory_ids` ->
    // MUST reject and rebuild for BOTH MKKV (multi-constituent) and Hybrid composite!
    let mut flipped_mkkv_lines = Vec::new();
    for line in valid_cat.lines() {
        let mut v: serde_json::Value = serde_json::from_str(line).unwrap();
        if let Some(obj) = v.get_mut("entry").and_then(|e| e.as_object_mut()) {
            obj.insert("constituents_valid".into(), serde_json::json!(false));
            obj.remove("exact_bundle_hash");
        }
        flipped_mkkv_lines.push(serde_json::to_string(&v).unwrap());
    }
    fs::write(&cat_path, format!("{}\n", flipped_mkkv_lines.join("\n"))).unwrap();
    let cold_a3 = MemoryPageStore::open(&mkkv_dir).unwrap();
    let mut cur_a3 = cold_a3
        .open_mkkv_candidate_cursor(1, vec![1, 2, 10], Some(1_000), HashSet::new())
        .unwrap();
    assert_eq!(
        cold_a3.next_ranked_mkkv_candidates(&mut cur_a3, 1).unwrap(),
        vec!["p_high".to_string()]
    );
    assert_eq!(cold_a3.metrics_snapshot().catalog_rebuilds, 1);

    let mut flipped_hyb_lines = Vec::new();
    for line in hyb_cat_raw.lines() {
        let mut v: serde_json::Value = serde_json::from_str(line).unwrap();
        if let Some(obj) = v.get_mut("entry").and_then(|e| e.as_object_mut()) {
            obj.insert("constituents_valid".into(), serde_json::json!(false));
            obj.remove("exact_bundle_hash");
            obj.remove("hybrid_revisions_digest");
        }
        flipped_hyb_lines.push(serde_json::to_string(&v).unwrap());
    }
    fs::write(&hyb_cat_path, format!("{}\n", flipped_hyb_lines.join("\n"))).unwrap();
    let cold_hyb3 = MemoryPageStore::open(&hyb_dir).unwrap();
    let scan3 = cold_hyb3
        .scan_hybrid_exact_bundle_candidates(HybridFamily::Qwen4, 1, &[rev], &HashSet::new())
        .unwrap();
    assert_eq!(scan3.candidates, vec!["hyb_v2_page".to_string()]);
    assert_eq!(cold_hyb3.metrics_snapshot().catalog_rebuilds, 1);
}

#[test]
fn prefix_wal_persists_lookup_hit_count_and_last_hit_seq_across_cold_reload() {
    let dir = tempfile::tempdir().unwrap();
    let store = MemoryPageStore::open(dir.path().join("hit_wal")).unwrap();
    let mut idx = PrefixKvCacheIndex::new();
    let k1 = idx
        .insert(&make_prefix_key_input(1), "p_hit_1", 64, 4, None)
        .unwrap();
    let k2 = idx
        .insert(&make_prefix_key_input(2), "p_hit_2", 64, 4, None)
        .unwrap();
    idx.save_to_store(&store).unwrap(); // checkpoint at disk_rev = 1

    // Case 1: lookup_by_key hit followed directly by save_to_store (same persist_generation!)
    assert_eq!(idx.lookup_by_key(&k1, None).as_deref(), Some("p_hit_1"));
    assert_eq!(idx.lookup_by_key(&k1, None).as_deref(), Some("p_hit_1"));
    let expected_hit_count_1 = idx.get_entry(&k1).unwrap().hit_count;
    let expected_hit_seq_1 = idx.get_entry(&k1).unwrap().last_hit_seq;
    assert_eq!(expected_hit_count_1, 2);
    idx.save_to_store(&store).unwrap();
    assert!(
        store.root().join(PREFIX_KV_INDEX_WAL_FILENAME).is_file(),
        "lookup-hit save should append compact WAL delta"
    );
    let reloaded_1 = PrefixKvCacheIndex::load_from_store(&store).unwrap();
    assert_eq!(reloaded_1.stats().hits, 2);
    assert_eq!(
        reloaded_1.get_entry(&k1).unwrap().hit_count,
        expected_hit_count_1
    );
    assert_eq!(
        reloaded_1.get_entry(&k1).unwrap().last_hit_seq,
        expected_hit_seq_1
    );

    // Case 2: lookup hit on k2 followed by insert of k3 and off-lock save_snapshot_to_store
    assert_eq!(idx.lookup_by_key(&k2, None).as_deref(), Some("p_hit_2"));
    let expected_hit_count_2 = idx.get_entry(&k2).unwrap().hit_count;
    let expected_hit_seq_2 = idx.get_entry(&k2).unwrap().last_hit_seq;
    let k3 = idx
        .insert(&make_prefix_key_input(3), "p_hit_3", 64, 4, None)
        .unwrap();
    let snap = idx.snapshot_for_persist();
    let (_p, nb) = PrefixKvCacheIndex::save_snapshot_to_store(&snap, &store).unwrap();
    assert!(nb < 2_048, "expected compact WAL append, got {nb} bytes");
    let mut reloaded_2 = PrefixKvCacheIndex::load_from_store(&store).unwrap();
    assert_eq!(reloaded_2.stats().hits, 3);
    assert_eq!(
        reloaded_2.get_entry(&k1).unwrap().hit_count,
        expected_hit_count_1
    );
    assert_eq!(
        reloaded_2.get_entry(&k2).unwrap().hit_count,
        expected_hit_count_2
    );
    assert_eq!(
        reloaded_2.get_entry(&k2).unwrap().last_hit_seq,
        expected_hit_seq_2
    );
    assert_eq!(
        reloaded_2.get_entry(&k3).map(|e| e.page_ref.as_str()),
        Some("p_hit_3")
    );

    // Case 3: post-restart cold handle lookup hit -> save_to_store persists via authoritative WAL!
    assert_eq!(
        reloaded_2.lookup_by_key(&k3, None).as_deref(),
        Some("p_hit_3")
    );
    let expected_hit_seq_3 = reloaded_2.get_entry(&k3).unwrap().last_hit_seq;
    reloaded_2.save_to_store(&store).unwrap();
    let reloaded_3 = PrefixKvCacheIndex::load_from_store(&store).unwrap();
    assert_eq!(reloaded_3.stats().hits, 4);
    assert_eq!(reloaded_3.get_entry(&k3).unwrap().hit_count, 1);
    assert_eq!(
        reloaded_3.get_entry(&k3).unwrap().last_hit_seq,
        expected_hit_seq_3
    );

    // Case 4: Multi-writer checkpoint merge preserves Writer A's persisted hit_count/last_hit_seq
    // when Writer B (holding stale 0/0 metadata for the same entry) inserts an unrelated key and
    // triggers an authoritative checkpoint merge (while replacing an entry's page_ref resets it).
    let mw_store = MemoryPageStore::open(dir.path().join("hit_mw")).unwrap();
    let mut seed = PrefixKvCacheIndex::new();
    let k_shared = seed
        .insert(&make_prefix_key_input(10), "p_shared_v1", 64, 4, None)
        .unwrap();
    let k_replaced = seed
        .insert(&make_prefix_key_input(11), "p_rep_v1", 64, 4, None)
        .unwrap();
    seed.save_to_store(&mw_store).unwrap();

    let mut writer_a = PrefixKvCacheIndex::load_from_store(&mw_store).unwrap();
    let mut writer_b = PrefixKvCacheIndex::load_from_store(&mw_store).unwrap();

    // Writer A hits both entries and saves via WAL.
    assert_eq!(
        writer_a.lookup_by_key(&k_shared, None).as_deref(),
        Some("p_shared_v1")
    );
    assert_eq!(
        writer_a.lookup_by_key(&k_shared, None).as_deref(),
        Some("p_shared_v1")
    );
    assert_eq!(
        writer_a.lookup_by_key(&k_replaced, None).as_deref(),
        Some("p_rep_v1")
    );
    let a_shared_hits = writer_a.get_entry(&k_shared).unwrap().hit_count;
    let a_shared_seq = writer_a.get_entry(&k_shared).unwrap().last_hit_seq;
    assert_eq!(a_shared_hits, 2);
    writer_a.save_to_store(&mw_store).unwrap();

    // Writer B (stale 0 hits on k_shared) inserts unrelated k_b AND replaces k_replaced with a
    // distinct page_ref, then saves (triggering authoritative checkpoint merge).
    assert_eq!(writer_b.get_entry(&k_shared).unwrap().hit_count, 0);
    let k_b = writer_b
        .insert(&make_prefix_key_input(12), "p_from_b", 64, 4, None)
        .unwrap();
    writer_b
        .insert(&make_prefix_key_input(11), "p_rep_v2", 64, 4, None)
        .unwrap();
    writer_b.save_to_store(&mw_store).unwrap();

    let merged_disk = PrefixKvCacheIndex::load_from_store(&mw_store).unwrap();
    assert!(merged_disk.stats().hits >= 3);
    assert_eq!(
        merged_disk.get_entry(&k_shared).unwrap().hit_count,
        a_shared_hits,
        "multi-writer checkpoint merge must preserve Writer A's higher hit_count for identical entry"
    );
    assert_eq!(
        merged_disk.get_entry(&k_shared).unwrap().last_hit_seq,
        a_shared_seq,
        "multi-writer checkpoint merge must preserve Writer A's higher last_hit_seq for identical entry"
    );
    assert_eq!(
        merged_disk.get_entry(&k_b).map(|e| e.page_ref.as_str()),
        Some("p_from_b")
    );
    // Replaced entry with different page_ref must NOT inherit old page's hit_count.
    assert_eq!(
        merged_disk
            .get_entry(&k_replaced)
            .map(|e| (e.page_ref.as_str(), e.hit_count)),
        Some(("p_rep_v2", 0))
    );

    // Case 5: Save 2 fast-WAL upsert after Save 1 checkpoint merge (`set_observation_class`
    // mutates same incarnation without changing `inserted_seq`) MUST preserve Writer A's
    // persisted hit_count/last_hit_seq on WAL replay (not roll back to Writer B's stale 0/0)!
    writer_b
        .set_observation_class(&k_shared, PrefixObservationClass::EphemeralObservation)
        .unwrap();
    let snap_b2 = writer_b.snapshot_for_persist();
    let (_p, nb_b2) = PrefixKvCacheIndex::save_snapshot_to_store(&snap_b2, &mw_store).unwrap();
    assert!(
        nb_b2 < 2_048 && mw_store.root().join(PREFIX_KV_INDEX_WAL_FILENAME).is_file(),
        "Save 2 should take fast-WAL upsert path (got {nb_b2} bytes)"
    );
    let after_b2 = PrefixKvCacheIndex::load_from_store(&mw_store).unwrap();
    assert_eq!(
        after_b2.get_entry(&k_shared).unwrap().observation_class,
        PrefixObservationClass::EphemeralObservation
    );
    assert_eq!(
        after_b2.get_entry(&k_shared).unwrap().hit_count,
        a_shared_hits,
        "fast-WAL upsert of same incarnation must not roll back persisted hit_count"
    );
    assert_eq!(
        after_b2.get_entry(&k_shared).unwrap().last_hit_seq,
        a_shared_seq,
        "fast-WAL upsert of same incarnation must not roll back persisted last_hit_seq"
    );

    // Case 6: Fresh re-insert of the EXACT SAME `page_ref` creates a new incarnation
    // (`inserted_seq` advances) and resets `hit_count == 0` consistently on BOTH fast-WAL
    // upsert AND authoritative checkpoint merge!
    // 6a: Fast-WAL path (Writer B re-inserts same `p_shared_v1` -> hit_count resets to 0).
    writer_b
        .insert(&make_prefix_key_input(10), "p_shared_v1", 64, 4, None)
        .unwrap();
    let snap_b3 = writer_b.snapshot_for_persist();
    PrefixKvCacheIndex::save_snapshot_to_store(&snap_b3, &mw_store).unwrap();
    let after_reinsert_wal = PrefixKvCacheIndex::load_from_store(&mw_store).unwrap();
    assert_eq!(
        after_reinsert_wal.get_entry(&k_shared).unwrap().hit_count,
        0,
        "fresh re-insert of same page_ref via fast-WAL must reset hit_count to 0"
    );

    // 6b: Authoritative checkpoint merge path (Writer C hits, saves; Writer D re-inserts same
    // page_ref with new inserted_seq and saves -> hit_count resets to 0).
    let mut writer_c = PrefixKvCacheIndex::load_from_store(&mw_store).unwrap();
    let mut writer_d = PrefixKvCacheIndex::load_from_store(&mw_store).unwrap();
    assert_eq!(
        writer_c.lookup_by_key(&k_shared, None).as_deref(),
        Some("p_shared_v1")
    );
    writer_c.save_to_store(&mw_store).unwrap();
    writer_d
        .insert(&make_prefix_key_input(10), "p_shared_v1", 64, 4, None)
        .unwrap();
    writer_d.save_to_store(&mw_store).unwrap();
    let after_reinsert_ckpt = PrefixKvCacheIndex::load_from_store(&mw_store).unwrap();
    assert_eq!(
        after_reinsert_ckpt.get_entry(&k_shared).unwrap().hit_count,
        0,
        "fresh re-insert of same page_ref via checkpoint merge must reset hit_count to 0"
    );
}

#[test]
fn v2_catalog_round_trips_edge_case_empty_manifests_without_infinite_cold_rebuilds() {
    let dir = tempfile::tempdir().unwrap();
    let pages_dir = dir.path().join("edge_pages");
    let store = MemoryPageStore::open(&pages_dir).unwrap();
    let blob = make_mkkv_v2_blob(2);
    let raw = b"edge_manifest_payload".to_vec();
    let ch = sha256_bytes_hex(&raw);
    let cs = compute_combined_checksum(&raw, Some(&blob));

    // Edge case 1: MKKV v2 manifest with memory_id <= 0 and empty constituent_memory_ids/chunk_spans.
    let mkkv_empty = MemoryPageManifest {
        memory_id: 0,
        revision_id: 1,
        parent_id: None,
        lineage_id: 0,
        principal_scope: (1, 1),
        policy_generation: 1,
        transaction_generation: 1,
        valid_from_ts: 1_000,
        valid_to_ts: VALID_OPEN_END,
        content_hash: ch.clone(),
        source_byte_ranges: vec![(0, raw.len())],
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
        payload_reference: "edge_mkkv_empty".into(),
        checksum: cs.clone(),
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
    store
        .stage_and_publish(
            &mkkv_empty,
            &PagePayload {
                raw_bytes: raw.clone(),
                latent_blob: Some(blob.clone()),
            },
        )
        .unwrap();

    // Edge case 2: Schema-2 composite hybrid manifest with empty ordered_revisions.
    let mhsp = make_valid_mhsp_v2_bytes(4, 4096);
    let env = HybridEnvelope::decode(&mhsp).unwrap();
    let psha: String = env
        .prefix_token_sha256
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let hyb_cs = compute_combined_checksum(&raw, Some(&mhsp));
    let hyb_empty = MemoryPageManifest {
        memory_id: 77,
        revision_id: 77,
        parent_id: None,
        lineage_id: 77,
        principal_scope: (1, 1),
        policy_generation: 3,
        transaction_generation: 1,
        valid_from_ts: 1_000,
        valid_to_ts: VALID_OPEN_END,
        content_hash: ch.clone(),
        source_byte_ranges: vec![(0, raw.len())],
        tokenizer_fingerprint: HYBRID_TOK_FP_HEX.into(),
        token_ids: Vec::new(),
        byte_token_map: Vec::new(),
        embedder_fingerprint: String::new(),
        representation_kind: "qwen4_hybrid_state".into(),
        model_fingerprint: HYBRID_MODEL_FP_HEX.into(),
        adapter_fingerprint: None,
        layer_set: vec![0, 1],
        shape: vec![2, 4],
        dtype: "hybrid_q8".into(),
        quantization: "q8_0".into(),
        position_contract: "zero_based_v1".into(),
        payload_reference: "edge_hyb_empty".into(),
        checksum: hyb_cs,
        manifest_hmac_hex: None,
        manifest_schema: Some(2),
        ordered_revisions: Vec::new(),
        prefix_token_sha256: Some(psha),
        n_pos: Some(4),
        tmax: Some(4096),
        enable_thinking: Some(false),
        separator: Some("\u{241f}MINDFALL-SPLIT\u{241f}".into()),
        family: Some("qwen4".into()),
        question_sha256: None,
        system_prompt_sha256: Some(sha256_bytes_hex(b"sys")),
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
    store
        .stage_and_publish(
            &hyb_empty,
            &PagePayload {
                raw_bytes: raw.clone(),
                latent_blob: Some(mhsp),
            },
        )
        .unwrap();

    // Plus one normal valid MKKV page so we verify normal lookups still hit O(1) alongside edges.
    write_mkkv_page(
        store.root(),
        "normal_mkkv_ok",
        1,
        1,
        5,
        &[5],
        10,
        5,
        1_000,
        &raw,
        &ch,
        &cs,
        &blob,
    );
    assert_eq!(store.rebuild_page_catalog().unwrap(), 3);

    // Cold handle #1 and cold handle #2 MUST BOTH load the v2 catalog with 0 rebuilds & 0 dir scans!
    for round in 0..2 {
        let cold = MemoryPageStore::open(&pages_dir).unwrap();
        let mut cur = cold
            .open_mkkv_candidate_cursor(1, vec![5], Some(1_000), HashSet::new())
            .unwrap();
        let got = cold.next_ranked_mkkv_candidates(&mut cur, 4).unwrap();
        assert_eq!(got, vec!["normal_mkkv_ok".to_string()]);
        let rev = OrderedRevision {
            memory_id: 77,
            revision_id: 77,
            lineage_id: 77,
            content_hash: ch.clone(),
            valid_from_ts: 1_000,
            valid_to_ts: VALID_OPEN_END,
            repo_id: 1,
        };
        let hyb_scan = cold
            .scan_hybrid_exact_bundle_candidates(
                HybridFamily::Qwen4,
                1,
                std::slice::from_ref(&rev),
                &HashSet::new(),
            )
            .unwrap();
        assert!(
            hyb_scan.candidates.is_empty(),
            "schema-invalid empty composite hybrid page must not appear in exact-bundle index"
        );
        let m = cold.metrics_snapshot();
        assert_eq!(
            m.catalog_rebuilds, 0,
            "cold handle round {round} must not self-reject & rebuild catalog"
        );
        assert_eq!(m.dir_scans, 0);
    }
}
