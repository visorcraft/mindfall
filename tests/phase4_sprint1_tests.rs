use std::collections::HashSet;
use std::fs;

use mindfall::kv_economics::{
    estimate_kv_storage, rebase_partial_rope_key, BoltKvGeometry, MongrelKvScope,
    BOLT_SLIDING_WINDOW_TOKENS,
};
use mindfall::literal_vm::{
    execute_literal_vm, extract_write_side_literals, AuthorizedLiteralSource, LiteralSlotKind,
    LiteralVmOp,
};
use mindfall::memory_page::{
    sha256_bytes_hex, MemoryPageManifest, MemoryPageStore, PagePayload, PageTransport,
};
use mindfall::page_lifecycle::{
    validate_header_before_map, ManagedMemoryPage, PageSecurityHeader, PageState,
};
use sha2::{Digest, Sha256};
use tempfile::tempdir;

fn combined_checksum(raw: &[u8], latent: Option<&[u8]>) -> String {
    let mut h = Sha256::new();
    h.update(raw);
    if let Some(lat) = latent {
        h.update([0x01]);
        h.update(lat);
    } else {
        h.update([0x00]);
    }
    let mut out = String::with_capacity(64);
    for b in h.finalize() {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

#[test]
fn p42_page_lifecycle_validation_overflow_cross_principal_scrub_and_fuzz() {
    let overflow_hdr = PageSecurityHeader {
        page_id: 1,
        principal_id: 10,
        policy_generation: 3,
        representation_fp: "fp-v1".into(),
        dims: vec![usize::MAX / 2, 4],
        element_bytes: 2,
        payload_len: 16,
        signature_hex: "deadbeef".into(),
    };
    assert!(validate_header_before_map(&overflow_hdr, "fp-v1", "deadbeef", 1).is_err());

    let bad_len_hdr = PageSecurityHeader {
        page_id: 2,
        principal_id: 10,
        policy_generation: 3,
        representation_fp: "fp-v1".into(),
        dims: vec![2, 4],
        element_bytes: 2,
        payload_len: 12, // should be 16
        signature_hex: "deadbeef".into(),
    };
    assert!(validate_header_before_map(&bad_len_hdr, "fp-v1", "deadbeef", 1).is_err());

    let good_hdr = PageSecurityHeader {
        page_id: 7,
        principal_id: 10,
        policy_generation: 5,
        representation_fp: "fp-v1".into(),
        dims: vec![4, 4],
        element_bytes: 1,
        payload_len: 16,
        signature_hex: "sig123".into(),
    };
    let secret = b"TOP_SECRET_DATA!".to_vec();
    let mut page = ManagedMemoryPage::new(good_hdr, secret).unwrap();
    assert_eq!(page.state(), PageState::Created);

    // Cannot skip straight to scrub/release or wrong sig/fp.
    assert!(page.scrub().is_err());
    assert!(page.release().is_err());
    assert!(page.authenticate("bad", "fp-v1").is_err());
    page.authenticate("sig123", "fp-v1").unwrap();

    // Cross-principal and revoked policy generation fail closed.
    assert!(page.authorize(99, 1).is_err());
    assert!(page.authorize(10, 6).is_err());
    page.authorize(10, 5).unwrap();

    let handle = page.lease(10, 5).unwrap();
    let mut bad_handle = handle;
    bad_handle.principal_id = 99;
    assert!(page.map(bad_handle, 5).is_err());
    assert!(page.map(handle, 6).is_err()); // revoked policy

    page.map(handle, 5).unwrap();
    page.attach(handle, 5).unwrap();
    page.begin_execute(handle, 5).unwrap();
    // Cannot detach/scrub/release before fencing.
    assert!(page.detach().is_err());
    assert!(page.scrub().is_err());
    page.fence().unwrap();
    page.detach().unwrap();
    assert!(page.release().is_err());
    page.scrub().unwrap();
    assert!(page.buffer().iter().all(|&b| b == 0));
    page.release().unwrap();
    assert_eq!(page.state(), PageState::Released);
}

#[test]
fn p43_memory_page_manifest_transports_checksum_compat_and_orphan_recovery() {
    let dir = tempdir().unwrap();
    let store = MemoryPageStore::open(dir.path()).unwrap();

    let raw = b"fn answer() -> u32 { 42 }\n".to_vec();
    let latent = vec![0x11u8, 0x22, 0x33, 0x44];
    let manifest = MemoryPageManifest {
        memory_id: 100,
        revision_id: 1,
        parent_id: None,
        lineage_id: 100,
        principal_scope: (1, 1),
        policy_generation: 2,
        transaction_generation: 9,
        valid_from_ts: 1000,
        valid_to_ts: i64::MAX,
        content_hash: sha256_bytes_hex(&raw),
        source_byte_ranges: vec![(0, raw.len())],
        tokenizer_fingerprint: "tok-bolt-v1".into(),
        token_ids: vec![1, 2, 3, 4],
        byte_token_map: vec![(0, 2), (2, 8)],
        embedder_fingerprint: "emb-p2c-768".into(),
        representation_kind: "layer8_bf16".into(),
        model_fingerprint: "bolt-e4b".into(),
        adapter_fingerprint: None,
        layer_set: vec![8],
        shape: vec![1, 4],
        dtype: "u8".into(),
        quantization: "none".into(),
        position_contract: "rope-1d".into(),
        payload_reference: "page_100_r1".into(),
        checksum: combined_checksum(&raw, Some(&latent)),
        manifest_hmac_hex: None,
        ..Default::default()
    };
    let payload = PagePayload {
        raw_bytes: raw.clone(),
        latent_blob: Some(latent.clone()),
    };

    // Path traversal reference rejected.
    let mut bad_ref = manifest.clone();
    bad_ref.payload_reference = "../escape".into();
    assert!(store.stage_and_publish(&bad_ref, &payload).is_err());

    store.stage_and_publish(&manifest, &payload).unwrap();

    // Exact round trip across all 3 transports.
    let (_, text_out) = store
        .load_verified(
            "page_100_r1",
            "tok-bolt-v1",
            "bolt-e4b",
            PageTransport::Text,
        )
        .unwrap();
    let (_, lit_out) = store
        .load_verified(
            "page_100_r1",
            "tok-bolt-v1",
            "bolt-e4b",
            PageTransport::Literal,
        )
        .unwrap();
    let (_, lat_out) = store
        .load_verified(
            "page_100_r1",
            "tok-bolt-v1",
            "bolt-e4b",
            PageTransport::Latent,
        )
        .unwrap();
    assert_eq!(text_out, raw);
    assert_eq!(lit_out, raw);
    assert_eq!(lat_out, latent);

    // Incompatible tokenizer or model fingerprint fails closed.
    assert!(store
        .load_verified("page_100_r1", "tok-other", "bolt-e4b", PageTransport::Text)
        .is_err());
    assert!(store
        .load_verified(
            "page_100_r1",
            "tok-bolt-v1",
            "other-model",
            PageTransport::Latent
        )
        .is_err());

    // Orphaned .tmp and unreferenced page swept without deleting active page.
    fs::write(dir.path().join("crash.raw.tmp"), b"partial").unwrap();
    fs::write(dir.path().join("orphan_999.raw"), b"stale").unwrap();
    let active: HashSet<String> = ["page_100_r1".to_string()].into_iter().collect();
    let swept = store.recover_orphaned_blobs(&active).unwrap();
    assert_eq!(swept, 2);
    assert!(dir.path().join("page_100_r1.manifest.json").exists());
}

#[test]
fn p45_bolt_kv_arithmetic_exact_ratio_and_partial_rope_rebase_invertibility() {
    let geom = BoltKvGeometry::nemotron_bolt_e4b();
    assert_eq!(geom.full_owner_scalars_per_tok(), 28_672);
    assert_eq!(geom.donor_22_23_scalars_per_tok(), 3_072);

    let est = estimate_kv_storage(&geom, 1_000_000, 200);
    assert!((est.reduction_ratio - (28_672.0 / 3_072.0)).abs() < 1e-6);
    assert_eq!(est.donor_fp16_bytes, 1_000_000u128 * 200 * 3_072 * 2);
    assert_eq!(est.donor_q4_bytes, 1_000_000u128 * 200 * 3_072 / 2);

    // Gemma4 proportional partial RoPE rebase must rotate only (j, j + head_dim/2) for j < rope_dim/2
    // and invert cleanly, preserving non-rotary dimensions bit-for-bit.
    let key: Vec<f32> = (0..16).map(|i| (i as f32 + 1.0) * 0.25).collect();
    let rope_dim = 8;
    let half = key.len() / 2;
    let pairs = rope_dim / 2;
    let rebased = rebase_partial_rope_key(&key, 5, 42, rope_dim, 10_000.0).unwrap();
    // Unrotated middle/tail preserved bit-for-bit.
    assert_eq!(&rebased[pairs..half], &key[pairs..half]);
    assert_eq!(&rebased[half + pairs..], &key[half + pairs..]);
    // Rotated pairs changed and invert back accurately.
    assert_ne!(&rebased[..pairs], &key[..pairs]);
    assert_ne!(&rebased[half..half + pairs], &key[half..half + pairs]);
    let roundtrip = rebase_partial_rope_key(&rebased, 42, 5, rope_dim, 10_000.0).unwrap();
    for i in 0..key.len() {
        assert!((roundtrip[i] - key[i]).abs() < 1e-5);
    }
    // Odd rope_dim rejected fail closed.
    assert!(rebase_partial_rope_key(&key, 0, 1, 7, 10_000.0).is_err());
}

#[test]
fn p56_write_side_literal_extraction_and_literal_vm_exact_copy_fail_closed() {
    let text = "deploy src/server.rs port=8443 url=https://api.example.com/v2 \
                ver=v1.2.3 date=2026-12-20 env=MINDFALL_HOME sha=a1b2c3d4 timeout=250ms — ok";
    let lits = extract_write_side_literals(text);
    for lit in &lits {
        let (s, e) = lit.byte_range;
        assert_eq!(&text[s..e], lit.text);
    }
    let has = |k: LiteralSlotKind, v: &str| lits.iter().any(|l| l.kind == k && l.text == v);
    assert!(has(LiteralSlotKind::Path, "src/server.rs"));
    assert!(has(LiteralSlotKind::Port, "8443"));
    assert!(has(LiteralSlotKind::Url, "https://api.example.com/v2"));
    assert!(has(LiteralSlotKind::Version, "v1.2.3"));
    assert!(has(LiteralSlotKind::IsoDate, "2026-12-20"));
    assert!(has(LiteralSlotKind::EnvVar, "MINDFALL_HOME"));
    assert!(has(LiteralSlotKind::HexHash, "a1b2c3d4"));
    assert!(has(LiteralSlotKind::NumericUnit, "250ms"));

    let sha = sha256_bytes_hex(text.as_bytes());
    let sources = vec![AuthorizedLiteralSource {
        memory_id: 50,
        revision_ts: 900,
        tenant_id: 1,
        repo_id: 1,
        content: text.to_string(),
        content_sha256: sha.clone(),
    }];
    let port_lit = lits
        .iter()
        .find(|l| l.kind == LiteralSlotKind::Port)
        .unwrap();
    let ok = execute_literal_vm(
        &LiteralVmOp::CopySpan {
            memory_id: 50,
            byte_start: port_lit.byte_range.0,
            byte_end: port_lit.byte_range.1,
            expected_sha256: sha.clone(),
        },
        &sources,
        1,
        1,
    )
    .unwrap();
    assert_eq!(ok.text.as_deref(), Some("8443"));
    assert_eq!(ok.source_memory_id, Some(50));
    assert!(!ok.abstained);

    // Cross-tenant, hash mismatch, and mid-UTF-8-char slice all fail closed.
    assert!(execute_literal_vm(
        &LiteralVmOp::CopySpan {
            memory_id: 50,
            byte_start: port_lit.byte_range.0,
            byte_end: port_lit.byte_range.1,
            expected_sha256: sha.clone(),
        },
        &sources,
        2,
        1,
    )
    .is_err());
    assert!(execute_literal_vm(
        &LiteralVmOp::CopySpan {
            memory_id: 50,
            byte_start: port_lit.byte_range.0,
            byte_end: port_lit.byte_range.1,
            expected_sha256: "00".repeat(32),
        },
        &sources,
        1,
        1,
    )
    .is_err());
    let dash_pos = text.find('—').unwrap();
    assert!(execute_literal_vm(
        &LiteralVmOp::CopySpan {
            memory_id: 50,
            byte_start: dash_pos + 1, // mid-UTF-8 char
            byte_end: text.len(),
            expected_sha256: sha,
        },
        &sources,
        1,
        1,
    )
    .is_err());

    let abst = execute_literal_vm(
        &LiteralVmOp::Abstain {
            reason: "no evidence".into(),
        },
        &sources,
        1,
        1,
    )
    .unwrap();
    assert!(abst.abstained);
    assert!(abst.text.is_none());
}

#[test]
fn p45_mongrel_kv_scope_parity_and_manifest_scope_validation() {
    let geom = BoltKvGeometry::nemotron_bolt_e4b();
    assert_eq!(geom.sliding_window_tokens, BOLT_SLIDING_WINDOW_TOKENS);
    assert_eq!(geom.sliding_window_tokens, 512);

    assert_eq!(MongrelKvScope::FaPlus22.layer_ids(), &[5, 11, 17, 22, 23]);
    assert_eq!(
        MongrelKvScope::Fa5To23GlobalOnly.layer_ids(),
        &[5, 11, 17, 23]
    );
    assert_eq!(
        MongrelKvScope::Top17To23.layer_ids(),
        &[17, 18, 19, 20, 21, 22, 23]
    );

    let fa_plus = geom.scope_bytes_per_tok(MongrelKvScope::FaPlus22);
    assert_eq!(
        (fa_plus.bf16, fa_plus.q8_g32, fa_plus.q4_g32),
        (18_432, 9_792, 5_184)
    );
    let fa_only = geom.scope_bytes_per_tok(MongrelKvScope::Fa5To23GlobalOnly);
    assert_eq!(
        (fa_only.bf16, fa_only.q8_g32, fa_only.q4_g32),
        (16_384, 8_704, 4_608)
    );
    let full = geom.scope_bytes_per_tok(MongrelKvScope::Full0To23);
    assert_eq!(
        (full.bf16, full.q8_g32, full.q4_g32),
        (57_344, 30_464, 16_128)
    );
    let top17 = geom.scope_bytes_per_tok(MongrelKvScope::Top17To23);
    assert_eq!(
        (top17.bf16, top17.q8_g32, top17.q4_g32),
        (18_432, 9_792, 5_184)
    );

    let manifest = MemoryPageManifest {
        memory_id: 1,
        revision_id: 1,
        parent_id: None,
        lineage_id: 1,
        principal_scope: (1, 1),
        policy_generation: 1,
        transaction_generation: 1,
        valid_from_ts: 0,
        valid_to_ts: i64::MAX,
        content_hash: sha256_bytes_hex(b"ok"),
        source_byte_ranges: vec![(0, 2)],
        tokenizer_fingerprint: "tok".into(),
        token_ids: vec![1, 2],
        byte_token_map: vec![(0, 1), (1, 2)],
        embedder_fingerprint: "emb".into(),
        representation_kind: "mongrel_kv".into(),
        model_fingerprint: "bolt".into(),
        adapter_fingerprint: None,
        layer_set: vec![5, 11, 17, 22, 23],
        shape: vec![5, 2],
        dtype: "bf16".into(),
        quantization: "none".into(),
        position_contract: "abs".into(),
        payload_reference: "p_scope_1".into(),
        checksum: "0".repeat(64),
        manifest_hmac_hex: None,
        ..Default::default()
    };
    manifest
        .validate_mongrel_kv_scope(MongrelKvScope::FaPlus22)
        .unwrap();
    assert!(manifest
        .validate_mongrel_kv_scope(MongrelKvScope::Top17To23)
        .is_err());
    assert!(manifest
        .validate_mongrel_kv_scope(MongrelKvScope::Fa5To23GlobalOnly)
        .is_err());
}

#[test]
fn p43_mongrel_kv_v1_roundtrip_byte_parity_validation_and_cli_inspect() {
    use mindfall::memory_page::{
        decode_mongrel_kv_blob, encode_mongrel_kv_blob, KvQuantKind, MongrelKvLayerBlob,
        MongrelKvPageBlob, MONGREL_KV_HEADER_BYTES, MONGREL_KV_LAYER_DESC_BYTES,
    };
    use std::process::Command;

    let geom = BoltKvGeometry::nemotron_bolt_e4b();
    let scope = MongrelKvScope::FaPlus22;
    let n_tokens = 3u32;
    let exp_bpt = geom.scope_bytes_per_tok(scope);

    for (quant, bpt) in [
        (KvQuantKind::Bf16, exp_bpt.bf16),
        (KvQuantKind::Int8Group32, exp_bpt.q8_g32),
        (KvQuantKind::Int4Group32, exp_bpt.q4_g32),
    ] {
        let mut layers = Vec::new();
        for (idx, &lid) in scope.layer_ids().iter().enumerate() {
            let is_glob = MongrelKvScope::is_global_layer(lid);
            let hd = if is_glob { 512u16 } else { 256u16 };
            let n_el = (n_tokens as usize) * 2 * (hd as usize);
            let (dlen, slen) = match quant {
                KvQuantKind::Bf16 => (n_el * 2, 0),
                KvQuantKind::Int8Group32 => (n_el, (n_el / 32) * 2),
                KvQuantKind::Int4Group32 => (n_el / 2, (n_el / 32) * 2),
            };
            layers.push(MongrelKvLayerBlob {
                layer_id: lid,
                head_dim: hd,
                is_global: is_glob,
                quant: None,
                k_data: vec![(idx as u8).wrapping_add(1); dlen],
                v_data: vec![(idx as u8).wrapping_add(2); dlen],
                k_scales_f16: vec![0x3C; slen],
                v_scales_f16: vec![0x3C; slen],
            });
        }
        let blob = MongrelKvPageBlob {
            scope,
            quant,
            group_size: quant.group_size(),
            n_tokens,
            n_kv_heads: 2,
            is_mixed_v2: false,
            layers,
        };
        let encoded = encode_mongrel_kv_blob(&blob).unwrap();
        let overhead =
            MONGREL_KV_HEADER_BYTES + scope.layer_ids().len() * MONGREL_KV_LAYER_DESC_BYTES;
        assert_eq!(encoded.len(), overhead + (n_tokens as usize) * bpt);
        let decoded = decode_mongrel_kv_blob(&encoded).unwrap();
        assert_eq!(decoded, blob);

        // Truncated & trailing bytes fail closed.
        assert!(decode_mongrel_kv_blob(&encoded[..encoded.len() - 1]).is_err());
        let mut trailing = encoded.clone();
        trailing.push(0xAA);
        assert!(decode_mongrel_kv_blob(&trailing).is_err());

        // Non-zero flags & bad magic fail closed.
        let mut bad_flags = encoded.clone();
        bad_flags[18] = 1;
        assert!(decode_mongrel_kv_blob(&bad_flags).is_err());
        let mut bad_magic = encoded.clone();
        bad_magic[0] = b'X';
        assert!(decode_mongrel_kv_blob(&bad_magic).is_err());

        // Wrong scope ID fails closed.
        let mut bad_scope = encoded;
        bad_scope[6] = 1; // Top17To23 != FaPlus22 layers
        assert!(decode_mongrel_kv_blob(&bad_scope).is_err());
    }

    // MemoryPageStore::inspect_all_pages + CLI --inspect-pages / --sweep-orphan-pages.
    let dir = tempdir().unwrap();
    let store = MemoryPageStore::open(dir.path()).unwrap();
    let mut layers = Vec::new();
    for &lid in scope.layer_ids() {
        let is_glob = MongrelKvScope::is_global_layer(lid);
        let hd = if is_glob { 512u16 } else { 256u16 };
        let n_el = 2usize * 2 * (hd as usize);
        layers.push(MongrelKvLayerBlob {
            layer_id: lid,
            head_dim: hd,
            is_global: is_glob,
            quant: None,
            k_data: vec![7u8; n_el],
            v_data: vec![9u8; n_el],
            k_scales_f16: vec![0x3Cu8; (n_el / 32) * 2],
            v_scales_f16: vec![0x3Cu8; (n_el / 32) * 2],
        });
    }
    let lat = encode_mongrel_kv_blob(&MongrelKvPageBlob {
        scope,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens: 2,
        n_kv_heads: 2,
        is_mixed_v2: false,
        layers,
    })
    .unwrap();
    let raw = b"mongrelkv page raw body".to_vec();
    let manifest = MemoryPageManifest {
        memory_id: 10,
        revision_id: 1,
        parent_id: None,
        lineage_id: 10,
        principal_scope: (1, 1),
        policy_generation: 1,
        transaction_generation: 1,
        valid_from_ts: 1,
        valid_to_ts: i64::MAX,
        content_hash: sha256_bytes_hex(&raw),
        source_byte_ranges: vec![(0, raw.len())],
        tokenizer_fingerprint: "tok".into(),
        token_ids: vec![1, 2],
        byte_token_map: vec![],
        embedder_fingerprint: "emb".into(),
        representation_kind: "mongrel_kv".into(),
        model_fingerprint: "bolt".into(),
        adapter_fingerprint: None,
        layer_set: scope.layer_ids().to_vec(),
        shape: vec![5, 2, 2],
        dtype: "int8".into(),
        quantization: "int8_g32".into(),
        position_contract: "abs_rope_sw512".into(),
        payload_reference: "p_mongrel_kv_1".into(),
        checksum: combined_checksum(&raw, Some(&lat)),
        manifest_hmac_hex: None,
        ..Default::default()
    };
    store
        .stage_and_publish(
            &manifest,
            &PagePayload {
                raw_bytes: raw,
                latent_blob: Some(lat),
            },
        )
        .unwrap();
    fs::write(dir.path().join("stray.raw.tmp"), b"orphan").unwrap();

    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    let insp = Command::new(bin)
        .args(["--inspect-pages", dir.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        insp.status.success(),
        "inspect-pages failed: {}",
        String::from_utf8_lossy(&insp.stderr)
    );
    let insp_json: serde_json::Value = serde_json::from_slice(&insp.stdout).unwrap();
    assert_eq!(insp_json["valid_pages"], 1);
    assert_eq!(insp_json["invalid_pages"], 0);
    assert_eq!(insp_json["orphan_files"].as_array().unwrap().len(), 1);
    assert_eq!(insp_json["pages"][0]["mongrel_kv_scope"], "fa_plus_22");
    assert_eq!(insp_json["pages"][0]["mongrel_kv_quant"], "int8_g32");

    let swp = Command::new(bin)
        .args(["--sweep-orphan-pages", dir.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert!(swp.status.success());
    let swp_json: serde_json::Value = serde_json::from_slice(&swp.stdout).unwrap();
    assert_eq!(swp_json["removed"], 1);
    assert_eq!(swp_json["retained_manifests"], 1);

    // Corrupt 1 byte in .lat and verify --inspect-pages fails closed.
    let lat_path = dir.path().join("p_mongrel_kv_1.lat");
    let mut bytes = fs::read(&lat_path).unwrap();
    bytes[25] ^= 0xFF;
    fs::write(&lat_path, &bytes).unwrap();
    let bad = Command::new(bin)
        .args(["--inspect-pages", dir.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    // Restore original .lat bytes so subsequent manifest cross-checks test one fault at a time.
    bytes[25] ^= 0xFF;
    fs::write(&lat_path, &bytes).unwrap();

    // P2-12 / Codex R11 P2-01: Active OS File::try_lock() blocks sweep_orphan_files_locked and auto-releases on drop.
    let lock_path = dir.path().join("_mindfall_pages.lock");
    let held_lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .unwrap();
    held_lock.try_lock().unwrap();
    assert!(store.sweep_orphan_files_locked().is_err());
    drop(held_lock);
    assert_eq!(store.sweep_orphan_files_locked().unwrap(), (0, 1));

    // Codex R11 P1-03: stage_and_publish enforces strict immutability (refuses overwrite).
    let raw_p1 = fs::read(dir.path().join("p_mongrel_kv_1.raw")).unwrap();
    let lat_p1 = fs::read(dir.path().join("p_mongrel_kv_1.lat")).unwrap();
    let man_p1: MemoryPageManifest =
        serde_json::from_slice(&fs::read(dir.path().join("p_mongrel_kv_1.manifest.json")).unwrap())
            .unwrap();
    assert!(store
        .stage_and_publish(
            &man_p1,
            &PagePayload {
                raw_bytes: raw_p1.clone(),
                latent_blob: Some(lat_p1.clone()),
            },
        )
        .is_err());

    // Codex R10B P2-02 & R11 P2-01: manifest metadata mismatch fails BOTH inspect AND load_verified.
    let man_path = dir.path().join("p_mongrel_kv_1.manifest.json");
    let orig_man = fs::read_to_string(&man_path).unwrap();
    let mut bad_man: serde_json::Value = serde_json::from_str(&orig_man).unwrap();
    bad_man["quantization"] = serde_json::json!("int4_g32");
    fs::write(&man_path, serde_json::to_vec_pretty(&bad_man).unwrap()).unwrap();
    assert_eq!(store.inspect_all_pages().unwrap().invalid_pages, 1);
    assert!(store
        .load_verified(
            "p_mongrel_kv_1",
            "tok-v1",
            "bolt-e4b",
            PageTransport::Latent
        )
        .is_err());
    fs::write(&man_path, &orig_man).unwrap();
    // Missing .lat for representation_kind=mongrel_kv fails closed even with valid raw checksum.
    let raw_bytes = fs::read(dir.path().join("p_mongrel_kv_1.raw")).unwrap();
    let mut no_lat_man: serde_json::Value = serde_json::from_str(&orig_man).unwrap();
    no_lat_man["payload_reference"] = serde_json::json!("p_mongrel_kv_missing_lat");
    no_lat_man["checksum"] =
        serde_json::json!(sha256_bytes_hex(&[raw_bytes.as_slice(), &[0x00]].concat()));
    fs::write(dir.path().join("p_mongrel_kv_missing_lat.raw"), &raw_bytes).unwrap();
    fs::write(
        dir.path().join("p_mongrel_kv_missing_lat.manifest.json"),
        serde_json::to_vec_pretty(&no_lat_man).unwrap(),
    )
    .unwrap();
    assert_eq!(store.inspect_all_pages().unwrap().invalid_pages, 1);
    // Sweep NEVER deletes .manifest.json files (Codex R10B P1-02).
    assert_eq!(store.sweep_orphan_files_locked().unwrap().1, 2);
    assert!(dir
        .path()
        .join("p_mongrel_kv_missing_lat.manifest.json")
        .exists());

    // Backlog #1 & #2: Pure-Rust MongrelKV quant/dequant roundtrip + authorized exact-prefix KV injection plan.
    use mindfall::memory_page::{
        dequantize_mongrel_kv_tensor_to_f32, plan_authorized_kv_injection,
        quantize_tensor_to_mongrel_kv,
    };
    use mindfall::working_set::{WorkingSetBudget, WorkingSetController};

    let vals: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.05).collect();
    for (q, tol) in [
        (KvQuantKind::Bf16, 0.02f32),
        (KvQuantKind::Int8Group32, 0.03f32),
        (KvQuantKind::Int4Group32, 0.35f32),
    ] {
        let (d, s) = quantize_tensor_to_mongrel_kv(&vals, q).unwrap();
        let rec = dequantize_mongrel_kv_tensor_to_f32(&d, &s, q, vals.len()).unwrap();
        let max_d = vals
            .iter()
            .zip(rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_d < tol, "quant {q:?} max_d={max_d} >= {tol}");
    }

    let mut ws = WorkingSetController::new(WorkingSetBudget {
        max_bytes: 1024 * 1024,
        max_entries: 16,
    });
    let plan = plan_authorized_kv_injection(
        &store,
        &mut ws,
        &["p_mongrel_kv_1".to_string()],
        man_p1.principal_scope.0,
        man_p1.principal_scope.1,
        7,
        man_p1.policy_generation,
        man_p1.valid_from_ts,
        &man_p1.tokenizer_fingerprint,
        &man_p1.model_fingerprint,
        man_p1.adapter_fingerprint.as_deref(),
        MongrelKvScope::FaPlus22,
        KvQuantKind::Int8Group32,
        4,
        8,
    )
    .unwrap();
    assert_eq!(plan.slots.len(), 1);
    assert_eq!(plan.total_evidence_tokens, 2);
    assert_eq!(ws.len(), 1);
    // Cross-tenant or revoked policy_generation fails closed without admitting.
    assert!(plan_authorized_kv_injection(
        &store,
        &mut ws,
        &["p_mongrel_kv_1".to_string()],
        man_p1.principal_scope.0 + 99,
        man_p1.principal_scope.1,
        7,
        man_p1.policy_generation,
        man_p1.valid_from_ts,
        &man_p1.tokenizer_fingerprint,
        &man_p1.model_fingerprint,
        man_p1.adapter_fingerprint.as_deref(),
        MongrelKvScope::FaPlus22,
        KvQuantKind::Int8Group32,
        4,
        8,
    )
    .is_err());
    assert!(plan_authorized_kv_injection(
        &store,
        &mut ws,
        &["p_mongrel_kv_1".to_string()],
        man_p1.principal_scope.0,
        man_p1.principal_scope.1,
        7,
        man_p1.policy_generation + 1,
        man_p1.valid_from_ts,
        &man_p1.tokenizer_fingerprint,
        &man_p1.model_fingerprint,
        man_p1.adapter_fingerprint.as_deref(),
        MongrelKvScope::FaPlus22,
        KvQuantKind::Int8Group32,
        4,
        8,
    )
    .is_err());
}

#[test]
fn p43_mongrel_kv_v2_mixed_precision_roundtrip_manifest_validation_and_bench_cli() {
    use mindfall::memory_page::{
        decode_mongrel_kv_blob, dequantize_mongrel_kv_layer_to_f32, encode_mongrel_kv_blob,
        encode_mongrel_kv_blob_v2, quantize_tensor_to_mongrel_kv,
        verify_manifest_and_mongrel_kv_blob, KvQuantKind, MongrelKvLayerBlob, MongrelKvPageBlob,
        MONGREL_KV_HEADER_BYTES, MONGREL_KV_QUANT_MIXED_V2, MONGREL_KV_V2_LAYER_DESC_BYTES,
        MONGREL_KV_VERSION_V2,
    };
    use std::process::Command;

    let scope = MongrelKvScope::Fa5To23GlobalOnly;
    let n_tokens = 2u32;
    let mut layers = Vec::new();
    let mut expected_f32 = Vec::new();

    for &lid in scope.layer_ids() {
        let lq = if lid == 23 {
            KvQuantKind::Int8Group32
        } else {
            KvQuantKind::Int4Group32
        };
        let hd = 512u16;
        let n_el = (n_tokens as usize) * 2 * (hd as usize);
        let k_src: Vec<f32> = (0..n_el)
            .map(|i| ((i as f32) * 0.017 + lid as f32).sin() * 0.6)
            .collect();
        let v_src: Vec<f32> = (0..n_el)
            .map(|i| ((i as f32) * 0.013 - lid as f32).cos() * 0.6)
            .collect();
        let (k_data, k_scales_f16) = quantize_tensor_to_mongrel_kv(&k_src, lq).unwrap();
        let (v_data, v_scales_f16) = quantize_tensor_to_mongrel_kv(&v_src, lq).unwrap();
        let layer_blob = MongrelKvLayerBlob {
            layer_id: lid,
            head_dim: hd,
            is_global: true,
            quant: Some(lq),
            k_data,
            v_data,
            k_scales_f16,
            v_scales_f16,
        };
        let (ek, ev) =
            dequantize_mongrel_kv_layer_to_f32(&layer_blob, KvQuantKind::Bf16, n_tokens, 2)
                .unwrap();
        expected_f32.push((lid, lq, ek, ev));
        layers.push(layer_blob);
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

    // v1 encoder must reject mixed v2 page.
    assert!(encode_mongrel_kv_blob(&page).is_err());

    let encoded = encode_mongrel_kv_blob_v2(&page).unwrap();
    // Header checks: version=2, quant_id=0xFF, group_size=0, flags=0.
    assert_eq!(
        u16::from_le_bytes([encoded[4], encoded[5]]),
        MONGREL_KV_VERSION_V2
    );
    assert_eq!(encoded[7], MONGREL_KV_QUANT_MIXED_V2);
    assert_eq!(u16::from_le_bytes([encoded[8], encoded[9]]), 0);
    // Exact byte size: 20 B header + 4 * 24 B descriptors + 2 tokens * 5,632 B/tok.
    let overhead = MONGREL_KV_HEADER_BYTES + 4 * MONGREL_KV_V2_LAYER_DESC_BYTES;
    assert_eq!(encoded.len(), overhead + (n_tokens as usize) * 5_632);

    // Check first layer descriptor uses v2 quant ID (3 = int4_g32), group_size=32, reserved=0,0.
    assert_eq!(encoded[MONGREL_KV_HEADER_BYTES + 4], 3);
    assert_eq!(encoded[MONGREL_KV_HEADER_BYTES + 5], 32);
    assert_eq!(encoded[MONGREL_KV_HEADER_BYTES + 6], 0);
    assert_eq!(encoded[MONGREL_KV_HEADER_BYTES + 7], 0);

    // Auto-dispatching decode round-trips bit-identically and dequant respects per-layer quant.
    let decoded = decode_mongrel_kv_blob(&encoded).unwrap();
    assert!(decoded.is_mixed_v2);
    assert_eq!(decoded, page);
    for (l_blob, (lid, lq, ek, ev)) in decoded.layers.iter().zip(expected_f32.iter()) {
        assert_eq!(l_blob.layer_id, *lid);
        assert_eq!(l_blob.quant, Some(*lq));
        let (dk, dv) =
            dequantize_mongrel_kv_layer_to_f32(l_blob, KvQuantKind::Bf16, decoded.n_tokens, 2)
                .unwrap();
        assert_eq!(&dk, ek);
        assert_eq!(&dv, ev);
    }

    // Fail-closed negative checks: layer_quant_id=0, non-zero reserved, bad header quant_id,
    // wrong group_size, trailing byte, truncation.
    let mut bad_q0 = encoded.clone();
    bad_q0[MONGREL_KV_HEADER_BYTES + 4] = 0; // v2 forbids 0
    assert!(decode_mongrel_kv_blob(&bad_q0).is_err());

    let mut bad_res = encoded.clone();
    bad_res[MONGREL_KV_HEADER_BYTES + 6] = 1;
    assert!(decode_mongrel_kv_blob(&bad_res).is_err());

    let mut bad_hdr_q = encoded.clone();
    bad_hdr_q[7] = 1;
    assert!(decode_mongrel_kv_blob(&bad_hdr_q).is_err());

    let mut bad_gs = encoded.clone();
    bad_gs[MONGREL_KV_HEADER_BYTES + 5] = 0; // int4_g32 requires 32
    assert!(decode_mongrel_kv_blob(&bad_gs).is_err());

    let mut trailing = encoded.clone();
    trailing.push(0);
    assert!(decode_mongrel_kv_blob(&trailing).is_err());
    assert!(decode_mongrel_kv_blob(&encoded[..encoded.len() - 1]).is_err());

    // Manifest cross-check requires quantization="mixed_v2" and dtype="mixed_v2".
    let raw = b"mongrelkv v2 mixed page body".to_vec();
    let mut manifest = MemoryPageManifest {
        memory_id: 22,
        revision_id: 1,
        parent_id: None,
        lineage_id: 22,
        principal_scope: (1, 1),
        policy_generation: 1,
        transaction_generation: 1,
        valid_from_ts: 1,
        valid_to_ts: i64::MAX,
        content_hash: sha256_bytes_hex(&raw),
        source_byte_ranges: vec![(0, raw.len())],
        tokenizer_fingerprint: "tok".into(),
        token_ids: vec![1, 2],
        byte_token_map: vec![],
        embedder_fingerprint: "emb".into(),
        representation_kind: "mongrel_kv".into(),
        model_fingerprint: "bolt".into(),
        adapter_fingerprint: None,
        layer_set: scope.layer_ids().to_vec(),
        shape: vec![4, n_tokens as usize, 2],
        dtype: "mixed_v2".into(),
        quantization: "mixed_v2".into(),
        position_contract: "abs_rope_sw512".into(),
        payload_reference: "p_mongrel_kv_v2".into(),
        checksum: combined_checksum(&raw, Some(&encoded)),
        manifest_hmac_hex: None,
        ..Default::default()
    };
    let checked = verify_manifest_and_mongrel_kv_blob(&manifest, Some(&encoded))
        .unwrap()
        .unwrap();
    assert!(checked.is_mixed_v2);
    assert_eq!(checked.effective_quant_str(), "mixed_v2");

    manifest.quantization = "int4_g32".into();
    assert!(verify_manifest_and_mongrel_kv_blob(&manifest, Some(&encoded)).is_err());
    manifest.quantization = "mixed_v2".into();
    manifest.dtype = "int4".into();
    assert!(verify_manifest_and_mongrel_kv_blob(&manifest, Some(&encoded)).is_err());
    manifest.dtype = "mixed_v2".into();

    // Also verify page store publish + inspect reports mixed_v2 cleanly.
    let dir = tempdir().unwrap();
    let store = MemoryPageStore::open(dir.path()).unwrap();
    store
        .stage_and_publish(
            &manifest,
            &PagePayload {
                raw_bytes: raw,
                latent_blob: Some(encoded),
            },
        )
        .unwrap();
    let report = store.inspect_all_pages().unwrap();
    assert_eq!(report.valid_pages, 1);
    assert_eq!(report.invalid_pages, 0);
    assert_eq!(
        report.pages[0].mongrel_kv_quant.as_deref(),
        Some("mixed_v2")
    );

    // CLI --bench-mongrelkv-arm supports fa_5_11_17_23 l23q8_restq4 (~5,632 B/tok).
    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    let bench = Command::new(bin)
        .args([
            "--bench-mongrelkv-arm",
            "fa_5_11_17_23",
            "l23q8_restq4",
            "64",
        ])
        .output()
        .unwrap();
    assert!(
        bench.status.success(),
        "bench-mongrelkv-arm failed: {}",
        String::from_utf8_lossy(&bench.stderr)
    );
    let bj: serde_json::Value = serde_json::from_slice(&bench.stdout).unwrap();
    assert_eq!(bj["mongrel_kv_version"], 2);
    assert_eq!(bj["quant"], "l23q8_restq4");
    assert_eq!(bj["rope_checksum_finite"], true);
    let bpt = bj["bytes_per_token"].as_f64().unwrap();
    assert!(
        (bpt - 5_632.0).abs() < 4.0,
        "expected ~5632 B/tok, got {bpt}"
    );
}

#[test]
fn p43_prefix_kv_cache_index_persistence_invalidation_and_working_set() {
    use mindfall::memory_page::{
        KvQuantKind, MongrelKvPrefixKeyInput, PrefixKvCacheIndex, PREFIX_KV_INDEX_FILENAME,
    };
    use mindfall::working_set::{WorkingSetBudget, WorkingSetController};
    use std::process::Command;

    let dir = tempdir().unwrap();
    let store = MemoryPageStore::open(dir.path()).unwrap();
    let mut ws = WorkingSetController::new(WorkingSetBudget {
        max_bytes: 1_000,
        max_entries: 4,
    });
    let mut idx = PrefixKvCacheIndex::new();

    let key_a = MongrelKvPrefixKeyInput {
        tenant_id: 1,
        repo_id: 10,
        snapshot_epoch: 1,
        policy_generation: 2,
        ordered_revisions: vec![(101, 1, "h1".into()), (102, 3, "h2".into())],
        tokenizer_fingerprint: "tok-v1".into(),
        model_fingerprint: "bolt-e4b".into(),
        adapter_fingerprint: None,
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int8Group32,
        position_contract: "abs_rope_sw512".into(),
        format_version: None,
        layer_quants: None,
        system_prompt_sha256: None,
    };
    let mut key_b = key_a.clone();
    key_b.repo_id = 20;
    key_b.policy_generation = 5;
    key_b.ordered_revisions = vec![(201, 1, "hb".into())];
    let mut key_c = key_a.clone();
    key_c.tenant_id = 2;
    key_c.ordered_revisions = vec![(101, 1, "h1".into())];

    // Path-traversal page_ref rejected without mutating index or working set.
    assert!(idx
        .insert(&key_a, "../bad", 400, 32, Some(&mut ws))
        .is_err());
    assert!(idx.is_empty());
    assert!(ws.is_empty());

    let hex_a = idx
        .insert(&key_a, "page_a", 400, 32, Some(&mut ws))
        .unwrap();
    let hex_b = idx
        .insert(&key_b, "page_b", 400, 32, Some(&mut ws))
        .unwrap();
    assert_eq!(ws.used_bytes(), 800);

    // Exact hit & miss counters.
    assert_eq!(
        idx.lookup(&key_a, Some(&mut ws)).unwrap().as_deref(),
        Some("page_a")
    );
    assert_eq!(idx.lookup(&key_c, Some(&mut ws)).unwrap(), None);
    assert_eq!(idx.stats().hits, 1);
    assert_eq!(idx.stats().misses, 1);

    // Persist and reload atomically under MemoryPageStore lockfile.
    let saved_path = idx.save_to_store(&store).unwrap();
    assert_eq!(
        saved_path.file_name().and_then(|n| n.to_str()),
        Some(PREFIX_KV_INDEX_FILENAME)
    );
    let mut reloaded = PrefixKvCacheIndex::load_from_store(&store).unwrap();
    assert_eq!(reloaded.len(), 2);
    assert_eq!(reloaded.stats().hits, 1);
    assert_eq!(reloaded.stats().misses, 1);
    assert_eq!(
        reloaded.lookup_by_key(&hex_a, None).as_deref(),
        Some("page_a")
    );

    // MemoryPageStore::inspect_all_pages ignores index file cleanly.
    let insp = store.inspect_all_pages().unwrap();
    assert!(insp.orphan_files.is_empty());

    // Evicting page_b from working set by inserting page_c (400 B, budget 1000 B)
    // causes lookup_by_key(hex_b, Some(&mut ws)) to miss and prune the stale index entry.
    // Touch key_a so key_b is colder and gets evicted first.
    assert_eq!(
        idx.lookup(&key_a, Some(&mut ws)).unwrap().as_deref(),
        Some("page_a")
    );
    let _hex_c = idx
        .insert(&key_c, "page_c", 400, 32, Some(&mut ws))
        .unwrap();
    assert_eq!(idx.lookup_by_key(&hex_b, Some(&mut ws)), None);

    // Instant invalidation by memory_revision, policy_generation, and repo_id.
    assert_eq!(reloaded.invalidate_memory_revision(1, 102, Some(99)), 0);
    assert_eq!(reloaded.invalidate_memory_revision(1, 102, Some(3)), 1);
    assert_eq!(reloaded.lookup_by_key(&hex_a, None), None);
    assert_eq!(reloaded.invalidate_policy_below(1, 4), 0);
    assert_eq!(reloaded.invalidate_policy_below(1, 6), 1);
    assert_eq!(reloaded.lookup_by_key(&hex_b, None), None);
    assert_eq!(reloaded.stats().invalidations, 2);

    reloaded.insert(&key_a, "page_a2", 100, 8, None).unwrap();
    assert_eq!(reloaded.invalidate_repo(1, 10), 1);
    assert!(reloaded.is_empty());

    // Fail-closed validation for tenant_id <= 0 (no silent clamping to 0).
    let mut bad_tenant = key_a.clone();
    bad_tenant.tenant_id = 0;
    assert!(bad_tenant.compute_hex().is_err());
    assert!(idx
        .insert(&bad_tenant, "page_bad", 100, 8, Some(&mut ws))
        .is_err());
    bad_tenant.tenant_id = -5;
    assert!(bad_tenant.compute_hex().is_err());
    assert!(idx.invalidate_tenant(-5, Some(&mut ws)).is_err());
    assert!(idx
        .invalidate_repo_with_working_set(0, 10, Some(&mut ws))
        .is_err());
    assert!(idx
        .invalidate_memory_revision_with_working_set(-1, 101, None, Some(&mut ws))
        .is_err());
    assert!(idx
        .invalidate_policy_below_with_working_set(0, 2, Some(&mut ws))
        .is_err());

    // Eager WorkingSetController eviction on invalidation (plus atomic pinned refusal).
    let mut ws2 = WorkingSetController::new(WorkingSetBudget {
        max_bytes: 2_000,
        max_entries: 8,
    });
    let mut idx2 = PrefixKvCacheIndex::new();
    let ha = idx2.insert(&key_a, "pa", 300, 16, Some(&mut ws2)).unwrap();
    let hb = idx2.insert(&key_b, "pb", 300, 16, Some(&mut ws2)).unwrap();
    let hc = idx2.insert(&key_c, "pc", 300, 16, Some(&mut ws2)).unwrap();
    assert_eq!(ws2.used_bytes(), 900);
    assert_eq!(ws2.len(), 3);

    let ws_key_a = PrefixKvCacheIndex::ws_cache_key(key_a.tenant_id, key_a.repo_id, &ha);
    let ws_key_b = PrefixKvCacheIndex::ws_cache_key(key_b.tenant_id, key_b.repo_id, &hb);
    let ws_key_c = PrefixKvCacheIndex::ws_cache_key(key_c.tenant_id, key_c.repo_id, &hc);

    // Pinned entry blocks invalidation atomically (neither index nor working set mutates).
    ws2.pin(&ws_key_a).unwrap();
    assert!(idx2
        .invalidate_repo_with_working_set(1, 10, Some(&mut ws2))
        .is_err());
    assert!(idx2.get_entry(&ha).is_some());
    assert!(ws2.get(&ws_key_a).is_some());
    ws2.unpin(&ws_key_a).unwrap();

    // Unpinned invalidations eagerly free bytes & entries in WorkingSetController.
    assert_eq!(
        idx2.invalidate_memory_revision_with_working_set(1, 102, Some(3), Some(&mut ws2))
            .unwrap(),
        1
    );
    assert!(ws2.get(&ws_key_a).is_none());
    assert_eq!(ws2.used_bytes(), 600);

    assert_eq!(
        idx2.invalidate_policy_below_with_working_set(1, 6, Some(&mut ws2))
            .unwrap(),
        1
    );
    assert!(ws2.get(&ws_key_b).is_none());
    assert_eq!(ws2.used_bytes(), 300);

    assert_eq!(
        idx2.invalidate_repo_with_working_set(2, 10, Some(&mut ws2))
            .unwrap(),
        1
    );
    assert!(ws2.get(&ws_key_c).is_none());
    assert_eq!(ws2.used_bytes(), 0);
    assert!(ws2.is_empty());

    // CLI rejects --strict-write-intent when combined with --mcp.
    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    let bad_cli = Command::new(bin)
        .args([
            "--db",
            dir.path().to_str().unwrap(),
            "--allow-hash-embedder",
            "--mcp",
            "--strict-write-intent",
        ])
        .output()
        .unwrap();
    assert!(!bad_cli.status.success());
    assert!(String::from_utf8_lossy(&bad_cli.stderr).contains("strict-write-intent"));
}

#[test]
fn p45_partial_rope_delta_table_mixed_v2_session_zero_rebase_and_cli() {
    use mindfall::kv_economics::PartialRopeDeltaTable;
    use mindfall::memory_page::{
        encode_mongrel_kv_blob_v2, plan_authorized_kv_injection_any, quantize_tensor_to_mongrel_kv,
        ExpectedPageQuant, KvQuantKind, MongrelKvLayerBlob, MongrelKvPageBlob,
        MongrelKvPageSession,
    };
    use mindfall::working_set::{WorkingSetBudget, WorkingSetController};
    use std::process::Command;

    // 1. Precomputed PartialRopeDeltaTable matches rebase_partial_rope_key bit-for-bit & inverts.
    let head_dim = 512usize;
    let rope_dim = 128usize;
    let n_vecs = 6usize;
    let mut keys: Vec<f32> = (0..(n_vecs * head_dim))
        .map(|i| ((i as f32) * 0.031).sin() * 0.8)
        .collect();
    let orig = keys.clone();
    let ref_first =
        rebase_partial_rope_key(&orig[..head_dim], 0, 64, rope_dim, 1_000_000.0).unwrap();
    let fwd = PartialRopeDeltaTable::new(64, head_dim, rope_dim, 1_000_000.0).unwrap();
    fwd.apply_batch_in_place(&mut keys, head_dim).unwrap();
    assert_eq!(&keys[..head_dim], ref_first.as_slice());
    // Unrotated proportional slices [64..256) and [320..512) preserved bit-for-bit.
    let half = head_dim / 2;
    let pairs = rope_dim / 2;
    assert_eq!(&keys[pairs..half], &orig[pairs..half]);
    assert_eq!(&keys[half + pairs..head_dim], &orig[half + pairs..head_dim]);
    let inv = PartialRopeDeltaTable::new(-64, head_dim, rope_dim, 1_000_000.0).unwrap();
    inv.apply_batch_in_place(&mut keys, head_dim).unwrap();
    let max_rt = keys
        .iter()
        .zip(orig.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_rt < 1e-5, "RoPE roundtrip max_rt={max_rt}");

    // 2. plan_authorized_kv_injection_any + MongrelKvPageSession zero-rebase exact-prefix hit.
    let scope = MongrelKvScope::Fa5To23GlobalOnly;
    let n_tokens = 2u32;
    let mut layers = Vec::new();
    for &lid in scope.layer_ids() {
        let lq = if lid == 23 {
            KvQuantKind::Int8Group32
        } else {
            KvQuantKind::Int4Group32
        };
        let n_el = (n_tokens as usize) * 2 * 512;
        let k_src: Vec<f32> = (0..n_el)
            .map(|i| ((i as f32) * 0.011).sin() * 0.5)
            .collect();
        let v_src: Vec<f32> = (0..n_el)
            .map(|i| ((i as f32) * 0.013).cos() * 0.5)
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
    let lat = encode_mongrel_kv_blob_v2(&MongrelKvPageBlob {
        scope,
        quant: KvQuantKind::Bf16,
        group_size: 0,
        n_tokens,
        n_kv_heads: 2,
        is_mixed_v2: true,
        layers,
    })
    .unwrap();
    let dir = tempdir().unwrap();
    let store = MemoryPageStore::open(dir.path()).unwrap();
    let raw = b"mixed v2 session body".to_vec();
    let manifest = MemoryPageManifest {
        memory_id: 77,
        revision_id: 3,
        parent_id: None,
        lineage_id: 77,
        principal_scope: (1, 1),
        policy_generation: 2,
        transaction_generation: 1,
        valid_from_ts: 10,
        valid_to_ts: i64::MAX,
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
        shape: vec![4, n_tokens as usize, 2],
        dtype: "mixed_v2".into(),
        quantization: "mixed_v2".into(),
        position_contract: "abs_rope_sw512".into(),
        payload_reference: "p_sess_v2".into(),
        checksum: combined_checksum(&raw, Some(&lat)),
        manifest_hmac_hex: None,
        ..Default::default()
    };
    store
        .stage_and_publish(
            &manifest,
            &PagePayload {
                raw_bytes: raw,
                latent_blob: Some(lat.clone()),
            },
        )
        .unwrap();

    let mut ws = WorkingSetController::new(WorkingSetBudget {
        max_bytes: 1024 * 1024,
        max_entries: 16,
    });
    let plan = plan_authorized_kv_injection_any(
        &store,
        &mut ws,
        &["p_sess_v2".to_string()],
        1,
        1,
        9,
        2,
        100,
        "tok-s",
        "bolt-s",
        None,
        scope,
        ExpectedPageQuant::MixedV2,
        4,
        8,
    )
    .unwrap();
    assert_eq!(plan.slots.len(), 1);
    assert_eq!(plan.total_blob_bytes, lat.len());
    // Reject mixed v2 page when uniform v1 is requested.
    assert!(plan_authorized_kv_injection_any(
        &store,
        &mut ws,
        &["p_sess_v2".to_string()],
        1,
        1,
        9,
        2,
        100,
        "tok-s",
        "bolt-s",
        None,
        scope,
        ExpectedPageQuant::UniformV1(KvQuantKind::Int4Group32),
        4,
        8,
    )
    .is_err());

    let mut session = MongrelKvPageSession::new(
        WorkingSetBudget {
            max_bytes: 1024 * 1024,
            max_entries: 16,
        },
        128,
        1_000_000.0,
    );
    let cold = session
        .prepare_page(
            &store,
            "p_sess_v2",
            1,
            1,
            9,
            2,
            100,
            "tok-s",
            "bolt-s",
            None,
            scope,
            ExpectedPageQuant::MixedV2,
            0,
            64,
        )
        .unwrap();
    assert!(!cold.cache_hit);
    assert!(cold.rebased);
    assert_eq!(cold.quant_label, "mixed_v2");
    // Exactly 1 resident entry (no double-counting inside WorkingSetController).
    assert_eq!(session.working_set.len(), 1);
    assert_eq!(session.working_set.used_bytes(), lat.len());

    let warm = session
        .prepare_page(
            &store,
            "p_sess_v2",
            1,
            1,
            9,
            2,
            100,
            "tok-s",
            "bolt-s",
            None,
            scope,
            ExpectedPageQuant::MixedV2,
            0,
            64,
        )
        .unwrap();
    assert!(warm.cache_hit);
    assert!(!warm.rebased);
    assert_eq!(warm.rope_rebase_ms, 0.0);
    // P1-01: Warm cache hit returns EXACT rebased tensors identical to cold (mixed v2),
    // sharing the same Arc allocation without deep cloning.
    assert!(std::sync::Arc::ptr_eq(
        &warm.layers_k_f32,
        &cold.layers_k_f32
    ));
    assert!(std::sync::Arc::ptr_eq(
        &warm.layers_v_f32,
        &cold.layers_v_f32
    ));
    assert_eq!(warm.layers_k_f32, cold.layers_k_f32);
    assert_eq!(warm.layers_v_f32, cold.layers_v_f32);
    assert_eq!(session.prefix_index.stats().hits, 1);

    // Different target position offset triggers rebase again and yields distinct rotated keys.
    let moved = session
        .prepare_page(
            &store,
            "p_sess_v2",
            1,
            1,
            9,
            2,
            100,
            "tok-s",
            "bolt-s",
            None,
            scope,
            ExpectedPageQuant::MixedV2,
            0,
            128,
        )
        .unwrap();
    assert!(!moved.cache_hit);
    assert!(moved.rebased);
    assert_ne!(moved.layers_k_f32, cold.layers_k_f32);

    // P1-01 (v1): Cold == warm exact rebased tensor equality on uniform v1 page too.
    let mut v1_layers = Vec::new();
    for &lid in scope.layer_ids() {
        let n_el = (n_tokens as usize) * 2 * 512;
        let k_src: Vec<f32> = (0..n_el)
            .map(|i| ((i as f32) * 0.019).sin() * 0.5)
            .collect();
        let v_src: Vec<f32> = (0..n_el)
            .map(|i| ((i as f32) * 0.023).cos() * 0.5)
            .collect();
        let (k_data, k_scales_f16) =
            quantize_tensor_to_mongrel_kv(&k_src, KvQuantKind::Int8Group32).unwrap();
        let (v_data, v_scales_f16) =
            quantize_tensor_to_mongrel_kv(&v_src, KvQuantKind::Int8Group32).unwrap();
        v1_layers.push(MongrelKvLayerBlob {
            layer_id: lid,
            head_dim: 512,
            is_global: true,
            quant: None,
            k_data,
            v_data,
            k_scales_f16,
            v_scales_f16,
        });
    }
    let v1_lat = mindfall::memory_page::encode_mongrel_kv_blob(&MongrelKvPageBlob {
        scope,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens,
        n_kv_heads: 2,
        is_mixed_v2: false,
        layers: v1_layers,
    })
    .unwrap();
    let v1_raw = b"v1 session body".to_vec();
    let mut v1_man = manifest.clone();
    v1_man.memory_id = 78;
    v1_man.content_hash = sha256_bytes_hex(&v1_raw);
    v1_man.dtype = "int8".into();
    v1_man.quantization = "int8_g32".into();
    v1_man.payload_reference = "p_sess_v1".into();
    v1_man.checksum = combined_checksum(&v1_raw, Some(&v1_lat));
    let v1_dir = tempdir().unwrap();
    let v1_store = MemoryPageStore::open(v1_dir.path()).unwrap();
    v1_store
        .stage_and_publish(
            &v1_man,
            &PagePayload {
                raw_bytes: v1_raw,
                latent_blob: Some(v1_lat.clone()),
            },
        )
        .unwrap();
    let mut v1_sess = MongrelKvPageSession::new(
        WorkingSetBudget {
            max_bytes: 2 * 1024 * 1024,
            max_entries: 16,
        },
        128,
        1_000_000.0,
    );
    let v1_cold = v1_sess
        .prepare_page(
            &v1_store,
            "p_sess_v1",
            1,
            1,
            9,
            2,
            100,
            "tok-s",
            "bolt-s",
            None,
            scope,
            ExpectedPageQuant::UniformV1(KvQuantKind::Int8Group32),
            0,
            64,
        )
        .unwrap();
    let v1_warm = v1_sess
        .prepare_page(
            &v1_store,
            "p_sess_v1",
            1,
            1,
            9,
            2,
            100,
            "tok-s",
            "bolt-s",
            None,
            scope,
            ExpectedPageQuant::UniformV1(KvQuantKind::Int8Group32),
            0,
            64,
        )
        .unwrap();
    assert!(!v1_cold.cache_hit && v1_cold.rebased);
    assert!(v1_warm.cache_hit && !v1_warm.rebased && v1_warm.rope_rebase_ms == 0.0);
    assert_eq!(v1_warm.layers_k_f32, v1_cold.layers_k_f32);
    assert_eq!(v1_warm.layers_v_f32, v1_cold.layers_v_f32);

    // P1-03: Manifest authorization rejects BEFORE reading missing `.raw`/`.lat` payload files.
    let auth_dir = tempdir().unwrap();
    let auth_store = MemoryPageStore::open(auth_dir.path()).unwrap();
    let mut auth_only_man = manifest.clone();
    auth_only_man.payload_reference = "p_manifest_only".into();
    std::fs::write(
        auth_dir.path().join("p_manifest_only.manifest.json"),
        serde_json::to_vec_pretty(&auth_only_man).unwrap(),
    )
    .unwrap();
    let auth_err = session
        .prepare_page(
            &auth_store,
            "p_manifest_only",
            2, // wrong tenant
            1,
            9,
            2,
            100,
            "tok-s",
            "bolt-s",
            None,
            scope,
            ExpectedPageQuant::MixedV2,
            0,
            64,
        )
        .unwrap_err();
    assert!(
        matches!(auth_err, mindfall::MindfallError::Authorization(_)),
        "expected Authorization error before reading payload bytes, got {auth_err:?}"
    );

    // P2-01: Atomic staging in plan_authorized_kv_injection_any rejects self-eviction (max_entries=1).
    let mut tiny_ws = WorkingSetController::new(WorkingSetBudget {
        max_bytes: 1024 * 1024,
        max_entries: 1,
    });
    let mut p2_man = manifest.clone();
    p2_man.memory_id = 79;
    p2_man.payload_reference = "p_sess_v2_b".into();
    let p2_raw = b"mixed v2 session body".to_vec();
    store
        .stage_and_publish(
            &p2_man,
            &PagePayload {
                raw_bytes: p2_raw,
                latent_blob: Some(lat.clone()),
            },
        )
        .unwrap();
    assert!(plan_authorized_kv_injection_any(
        &store,
        &mut tiny_ws,
        &["p_sess_v2".to_string(), "p_sess_v2_b".to_string()],
        1,
        1,
        9,
        2,
        100,
        "tok-s",
        "bolt-s",
        None,
        scope,
        ExpectedPageQuant::MixedV2,
        4,
        8,
    )
    .is_err());
    assert!(
        tiny_ws.is_empty(),
        "failed multi-page plan must leave working_set untouched"
    );

    // NEW P2-01: max_entries=2 + 1 unrelated hot entry + 2 requested pages must evict the
    // unrelated hot entry (via temporary staging pins), keep both requested pages, and leave them unpinned.
    let mut two_ws = WorkingSetController::new(WorkingSetBudget {
        max_bytes: 1024 * 1024,
        max_entries: 2,
    });
    two_ws.admit("unrelated_hot", 10, 1, 999, false).unwrap();
    plan_authorized_kv_injection_any(
        &store,
        &mut two_ws,
        &["p_sess_v2".to_string(), "p_sess_v2_b".to_string()],
        1,
        1,
        9,
        2,
        100,
        "tok-s",
        "bolt-s",
        None,
        scope,
        ExpectedPageQuant::MixedV2,
        4,
        8,
    )
    .unwrap();
    assert!(two_ws.get("unrelated_hot").is_none());
    let e1 = two_ws.get("mongrelkv:1:1:p_sess_v2:3").unwrap();
    let e2 = two_ws.get("mongrelkv:1:1:p_sess_v2_b:3").unwrap();
    assert_eq!(e1.pin_count, 0);
    assert_eq!(e2.pin_count, 0);

    // NEW P1-01 & P1-02: Decoded cache keeps <= 1 entry per prefix_key, enforces byte cap,
    // and never serves stale tensors from page A when page B shares prefix_key with different payload/checksum.
    let r12b_dir = tempdir().unwrap();
    let r12b_store = MemoryPageStore::open(r12b_dir.path()).unwrap();
    let mut b_layers = Vec::new();
    for &lid in scope.layer_ids() {
        let lq = if lid == 23 {
            KvQuantKind::Int8Group32
        } else {
            KvQuantKind::Int4Group32
        };
        let n_el = (n_tokens as usize) * 2 * 512;
        let k_src: Vec<f32> = (0..n_el)
            .map(|i| ((i as f32) * 0.041).cos() * 0.7)
            .collect();
        let v_src: Vec<f32> = (0..n_el)
            .map(|i| ((i as f32) * 0.037).sin() * 0.7)
            .collect();
        let (k_data, k_scales_f16) = quantize_tensor_to_mongrel_kv(&k_src, lq).unwrap();
        let (v_data, v_scales_f16) = quantize_tensor_to_mongrel_kv(&v_src, lq).unwrap();
        b_layers.push(MongrelKvLayerBlob {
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
    let b_lat = encode_mongrel_kv_blob_v2(&MongrelKvPageBlob {
        scope,
        quant: KvQuantKind::Bf16,
        group_size: 0,
        n_tokens,
        n_kv_heads: 2,
        is_mixed_v2: true,
        layers: b_layers,
    })
    .unwrap();
    assert_ne!(b_lat, lat);
    let same_raw = b"mixed v2 session body".to_vec();
    let mut man_b = manifest.clone();
    man_b.payload_reference = "p_sess_v2_alt".into();
    man_b.checksum = combined_checksum(&same_raw, Some(&b_lat));
    r12b_store
        .stage_and_publish(
            &manifest,
            &PagePayload {
                raw_bytes: same_raw.clone(),
                latent_blob: Some(lat.clone()),
            },
        )
        .unwrap();
    r12b_store
        .stage_and_publish(
            &man_b,
            &PagePayload {
                raw_bytes: same_raw,
                latent_blob: Some(b_lat),
            },
        )
        .unwrap();

    let mut r12b_sess = MongrelKvPageSession::new(
        WorkingSetBudget {
            max_bytes: 4 * 1024 * 1024,
            max_entries: 16,
        },
        128,
        1_000_000.0,
    );
    let a_64 = r12b_sess
        .prepare_page(
            &r12b_store,
            "p_sess_v2",
            1,
            1,
            9,
            2,
            100,
            "tok-s",
            "bolt-s",
            None,
            scope,
            ExpectedPageQuant::MixedV2,
            0,
            64,
        )
        .unwrap();
    assert_eq!(r12b_sess.decoded_cache_len(), 1);
    let b_128 = r12b_sess
        .prepare_page(
            &r12b_store,
            "p_sess_v2_alt",
            1,
            1,
            9,
            2,
            100,
            "tok-s",
            "bolt-s",
            None,
            scope,
            ExpectedPageQuant::MixedV2,
            0,
            128,
        )
        .unwrap();
    assert!(!b_128.cache_hit);
    assert_eq!(r12b_sess.decoded_cache_len(), 1);
    let b_64 = r12b_sess
        .prepare_page(
            &r12b_store,
            "p_sess_v2_alt",
            1,
            1,
            9,
            2,
            100,
            "tok-s",
            "bolt-s",
            None,
            scope,
            ExpectedPageQuant::MixedV2,
            0,
            64,
        )
        .unwrap();
    assert!(!b_64.cache_hit);
    assert_ne!(b_64.layers_k_f32, a_64.layers_k_f32);
    assert_ne!(b_64.layers_v_f32, a_64.layers_v_f32);
    assert_eq!(r12b_sess.decoded_cache_len(), 1);
    // Lowering decoded cap to 0 evicts everything cleanly.
    r12b_sess.set_max_decoded_cache_bytes(0);
    assert_eq!(r12b_sess.decoded_cache_len(), 0);
    assert_eq!(r12b_sess.decoded_cache_bytes(), 0);

    // Round-12C NEW P2-02: Preparing tenant 2/repo 2 must NOT prune resident tenant 1/repo 1 decoded entry.
    let mut t2_man = manifest.clone();
    t2_man.memory_id = 88;
    t2_man.principal_scope = (2, 2);
    t2_man.payload_reference = "p_sess_t2".into();
    r12b_store
        .stage_and_publish(
            &t2_man,
            &PagePayload {
                raw_bytes: b"mixed v2 session body".to_vec(),
                latent_blob: Some(lat.clone()),
            },
        )
        .unwrap();
    let mut xscope_sess = MongrelKvPageSession::new(
        WorkingSetBudget {
            max_bytes: 4 * 1024 * 1024,
            max_entries: 16,
        },
        128,
        1_000_000.0,
    );
    let _t1_cold = xscope_sess
        .prepare_page(
            &r12b_store,
            "p_sess_v2",
            1,
            1,
            9,
            2,
            100,
            "tok-s",
            "bolt-s",
            None,
            scope,
            ExpectedPageQuant::MixedV2,
            0,
            64,
        )
        .unwrap();
    let _t2_cold = xscope_sess
        .prepare_page(
            &r12b_store,
            "p_sess_t2",
            2,
            2,
            9,
            2,
            100,
            "tok-s",
            "bolt-s",
            None,
            scope,
            ExpectedPageQuant::MixedV2,
            0,
            64,
        )
        .unwrap();
    assert_eq!(xscope_sess.decoded_cache_len(), 2);
    let t1_warm = xscope_sess
        .prepare_page(
            &r12b_store,
            "p_sess_v2",
            1,
            1,
            9,
            2,
            100,
            "tok-s",
            "bolt-s",
            None,
            scope,
            ExpectedPageQuant::MixedV2,
            0,
            64,
        )
        .unwrap();
    assert!(t1_warm.cache_hit);
    assert_eq!(xscope_sess.decoded_cache_len(), 2);

    // P2-02: Mixed v2 prefix key never collides with uniform v1 `"abs|mixed_v2"`, and differs across per-layer maps.
    let v1_spoof = mindfall::memory_page::MongrelKvPrefixKeyInput {
        tenant_id: 1,
        repo_id: 1,
        snapshot_epoch: 1,
        policy_generation: 1,
        ordered_revisions: vec![(1, 1, "h".into())],
        tokenizer_fingerprint: "tok".into(),
        model_fingerprint: "mod".into(),
        adapter_fingerprint: None,
        scope,
        quant: KvQuantKind::Bf16,
        position_contract: "abs|mixed_v2".into(),
        format_version: None,
        layer_quants: None,
        system_prompt_sha256: None,
    };
    let v2_real = mindfall::memory_page::MongrelKvPrefixKeyInput {
        position_contract: "abs".into(),
        format_version: Some(mindfall::memory_page::MONGREL_KV_VERSION_V2),
        layer_quants: Some(vec![
            (5, KvQuantKind::Int4Group32),
            (11, KvQuantKind::Int4Group32),
            (17, KvQuantKind::Int4Group32),
            (23, KvQuantKind::Int8Group32),
        ]),
        ..v1_spoof.clone()
    };
    let v2_alt = mindfall::memory_page::MongrelKvPrefixKeyInput {
        layer_quants: Some(vec![
            (5, KvQuantKind::Int4Group32),
            (11, KvQuantKind::Int4Group32),
            (17, KvQuantKind::Int8Group32),
            (23, KvQuantKind::Int8Group32),
        ]),
        ..v2_real.clone()
    };
    assert_ne!(
        v1_spoof.compute_hex().unwrap(),
        v2_real.compute_hex().unwrap()
    );
    assert_ne!(
        v2_real.compute_hex().unwrap(),
        v2_alt.compute_hex().unwrap()
    );

    // P2-02: Inconsistent OR empty position_contract across multi-page plan fails closed.
    let mut bad_pc_man = manifest.clone();
    bad_pc_man.memory_id = 80;
    bad_pc_man.payload_reference = "p_sess_v2_badpc".into();
    bad_pc_man.position_contract = "different_rope".into();
    let mut empty_pc_man = manifest.clone();
    empty_pc_man.memory_id = 81;
    empty_pc_man.payload_reference = "p_sess_v2_emptypc".into();
    empty_pc_man.position_contract = String::new();
    let bad_pc_dir = tempdir().unwrap();
    let bad_pc_store = MemoryPageStore::open(bad_pc_dir.path()).unwrap();
    bad_pc_store
        .stage_and_publish(
            &manifest,
            &PagePayload {
                raw_bytes: b"mixed v2 session body".to_vec(),
                latent_blob: Some(lat.clone()),
            },
        )
        .unwrap();
    bad_pc_store
        .stage_and_publish(
            &bad_pc_man,
            &PagePayload {
                raw_bytes: b"mixed v2 session body".to_vec(),
                latent_blob: Some(lat.clone()),
            },
        )
        .unwrap();
    bad_pc_store
        .stage_and_publish(
            &empty_pc_man,
            &PagePayload {
                raw_bytes: b"mixed v2 session body".to_vec(),
                latent_blob: Some(lat.clone()),
            },
        )
        .unwrap();
    let mut ok_ws = WorkingSetController::new(WorkingSetBudget {
        max_bytes: 1024 * 1024,
        max_entries: 16,
    });
    for pair in [
        ["p_sess_v2", "p_sess_v2_badpc"],
        ["p_sess_v2_emptypc", "p_sess_v2"],
        ["p_sess_v2", "p_sess_v2_emptypc"],
    ] {
        assert!(plan_authorized_kv_injection_any(
            &bad_pc_store,
            &mut ok_ws,
            &[pair[0].to_string(), pair[1].to_string()],
            1,
            1,
            9,
            2,
            100,
            "tok-s",
            "bolt-s",
            None,
            scope,
            ExpectedPageQuant::MixedV2,
            4,
            8,
        )
        .is_err());
    }

    // Cross-tenant and revoked policy generation fail closed.
    assert!(session
        .prepare_page(
            &store,
            "p_sess_v2",
            2,
            1,
            9,
            2,
            100,
            "tok-s",
            "bolt-s",
            None,
            scope,
            ExpectedPageQuant::MixedV2,
            0,
            64,
        )
        .is_err());
    assert!(session
        .prepare_page(
            &store,
            "p_sess_v2",
            1,
            1,
            9,
            99,
            100,
            "tok-s",
            "bolt-s",
            None,
            scope,
            ExpectedPageQuant::MixedV2,
            0,
            64,
        )
        .is_err());

    // 3. CLI end-to-end smoke: --bench-a2-e2e, --pack-cartridge, --verify-cartridge, --sleep-maintenance, --mcp rejection.
    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    let e2e = Command::new(bin)
        .args(["--bench-a2-e2e", "fa_5_11_17_23", "l23q8_restq4", "64"])
        .output()
        .unwrap();
    assert!(
        e2e.status.success(),
        "bench-a2-e2e failed: {}",
        String::from_utf8_lossy(&e2e.stderr)
    );
    let ej: serde_json::Value = serde_json::from_slice(&e2e.stdout).unwrap();
    assert_eq!(ej["cold_cache_hit"], false);
    assert_eq!(ej["cold_rebased"], true);
    assert_eq!(ej["warm_cache_hit"], true);
    assert_eq!(ej["warm_rebased"], false);
    assert_eq!(ej["warm_rope_rebase_ms"], 0.0);
    assert_eq!(ej["citation_repaired_groups"], 1);
    assert_eq!(ej["working_set_entries"], 1);

    // First-class l23bf16 mixed_v2 preset CLI checks.
    let bm = Command::new(bin)
        .args(["--bench-mongrelkv-arm", "fa_5_11_17_23", "l23bf16", "64"])
        .output()
        .unwrap();
    assert!(
        bm.status.success(),
        "bench-mongrelkv-arm l23bf16 failed: {}",
        String::from_utf8_lossy(&bm.stderr)
    );
    let bmj: serde_json::Value = serde_json::from_slice(&bm.stdout).unwrap();
    assert_eq!(bmj["mongrel_kv_version"], 2);
    assert_eq!(bmj["quant"], "l23bf16");
    assert_eq!(bmj["rope_checksum_finite"], true);

    let e2e_b = Command::new(bin)
        .args(["--bench-a2-e2e", "fa_5_11_17_23", "l23bf16", "64"])
        .output()
        .unwrap();
    assert!(
        e2e_b.status.success(),
        "bench-a2-e2e l23bf16 failed: {}",
        String::from_utf8_lossy(&e2e_b.stderr)
    );
    let ejb: serde_json::Value = serde_json::from_slice(&e2e_b.stdout).unwrap();
    assert_eq!(ejb["mongrel_kv_version"], 2);
    assert_eq!(ejb["quant"], "l23bf16");
    assert_eq!(ejb["warm_cache_hit"], true);
    assert_eq!(ejb["warm_rope_rebase_ms"], 0.0);

    // Unsupported scope string with mixed preset fails closed.
    let bad_l23 = Command::new(bin)
        .args(["--bench-mongrelkv-arm", "donor_22_only", "l23bf16", "64"])
        .output()
        .unwrap();
    assert!(!bad_l23.status.success());

    let cart_path = dir.path().join("hot.cartridge.json");
    let pk = Command::new(bin)
        .args([
            "--pack-cartridge",
            dir.path().to_str().unwrap(),
            cart_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        pk.status.success(),
        "pack-cartridge failed: {}",
        String::from_utf8_lossy(&pk.stderr)
    );
    let vf = Command::new(bin)
        .args(["--verify-cartridge", cart_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        vf.status.success(),
        "verify-cartridge failed: {}",
        String::from_utf8_lossy(&vf.stderr)
    );
    let vj: serde_json::Value = serde_json::from_slice(&vf.stdout).unwrap();
    assert_eq!(vj["ok"], true);
    assert_eq!(vj["entry_count"], 2);
    // P1-02: Without expected CLI flags, verify reports integrity_only and scope_authenticated=false.
    assert_eq!(vj["verification_mode"], "integrity_only");
    assert_eq!(vj["scope_authenticated"], false);

    // P1-02: Full matching independent expectations report integrity_and_expectations_matched
    // and scope_authenticated=false (header provenance unauthenticated in cartridge v1).
    let vf_full = Command::new(bin)
        .args([
            "--verify-cartridge",
            cart_path.to_str().unwrap(),
            "--expected-tenant",
            "1",
            "--expected-repo",
            "1",
            "--expected-min-policy-gen",
            "2",
            "--expected-model-fp",
            "bolt-s",
            "--expected-tokenizer-fp",
            "tok-s",
            "--expected-embedder-fp",
            "emb-s",
        ])
        .output()
        .unwrap();
    assert!(vf_full.status.success());
    let vfj: serde_json::Value = serde_json::from_slice(&vf_full.stdout).unwrap();
    assert_eq!(
        vfj["verification_mode"],
        "integrity_and_expectations_matched"
    );
    assert_eq!(vfj["expectations_matched"], true);
    assert_eq!(vfj["scope_authenticated"], false);

    // P1-02: Mismatched expected tenant fails closed.
    let vf_bad = Command::new(bin)
        .args([
            "--verify-cartridge",
            cart_path.to_str().unwrap(),
            "--expected-tenant",
            "999",
        ])
        .output()
        .unwrap();
    assert!(!vf_bad.status.success());

    // P2-04: Adapter-bound latent page is rejected by --pack-cartridge.
    let adp_dir = tempdir().unwrap();
    let adp_store = MemoryPageStore::open(adp_dir.path()).unwrap();
    let mut adp_man = manifest.clone();
    adp_man.payload_reference = "p_adp".into();
    adp_man.adapter_fingerprint = Some("lora-v41".into());
    adp_store
        .stage_and_publish(
            &adp_man,
            &PagePayload {
                raw_bytes: b"mixed v2 session body".to_vec(),
                latent_blob: Some(lat),
            },
        )
        .unwrap();
    let adp_out = adp_dir.path().join("adp.cartridge.json");
    let adp_pk = Command::new(bin)
        .args([
            "--pack-cartridge",
            adp_dir.path().to_str().unwrap(),
            adp_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!adp_pk.status.success());
    assert!(String::from_utf8_lossy(&adp_pk.stderr).contains("adapter_fingerprint"));

    let sl = Command::new(bin)
        .args(["--sleep-maintenance", dir.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        sl.status.success(),
        "sleep-maintenance failed: {}",
        String::from_utf8_lossy(&sl.stderr)
    );
    let sj: serde_json::Value = serde_json::from_slice(&sl.stdout).unwrap();
    assert_eq!(sj["authoritative_pages"], 2);

    for bad_flag in [
        vec!["--mcp", "--bench-a2-e2e", "fa_5_11_17_23", "int8", "8"],
        vec!["--mcp", "--compile-evidence", "test"],
        vec!["--mcp", "--verify-cartridge", "x"],
        vec!["--mcp", "--sleep-maintenance", "x"],
        vec!["--mcp", "--qualify-a2", "x"],
        vec!["--mcp", "--recall-bridge", "test"],
        vec!["--mcp", "--archive-media", "x"],
        vec!["--mcp", "--query-media", "test"],
        vec!["--mcp", "--route-shards", "x"],
    ] {
        let out = Command::new(bin)
            .args([
                "--db",
                dir.path().to_str().unwrap(),
                "--allow-hash-embedder",
            ])
            .args(&bad_flag)
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "expected --mcp to reject {bad_flag:?}"
        );
    }
}

#[test]
fn p41_p44_recall_bridge_and_route_shards_cli_fail_closed() {
    use mindfall::runtime::HashEmbeddingProvider;
    use mindfall::schema::VALID_OPEN_END;
    use mindfall::store::{MemoryInput, MindfallStore};
    use mindfall::tokenizer::encode_boosted_sparse_terms;
    use std::fs;
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    let dir = tempdir().unwrap();

    // 1. Standalone --recall-bridge refuses nonexistent DB without creating it.
    let missing_db = dir.path().join("missing_bridge_db");
    let miss = Command::new(bin)
        .args([
            "--db",
            missing_db.to_str().unwrap(),
            "--allow-hash-embedder",
            "--recall-bridge",
            "timeout_ms",
        ])
        .output()
        .unwrap();
    assert!(!miss.status.success());
    assert!(!missing_db.exists());

    // 2. Real --recall-bridge query returns scoped hits + snapshot_epoch and never leaks tenant 2.
    let db_dir = dir.path().join("bridge_db");
    let emb = HashEmbeddingProvider::new(64);
    let store = MindfallStore::create(&db_dir, 64).unwrap();
    store
        .check_or_persist_embedder_fingerprint(&emb.fingerprint(), false)
        .unwrap();
    store
        .insert_memory(&MemoryInput {
            id: 1,
            tenant_id: 1,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "code".into(),
            origin_lineage_id: 1,
            symbol_path: "src/cfg.rs::timeout".into(),
            content: "const DEFAULT_TIMEOUT_MS: u64 = 1234;".into(),
            dense_vec: Some(emb.embed_one("DEFAULT_TIMEOUT_MS 1234")),
            sparse_terms: encode_boosted_sparse_terms("DEFAULT_TIMEOUT_MS 1234", 2.5),
            valid_from_ts: 100,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 100,
            superseded_by: None,
            trust_ring: Default::default(),
        })
        .unwrap();
    store
        .insert_memory(&MemoryInput {
            id: 2,
            tenant_id: 2,
            repo_id: 1,
            state: "active".into(),
            memory_kind: "code".into(),
            origin_lineage_id: 2,
            symbol_path: "src/secret.rs::timeout".into(),
            content: "secret tenant two DEFAULT_TIMEOUT_MS 9999".into(),
            dense_vec: Some(emb.embed_one("DEFAULT_TIMEOUT_MS 9999")),
            sparse_terms: encode_boosted_sparse_terms("DEFAULT_TIMEOUT_MS 9999", 2.5),
            valid_from_ts: 100,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 100,
            superseded_by: None,
            trust_ring: Default::default(),
        })
        .unwrap();
    drop(store);

    let ok_rb = Command::new(bin)
        .args([
            "--db",
            db_dir.to_str().unwrap(),
            "--allow-hash-embedder",
            "--tenant",
            "1",
            "--repo",
            "1",
            "--recall-bridge",
            "DEFAULT_TIMEOUT_MS",
            "--top-k",
            "5",
        ])
        .output()
        .unwrap();
    assert!(
        ok_rb.status.success(),
        "recall-bridge failed: {}",
        String::from_utf8_lossy(&ok_rb.stderr)
    );
    let rbj: serde_json::Value = serde_json::from_slice(&ok_rb.stdout).unwrap();
    assert_eq!(rbj["hits"].as_array().unwrap().len(), 1);
    assert_eq!(rbj["hits"][0]["memory_id"], 1);
    assert!(rbj["snapshot_epoch"].as_u64().is_some());

    // 3. --route-shards CLI: authorized routing, tenant mismatch, and negative margin fail-closed.
    let shards_ok = dir.path().join("shards_ok.json");
    fs::write(
        &shards_ok,
        serde_json::to_vec(&serde_json::json!({
            "shards": [
                {
                    "shard_id": "t2_secret",
                    "tenant_id": 2,
                    "repo_id": 1,
                    "min_ts": 0,
                    "max_ts": 1000,
                    "entity_prefix": "src/",
                    "centroid": [1.0, 0.0],
                    "doc_count": 50
                },
                {
                    "shard_id": "t1_main",
                    "tenant_id": 1,
                    "repo_id": 1,
                    "min_ts": 0,
                    "max_ts": 1000,
                    "entity_prefix": "src/",
                    "centroid": [0.9, 0.1],
                    "doc_count": 20
                }
            ],
            "query": {
                "tenant_id": 1,
                "repo_id": 1,
                "as_of_ts": 500,
                "entity_prefix": "src/",
                "query_vec": [1.0, 0.0],
                "max_shards": 1,
                "uncertainty_margin": 0.05
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let rs_ok = Command::new(bin)
        .args([
            "--tenant",
            "1",
            "--repo",
            "1",
            "--route-shards",
            shards_ok.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        rs_ok.status.success(),
        "route-shards failed: {}",
        String::from_utf8_lossy(&rs_ok.stderr)
    );
    let rsj: serde_json::Value = serde_json::from_slice(&rs_ok.stdout).unwrap();
    assert_eq!(rsj["selected_shards"], serde_json::json!(["t1_main"]));
    assert_eq!(rsj["pruned_unauthorized_count"], 1);

    // Cross-tenant CLI flag mismatch fails closed.
    let rs_bad_t = Command::new(bin)
        .args([
            "--tenant",
            "2",
            "--route-shards",
            shards_ok.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!rs_bad_t.status.success());

    // Negative uncertainty_margin fails closed.
    let shards_bad_m = dir.path().join("shards_bad_m.json");
    fs::write(
        &shards_bad_m,
        serde_json::to_vec(&serde_json::json!({
            "shards": [],
            "query": {
                "tenant_id": 1,
                "repo_id": 1,
                "as_of_ts": null,
                "entity_prefix": null,
                "query_vec": [1.0, 0.0],
                "max_shards": 1,
                "uncertainty_margin": -0.1
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let rs_bad_m = Command::new(bin)
        .args([
            "--tenant",
            "1",
            "--route-shards",
            shards_bad_m.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!rs_bad_m.status.success());

    // Round-13 P2-03: Reject --repo-slug unconditionally with --route-shards (even when --db is passed)
    // and reject repo_id <= 0.
    for extra in [
        vec!["--tenant", "1", "--repo-slug", "acme/core"],
        vec![
            "--db",
            db_dir.to_str().unwrap(),
            "--tenant",
            "1",
            "--repo-slug",
            "restricted",
        ],
        vec!["--tenant", "1", "--repo", "0"],
    ] {
        let out = Command::new(bin)
            .args(&extra)
            .args(["--route-shards", shards_ok.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "expected --route-shards rejection for {extra:?}"
        );
    }

    // Round-13 P2-04: Unauthorized shard with mismatched centroid dim is pruned without aborting.
    let shards_unauth_bad = dir.path().join("shards_unauth_bad.json");
    fs::write(
        &shards_unauth_bad,
        serde_json::to_vec(&serde_json::json!({
            "shards": [
                {
                    "shard_id": "t2_malformed_secret",
                    "tenant_id": 2,
                    "repo_id": 1,
                    "min_ts": 0,
                    "max_ts": 1000,
                    "entity_prefix": "src/",
                    "centroid": [1.0, 0.0, 0.0],
                    "doc_count": 5
                },
                {
                    "shard_id": "t1_repo0_bad",
                    "tenant_id": 1,
                    "repo_id": 0,
                    "min_ts": 0,
                    "max_ts": 1000,
                    "entity_prefix": "src/",
                    "centroid": [1.0, 0.0, 0.0],
                    "doc_count": 5
                },
                {
                    "shard_id": "t1_good",
                    "tenant_id": 1,
                    "repo_id": 1,
                    "min_ts": 0,
                    "max_ts": 1000,
                    "entity_prefix": "src/",
                    "centroid": [1.0, 0.0],
                    "doc_count": 10
                }
            ],
            "query": {
                "tenant_id": 1,
                "repo_id": 1,
                "as_of_ts": 500,
                "entity_prefix": "src/",
                "query_vec": [1.0, 0.0],
                "max_shards": 2,
                "uncertainty_margin": 0.05
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let rs_unauth = Command::new(bin)
        .args([
            "--tenant",
            "1",
            "--repo",
            "1",
            "--route-shards",
            shards_unauth_bad.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        rs_unauth.status.success(),
        "unauthorized malformed shard must not abort: {}",
        String::from_utf8_lossy(&rs_unauth.stderr)
    );
    let rsuj: serde_json::Value = serde_json::from_slice(&rs_unauth.stdout).unwrap();
    assert_eq!(rsuj["selected_shards"], serde_json::json!(["t1_good"]));
    assert_eq!(rsuj["pruned_unauthorized_count"], 2);

    // Round-13 P2-05 & P2-06: Contradictory temporal modes and out-of-range top_k fail closed.
    let rb_top51 = Command::new(bin)
        .args([
            "--db",
            db_dir.to_str().unwrap(),
            "--allow-hash-embedder",
            "--recall-bridge",
            "DEFAULT_TIMEOUT_MS",
            "--top-k",
            "51",
        ])
        .output()
        .unwrap();
    assert!(!rb_top51.status.success());

    let store_rb = MindfallStore::open(&db_dir).unwrap();
    for (mode, as_of_ts, top_k) in [
        (mindfall::protocol::QueryMode::Hybrid, Some(100), 5),
        (mindfall::protocol::QueryMode::AsOf, None, 5),
        (mindfall::protocol::QueryMode::Hybrid, None, 0),
        (
            mindfall::protocol::QueryMode::Hybrid,
            None,
            mindfall::recall_bridge::MAX_RECALL_BRIDGE_TOP_K + 1,
        ),
    ] {
        let bad_req = mindfall::recall_bridge::RecallBridgeRequest {
            request_id: "r_bad".into(),
            tenant_id: 1,
            repo_id: 1,
            query: "DEFAULT_TIMEOUT_MS".into(),
            mode,
            top_k,
            as_of_ts,
            already_injected_ids: Vec::new(),
            replica_watermark: None,
        };
        assert!(
            mindfall::recall_bridge::execute_recall_bridge(
                &store_rb,
                Some(std::sync::Arc::new(emb.clone())),
                &bad_req,
                200,
            )
            .is_err(),
            "expected failure for mode={mode:?} as_of_ts={as_of_ts:?} top_k={top_k}"
        );
    }
}
