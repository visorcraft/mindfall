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

    // Partial RoPE rebase must rotate only [0..rope_dim] and invert cleanly.
    let key: Vec<f32> = (0..16).map(|i| (i as f32 + 1.0) * 0.25).collect();
    let rope_dim = 8;
    let rebased = rebase_partial_rope_key(&key, 5, 42, rope_dim, 10_000.0).unwrap();
    // Unrotated tail preserved bit-for-bit.
    assert_eq!(&rebased[rope_dim..], &key[rope_dim..]);
    // Rotated head changed and inverts back accurately.
    assert_ne!(&rebased[..rope_dim], &key[..rope_dim]);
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
