use std::collections::HashSet;

use mindfall::attribution::{export_span_attributions, verify_attribution_grounding};
use mindfall::cartridge::{pack_hot_cartridge, unpack_and_verify_cartridge, CartridgeEntry};
use mindfall::multimodal_evidence::{
    archive_multimodal_evidence, query_multimodal_evidence, MediaModality, MultimodalEvidenceInput,
};
use mindfall::runtime::HashEmbeddingProvider;
use mindfall::schema::VALID_OPEN_END;
use mindfall::store::{MemoryInput, MindfallStore};
use mindfall::time_travel::{
    compare_revisions_at_timestamps, explain_temporal_selection, TemporalCandidateView,
};
use mindfall::tokenizer::encode_boosted_sparse_terms;
use tempfile::tempdir;

fn make_input(id: i64, sym: &str, content: &str, emb: &HashEmbeddingProvider) -> MemoryInput {
    MemoryInput {
        id,
        tenant_id: 1,
        repo_id: 1,
        state: "active".into(),
        memory_kind: "code".into(),
        origin_lineage_id: id,
        symbol_path: sym.into(),
        content: content.into(),
        dense_vec: Some(emb.embed_one(content)),
        sparse_terms: encode_boosted_sparse_terms(content, 2.5),
        valid_from_ts: 100,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: 100,
        superseded_by: None,
        trust_ring: Default::default(),
    }
}

#[test]
fn p59_attribution_export_and_grounding_audit() {
    let raw = vec![
        ("8443".into(), 10, 100, (5, 9), 0.92, 1),
        ("noise".into(), 11, 100, (0, 5), 0.01, 1), // below threshold
        ("nan_w".into(), 12, 100, (0, 5), f64::NAN, 1),
        ("8080".into(), 20, 100, (1, 5), 0.55, 1),
    ];
    let exported = export_span_attributions(&raw, 0.10);
    assert_eq!(exported.len(), 2);
    assert_eq!(exported[0].source_memory_id, 10);
    assert_eq!(exported[1].source_memory_id, 20);

    let auth: HashSet<i64> = [10, 20].into_iter().collect();
    let ok = verify_attribution_grounding(&exported, &auth, 1, 0.10);
    assert!(ok.passed);
    assert_eq!(ok.grounded_spans, 2);
    assert!((ok.grounding_rate - 1.0).abs() < 1e-9);

    // Removing mem 20 or switching principal flags unauthorized.
    let partial_auth: HashSet<i64> = [10].into_iter().collect();
    let bad = verify_attribution_grounding(&exported, &partial_auth, 1, 0.10);
    assert!(!bad.passed);
    assert_eq!(bad.unauthorized_spans, 1);

    let wrong_p = verify_attribution_grounding(&exported, &auth, 2, 0.10);
    assert!(!wrong_p.passed);
    assert_eq!(wrong_p.unauthorized_spans, 2);
}

#[test]
fn p513_time_travel_explanation_and_store_revision_diff() {
    let views = vec![
        TemporalCandidateView {
            memory_id: 1,
            symbol_path: "cfg::port".into(),
            valid_from_ts: 100,
            valid_to_ts: 199,
            state: "superseded".into(),
            content: "port=8080".into(),
        },
        TemporalCandidateView {
            memory_id: 2,
            symbol_path: "cfg::port".into(),
            valid_from_ts: 200,
            valid_to_ts: VALID_OPEN_END,
            state: "active".into(),
            content: "port=8443".into(),
        },
    ];
    let d150 = explain_temporal_selection(&views, 150);
    assert_eq!(d150.selected_memory_id, Some(1));
    assert_eq!(d150.excluded_reasons, vec![(2, "not_yet_valid".into())]);

    let d250 = explain_temporal_selection(&views, 250);
    assert_eq!(d250.selected_memory_id, Some(2));
    assert_eq!(
        d250.excluded_reasons,
        vec![(1, "expired_or_superseded".into())]
    );

    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 16).unwrap();
    let emb = HashEmbeddingProvider::new(16);
    let id1 = store.try_next_memory_id().unwrap();
    store
        .insert_memory(&make_input(id1, "cfg::port", "port=8080", &emb))
        .unwrap();
    let id2 = store.try_next_memory_id().unwrap();
    let mut v2 = make_input(id2, "cfg::port", "port=8443", &emb);
    v2.origin_lineage_id = id1;
    store.supersede_memory(id1, &v2, 500).unwrap();

    let diff = compare_revisions_at_timestamps(&store, 1, 1, "cfg::port", 250, 600).unwrap();
    assert!(diff.changed);
    assert_eq!(diff.id_at_a, Some(id1));
    assert_eq!(diff.id_at_b, Some(id2));
    assert_eq!(diff.content_at_a.as_deref(), Some("port=8080"));
    assert_eq!(diff.content_at_b.as_deref(), Some("port=8443"));
}

#[test]
fn p64_hot_memory_cartridge_pack_verify_and_tamper_rejection() {
    let entries = vec![
        CartridgeEntry {
            memory_id: 20,
            revision_ts: 200,
            symbol_path: "b".into(),
            raw_bytes: b"beta".to_vec(),
            latent_bytes: Some(vec![1, 2, 3]),
        },
        CartridgeEntry {
            memory_id: 10,
            revision_ts: 100,
            symbol_path: "a".into(),
            raw_bytes: b"alpha".to_vec(),
            latent_bytes: None,
        },
    ];
    let packed =
        pack_hot_cartridge("cart-1", 1, 1, 4, "bolt-e4b", "tok-v1", "p2c-768", entries).unwrap();
    let unpacked =
        unpack_and_verify_cartridge(&packed, 1, 1, 4, "bolt-e4b", "tok-v1", "p2c-768").unwrap();
    assert_eq!(unpacked.header.entry_count, 2);
    // Canonically sorted by (memory_id, revision_ts).
    assert_eq!(unpacked.entries[0].memory_id, 10);
    assert_eq!(unpacked.entries[1].memory_id, 20);

    // Wrong tenant, revoked policy, and wrong model fingerprint all fail closed.
    assert!(
        unpack_and_verify_cartridge(&packed, 2, 1, 4, "bolt-e4b", "tok-v1", "p2c-768").is_err()
    );
    assert!(
        unpack_and_verify_cartridge(&packed, 1, 1, 5, "bolt-e4b", "tok-v1", "p2c-768").is_err()
    );
    assert!(unpack_and_verify_cartridge(&packed, 1, 1, 4, "other-m", "tok-v1", "p2c-768").is_err());

    // Tampered payload rejected via SHA-256 verification.
    let s = String::from_utf8(packed.clone())
        .unwrap()
        .replace("[97,108,112,104,97]", "[97,108,112,104,98]");
    let tampered = s.into_bytes();
    assert_ne!(tampered, packed);
    assert!(
        unpack_and_verify_cartridge(&tampered, 1, 1, 4, "bolt-e4b", "tok-v1", "p2c-768").is_err()
    );
}

#[test]
fn p66_multimodal_evidence_redaction_hash_and_temporal_scope() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 16).unwrap();
    let emb = HashEmbeddingProvider::new(16);

    let img_rec = archive_multimodal_evidence(
        &store,
        &emb,
        &MultimodalEvidenceInput {
            tenant_id: 1,
            repo_id: 1,
            modality: MediaModality::ScreenCapture,
            media_ref: "shot_01.png".into(),
            media_bytes: b"\x89PNGfakebytes".to_vec(),
            transcript_or_ocr: "dashboard api_key=sk-1234567890abcdef1234 healthy".into(),
            captured_at_ns: 1_000,
            source_revision: "rev-1".into(),
        },
    )
    .unwrap();
    assert!(img_rec.redactions_applied >= 1);
    assert!(!img_rec.redacted_text.contains("sk-1234567890abcdef1234"));
    assert_eq!(img_rec.media_bytes_len, 13);

    archive_multimodal_evidence(
        &store,
        &emb,
        &MultimodalEvidenceInput {
            tenant_id: 1,
            repo_id: 1,
            modality: MediaModality::Audio,
            media_ref: "standup.wav".into(),
            media_bytes: b"RIFFfakewav".to_vec(),
            transcript_or_ocr: "shipped v0.4.0 latency target".into(),
            captured_at_ns: 2_000,
            source_revision: "rev-2".into(),
        },
    )
    .unwrap();

    let all = query_multimodal_evidence(&store, 1, 1, None, None).unwrap();
    assert_eq!(all.len(), 2);
    let only_img =
        query_multimodal_evidence(&store, 1, 1, Some(MediaModality::ScreenCapture), None).unwrap();
    assert_eq!(only_img.len(), 1);
    assert_eq!(only_img[0].media_ref, "shot_01.png");

    // Temporal as_of=1500 excludes audio captured at 2000.
    let at_1500 = query_multimodal_evidence(&store, 1, 1, None, Some(1_500)).unwrap();
    assert_eq!(at_1500.len(), 1);
    assert_eq!(at_1500[0].media_ref, "shot_01.png");

    // Cross-tenant query returns empty (fail closed).
    assert!(query_multimodal_evidence(&store, 2, 1, None, None)
        .unwrap()
        .is_empty());
}
