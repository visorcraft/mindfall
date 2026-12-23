use std::sync::Arc;

use mindfall::adaptive_router::{
    choose_execution_route, AdaptiveRoutingPolicy, ExecutionRoute, RoutingSignals,
};
use mindfall::hierarchical_route::{route_authorized_shards, NamespaceShard, ShardRouteQuery};
use mindfall::protocol::QueryMode;
use mindfall::recall_bridge::{
    execute_recall_bridge, DerivedReplicaWatermark, RecallBridgeRequest,
};
use mindfall::runtime::HashEmbeddingProvider;
use mindfall::schema::VALID_OPEN_END;
use mindfall::segmented_kv::{
    build_segmented_attention_mask, build_segmented_attention_mask_with_window,
    can_attend_with_window, validate_segmented_layout, KvSegmentKind, KvSegmentSpan,
};
use mindfall::store::{MemoryInput, MindfallStore};
use mindfall::tokenizer::encode_boosted_sparse_terms;
use tempfile::tempdir;

fn make_input(
    id: i64,
    tenant_id: i64,
    repo_id: i64,
    sym: &str,
    content: &str,
    emb: &HashEmbeddingProvider,
) -> MemoryInput {
    MemoryInput {
        id,
        tenant_id,
        repo_id,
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
fn p41_recall_bridge_stale_replica_dedup_and_no_double_stats() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 16).unwrap();
    let emb = Arc::new(HashEmbeddingProvider::new(16));

    let id1 = store.try_next_memory_id().unwrap();
    let id2 = store.try_next_memory_id().unwrap();
    store
        .insert_memory(&make_input(id1, 1, 1, "cfg::a", "timeout_ms=1234", &emb))
        .unwrap();
    store
        .insert_memory(&make_input(
            id2,
            1,
            1,
            "cfg::b",
            "timeout_ms=1234 alt",
            &emb,
        ))
        .unwrap();

    // Stale derived replica fails closed.
    let stale_req = RecallBridgeRequest {
        request_id: "r_stale".into(),
        tenant_id: 1,
        repo_id: 1,
        query: "timeout_ms=1234".into(),
        mode: QueryMode::Exact,
        top_k: 5,
        as_of_ts: None,
        already_injected_ids: Vec::new(),
        replica_watermark: Some(DerivedReplicaWatermark {
            replica_id: "a520-local".into(),
            applied_epoch: 3,
            required_min_epoch: 5,
        }),
    };
    assert!(execute_recall_bridge(&store, Some(emb.clone()), &stale_req, 500).is_err());

    // Fresh bridge deduplicates already-injected hit and never increments access stats.
    let ok_req = RecallBridgeRequest {
        request_id: "r_ok".into(),
        tenant_id: 1,
        repo_id: 1,
        query: "timeout_ms=1234".into(),
        mode: QueryMode::Exact,
        top_k: 5,
        as_of_ts: None,
        already_injected_ids: vec![id1],
        replica_watermark: Some(DerivedReplicaWatermark {
            replica_id: "a520-local".into(),
            applied_epoch: 10,
            required_min_epoch: 5,
        }),
    };
    let resp = execute_recall_bridge(&store, Some(emb), &ok_req, 500).unwrap();
    assert_eq!(resp.deduplicated_count, 1);
    assert_eq!(resp.hits.len(), 1);
    assert_eq!(resp.hits[0].memory_id, id2);
    let stats_after = store.read_stats(id2).unwrap().unwrap();
    assert_eq!(stats_after.0, 0); // access_count untouched (no double counting)
}

#[test]
fn p44_hierarchical_shard_routing_pre_auth_and_uncertainty_fallback() {
    let shards = vec![
        NamespaceShard {
            shard_id: "t2_secret".into(),
            tenant_id: 2, // unauthorized
            repo_id: 1,
            min_ts: 0,
            max_ts: 1000,
            entity_prefix: Some("src/".into()),
            centroid: vec![1.0, 0.0], // exact match to query — MUST STILL BE PRUNED!
            doc_count: 500,
        },
        NamespaceShard {
            shard_id: "t1_a".into(),
            tenant_id: 1,
            repo_id: 1,
            min_ts: 0,
            max_ts: 1000,
            entity_prefix: Some("src/".into()),
            centroid: vec![0.80, 0.60],
            doc_count: 100,
        },
        NamespaceShard {
            shard_id: "t1_b".into(),
            tenant_id: 1,
            repo_id: 1,
            min_ts: 0,
            max_ts: 1000,
            entity_prefix: Some("src/".into()),
            centroid: vec![0.79, 0.61], // tiny margin -> triggers exhaustive fallback
            doc_count: 100,
        },
        NamespaceShard {
            shard_id: "t1_future".into(),
            tenant_id: 1,
            repo_id: 1,
            min_ts: 2000,
            max_ts: 3000,
            entity_prefix: Some("src/".into()),
            centroid: vec![1.0, 0.0],
            doc_count: 50,
        },
    ];

    let plan = route_authorized_shards(
        &shards,
        &ShardRouteQuery {
            tenant_id: 1,
            repo_id: Some(1),
            as_of_ts: Some(500),
            entity_prefix: Some("src/".into()),
            query_vec: vec![1.0, 0.0],
            max_shards: 1,
            uncertainty_margin: 0.05,
        },
    );
    assert_eq!(plan.authorized_shard_count, 2);
    assert_eq!(plan.pruned_unauthorized_count, 2);
    assert_eq!(plan.selected_shards, vec!["t1_a"]);
    assert!(plan.fallback_exhaustive_authorized);
}

#[test]
fn p46_segmented_kv_isolation_no_cross_block_bleed_and_principal_guard() {
    let layout = vec![
        KvSegmentSpan {
            kind: KvSegmentKind::System,
            token_start: 0,
            token_len: 2,
        },
        KvSegmentSpan {
            kind: KvSegmentKind::Query,
            token_start: 2,
            token_len: 2,
        },
        KvSegmentSpan {
            kind: KvSegmentKind::EvidenceBlock {
                memory_id: 10,
                principal_id: 1,
            },
            token_start: 4,
            token_len: 2,
        },
        KvSegmentSpan {
            kind: KvSegmentKind::EvidenceBlock {
                memory_id: 20,
                principal_id: 1,
            },
            token_start: 6,
            token_len: 2,
        },
        KvSegmentSpan {
            kind: KvSegmentKind::Generation,
            token_start: 8,
            token_len: 2,
        },
    ];
    let mask = build_segmented_attention_mask(&layout, 1).unwrap();
    assert_eq!(mask.len(), 10);
    // Query cannot attend forward to EvidenceBlock or Generation.
    assert!(!mask[2][4]);
    assert!(mask[2][1]);
    // EvidenceBlock 20 (tokens 6..8) attends to System/Query/itself, NEVER EvidenceBlock 10 (4..6)!
    assert!(mask[6][0]);
    assert!(mask[6][3]);
    assert!(mask[7][6]);
    assert!(!mask[6][4]);
    assert!(!mask[7][5]);
    // Generation attends causally to everything earlier including both EvidenceBlocks.
    assert!(mask[8][4]);
    assert!(mask[8][6]);
    assert!(!mask[8][9]);

    // Wrong principal fails closed.
    assert!(validate_segmented_layout(&layout, 2).is_err());

    // Non-contiguous gap fails closed.
    let gap = vec![
        KvSegmentSpan {
            kind: KvSegmentKind::System,
            token_start: 0,
            token_len: 2,
        },
        KvSegmentSpan {
            kind: KvSegmentKind::Query,
            token_start: 3, // gap!
            token_len: 1,
        },
    ];
    assert!(validate_segmented_layout(&gap, 1).is_err());
}

#[test]
fn p62_adaptive_router_fail_closed_invariants() {
    let policy = AdaptiveRoutingPolicy::default();

    // Clean high-confidence read-only literal -> LatentFastPath.
    assert_eq!(
        choose_execution_route(
            &RoutingSignals {
                has_mutation_intent: false,
                requires_audit_trail: false,
                is_multi_hop_or_temporal: false,
                latent_p_null: 0.02,
                latent_top_span_prob: 0.94,
                literal_slots_detected: 1,
            },
            &policy,
        ),
        ExecutionRoute::LatentFastPath
    );

    // Borderline confidence -> HybridVerify.
    assert_eq!(
        choose_execution_route(
            &RoutingSignals {
                has_mutation_intent: false,
                requires_audit_trail: false,
                is_multi_hop_or_temporal: false,
                latent_p_null: 0.05,
                latent_top_span_prob: 0.70,
                literal_slots_detected: 1,
            },
            &policy,
        ),
        ExecutionRoute::HybridVerify
    );

    // Mutations, audit, temporal/multi-hop, high p_null, and NaN ALL force ExplicitAuditPath.
    for sig in [
        RoutingSignals {
            has_mutation_intent: true,
            requires_audit_trail: false,
            is_multi_hop_or_temporal: false,
            latent_p_null: 0.0,
            latent_top_span_prob: 0.99,
            literal_slots_detected: 1,
        },
        RoutingSignals {
            has_mutation_intent: false,
            requires_audit_trail: true,
            is_multi_hop_or_temporal: false,
            latent_p_null: 0.0,
            latent_top_span_prob: 0.99,
            literal_slots_detected: 1,
        },
        RoutingSignals {
            has_mutation_intent: false,
            requires_audit_trail: false,
            is_multi_hop_or_temporal: true,
            latent_p_null: 0.0,
            latent_top_span_prob: 0.99,
            literal_slots_detected: 1,
        },
        RoutingSignals {
            has_mutation_intent: false,
            requires_audit_trail: false,
            is_multi_hop_or_temporal: false,
            latent_p_null: 0.25,
            latent_top_span_prob: 0.99,
            literal_slots_detected: 1,
        },
        RoutingSignals {
            has_mutation_intent: false,
            requires_audit_trail: false,
            is_multi_hop_or_temporal: false,
            latent_p_null: f64::NAN,
            latent_top_span_prob: 0.99,
            literal_slots_detected: 1,
        },
    ] {
        assert_eq!(
            choose_execution_route(&sig, &policy),
            ExecutionRoute::ExplicitAuditPath
        );
    }
}

#[test]
fn p46_segmented_kv_sliding_window_truncation_and_fail_closed() {
    let seg_sys = KvSegmentSpan {
        kind: KvSegmentKind::System,
        token_start: 0,
        token_len: 10,
    };
    let seg_ev = KvSegmentSpan {
        kind: KvSegmentKind::EvidenceBlock {
            memory_id: 7,
            principal_id: 1,
        },
        token_start: 10,
        token_len: 520,
    };
    let seg_gen = KvSegmentSpan {
        kind: KvSegmentKind::Generation,
        token_start: 530,
        token_len: 4,
    };
    // Exactly at distance 511 -> allowed; at distance 512 -> masked out.
    assert!(can_attend_with_window(
        &seg_gen,
        &seg_ev,
        530,
        19,
        Some(512)
    ));
    assert!(!can_attend_with_window(
        &seg_gen,
        &seg_ev,
        530,
        18,
        Some(512)
    ));
    assert!(can_attend_with_window(&seg_gen, &seg_ev, 530, 18, None));
    assert!(!can_attend_with_window(
        &seg_gen,
        &seg_sys,
        530,
        0,
        Some(512)
    ));
    assert!(can_attend_with_window(&seg_gen, &seg_sys, 530, 0, None));

    // Zero window fails closed.
    assert!(
        build_segmented_attention_mask_with_window(&[seg_sys, seg_ev, seg_gen], 1, Some(0))
            .is_err()
    );

    // Small window mask enforces q_pos - k_pos < win everywhere.
    let small = vec![
        KvSegmentSpan {
            kind: KvSegmentKind::System,
            token_start: 0,
            token_len: 3,
        },
        KvSegmentSpan {
            kind: KvSegmentKind::Generation,
            token_start: 3,
            token_len: 3,
        },
    ];
    let mask = build_segmented_attention_mask_with_window(&small, 1, Some(2)).unwrap();
    assert!(mask[5][5]);
    assert!(mask[5][4]);
    assert!(!mask[5][3]);
    assert!(!mask[5][0]);
}
