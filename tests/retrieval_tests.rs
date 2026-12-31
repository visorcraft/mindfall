use std::collections::HashSet;

use mindfall::batch_replay::{
    run_batch_exec_jsonl_traced, run_batch_exec_jsonl_with_options, BatchReplayOptions,
    BatchReplayRequest, BatchReplayResponse, TracedBatchReplayResponse,
};
use mindfall::explore::{summarize_hit_graph, AuthorizedTypedGraph};
use mindfall::protocol::{
    EvidenceFormat, MemQueryOp, ProtocolContext, ProtocolExecutor, ProtocolOutcome, QueryMode,
};
use mindfall::retrieval::{
    compare_quantizers, ema_update, evaluate_utility_replay, expand_bounded_ppr, expand_one_hop,
    insert_edge_batch, EdgeInput, GraphAuthFilter, PprParams, RaBitQIndex, ReplayEvent,
    UtilityPolicy,
};
use mindfall::schema::{edge_col, mem_col, MEMORIES_TABLE, MEMORY_EDGES_TABLE, VALID_OPEN_END};
use mindfall::store::{MemoryInput, MindfallStore};
use mindfall::tokenizer::CutoffBm25Index;
use mongreldb_core::query::VectorMetric;
use mongreldb_core::{
    ColumnMask, MaskStrategy, Permission, PolicyCommand, RowPolicy, SecurityCatalog, SecurityExpr,
    Value,
};
use tempfile::tempdir;

#[allow(clippy::too_many_arguments)]
fn make_mem(
    id: i64,
    tenant_id: i64,
    repo_id: i64,
    state: &str,
    symbol_path: &str,
    content: &str,
    valid_from_ts: i64,
    valid_to_ts: i64,
) -> MemoryInput {
    let mut idx = CutoffBm25Index::new();
    idx.add_document(valid_from_ts, content);
    MemoryInput {
        id,
        tenant_id,
        repo_id,
        state: state.into(),
        memory_kind: "symbol".into(),
        origin_lineage_id: id,
        symbol_path: symbol_path.into(),
        content: content.into(),
        dense_vec: Some(vec![1.0, 0.0, 0.0, 0.0]),
        sparse_terms: idx.encode_doc_at(content, valid_from_ts),
        valid_from_ts,
        valid_to_ts,
        ingested_at: valid_from_ts,
        superseded_by: None,
        trust_ring: Default::default(),
    }
}

#[test]
fn graph_expansion_1hop_and_bounded_ppr_enforce_tenant_repo_validity_pre_traversal() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 4).unwrap();

    // Nodes:
    // 1: seed (tenant 1, repo 10, active, valid [1000, MAX])
    // 2: 1-hop neighbor (tenant 1, repo 10, active, valid [1000, MAX])
    // 3: 2-hop neighbor (tenant 1, repo 10, active, valid [1000, MAX])
    // 4: superseded node (tenant 1, repo 10, superseded, valid [1000, 1500])
    // 5: other-tenant node (tenant 2, repo 10, active)
    // 6: other-repo node (tenant 1, repo 20, active)
    // 7: future node (tenant 1, repo 10, active, valid [5000, MAX])
    store
        .insert_memory_batch(&[
            make_mem(1, 1, 10, "active", "n1", "seed", 1_000, VALID_OPEN_END),
            make_mem(2, 1, 10, "active", "n2", "hop1", 1_000, VALID_OPEN_END),
            make_mem(3, 1, 10, "active", "n3", "hop2", 1_000, VALID_OPEN_END),
            make_mem(4, 1, 10, "superseded", "n4", "stale", 1_000, 1_500),
            make_mem(
                5,
                2,
                10,
                "active",
                "n5",
                "other tenant",
                1_000,
                VALID_OPEN_END,
            ),
            make_mem(
                6,
                1,
                20,
                "active",
                "n6",
                "other repo",
                1_000,
                VALID_OPEN_END,
            ),
            make_mem(7, 1, 10, "active", "n7", "future", 5_000, VALID_OPEN_END),
        ])
        .unwrap();

    insert_edge_batch(
        &store,
        &[
            EdgeInput {
                edge_id: 101,
                tenant_id: 1,
                repo_id: 10,
                src_memory_id: 1,
                dst_memory_id: 2,
                edge_kind: "calls".into(),
                weight: 1.0,
                valid_from_ts: 1_000,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 1_000,
            },
            EdgeInput {
                edge_id: 102,
                tenant_id: 1,
                repo_id: 10,
                src_memory_id: 2,
                dst_memory_id: 3,
                edge_kind: "calls".into(),
                weight: 1.0,
                valid_from_ts: 1_000,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 1_000,
            },
            // Edge to superseded node 4.
            EdgeInput {
                edge_id: 103,
                tenant_id: 1,
                repo_id: 10,
                src_memory_id: 1,
                dst_memory_id: 4,
                edge_kind: "calls".into(),
                weight: 5.0,
                valid_from_ts: 1_000,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 1_000,
            },
            // Cross-tenant edge to node 5.
            EdgeInput {
                edge_id: 104,
                tenant_id: 1,
                repo_id: 10,
                src_memory_id: 1,
                dst_memory_id: 5,
                edge_kind: "calls".into(),
                weight: 5.0,
                valid_from_ts: 1_000,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 1_000,
            },
            // Cross-repo edge to node 6.
            EdgeInput {
                edge_id: 105,
                tenant_id: 1,
                repo_id: 10,
                src_memory_id: 1,
                dst_memory_id: 6,
                edge_kind: "calls".into(),
                weight: 5.0,
                valid_from_ts: 1_000,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 1_000,
            },
            // Future edge to future node 7.
            EdgeInput {
                edge_id: 106,
                tenant_id: 1,
                repo_id: 10,
                src_memory_id: 1,
                dst_memory_id: 7,
                edge_kind: "calls".into(),
                weight: 5.0,
                valid_from_ts: 5_000,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 5_000,
            },
        ],
    )
    .unwrap();

    let filter = GraphAuthFilter {
        tenant_id: 1,
        repo_id: Some(10),
        as_of_ts: None,
        cutoff_ts: 2_000,
        allowed_kinds: Some(vec!["calls".into()]),
        read_snapshot: None,
    };

    // 1-hop expansion MUST return ONLY node 2 (nodes 4, 5, 6, 7 strictly excluded).
    let one_hop = expand_one_hop(&store, &[(1, 1.0)], &filter, 10).unwrap();
    let one_hop_ids: Vec<i64> = one_hop.iter().map(|h| h.memory_id).collect();
    assert_eq!(one_hop_ids, vec![2]);

    // Bounded PPR (max_hops=2) MUST return nodes 2 and 3 ONLY, with min_hops 1 and 2.
    let ppr = expand_bounded_ppr(
        &store,
        &[(1, 1.0)],
        &filter,
        &PprParams {
            max_hops: 2,
            include_seeds: false,
            ..Default::default()
        },
    )
    .unwrap();
    let ppr_ids: Vec<i64> = ppr.iter().map(|h| h.memory_id).collect();
    assert_eq!(ppr_ids, vec![2, 3]);
    assert_eq!(ppr[0].min_hops, 1);
    assert_eq!(ppr[1].min_hops, 2);
    assert!(ppr[0].score > ppr[1].score);
}

#[test]
fn graph_expansion_enforces_rls_principal_policy() {
    let dir = tempdir().unwrap();

    {
        let admin_store =
            MindfallStore::create_with_credentials(dir.path(), 4, "admin", "admin-pass").unwrap();
        admin_store.enable_edges_table().unwrap();

        let admin = admin_store.db();
        admin.create_user("alice", "alice-pass").unwrap();
        admin.create_role("reader").unwrap();
        admin
            .grant_permission(
                "reader",
                Permission::Select {
                    table: MEMORIES_TABLE.into(),
                },
            )
            .unwrap();
        admin
            .grant_permission(
                "reader",
                Permission::Select {
                    table: MEMORY_EDGES_TABLE.into(),
                },
            )
            .unwrap();
        admin.grant_role("alice", "reader").unwrap();

        // Node 1 & 2 owned by alice, node 3 owned by bob.
        admin_store
            .insert_memory_batch(&[
                make_mem(
                    1,
                    1,
                    1,
                    "active",
                    "alice",
                    "alice seed",
                    1_000,
                    VALID_OPEN_END,
                ),
                make_mem(
                    2,
                    1,
                    1,
                    "active",
                    "alice",
                    "alice neighbor",
                    1_000,
                    VALID_OPEN_END,
                ),
                make_mem(
                    3,
                    1,
                    1,
                    "active",
                    "bob",
                    "bob secret",
                    1_000,
                    VALID_OPEN_END,
                ),
            ])
            .unwrap();

        insert_edge_batch(
            &admin_store,
            &[
                EdgeInput {
                    edge_id: 1,
                    tenant_id: 1,
                    repo_id: 1,
                    src_memory_id: 1,
                    dst_memory_id: 2,
                    edge_kind: "alice".into(),
                    weight: 1.0,
                    valid_from_ts: 1_000,
                    valid_to_ts: VALID_OPEN_END,
                    ingested_at: 1_000,
                },
                EdgeInput {
                    edge_id: 2,
                    tenant_id: 1,
                    repo_id: 1,
                    src_memory_id: 1,
                    dst_memory_id: 3,
                    edge_kind: "alice".into(),
                    weight: 10.0,
                    valid_from_ts: 1_000,
                    valid_to_ts: VALID_OPEN_END,
                    ingested_at: 1_000,
                },
            ],
        )
        .unwrap();

        admin
            .set_security_catalog(SecurityCatalog {
                rls_tables: vec![MEMORIES_TABLE.into(), MEMORY_EDGES_TABLE.into()],
                policies: vec![
                    RowPolicy {
                        name: "mem_owner_only".into(),
                        table: MEMORIES_TABLE.into(),
                        command: PolicyCommand::Select,
                        subjects: vec!["public".into()],
                        permissive: true,
                        using: Some(SecurityExpr::ColumnEqCurrentUser {
                            column: mem_col::SYMBOL_PATH,
                        }),
                        with_check: None,
                    },
                    RowPolicy {
                        name: "edge_owner_only".into(),
                        table: MEMORY_EDGES_TABLE.into(),
                        command: PolicyCommand::Select,
                        subjects: vec!["public".into()],
                        permissive: true,
                        using: Some(SecurityExpr::ColumnEqCurrentUser {
                            column: edge_col::EDGE_KIND,
                        }),
                        with_check: None,
                    },
                ],
                masks: Vec::new(),
            })
            .unwrap();
    }

    let alice_store =
        MindfallStore::open_with_credentials(dir.path(), "alice", "alice-pass").unwrap();
    let filter = GraphAuthFilter {
        tenant_id: 1,
        repo_id: Some(1),
        as_of_ts: None,
        cutoff_ts: 2_000,
        allowed_kinds: None,
        read_snapshot: None,
    };

    // Even though edge 2 points 1 -> 3 with weight 10.0, node 3 is RLS-hidden from alice.
    let hits = expand_one_hop(&alice_store, &[(1, 1.0)], &filter, 10).unwrap();
    assert_eq!(
        hits.iter().map(|h| h.memory_id).collect::<Vec<_>>(),
        vec![2]
    );
}

#[test]
fn rabitq_prototype_orthogonality_compression_and_recall_vs_binary_sign() {
    // Build a shifted anisotropic 64-dim corpus (realistic for real neural encoders
    // whose embeddings live in a narrow cone off the origin).
    let dim = 64usize;
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next_f32 = || -> f32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    };

    // Common non-zero mean shift (narrow cone) + 10 distinct semantic clusters.
    let shift: Vec<f32> = (0..dim)
        .map(|j| if j % 2 == 0 { 2.5 } else { -1.5 })
        .collect();
    let cluster_centers: Vec<Vec<f32>> = (0..10)
        .map(|_| (0..dim).map(|_| 0.8 * next_f32()).collect())
        .collect();

    let mut corpus = Vec::with_capacity(200);
    for i in 1..=200i64 {
        let cluster = &cluster_centers[(i as usize) % cluster_centers.len()];
        let mut v: Vec<f32> = (0..dim)
            .map(|j| shift[j] + cluster[j] + 0.15 * next_f32())
            .collect();
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut v {
            *x /= norm;
        }
        corpus.push((i, v));
    }

    let queries: Vec<Vec<f32>> = (0..25)
        .map(|qi| {
            let base = &corpus[qi * 7].1;
            let mut q: Vec<f32> = base.iter().map(|&x| x + 0.03 * next_f32()).collect();
            let norm: f32 = q.iter().map(|x| x * x).sum::<f32>().sqrt();
            for x in &mut q {
                *x /= norm;
            }
            q
        })
        .collect();

    let idx = RaBitQIndex::build(&corpus, 42).unwrap();
    assert!(
        idx.orthogonality_error() < 1e-4,
        "orthogonal rotation error too high: {}",
        idx.orthogonality_error()
    );
    assert!(idx.bytes_per_vector() < (dim * 4) as f64);

    // Verify Euclidean search also works cleanly.
    let euc = idx.search(&queries[0], 5, VectorMetric::Euclidean).unwrap();
    assert_eq!(euc.len(), 5);
    assert!(euc[0].1 >= euc[4].1);

    let cmp = compare_quantizers(&corpus, &queries, 10, 42).unwrap();
    assert!(
        cmp.rabitq_recall > cmp.binary_sign_recall,
        "expected RaBitQ ({:.3}) to beat unrotated BinarySign ({:.3}) on shifted cone",
        cmp.rabitq_recall,
        cmp.binary_sign_recall
    );
    assert!(
        cmp.rabitq_recall >= 0.65,
        "expected strong RaBitQ recall@10, got {:.3}",
        cmp.rabitq_recall
    );
}

#[test]
fn episodic_utility_ema_replay_beats_controls_without_future_leakage() {
    // Verify exact EMA formula: U_{t+1} = U_t + alpha * (r - U_t).
    let u1 = ema_update(0.0, 1.0, 0.25);
    assert!((u1 - 0.25).abs() < 1e-12);
    let u2 = ema_update(u1, 0.0, 0.25);
    assert!((u2 - 0.1875).abs() < 1e-12);

    // Out-of-order timestamps must be rejected.
    let bad_events = vec![
        ReplayEvent {
            timestamp_ns: 2_000,
            query_id: 1,
            candidates: vec![(1, 0.5)],
            gold_ids: vec![1],
            outcome_rewards: vec![],
        },
        ReplayEvent {
            timestamp_ns: 1_000,
            query_id: 2,
            candidates: vec![(1, 0.5)],
            gold_ids: vec![1],
            outcome_rewards: vec![],
        },
    ];
    assert!(evaluate_utility_replay(&bad_events, &[UtilityPolicy::NoUpdateControl], 5).is_err());

    // Chronological stream: distractor memory 10 has slightly higher base score (0.82)
    // and gets accessed frequently/recently, but has reward 0.0; helpful memory 20 has
    // base score 0.78 and consistently yields reward 1.0 after each query.
    let mut events = Vec::new();
    for step in 0..12 {
        events.push(ReplayEvent {
            timestamp_ns: (step as i64 + 1) * 1_000,
            query_id: step,
            candidates: vec![(10, 0.82), (20, 0.78), (30, 0.50)],
            gold_ids: vec![20],
            outcome_rewards: vec![(10, 0.0), (20, 1.0)],
        });
    }

    let policies = [
        UtilityPolicy::NoUpdateControl,
        UtilityPolicy::RecencyControl {
            half_life_ns: 5_000.0,
            weight: 0.10,
        },
        UtilityPolicy::FrequencyControl { weight: 0.05 },
        UtilityPolicy::EpisodicUtilityEma {
            alpha: 0.35,
            weight: 0.20,
        },
    ];
    let reports = evaluate_utility_replay(&events, &policies, 3).unwrap();
    assert_eq!(reports.len(), 4);

    let control = &reports[0];
    let recency = &reports[1];
    let freq = &reports[2];
    let ema = &reports[3];

    // Step 0 has no future leakage, so EMA cannot be 1.0 (step 0 ranks 10 ahead of 20 -> MRR 0.5).
    assert!(ema.mrr_at_k < 1.0);
    assert!(ema.delta_mrr_vs_control > 0.30);
    assert!(ema.mrr_at_k > control.mrr_at_k);
    assert!(ema.mrr_at_k > recency.mrr_at_k);
    assert!(ema.mrr_at_k > freq.mrr_at_k);
    assert!(ema.ndcg_at_k > control.ndcg_at_k);
}

#[test]
fn pk_and_bitmap_key_encoding_matches_be_bytes_for_edge_i64_values() {
    for id in [i64::MIN, -1, 0, 1, 42, i64::MAX] {
        assert_eq!(
            Value::Int64(id).encode_key(),
            id.to_be_bytes().to_vec(),
            "encode_key must match big-endian bytes for {id}"
        );
    }
}

#[test]
fn graph_expansion_masked_temporal_and_weight_columns_fail_closed() {
    let dir = tempdir().unwrap();
    {
        let store =
            MindfallStore::create_with_credentials(dir.path(), 4, "admin", "admin-pass").unwrap();
        store.enable_edges_table().unwrap();
        store
            .insert_memory_batch(&[
                make_mem(
                    1,
                    1,
                    1,
                    "active",
                    "src/seed.rs::seed",
                    "seed fn",
                    100,
                    VALID_OPEN_END,
                ),
                make_mem(
                    2,
                    1,
                    1,
                    "active",
                    "src/valid.rs::valid",
                    "valid callee",
                    100,
                    VALID_OPEN_END,
                ),
                make_mem(
                    3,
                    1,
                    1,
                    "active",
                    "src/expired.rs::exp",
                    "expired callee",
                    100,
                    VALID_OPEN_END,
                ),
                make_mem(
                    4,
                    1,
                    1,
                    "active",
                    "src/future.rs::fut",
                    "future callee",
                    100,
                    VALID_OPEN_END,
                ),
            ])
            .unwrap();
        insert_edge_batch(
            &store,
            &[
                // Valid at cutoff 1_000
                EdgeInput {
                    edge_id: 1,
                    tenant_id: 1,
                    repo_id: 1,
                    src_memory_id: 1,
                    dst_memory_id: 2,
                    edge_kind: "calls".into(),
                    weight: 1.0,
                    valid_from_ts: 100,
                    valid_to_ts: VALID_OPEN_END,
                    ingested_at: 100,
                },
                // Expired at cutoff 1_000
                EdgeInput {
                    edge_id: 2,
                    tenant_id: 1,
                    repo_id: 1,
                    src_memory_id: 1,
                    dst_memory_id: 3,
                    edge_kind: "calls".into(),
                    weight: 5.0,
                    valid_from_ts: 100,
                    valid_to_ts: 500,
                    ingested_at: 100,
                },
                // Future at cutoff 1_000
                EdgeInput {
                    edge_id: 3,
                    tenant_id: 1,
                    repo_id: 1,
                    src_memory_id: 1,
                    dst_memory_id: 4,
                    edge_kind: "calls".into(),
                    weight: 5.0,
                    valid_from_ts: 2_000,
                    valid_to_ts: VALID_OPEN_END,
                    ingested_at: 100,
                },
            ],
        )
        .unwrap();

        let db = store.db();
        db.create_user("bob", "bob-pass").unwrap();
        db.create_role("reader").unwrap();
        db.grant_permission(
            "reader",
            Permission::Select {
                table: MEMORIES_TABLE.into(),
            },
        )
        .unwrap();
        db.grant_permission(
            "reader",
            Permission::Select {
                table: MEMORY_EDGES_TABLE.into(),
            },
        )
        .unwrap();
        db.grant_role("bob", "reader").unwrap();
        // Mask valid_from_ts and valid_to_ts on memory_edges to Null for bob.
        // Pre-masking DB temporal evaluation MUST still reject expired (3) and future (4)
        // while admitting genuinely valid (2)!
        db.set_security_catalog(SecurityCatalog {
            rls_tables: Vec::new(),
            policies: Vec::new(),
            masks: vec![
                ColumnMask {
                    name: "mask_edge_valid_from".into(),
                    table: MEMORY_EDGES_TABLE.into(),
                    column: edge_col::VALID_FROM_TS,
                    strategy: MaskStrategy::Null,
                    exempt_subjects: Vec::new(),
                },
                ColumnMask {
                    name: "mask_edge_valid_to".into(),
                    table: MEMORY_EDGES_TABLE.into(),
                    column: edge_col::VALID_TO_TS,
                    strategy: MaskStrategy::Null,
                    exempt_subjects: Vec::new(),
                },
            ],
        })
        .unwrap();
    }

    let bob_store = MindfallStore::open_with_credentials(dir.path(), "bob", "bob-pass").unwrap();
    let filter = GraphAuthFilter::new(1, Some(1), 1_000, None);
    let hits = expand_one_hop(&bob_store, &[(1, 1.0)], &filter, 10).unwrap();
    assert_eq!(
        hits.iter().map(|h| h.memory_id).collect::<Vec<_>>(),
        vec![2],
        "masked temporal columns must reject expired/future edges and keep valid edges"
    );

    // Now also mask edge weight to Null: must fail closed (never default to weight=1.0).
    drop(bob_store);
    {
        let root_store =
            MindfallStore::open_with_credentials(dir.path(), "admin", "admin-pass").unwrap();
        root_store
            .db()
            .set_security_catalog(SecurityCatalog {
                rls_tables: Vec::new(),
                policies: Vec::new(),
                masks: vec![ColumnMask {
                    name: "mask_edge_weight".into(),
                    table: MEMORY_EDGES_TABLE.into(),
                    column: edge_col::WEIGHT,
                    strategy: MaskStrategy::Null,
                    exempt_subjects: Vec::new(),
                }],
            })
            .unwrap();
    }
    let bob_store2 = MindfallStore::open_with_credentials(dir.path(), "bob", "bob-pass").unwrap();
    let masked_weight_hits = expand_one_hop(&bob_store2, &[(1, 1.0)], &filter, 10).unwrap();
    assert!(
        masked_weight_hits.is_empty(),
        "masked edge weight must fail closed instead of defaulting to 1.0"
    );
}

#[test]
fn pinned_get_memory_at_and_get_memories_at_pk_hint_preserve_snapshot_across_supersession() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 4).unwrap();
    store
        .insert_memory_batch(&[
            make_mem(
                10,
                1,
                1,
                "active",
                "src/a.rs::a",
                "version one alpha",
                100,
                VALID_OPEN_END,
            ),
            make_mem(
                11,
                1,
                1,
                "active",
                "src/b.rs::b",
                "version one beta",
                100,
                VALID_OPEN_END,
            ),
        ])
        .unwrap();

    // Warm the current-state id_to_rowid cache via unpinned reads.
    assert_eq!(store.get_memory(10).unwrap().unwrap().state, "active");
    assert_eq!(store.get_memory(11).unwrap().unwrap().state, "active");

    let snap_before = store.begin_turn_snapshot();

    // Supersede id=10 -> id=20 after snap_before.
    let mut replacement = make_mem(
        20,
        1,
        1,
        "active",
        "src/a.rs::a",
        "version two alpha",
        200,
        VALID_OPEN_END,
    );
    replacement.origin_lineage_id = 10;
    store.supersede_memory(10, &replacement, 200).unwrap();

    // Current view sees 10 as superseded and 20 as active.
    assert_eq!(store.get_memory(10).unwrap().unwrap().state, "superseded");
    assert_eq!(store.get_memory(20).unwrap().unwrap().state, "active");

    // Pinned view at snap_before MUST still see 10 as active and MUST NOT see 20!
    let pinned_10 = store
        .get_memory_at(10, Some(snap_before.snapshot()))
        .unwrap()
        .expect("id 10 visible at snap_before");
    assert_eq!(pinned_10.state, "active");
    assert_eq!(pinned_10.content, "version one alpha");
    assert!(
        store
            .get_memory_at(20, Some(snap_before.snapshot()))
            .unwrap()
            .is_none(),
        "id 20 must not be visible at snap_before"
    );

    // Batch lookup at snap_before matches point lookup.
    let batch = store
        .get_memories_at(&[10, 11, 20], Some(snap_before.snapshot()))
        .unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(batch.get(&10).unwrap().state, "active");
    assert_eq!(batch.get(&11).unwrap().state, "active");

    // Current unpinned lookup remains accurate (cache not poisoned by historical read).
    assert_eq!(store.get_memory(10).unwrap().unwrap().state, "superseded");
    assert_eq!(store.get_memory(20).unwrap().unwrap().state, "active");
}

#[test]
fn selective_protocol_graph_matches_full_loader_and_emits_dedicated_trace_timers() {
    let dir = tempdir().unwrap();
    let store = MindfallStore::create(dir.path(), 4).unwrap();

    // Build a multi-hop graph with:
    // - seed 1 (repo 1) with high degree (25 outgoing edges, highest-weight winner inserted LAST)
    // - depth-1 caller 100 -> 1 and depth-2 caller 200 -> 100 (reverse blast radius)
    // - cross-repo node 300 (repo 2) filtered out when allowed_repos = {1}
    // - expired edge and future edge
    let mut mems = vec![
        make_mem(
            1,
            1,
            1,
            "active",
            "src/auth.rs::verify_token",
            "fn verify_token(tok: &str) -> bool { check_sig(tok) }",
            100,
            VALID_OPEN_END,
        ),
        make_mem(
            100,
            1,
            1,
            "active",
            "src/http.rs::handle_req",
            "fn handle_req() { verify_token(x); }",
            100,
            VALID_OPEN_END,
        ),
        make_mem(
            200,
            1,
            1,
            "active",
            "src/main.rs::serve",
            "fn serve() { handle_req(); }",
            100,
            VALID_OPEN_END,
        ),
        make_mem(
            300,
            1,
            2,
            "active",
            "other/secret.rs::secret_callee",
            "fn secret_callee() {}",
            100,
            VALID_OPEN_END,
        ),
    ];
    for i in 10..35i64 {
        mems.push(make_mem(
            i,
            1,
            1,
            "active",
            &format!("src/helpers.rs::helper_{i}"),
            &format!("fn helper_{i}() {{ /* body {i} */ }}"),
            100,
            VALID_OPEN_END,
        ));
    }
    store.insert_memory_batch(&mems).unwrap();

    let mut edges = Vec::new();
    let mut eid = 1i64;
    // 25 outgoing edges from 1 -> 10..34; winning edge 1 -> 34 inserted LAST with highest weight!
    for i in 10..35i64 {
        let w = if i == 34 { 9.5 } else { 0.5 };
        edges.push(EdgeInput {
            edge_id: eid,
            tenant_id: 1,
            repo_id: 1,
            src_memory_id: 1,
            dst_memory_id: i,
            edge_kind: "calls".into(),
            weight: w,
            valid_from_ts: 100,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 100,
        });
        eid += 1;
    }
    // Depth-1 caller 100 -> 1, Depth-2 caller 200 -> 100
    for (src, dst, w) in [(100, 1, 2.0), (200, 100, 1.5)] {
        edges.push(EdgeInput {
            edge_id: eid,
            tenant_id: 1,
            repo_id: 1,
            src_memory_id: src,
            dst_memory_id: dst,
            edge_kind: "calls".into(),
            weight: w,
            valid_from_ts: 100,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 100,
        });
        eid += 1;
    }
    // Cross-repo edge 1 -> 300 (repo 2)
    edges.push(EdgeInput {
        edge_id: eid,
        tenant_id: 1,
        repo_id: 2,
        src_memory_id: 1,
        dst_memory_id: 300,
        edge_kind: "calls".into(),
        weight: 50.0,
        valid_from_ts: 100,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: 100,
    });
    eid += 1;
    // Expired edge & future edge
    edges.push(EdgeInput {
        edge_id: eid,
        tenant_id: 1,
        repo_id: 1,
        src_memory_id: 1,
        dst_memory_id: 10,
        edge_kind: "calls".into(),
        weight: 100.0,
        valid_from_ts: 100,
        valid_to_ts: 500,
        ingested_at: 100,
    });
    eid += 1;
    edges.push(EdgeInput {
        edge_id: eid,
        tenant_id: 1,
        repo_id: 1,
        src_memory_id: 1,
        dst_memory_id: 11,
        edge_kind: "calls".into(),
        weight: 100.0,
        valid_from_ts: 5_000,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: 100,
    });
    insert_edge_batch(&store, &edges).unwrap();
    store.checkpoint().unwrap();

    // Verify expand_one_hop ranks late-inserted winner 34 first!
    let filter = GraphAuthFilter::new(1, Some(1), 1_000, None);
    let one_hop = expand_one_hop(&store, &[(1, 1.0)], &filter, 16).unwrap();
    assert_eq!(one_hop[0].memory_id, 34);
    assert!(
        !one_hop.iter().any(|h| h.memory_id == 300),
        "cross-repo node 300 must not leak into repo 1 expansion"
    );

    // Compare full AuthorizedTypedGraph::load summary against protocol's selective loader!
    let allowed_repos: HashSet<i64> = [1].into_iter().collect();
    let full_graph =
        AuthorizedTypedGraph::load(&store, 1, Some(1), Some(&allowed_repos), 1_000, None, None)
            .unwrap();
    let expected_summary = summarize_hit_graph(&full_graph, 1, 2, 12).to_compact_line();
    assert!(
        expected_summary
            .as_deref()
            .is_some_and(|s| s.contains("id=100") && s.contains("id=200") && s.contains("id=34")),
        "expected depth-1 caller 100, depth-2 blast radius 200, and top callee 34 in summary: {expected_summary:?}"
    );

    let ctx = ProtocolContext {
        tenant_id: 1,
        default_repo_id: 1,
        allowed_repos: Some(allowed_repos.clone()),
        now_ns: 1_000,
        expand_graph_neighbors: true,
        touch_stats_on_query: false,
        ..Default::default()
    };
    let exec = ProtocolExecutor::new(&store, None, ctx);
    let op = MemQueryOp {
        mode: QueryMode::Hybrid,
        repo: None,
        as_of: None,
        prefix: None,
        symbols: Vec::new(),
        limit: Some(5),
        query: "verify_token check_sig".into(),
    };
    let (outcome, trace) = exec
        .execute_query_with_prefetched_row_ids_traced(&op, &[])
        .unwrap();
    let hit1 = match &outcome {
        ProtocolOutcome::Query { hits, .. } => hits.iter().find(|h| h.id == 1).expect("hit 1"),
        _ => panic!("expected Query outcome"),
    };
    assert_eq!(
        hit1.graph_summary, expected_summary,
        "selective neighborhood summary MUST match full AuthorizedTypedGraph::load byte-for-byte"
    );
    assert!(trace.graph_load_ms > 0.0, "graph_load_ms must be recorded");
    assert!(trace.graph_attach_ms >= 0.0);
    assert!(trace.graph_summary_ms >= 0.0);

    // Graph disabled & Exact mode MUST leave all 4 graph timers at exact 0.0!
    let ctx_off = ProtocolContext {
        tenant_id: 1,
        default_repo_id: 1,
        allowed_repos: Some(allowed_repos),
        now_ns: 1_000,
        expand_graph_neighbors: false,
        touch_stats_on_query: false,
        ..Default::default()
    };
    let exec_off = ProtocolExecutor::new(&store, None, ctx_off);
    let (_, trace_off) = exec_off
        .execute_query_with_prefetched_row_ids_traced(&op, &[])
        .unwrap();
    assert_eq!(trace_off.graph_load_ms, 0.0);
    assert_eq!(trace_off.graph_traverse_ms, 0.0);
    assert_eq!(trace_off.graph_attach_ms, 0.0);
    assert_eq!(trace_off.graph_summary_ms, 0.0);

    // Verify legacy JSONL omits query_trace while opt-in traced JSONL includes it with identical payload!
    let req_json = serde_json::to_string(&BatchReplayRequest {
        request_id: "r1".into(),
        span_xml: r#"<mem_query mode="hybrid" limit="5">verify_token check_sig</mem_query>"#.into(),
        tenant_id: Some(1),
        repo_id: Some(1),
        now_ns: Some(1_000),
        simulate_only: Some(true),
        allow_mutations: Some(false),
        allow_retire: Some(false),
        pin_snapshot: Some(true),
    })
    .unwrap();
    let opts = BatchReplayOptions {
        expand_graph_neighbors: true,
        ..Default::default()
    };
    let mut legacy_out = Vec::new();
    run_batch_exec_jsonl_with_options(
        std::io::Cursor::new(format!("{req_json}\n")),
        &mut legacy_out,
        &store,
        None,
        None,
        1,
        1,
        1_000,
        EvidenceFormat::Full,
        false,
        opts,
    )
    .unwrap();
    let legacy_str = String::from_utf8(legacy_out).unwrap();
    assert!(
        !legacy_str.contains("query_trace"),
        "default JSONL schema must remain unchanged without --trace-metrics"
    );
    let legacy_resp: BatchReplayResponse = serde_json::from_str(legacy_str.trim()).unwrap();

    let mut traced_out = Vec::new();
    run_batch_exec_jsonl_traced(
        std::io::Cursor::new(format!("{req_json}\n")),
        &mut traced_out,
        &store,
        None,
        None,
        1,
        1,
        1_000,
        EvidenceFormat::Full,
        false,
        opts,
    )
    .unwrap();
    let traced_str = String::from_utf8(traced_out).unwrap();
    let traced_resp: TracedBatchReplayResponse = serde_json::from_str(traced_str.trim()).unwrap();
    assert_eq!(traced_resp.response.cited_ids, legacy_resp.cited_ids);
    assert_eq!(
        traced_resp.response.candidate_scores,
        legacy_resp.candidate_scores
    );
    assert_eq!(traced_resp.response.xml, legacy_resp.xml);
    assert_eq!(
        traced_resp.response.snapshot_epoch,
        legacy_resp.snapshot_epoch
    );
    let qt = traced_resp.query_trace.expect("query_trace emitted");
    assert!(qt.graph_load_ms > 0.0);
    assert!(
        qt.hot_lookup_hit,
        "graph node authorization + attachment should surface MongrelDB HOT PK hits"
    );
    assert_eq!(qt.hot_fallback_reason, None);
    assert_eq!(qt.rls_rows_evaluated, 0);
    assert_eq!(qt.authorization_ms, 0.0);

    // Verify explore_codebase (load_for_explore) matches full AuthorizedTypedGraph::load exactly.
    let expected_info = summarize_hit_graph(&full_graph, 1, 2, 12);
    let explore_bundle = mindfall::explore::explore_codebase(
        &store,
        None,
        &mindfall::explore::ExploreRequest {
            tenant_id: 1,
            repo_id: Some(1),
            allowed_repos: Some([1].into_iter().collect()),
            now_ns: 1_000,
            as_of_ts: None,
            query: "verify_token check_sig".into(),
            symbols: Vec::new(),
            prefix: None,
            limit: 5,
            max_call_depth: 2,
            max_blast_radius: 12,
            use_bm25: false,
            read_snapshot: None,
        },
    )
    .unwrap();
    let entry1 = explore_bundle
        .entries
        .iter()
        .find(|e| e.memory_id == 1)
        .expect("explore entry 1");
    assert_eq!(entry1.callers, expected_info.callers);
    assert_eq!(entry1.callees, expected_info.callees);
    assert_eq!(entry1.dependents, expected_info.dependents);
    assert_eq!(entry1.call_paths, expected_info.call_paths);
}
