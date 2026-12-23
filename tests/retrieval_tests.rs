use mindfall::retrieval::{
    compare_quantizers, ema_update, evaluate_utility_replay, expand_bounded_ppr, expand_one_hop,
    insert_edge_batch, EdgeInput, GraphAuthFilter, PprParams, RaBitQIndex, ReplayEvent,
    UtilityPolicy,
};
use mindfall::schema::{edge_col, mem_col, MEMORIES_TABLE, MEMORY_EDGES_TABLE, VALID_OPEN_END};
use mindfall::store::{MemoryInput, MindfallStore};
use mindfall::tokenizer::CutoffBm25Index;
use mongreldb_core::query::VectorMetric;
use mongreldb_core::{Permission, PolicyCommand, RowPolicy, SecurityCatalog, SecurityExpr};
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
