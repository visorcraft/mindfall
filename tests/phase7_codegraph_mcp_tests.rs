use std::collections::HashSet;
use std::fs;
use std::io::{BufReader, Cursor, Write};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

use mindfall::explore::{explore_codebase, ExploreRequest};
use mindfall::ingest::sync_repo_structural_with_edges;
use mindfall::ledger::TurnLedger;
use mindfall::mcp::{serve_mcp_stdio, McpServerConfig, McpServerContext};
use mindfall::protocol::{ProtocolContext, ProtocolExecutor, ProtocolOutcome};
use mindfall::retrieval::{insert_edge_batch, EdgeInput};
use mindfall::runtime::HashEmbeddingProvider;
use mindfall::schema::{edge_col, MEMORY_EDGES_TABLE, VALID_OPEN_END};
use mindfall::scip::{
    decode_scip_index, encode_scip_index, import_scip_bytes, ScipDocument, ScipIndex,
    ScipOccurrence, ScipRelationship, ScipSymbolInfo, SCIP_ROLE_DEFINITION, SCIP_ROLE_IMPORT,
};
use mindfall::store::{MemoryInput, MindfallStore, RepoRegistration};
use mindfall::tokenizer::encode_boosted_sparse_terms;
use mongreldb_core::query::{Condition, Query};
use mongreldb_core::Value;
use serde_json::{json, Value as JsonValue};
use tempfile::tempdir;

fn make_mem(
    id: i64,
    tenant_id: i64,
    repo_id: i64,
    symbol_path: &str,
    content: &str,
    emb: &HashEmbeddingProvider,
) -> MemoryInput {
    let dense = emb.embed_one(content);
    MemoryInput {
        id,
        tenant_id,
        repo_id,
        state: "active".into(),
        memory_kind: "code".into(),
        origin_lineage_id: id,
        symbol_path: symbol_path.into(),
        content: content.into(),
        dense_vec: Some(dense),
        sparse_terms: encode_boosted_sparse_terms(content, 2.5),
        valid_from_ts: 100,
        valid_to_ts: VALID_OPEN_END,
        ingested_at: 100,
        superseded_by: None,
        trust_ring: Default::default(),
    }
}

fn open_edge_kinds(store: &MindfallStore, tenant_id: i64, repo_id: i64) -> Vec<String> {
    let rows = store
        .db()
        .query_for_current_principal(
            MEMORY_EDGES_TABLE,
            &Query {
                conditions: vec![
                    Condition::BitmapEq {
                        column_id: edge_col::TENANT_ID,
                        value: tenant_id.to_be_bytes().to_vec(),
                    },
                    Condition::BitmapEq {
                        column_id: edge_col::REPO_ID,
                        value: repo_id.to_be_bytes().to_vec(),
                    },
                    Condition::Range {
                        column_id: edge_col::VALID_TO_TS,
                        lo: VALID_OPEN_END,
                        hi: VALID_OPEN_END,
                    },
                ],
                limit: None,
                offset: 0,
            },
            None,
        )
        .unwrap();
    let mut kinds: Vec<String> = rows
        .into_iter()
        .filter_map(|r| match r.columns.get(&edge_col::EDGE_KIND) {
            Some(Value::Bytes(b)) => Some(String::from_utf8_lossy(b).into_owned()),
            _ => None,
        })
        .collect();
    kinds.sort();
    kinds
}

#[test]
fn p7_repo_registry_crud_validation_and_tenant_isolation() {
    let dir = tempdir().unwrap();
    let emb = HashEmbeddingProvider::new(64);
    let store = MindfallStore::create(dir.path(), 64).unwrap();

    // Auto-allocated IDs for tenant 1.
    let r1 = store
        .register_repo(&RepoRegistration {
            tenant_id: 1,
            repo_id: None,
            slug: "visorcraft/mindfall".into(),
            display_name: Some("Mindfall".into()),
            root_path: Some("/work/mindfall".into()),
            languages: vec!["Rust".into(), "python".into(), "rust".into()],
            git_commit: Some("abc1234".into()),
            now_ns: 1000,
        })
        .unwrap();
    assert_eq!(r1.repo_id, 1);
    assert_eq!(r1.languages, vec!["python", "rust"]);

    let r2 = store
        .register_repo(&RepoRegistration {
            tenant_id: 1,
            repo_id: None,
            slug: "visorcraft/mongreldb".into(),
            display_name: None,
            root_path: None,
            languages: vec!["rust".into()],
            git_commit: Some("def5678".into()),
            now_ns: 1100,
        })
        .unwrap();
    assert_eq!(r2.repo_id, 2);

    // Idempotent metadata update preserves repo_id & registered_at.
    let r1_upd = store
        .register_repo(&RepoRegistration {
            tenant_id: 1,
            repo_id: None,
            slug: "visorcraft/mindfall".into(),
            display_name: None,
            root_path: None,
            languages: vec![],
            git_commit: Some("fff9999".into()),
            now_ns: 2000,
        })
        .unwrap();
    assert_eq!(r1_upd.repo_id, 1);
    assert_eq!(r1_upd.registered_at, 1000);
    assert_eq!(r1_upd.updated_at, 2000);
    assert_eq!(r1_upd.display_name, "Mindfall");
    assert_eq!(r1_upd.git_commit, "fff9999");

    // Reject invalid slugs.
    for bad in [
        "",
        "../escape",
        "/leading",
        "trailing/",
        "a//b",
        "has space",
    ] {
        assert!(
            store
                .register_repo(&RepoRegistration {
                    tenant_id: 1,
                    repo_id: None,
                    slug: bad.into(),
                    display_name: None,
                    root_path: None,
                    languages: vec![],
                    git_commit: None,
                    now_ns: 3000,
                })
                .is_err(),
            "slug '{bad}' must be rejected"
        );
    }

    // Refuse rebinding existing slug to a different repo_id.
    assert!(store
        .register_repo(&RepoRegistration {
            tenant_id: 1,
            repo_id: Some(99),
            slug: "visorcraft/mindfall".into(),
            display_name: None,
            root_path: None,
            languages: vec![],
            git_commit: None,
            now_ns: 3000,
        })
        .is_err());

    // Refuse duplicate repo_id across two slugs in the same tenant.
    assert!(store
        .register_repo(&RepoRegistration {
            tenant_id: 1,
            repo_id: Some(1),
            slug: "visorcraft/other".into(),
            display_name: None,
            root_path: None,
            languages: vec![],
            git_commit: None,
            now_ns: 3000,
        })
        .is_err());

    // Tenant isolation: tenant 2 cannot see tenant 1 repos and can use repo_id=1 independently.
    let t2 = store
        .register_repo(&RepoRegistration {
            tenant_id: 2,
            repo_id: Some(1),
            slug: "other/private".into(),
            display_name: None,
            root_path: None,
            languages: vec![],
            git_commit: None,
            now_ns: 3100,
        })
        .unwrap();
    assert_eq!(t2.repo_id, 1);
    assert_eq!(store.list_repos(1).unwrap().len(), 2);
    assert_eq!(store.list_repos(2).unwrap().len(), 1);
    assert!(store
        .resolve_repo_slug(1, "other/private")
        .unwrap()
        .is_none());
    assert_eq!(
        store
            .resolve_repo_slug(1, "visorcraft/mongreldb")
            .unwrap()
            .unwrap()
            .repo_id,
        2
    );
    assert_eq!(
        store.resolve_repo_slug(1, "2").unwrap().unwrap().slug,
        "visorcraft/mongreldb"
    );

    // Active memory counts per repo.
    store
        .insert_memory(&make_mem(1, 1, 1, "a.rs", "fn a() {}", &emb))
        .unwrap();
    store
        .insert_memory(&make_mem(2, 1, 1, "b.rs", "fn b() {}", &emb))
        .unwrap();
    store
        .insert_memory(&make_mem(3, 1, 2, "c.rs", "fn c() {}", &emb))
        .unwrap();
    let counts = store.count_active_memories_by_repo(1, None).unwrap();
    assert_eq!(counts.get(&1), Some(&2));
    assert_eq!(counts.get(&2), Some(&1));

    // Reopen preserves registry cleanly.
    drop(store);
    let reopened = MindfallStore::open(dir.path()).unwrap();
    assert_eq!(reopened.list_repos(1).unwrap().len(), 2);
}

#[test]
fn p7_scip_protobuf_roundtrip_precedence_and_validation() {
    let idx = ScipIndex {
        project_root: "file:///repo".into(),
        tool_name: "rust-analyzer".into(),
        tool_version: "0.3.2000".into(),
        documents: vec![ScipDocument {
            relative_path: "src/lib.rs".into(),
            language: "rust".into(),
            occurrences: vec![
                ScipOccurrence {
                    start_line: 4,
                    end_line: 4,
                    symbol: "rust-analyzer cargo demo 0.1.0 alpha().".into(),
                    symbol_roles: SCIP_ROLE_DEFINITION,
                    syntax_kind: 16,
                },
                ScipOccurrence {
                    start_line: 10,
                    end_line: 12,
                    symbol: "rust-analyzer cargo demo 0.1.0 beta().".into(),
                    symbol_roles: 0,
                    syntax_kind: 15,
                },
            ],
            symbols: vec![ScipSymbolInfo {
                symbol: "rust-analyzer cargo demo 0.1.0 Impl#".into(),
                display_name: "Impl".into(),
                documentation: vec!["doc".into()],
                relationships: vec![ScipRelationship {
                    symbol: "rust-analyzer cargo demo 0.1.0 Trait#".into(),
                    is_reference: false,
                    is_implementation: true,
                    is_type_definition: false,
                    is_definition: false,
                }],
                enclosing_symbol: String::new(),
            }],
        }],
        external_symbols: vec![],
    };
    let encoded = encode_scip_index(&idx);
    let decoded = decode_scip_index(&encoded).unwrap();
    assert_eq!(decoded, idx);

    // Manually encode an Occurrence with deprecated packed `range=[2, 0, 5]` (field 1)
    // AND typed `SingleLineRange { line: 9 }` (field 8); typed_range must win.
    let mut occ_bytes = Vec::new();
    // field 1, wire type 2 (packed varints): 0x0a, len 3, [2, 0, 5]
    occ_bytes.extend_from_slice(&[0x0a, 0x03, 2, 0, 5]);
    // field 8, wire type 2: (8 << 3) | 2 = 0x42, len 2, field 1 varint 9 = [0x08, 9]
    occ_bytes.extend_from_slice(&[0x42, 0x02, 0x08, 9]);
    // field 2 (symbol), wire type 2: "sym"
    occ_bytes.extend_from_slice(&[0x12, 0x03, b's', b'y', b'm']);
    // Wrap in Document (field 1 path, field 2 occ) and Index (field 2 doc).
    let mut doc_bytes = vec![0x0a, 0x03, b'a', b'.', b'r'];
    doc_bytes.push(0x12);
    doc_bytes.push(occ_bytes.len() as u8);
    doc_bytes.extend_from_slice(&occ_bytes);
    let mut idx_bytes = vec![0x12, doc_bytes.len() as u8];
    idx_bytes.extend_from_slice(&doc_bytes);
    let d2 = decode_scip_index(&idx_bytes).unwrap();
    assert_eq!(d2.documents[0].occurrences[0].start_line, 9);
    assert_eq!(d2.documents[0].occurrences[0].end_line, 9);

    // Deprecated unpacked 4-element range `[3, 0, 7, 1]`.
    let mut occ_unpacked = Vec::new();
    for v in [3u8, 0, 7, 1] {
        occ_unpacked.extend_from_slice(&[0x08, v]);
    }
    let mut doc2 = vec![0x12, occ_unpacked.len() as u8];
    doc2.extend_from_slice(&occ_unpacked);
    let mut idx2 = vec![0x12, doc2.len() as u8];
    idx2.extend_from_slice(&doc2);
    let d3 = decode_scip_index(&idx2).unwrap();
    assert_eq!(d3.documents[0].occurrences[0].start_line, 3);
    assert_eq!(d3.documents[0].occurrences[0].end_line, 7);

    // Malformed payloads must fail closed.
    assert!(decode_scip_index(&[0x80]).is_err()); // truncated varint
    assert!(decode_scip_index(&[0x0a, 0x10, 0x01]).is_err()); // length overflow
    assert!(decode_scip_index(&[0x0b]).is_err()); // bad wire type 3
    assert!(decode_scip_index(&[0x0a, 0x02, 0xff, 0xfe]).is_err()); // invalid UTF-8 in metadata submessage (invalid tag/wt)
}

#[test]
fn p7_scip_import_reconciles_bitemporally_and_preserves_structural_edges() {
    let dir = tempdir().unwrap();
    let repo = tempdir().unwrap();
    fs::create_dir_all(repo.path().join("src")).unwrap();
    fs::write(
        repo.path().join("src/a.rs"),
        "pub fn alpha_entry() {\n    beta_target();\n}\n",
    )
    .unwrap();
    fs::write(
        repo.path().join("src/b.rs"),
        "pub trait Runner {}\npub struct Worker;\nimpl Runner for Worker {}\npub fn beta_target() {}\n",
    )
    .unwrap();

    let emb = HashEmbeddingProvider::new(64);
    let store = MindfallStore::create(dir.path(), 64).unwrap();
    let _sync = sync_repo_structural_with_edges(&store, &emb, repo.path(), 1, 1, 1_000).unwrap();
    let before_kinds = open_edge_kinds(&store, 1, 1);
    assert!(before_kinds.iter().any(|k| k == "defines"));
    assert!(before_kinds.iter().any(|k| k == "parent_of"));

    let sym_alpha = "rust-analyzer cargo app 0.1.0 alpha_entry().";
    let sym_beta = "rust-analyzer cargo app 0.1.0 beta_target().";
    let sym_trait = "rust-analyzer cargo app 0.1.0 Runner#";
    let sym_worker = "rust-analyzer cargo app 0.1.0 Worker#";

    let scip1 = ScipIndex {
        project_root: "file:///app".into(),
        tool_name: "rust-analyzer".into(),
        tool_version: "0.3".into(),
        documents: vec![
            ScipDocument {
                relative_path: "src/a.rs".into(),
                language: "rust".into(),
                occurrences: vec![
                    ScipOccurrence {
                        start_line: 0,
                        end_line: 0,
                        symbol: sym_alpha.into(),
                        symbol_roles: SCIP_ROLE_DEFINITION,
                        syntax_kind: 16,
                    },
                    ScipOccurrence {
                        start_line: 1,
                        end_line: 1,
                        symbol: sym_beta.into(),
                        symbol_roles: 0,
                        syntax_kind: 15,
                    },
                    ScipOccurrence {
                        start_line: 0,
                        end_line: 0,
                        symbol: sym_trait.into(),
                        symbol_roles: SCIP_ROLE_IMPORT,
                        syntax_kind: 19,
                    },
                ],
                symbols: vec![],
            },
            ScipDocument {
                relative_path: "src/b.rs".into(),
                language: "rust".into(),
                occurrences: vec![
                    ScipOccurrence {
                        start_line: 0,
                        end_line: 0,
                        symbol: sym_trait.into(),
                        symbol_roles: SCIP_ROLE_DEFINITION,
                        syntax_kind: 19,
                    },
                    ScipOccurrence {
                        start_line: 1,
                        end_line: 1,
                        symbol: sym_worker.into(),
                        symbol_roles: SCIP_ROLE_DEFINITION,
                        syntax_kind: 19,
                    },
                    ScipOccurrence {
                        start_line: 3,
                        end_line: 3,
                        symbol: sym_beta.into(),
                        symbol_roles: SCIP_ROLE_DEFINITION,
                        syntax_kind: 16,
                    },
                ],
                symbols: vec![ScipSymbolInfo {
                    symbol: sym_worker.into(),
                    display_name: "Worker".into(),
                    documentation: vec![],
                    relationships: vec![ScipRelationship {
                        symbol: sym_trait.into(),
                        is_reference: false,
                        is_implementation: true,
                        is_type_definition: false,
                        is_definition: false,
                    }],
                    enclosing_symbol: String::new(),
                }],
            },
        ],
        external_symbols: vec![],
    };

    let bytes1 = encode_scip_index(&scip1);
    let rep1 = import_scip_bytes(&store, &bytes1, 1, 1, 2_000).unwrap();
    assert!(
        rep1.edges_added >= 2,
        "expected calls + scip_imports edges: {rep1:?}"
    );
    let after1 = open_edge_kinds(&store, 1, 1);
    assert!(after1.iter().any(|k| k == "calls"));
    assert!(after1.iter().any(|k| k == "scip_imports"));
    assert!(after1.iter().any(|k| k == "defines"));

    // Idempotent re-import: zero added, zero closed.
    let rep2 = import_scip_bytes(&store, &bytes1, 1, 1, 3_000).unwrap();
    assert_eq!(rep2.edges_added, 0);
    assert_eq!(rep2.edges_closed, 0);
    assert_eq!(rep2.edges_unchanged, rep1.edges_added);

    // Modified SCIP removing the `calls` edge closes it bi-temporally without touching `defines`.
    let mut scip2 = scip1;
    scip2.documents[0]
        .occurrences
        .retain(|o| o.symbol != sym_beta);
    let rep3 = import_scip_bytes(&store, &encode_scip_index(&scip2), 1, 1, 4_000).unwrap();
    assert_eq!(rep3.edges_closed, 1);
    assert_eq!(rep3.edges_added, 0);
    let after3 = open_edge_kinds(&store, 1, 1);
    assert!(!after3.iter().any(|k| k == "calls"));
    assert!(after3.iter().any(|k| k == "defines"));

    // Re-running structural sync preserves remaining SCIP edges (`scip_imports`).
    let _sync2 = sync_repo_structural_with_edges(&store, &emb, repo.path(), 1, 1, 5_000).unwrap();
    let after_sync = open_edge_kinds(&store, 1, 1);
    assert!(after_sync.iter().any(|k| k == "scip_imports"));
    assert!(after_sync.iter().any(|k| k == "defines"));
}

#[test]
fn p7_explore_call_paths_blast_radius_security_and_protocol_graph_summary() {
    let dir = tempdir().unwrap();
    let emb = HashEmbeddingProvider::new(64);
    let store = MindfallStore::create(dir.path(), 64).unwrap();

    store
        .register_repo(&RepoRegistration {
            tenant_id: 1,
            repo_id: Some(1),
            slug: "acme/payments".into(),
            display_name: None,
            root_path: None,
            languages: vec!["rust".into()],
            git_commit: None,
            now_ns: 50,
        })
        .unwrap();
    store
        .register_repo(&RepoRegistration {
            tenant_id: 1,
            repo_id: Some(2),
            slug: "acme/inventory".into(),
            display_name: None,
            root_path: None,
            languages: vec!["rust".into()],
            git_commit: None,
            now_ns: 50,
        })
        .unwrap();

    // E(10) -> A(11) -> B(12) -> C(13), D(14) -> B(12), plus cycle C(13) -> B(12).
    // Also cross-tenant X(20) -> B(12) and retired R(21) -> B(12).
    store
        .insert_memory(&make_mem(
            10,
            1,
            1,
            "src/e.rs::top",
            "fn top() { a_fn(); }",
            &emb,
        ))
        .unwrap();
    store
        .insert_memory(&make_mem(
            11,
            1,
            1,
            "src/a.rs::a_fn",
            "fn a_fn() { target_b(); }",
            &emb,
        ))
        .unwrap();
    store
        .insert_memory(&make_mem(
            12,
            1,
            1,
            "src/b.rs::target_b",
            "pub fn target_b() { target_b_unique_entry(); c_fn(); }",
            &emb,
        ))
        .unwrap();
    store
        .insert_memory(&make_mem(
            13,
            1,
            2,
            "src/c.rs::c_fn",
            "pub fn c_fn() { reserve_stock(); }",
            &emb,
        ))
        .unwrap();
    store
        .insert_memory(&make_mem(
            14,
            1,
            1,
            "src/d.rs::d_fn",
            "fn d_fn() { target_b(); }",
            &emb,
        ))
        .unwrap();
    store
        .insert_memory(&make_mem(
            20,
            2,
            1,
            "src/secret.rs::x",
            "secret_tenant_two",
            &emb,
        ))
        .unwrap();
    store
        .insert_memory(&make_mem(
            21,
            1,
            1,
            "src/old.rs::retired",
            "old_retired_fn",
            &emb,
        ))
        .unwrap();
    store.retire_memory(21, 150).unwrap();

    insert_edge_batch(
        &store,
        &[
            EdgeInput {
                edge_id: 100,
                tenant_id: 1,
                repo_id: 1,
                src_memory_id: 10,
                dst_memory_id: 11,
                edge_kind: "calls".into(),
                weight: 1.0,
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
            },
            EdgeInput {
                edge_id: 101,
                tenant_id: 1,
                repo_id: 1,
                src_memory_id: 11,
                dst_memory_id: 12,
                edge_kind: "calls".into(),
                weight: 1.0,
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
            },
            EdgeInput {
                edge_id: 102,
                tenant_id: 1,
                repo_id: 1,
                src_memory_id: 12,
                dst_memory_id: 13,
                edge_kind: "calls".into(),
                weight: 1.0,
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
            },
            EdgeInput {
                edge_id: 103,
                tenant_id: 1,
                repo_id: 1,
                src_memory_id: 14,
                dst_memory_id: 12,
                edge_kind: "calls".into(),
                weight: 1.0,
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
            },
            // Cycle back-edge C -> B.
            EdgeInput {
                edge_id: 104,
                tenant_id: 1,
                repo_id: 1,
                src_memory_id: 13,
                dst_memory_id: 12,
                edge_kind: "calls".into(),
                weight: 1.0,
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
            },
            // Cross-tenant forbidden edge.
            EdgeInput {
                edge_id: 105,
                tenant_id: 1,
                repo_id: 1,
                src_memory_id: 20,
                dst_memory_id: 12,
                edge_kind: "calls".into(),
                weight: 5.0,
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
            },
            // Retired node edge.
            EdgeInput {
                edge_id: 106,
                tenant_id: 1,
                repo_id: 1,
                src_memory_id: 21,
                dst_memory_id: 12,
                edge_kind: "calls".into(),
                weight: 5.0,
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
            },
        ],
    )
    .unwrap();

    // Multi-repo explore across authorized repos [1, 2].
    let allowed: HashSet<i64> = [1, 2].into_iter().collect();
    let bundle = explore_codebase(
        &store,
        Some(Arc::new(emb.clone())),
        &ExploreRequest {
            query: "target_b target_b_unique_entry".into(),
            symbols: vec!["target_b".into(), "target_b_unique_entry".into()],
            tenant_id: 1,
            allowed_repos: Some(allowed.clone()),
            repo_id: None,
            now_ns: 200,
            limit: 3,
            max_call_depth: 2,
            max_blast_radius: 12,
            ..Default::default()
        },
    )
    .unwrap();
    let entry_b = bundle.entries.iter().find(|e| e.memory_id == 12).unwrap();
    assert_eq!(entry_b.repo_slug.as_deref(), Some("acme/payments"));
    let caller_ids: HashSet<i64> = entry_b.callers.iter().map(|r| r.memory_id).collect();
    assert!(caller_ids.contains(&11) && caller_ids.contains(&14) && caller_ids.contains(&13));
    assert!(!caller_ids.contains(&20) && !caller_ids.contains(&21));
    assert_eq!(entry_b.callees.len(), 1);
    assert_eq!(entry_b.callees[0].memory_id, 13);
    let dep_ids: HashSet<i64> = entry_b.dependents.iter().map(|r| r.memory_id).collect();
    assert!(
        dep_ids.contains(&10),
        "2-hop upstream caller 10 must be in blast radius"
    );
    assert!(!dep_ids.contains(&20) && !dep_ids.contains(&21));
    assert!(!entry_b.call_paths.is_empty());

    let compact = bundle.to_compact_text();
    assert!(compact.contains("graph: callers="));
    assert!(!compact.contains("secret_tenant_two"));

    // Restricting allowed_repos to {1} hides cross-repo callee C(13, repo 2).
    let single = explore_codebase(
        &store,
        Some(Arc::new(emb.clone())),
        &ExploreRequest {
            query: "target_b target_b_unique_entry".into(),
            symbols: vec!["target_b".into(), "target_b_unique_entry".into()],
            tenant_id: 1,
            allowed_repos: Some([1].into_iter().collect()),
            repo_id: Some(1),
            now_ns: 200,
            limit: 1,
            max_call_depth: 2,
            max_blast_radius: 12,
            ..Default::default()
        },
    )
    .unwrap();
    let b1 = single.entries.iter().find(|e| e.memory_id == 12).unwrap();
    assert!(
        b1.callees.is_empty(),
        "repo 2 callee must not leak when restricted to repo 1"
    );

    // ProtocolExecutor graph_summary appears on hybrid query (without [mem:...] inside graph line)
    // and stays absent on mode="exact".
    let ctx = ProtocolContext {
        tenant_id: 1,
        default_repo_id: 1,
        allowed_repos: Some(allowed),
        now_ns: 200,
        default_limit: 1,
        expand_graph_neighbors: true,
        touch_stats_on_query: false,
        ..Default::default()
    };
    let exec = ProtocolExecutor::new(&store, Some(Arc::new(emb.clone())), ctx);
    let hyb = exec
        .execute_span(
            r#"<mem_query mode="hybrid" limit="1">target_b target_b_unique_entry</mem_query>"#,
        )
        .unwrap();
    let ProtocolOutcome::Query { hits, .. } = &hyb else {
        panic!("expected query outcome");
    };
    let gs = hits[0].graph_summary.as_deref().unwrap();
    assert!(gs.contains("callers="));
    assert!(gs.contains("blast_radius="));
    assert!(
        !gs.contains("[mem:"),
        "graph_summary must never emit [mem:<id>] tokens"
    );
    assert!(hyb.to_xml().contains("graph: callers="));

    let exact = exec
        .execute_span(
            r#"<mem_query mode="exact" limit="1">target_b target_b_unique_entry</mem_query>"#,
        )
        .unwrap();
    let ProtocolOutcome::Query { hits: eh, .. } = exact else {
        panic!("expected exact query outcome");
    };
    assert!(eh[0].graph_summary.is_none());
}

#[test]
fn p7_mcp_stdio_protocol_and_write_gating() {
    let dir = tempdir().unwrap();
    let emb = Arc::new(HashEmbeddingProvider::new(64));
    let store = MindfallStore::create(dir.path(), 64).unwrap();
    store
        .register_repo(&RepoRegistration {
            tenant_id: 1,
            repo_id: Some(1),
            slug: "acme/core".into(),
            display_name: Some("Core".into()),
            root_path: None,
            languages: vec!["rust".into()],
            git_commit: Some("111aaaa".into()),
            now_ns: 100,
        })
        .unwrap();
    store
        .insert_memory(&make_mem(
            1,
            1,
            1,
            "src/main.rs::boot",
            "fn boot() { start_engine(); }",
            &emb,
        ))
        .unwrap();

    let requests = [
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}),
        json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
        json!({"jsonrpc":"2.0","id":2,"method":"ping"}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/list"}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mindfall_list_repos","arguments":{}}}),
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mindfall_explore","arguments":{"query":"start_engine","repo":"acme/core"}}}),
        json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"mindfall_query","arguments":{"query":"start_engine","repo":"acme/core"}}}),
        json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"mindfall_write","arguments":{"kind":"note","symbol":"n/1","content":"blocked"}}}),
        json!({"jsonrpc":"2.0","id":8,"method":"unknown/method"}),
    ];
    let mut input = requests
        .iter()
        .map(|v| serde_json::to_string(v).unwrap())
        .collect::<Vec<_>>()
        .join("\n");
    input.push_str("\n{not valid json\n");

    let mut out_bytes = Vec::new();
    let mut ro_ctx = McpServerContext {
        store: &store,
        embedder: emb.clone(),
        embed_cache_stats: None,
        turn_ledger: None,
        config: McpServerConfig {
            tenant_id: 1,
            default_repo_id: 1,
            allow_writes: false,
            allow_retire: false,
            now_ns: Some(500),
            guarded_supersede: false,
            ..Default::default()
        },
    };
    serve_mcp_stdio(
        BufReader::new(Cursor::new(input.as_bytes())),
        &mut out_bytes,
        &mut ro_ctx,
    )
    .unwrap();

    let lines: Vec<JsonValue> = String::from_utf8(out_bytes)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    // 8 id'd requests + 1 parse error (notification emitted zero output).
    assert_eq!(lines.len(), 9);
    assert_eq!(lines[0]["id"], 1);
    assert_eq!(lines[0]["result"]["serverInfo"]["name"], "mindfall");
    assert_eq!(lines[1]["id"], 2);
    assert_eq!(lines[2]["id"], 3);
    assert_eq!(lines[2]["result"]["tools"].as_array().unwrap().len(), 5);
    assert!(lines[2]["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .any(|t| t["name"] == "mindfall_get"));
    assert_eq!(lines[3]["id"], 4);
    assert!(lines[3]["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("acme/core"));
    assert_eq!(lines[4]["id"], 5);
    assert!(lines[4]["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("start_engine"));
    assert_eq!(lines[5]["id"], 6);
    assert!(lines[5]["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("<mem_result"));
    assert!(lines[5]["result"].get("_meta").is_none());
    assert_eq!(lines[6]["id"], 7);
    assert_eq!(lines[6]["result"]["isError"], true);
    assert_eq!(lines[7]["id"], 8);
    assert_eq!(lines[7]["error"]["code"], -32601);
    assert_eq!(lines[8]["error"]["code"], -32700);

    // When embed_cache_stats callback is wired, mindfall_query includes _meta.embedding_cache.
    {
        let meta_req = format!(
            "{}\n",
            json!({"jsonrpc":"2.0","id":99,"method":"tools/call","params":{"name":"mindfall_query","arguments":{"query":"start_engine","mode":"hybrid","limit":2}}})
        );
        let mut meta_out = Vec::new();
        let mut meta_ctx = McpServerContext {
            store: &store,
            embedder: emb.clone(),
            embed_cache_stats: Some(Arc::new(|| mindfall::EmbedCacheStats {
                capacity: 1024,
                max_bytes: 8 * 1024 * 1024,
                entries: 3,
                resident_bytes: 9_600,
                hits: 7,
                misses: 3,
                evictions: 1,
            })),
            turn_ledger: None,
            config: McpServerConfig {
                tenant_id: 1,
                default_repo_id: 1,
                allow_writes: false,
                allow_retire: false,
                now_ns: Some(500),
                guarded_supersede: false,
                ..Default::default()
            },
        };
        serve_mcp_stdio(
            BufReader::new(Cursor::new(meta_req.as_bytes())),
            &mut meta_out,
            &mut meta_ctx,
        )
        .unwrap();
        let meta_resp: JsonValue = serde_json::from_slice(&meta_out).unwrap();
        assert_eq!(meta_resp["id"], 99);
        assert_eq!(
            meta_resp["result"]["_meta"]["embedding_cache"]["capacity"],
            1024
        );
        assert_eq!(meta_resp["result"]["_meta"]["embedding_cache"]["hits"], 7);
        assert_eq!(meta_resp["result"]["_meta"]["embedding_cache"]["misses"], 3);
        assert_eq!(
            meta_resp["result"]["_meta"]["embedding_cache"]["evictions"],
            1
        );
        assert_eq!(
            meta_resp["result"]["_meta"]["embedding_cache"]["entries"],
            3
        );
        assert_eq!(
            meta_resp["result"]["_meta"]["embedding_cache"]["resident_bytes"],
            9_600
        );
    }

    // Write-enabled MCP writes durably with TurnLedger verification.
    let ledger = Arc::new(Mutex::new(
        TurnLedger::open_and_recover(dir.path(), None, &[]).unwrap(),
    ));
    let write_req = format!(
        "{}\n",
        json!({"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"mindfall_write","arguments":{"kind":"note","symbol":"decision/mcp","content":"MCP writes enabled","repo":"acme/core"}}})
    );
    let mut w_out = Vec::new();
    let mut rw_ctx = McpServerContext {
        store: &store,
        embedder: emb,
        embed_cache_stats: None,
        turn_ledger: Some(ledger),
        config: McpServerConfig {
            tenant_id: 1,
            default_repo_id: 1,
            allow_writes: true,
            allow_retire: false,
            now_ns: Some(600),
            guarded_supersede: false,
            ..Default::default()
        },
    };
    serve_mcp_stdio(
        BufReader::new(Cursor::new(write_req.as_bytes())),
        &mut w_out,
        &mut rw_ctx,
    )
    .unwrap();
    let w_resp: JsonValue = serde_json::from_slice(&w_out).unwrap();
    assert_eq!(w_resp["id"], 10);
    assert!(w_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("status=\"ok\""));
    let (rep, _) = TurnLedger::verify_existing_dir(dir.path(), None).unwrap();
    assert_eq!(rep.entries_verified, 1);
}

#[test]
fn p7_cli_end_to_end_registry_scip_explore_and_mcp_stdout_clean() {
    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    let db_dir = tempdir().unwrap();
    let repo_dir = tempdir().unwrap();
    fs::create_dir_all(repo_dir.path().join("src")).unwrap();
    fs::write(
        repo_dir.path().join("src/main.rs"),
        "fn main() { compute_checksum(); }\nfn compute_checksum() -> u32 { 42 }\n",
    )
    .unwrap();

    // Sync + auto-register repo slug.
    let s1 = Command::new(bin)
        .args([
            "--db",
            db_dir.path().to_str().unwrap(),
            "--allow-hash-embedder",
            "--sync-repo",
            repo_dir.path().to_str().unwrap(),
            "--structural",
            "--repo-slug",
            "visorcraft/demo",
        ])
        .output()
        .unwrap();
    assert!(
        s1.status.success(),
        "sync failed: {}",
        String::from_utf8_lossy(&s1.stderr)
    );

    // --list-repos runs without embedder flags.
    let lr = Command::new(bin)
        .args(["--db", db_dir.path().to_str().unwrap(), "--list-repos"])
        .output()
        .unwrap();
    assert!(
        lr.status.success(),
        "list-repos failed: {}",
        String::from_utf8_lossy(&lr.stderr)
    );
    let lr_json: JsonValue = serde_json::from_slice(&lr.stdout).unwrap();
    assert_eq!(lr_json[0]["slug"], "visorcraft/demo");
    assert!(lr_json[0]["active_memories"].as_u64().unwrap() >= 1);

    // --import-scip runs without embedder flags.
    let scip_path = db_dir.path().join("index.scip");
    let scip_idx = ScipIndex {
        project_root: "file:///demo".into(),
        tool_name: "rust-analyzer".into(),
        tool_version: "0.3".into(),
        documents: vec![ScipDocument {
            relative_path: "src/main.rs".into(),
            language: "rust".into(),
            occurrences: vec![ScipOccurrence {
                start_line: 1,
                end_line: 1,
                symbol: "rust-analyzer cargo demo 0.1.0 compute_checksum().".into(),
                symbol_roles: SCIP_ROLE_DEFINITION,
                syntax_kind: 16,
            }],
            symbols: vec![],
        }],
        external_symbols: vec![],
    };
    fs::write(&scip_path, encode_scip_index(&scip_idx)).unwrap();
    let imp = Command::new(bin)
        .args([
            "--db",
            db_dir.path().to_str().unwrap(),
            "--repo-slug",
            "visorcraft/demo",
            "--import-scip",
            scip_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        imp.status.success(),
        "import-scip failed: {}",
        String::from_utf8_lossy(&imp.stderr)
    );
    let imp_json: JsonValue = serde_json::from_slice(&imp.stdout).unwrap();
    assert_eq!(imp_json["documents_parsed"], 1);
    assert_eq!(imp_json["definitions_mapped"], 1);

    // --explore --json returns valid JSON bundle.
    let exp = Command::new(bin)
        .args([
            "--db",
            db_dir.path().to_str().unwrap(),
            "--allow-hash-embedder",
            "--explore",
            "compute_checksum",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        exp.status.success(),
        "explore failed: {}",
        String::from_utf8_lossy(&exp.stderr)
    );
    let exp_json: JsonValue = serde_json::from_slice(&exp.stdout).unwrap();
    assert!(!exp_json["entries"].as_array().unwrap().is_empty());

    // --mcp stdout must contain strictly valid JSON-RPC frames (zero banners/warnings).
    let mut child = Command::new(bin)
        .args([
            "--db",
            db_dir.path().to_str().unwrap(),
            "--allow-hash-embedder",
            "--mcp",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mindfall_list_repos","arguments":{}}})
        )
        .unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "mcp failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout_str = String::from_utf8(out.stdout).unwrap();
    let frames: Vec<JsonValue> = stdout_str
        .lines()
        .map(|l| serde_json::from_str(l).expect("stdout must contain strictly JSON-RPC frames"))
        .collect();
    assert_eq!(frames.len(), 2);
    assert_eq!(
        frames[1]["result"]["structuredContent"]["repos"][0]["slug"],
        "visorcraft/demo"
    );

    // R9 P2-08: --mcp combined with --list-repos must fail closed.
    let bad_combo = Command::new(bin)
        .args([
            "--db",
            db_dir.path().to_str().unwrap(),
            "--allow-hash-embedder",
            "--mcp",
            "--list-repos",
        ])
        .output()
        .unwrap();
    assert!(!bad_combo.status.success());

    // R9 N-02: --list-repos on missing DB must fail closed without creating a DB.
    let missing_dir = tempdir().unwrap();
    let missing_db = missing_dir.path().join("does_not_exist");
    let miss_out = Command::new(bin)
        .args(["--db", missing_db.to_str().unwrap(), "--list-repos"])
        .output()
        .unwrap();
    assert!(!miss_out.status.success());
    assert!(!missing_db.join("_meta").exists());
}

#[test]
fn p7_r9_regression_suite_legacy_repo_scip_guards_explore_budget_and_mcp() {
    use mindfall::protocol::{budget_query_hits, CitedHit};
    use mindfall::scip::import_scip_index;

    let dir = tempdir().unwrap();
    let emb = Arc::new(HashEmbeddingProvider::new(64));
    let store = MindfallStore::create(dir.path(), 64).unwrap();

    // P0-03: legacy unregistered memories under repo_id=1 must be reserved on auto-allocation.
    store
        .insert_memory(&make_mem(
            1,
            1,
            1,
            "legacy/a.rs",
            "fn legacy_unregistered() {}",
            &emb,
        ))
        .unwrap();
    let reg = store
        .register_repo(&RepoRegistration {
            tenant_id: 1,
            repo_id: None,
            slug: "visorcraft/new-checkout".into(),
            display_name: None,
            root_path: None,
            languages: vec!["rust".into()],
            git_commit: None,
            now_ns: 100,
        })
        .unwrap();
    assert_eq!(
        reg.repo_id, 2,
        "auto-allocation must skip legacy unregistered repo_id=1"
    );

    // N-01: purely numeric slugs must be rejected.
    assert!(store
        .register_repo(&RepoRegistration {
            tenant_id: 1,
            repo_id: None,
            slug: "12345".into(),
            display_name: None,
            root_path: None,
            languages: vec![],
            git_commit: None,
            now_ns: 101,
        })
        .is_err());

    // P1-07 / P2-01 / P2-02: empty & 0-definition SCIP fail closed; weight change versions; non-monotonic rejected.
    store
        .insert_memory(&make_mem(
            2,
            1,
            2,
            "src/a.rs",
            "file: src/a.rs (lines 1-5)\nfn a() { b(); }",
            &emb,
        ))
        .unwrap();
    store
        .insert_memory(&make_mem(
            3,
            1,
            2,
            "src/b.rs",
            "file: src/b.rs (lines 1-5)\nfn b() {}",
            &emb,
        ))
        .unwrap();
    let valid_scip = ScipIndex {
        project_root: "file:///r".into(),
        tool_name: "ra".into(),
        tool_version: "1".into(),
        documents: vec![
            ScipDocument {
                relative_path: "src/a.rs".into(),
                language: "rust".into(),
                occurrences: vec![ScipOccurrence {
                    start_line: 0,
                    end_line: 0,
                    symbol: "sym::b().".into(),
                    symbol_roles: 0,
                    syntax_kind: 15,
                }],
                symbols: vec![],
            },
            ScipDocument {
                relative_path: "src/b.rs".into(),
                language: "rust".into(),
                occurrences: vec![ScipOccurrence {
                    start_line: 0,
                    end_line: 0,
                    symbol: "sym::b().".into(),
                    symbol_roles: SCIP_ROLE_DEFINITION,
                    syntax_kind: 16,
                }],
                symbols: vec![],
            },
        ],
        external_symbols: vec![],
    };
    let rep_ok = import_scip_index(&store, &valid_scip, 1, 2, 1000).unwrap();
    assert_eq!(rep_ok.edges_added, 1);
    assert!(import_scip_bytes(&store, &[], 1, 2, 1100).is_err());
    let unrelated = ScipIndex {
        project_root: "file:///other".into(),
        tool_name: "ra".into(),
        tool_version: "1".into(),
        documents: vec![ScipDocument {
            relative_path: "other/x.rs".into(),
            language: "rust".into(),
            occurrences: vec![ScipOccurrence {
                start_line: 0,
                end_line: 0,
                symbol: "sym::unrelated().".into(),
                symbol_roles: SCIP_ROLE_DEFINITION,
                syntax_kind: 16,
            }],
            symbols: vec![],
        }],
        external_symbols: vec![],
    };
    assert!(import_scip_index(&store, &unrelated, 1, 2, 1200).is_err());
    assert_eq!(open_edge_kinds(&store, 1, 2), vec!["calls"]);

    // Non-monotonic reconciliation timestamp rejected (P2-01).
    let mut desired = std::collections::BTreeMap::new();
    assert!(store
        .reconcile_edges_atomic(1, 2, &["calls"], &desired, 1000)
        .is_err());
    // Weight change versions the edge cleanly at monotonic timestamp.
    desired.insert((2, 3, "calls".into()), 2.0);
    let (added, unchanged, closed) = store
        .reconcile_edges_atomic(1, 2, &["calls"], &desired, 2000)
        .unwrap();
    assert_eq!((added, unchanged, closed), (1, 0, 1));

    // P2-02: malformed 2-elem deprecated range rejected.
    let bad_occ = vec![0x0a, 0x02, 1, 2]; // packed range len=2
    let bad_doc = [vec![0x12, bad_occ.len() as u8], bad_occ].concat();
    let bad_idx = [vec![0x12, bad_doc.len() as u8], bad_doc].concat();
    assert!(decode_scip_index(&bad_idx).is_err());

    // P2-03 & P2-04: edge repo_id allowlist and future-dated active exclusion in explore_codebase.
    let mut future_mem = make_mem(
        40,
        1,
        2,
        "src/future.rs",
        "fn future_only_symbol() {}",
        &emb,
    );
    future_mem.valid_from_ts = 999_999;
    store.insert_memory(&future_mem).unwrap();
    insert_edge_batch(
        &store,
        &[EdgeInput {
            edge_id: 900,
            tenant_id: 1,
            repo_id: 99, // excluded repo owning the edge
            src_memory_id: 2,
            dst_memory_id: 3,
            edge_kind: "references".into(),
            weight: 1.0,
            valid_from_ts: 100,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 100,
        }],
    )
    .unwrap();
    let exp = explore_codebase(
        &store,
        Some(emb.clone()),
        &ExploreRequest {
            query: "future_only_symbol".into(),
            symbols: vec!["future_only_symbol".into()],
            tenant_id: 1,
            allowed_repos: Some([2].into_iter().collect()),
            repo_id: None,
            now_ns: 2000,
            limit: 5,
            max_call_depth: 2,
            max_blast_radius: 12,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(exp.entries.iter().all(|e| e.memory_id != 40));
    let exp_b = explore_codebase(
        &store,
        Some(emb.clone()),
        &ExploreRequest {
            query: "fn a".into(),
            tenant_id: 1,
            allowed_repos: Some([2].into_iter().collect()),
            repo_id: None,
            now_ns: 2000,
            limit: 5,
            max_call_depth: 2,
            max_blast_radius: 12,
            ..Default::default()
        },
    )
    .unwrap();
    if let Some(ea) = exp_b.entries.iter().find(|e| e.memory_id == 2) {
        assert!(
            ea.callees.iter().all(|c| c.edge_kind != "references"),
            "edge owned by excluded repo 99 must not leak"
        );
    }

    // P2-07: budget_query_hits sheds huge graph_summary before losing primary hit.
    let mut hits = vec![CitedHit {
        id: 2,
        repo_id: 2,
        state: "active".into(),
        memory_kind: "code".into(),
        symbol_path: "src/a.rs".into(),
        valid_from_ts: 100,
        valid_to_ts: VALID_OPEN_END,
        trust_ring: Default::default(),
        score: 1.0,
        content: "short body".into(),
        neighbors: vec![],
        graph_summary: Some("callers=".to_string() + &"very_long_symbol_name_".repeat(80)),
    }];
    budget_query_hits(&mut hits, "short", &[], 60);
    assert!(
        hits[0].graph_summary.is_none(),
        "oversized graph_summary must be shed under tight token budget"
    );

    // P1-04, P1-05, P2-05: MCP cross-repo supersede, malformed arg types, mode/as_of validation.
    let reqs = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mindfall_write","arguments":{"kind":"note","symbol":"x","content":"y","repo":"visorcraft/new-checkout","supersede_id":1}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mindfall_write","arguments":{"kind":"note","symbol":"x","content":"y","repo":123}}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mindfall_write","arguments":{"kind":"note","symbol":"x","content":"y","supersede_id":"not-an-int"}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mindfall_query","arguments":{"query":"a","mode":"as_of"}}}),
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mindfall_query","arguments":{"query":"a","mode":"hybrid","as_of":"100"}}}),
    ];
    let inp = reqs
        .iter()
        .map(|v| serde_json::to_string(v).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let mut out = Vec::new();
    let mut ctx = McpServerContext {
        store: &store,
        embedder: emb,
        embed_cache_stats: None,
        turn_ledger: None,
        config: McpServerConfig {
            tenant_id: 1,
            default_repo_id: 2,
            allow_writes: true,
            allow_retire: false,
            now_ns: Some(3000),
            guarded_supersede: false,
            ..Default::default()
        },
    };
    serve_mcp_stdio(
        BufReader::new(Cursor::new(inp.as_bytes())),
        &mut out,
        &mut ctx,
    )
    .unwrap();
    let resps: Vec<JsonValue> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(resps.len(), 5);
    for (i, r) in resps.iter().enumerate() {
        assert_eq!(
            r["result"]["isError"],
            true,
            "request {} must fail closed: {r}",
            i + 1
        );
    }
    // Verify legacy memory 1 was NOT superseded.
    assert_eq!(store.get_memory(1).unwrap().unwrap().state, "active");
}

#[test]
fn p05_cli_embedder_fingerprint_enforcement_and_explicit_migration() {
    let bin = env!("CARGO_BIN_EXE_mindfall_runtime");
    let db_dir = tempdir().unwrap();

    // First open via an embedder-requiring command writes _mindfall_embedder_fp.json for dim=64.
    let s1 = Command::new(bin)
        .args([
            "--db",
            db_dir.path().to_str().unwrap(),
            "--allow-hash-embedder",
            "--dim",
            "64",
            "--explore",
            "fp_check",
        ])
        .output()
        .unwrap();
    assert!(
        s1.status.success(),
        "initial open failed: {}",
        String::from_utf8_lossy(&s1.stderr)
    );
    let fp_path = db_dir.path().join("_mindfall_embedder_fp.json");
    assert!(fp_path.exists());
    let fp1: JsonValue = serde_json::from_slice(&fs::read(&fp_path).unwrap()).unwrap();
    assert_eq!(fp1["dimension"], 64);

    // Matching reopen succeeds.
    let s2 = Command::new(bin)
        .args([
            "--db",
            db_dir.path().to_str().unwrap(),
            "--allow-hash-embedder",
            "--dim",
            "64",
            "--explore",
            "fp_check",
        ])
        .output()
        .unwrap();
    assert!(s2.status.success());

    // Mismatched dim fails closed without --allow-embedder-migrate.
    let s_bad = Command::new(bin)
        .args([
            "--db",
            db_dir.path().to_str().unwrap(),
            "--allow-hash-embedder",
            "--dim",
            "128",
            "--explore",
            "fp_check",
        ])
        .output()
        .unwrap();
    assert!(
        !s_bad.status.success(),
        "mismatched embedder dimension must fail closed"
    );
    assert!(
        String::from_utf8_lossy(&s_bad.stderr).contains("embedder fingerprint"),
        "expected fingerprint error, got: {}",
        String::from_utf8_lossy(&s_bad.stderr)
    );

    // Same-dim model_version drift fails closed, then --allow-embedder-migrate updates it.
    let mut drifted = fp1.clone();
    drifted["model_version"] = JsonValue::String("0".into());
    fs::write(&fp_path, serde_json::to_vec_pretty(&drifted).unwrap()).unwrap();
    let s_drift = Command::new(bin)
        .args([
            "--db",
            db_dir.path().to_str().unwrap(),
            "--allow-hash-embedder",
            "--dim",
            "64",
            "--explore",
            "fp_check",
        ])
        .output()
        .unwrap();
    assert!(!s_drift.status.success());

    let s_mig = Command::new(bin)
        .args([
            "--db",
            db_dir.path().to_str().unwrap(),
            "--allow-hash-embedder",
            "--dim",
            "64",
            "--allow-embedder-migrate",
            "--explore",
            "fp_check",
        ])
        .output()
        .unwrap();
    assert!(
        s_mig.status.success(),
        "explicit migration failed: {}",
        String::from_utf8_lossy(&s_mig.stderr)
    );
    let fp2: JsonValue = serde_json::from_slice(&fs::read(&fp_path).unwrap()).unwrap();
    assert_eq!(fp2["model_version"], "1");

    // P1-10 / Codex R10B P1-03: --allow-embedder-migrate MUST refuse cross-dimension migration in place.
    let s_xdim = Command::new(bin)
        .args([
            "--db",
            db_dir.path().to_str().unwrap(),
            "--allow-hash-embedder",
            "--dim",
            "128",
            "--allow-embedder-migrate",
            "--explore",
            "fp_check",
        ])
        .output()
        .unwrap();
    assert!(!s_xdim.status.success());
    let xdim_err = String::from_utf8_lossy(&s_xdim.stderr);
    assert!(
        xdim_err.contains("persisted memories schema dimension")
            || xdim_err.contains("cannot be migrated"),
        "unexpected xdim error: {xdim_err}"
    );

    // Codex R10B P1-03: populated legacy store missing _mindfall_embedder_fp.json fails closed unless migrated.
    let legacy_dir = tempdir().unwrap();
    let legacy_emb = Arc::new(HashEmbeddingProvider::new(64));
    let legacy_store = MindfallStore::create(legacy_dir.path(), 64).unwrap();
    legacy_store
        .insert_memory(&make_mem(
            1,
            1,
            1,
            "src/legacy.rs",
            "fn leg() {}",
            &legacy_emb,
        ))
        .unwrap();
    assert_eq!(legacy_store.stored_embedding_dim().unwrap(), 64);
    assert!(legacy_store.has_any_memory().unwrap());
    // Codex R10B P2-06: HashEmbeddingProvider fingerprint matches provider identity + xxh3 pooling.
    let hfp = legacy_emb.fingerprint();
    assert_eq!(hfp.provider_id, "mindfall-hash");
    assert_eq!(hfp.model_id, "mindfall-hash-64d");
    assert_eq!(hfp.preprocessing_version, "code-tok-v1");
    assert_eq!(hfp.pooling, "xxh3-bag-of-tokens");
    assert!(legacy_store
        .check_or_persist_embedder_fingerprint(&hfp, false)
        .is_err());
    assert!(legacy_store
        .check_or_persist_embedder_fingerprint(&hfp, true)
        .unwrap());
    // Codex R11 P1-04: populated store with existing fingerprint refuses incompatible relabeling even with allow_migrate=true.
    let mut drifted_hfp = hfp.clone();
    drifted_hfp.model_version = "99".into();
    assert!(legacy_store
        .check_or_persist_embedder_fingerprint(&drifted_hfp, true)
        .is_err());
    // Neural embedder fingerprint missing hashes fails closed.
    let mut missing_sha = hfp.clone();
    missing_sha.provider_id = "mindfall-candle-bert".into();
    missing_sha.weights_sha256 = None;
    assert!(missing_sha.validate_compatible(&missing_sha).is_err());

    // Codex R11 P2-02: SCIP symbol with >64 documentation entries fails closed.
    let too_many_docs = ScipIndex {
        project_root: "file:///r".into(),
        tool_name: "ra".into(),
        tool_version: "1".into(),
        documents: vec![ScipDocument {
            relative_path: "src/a.rs".into(),
            language: "rust".into(),
            occurrences: vec![],
            symbols: vec![mindfall::scip::ScipSymbolInfo {
                symbol: "sym::doc_bomb().".into(),
                documentation: vec!["d".into(); 65],
                relationships: vec![],
                display_name: "doc_bomb".into(),
                enclosing_symbol: String::new(),
            }],
        }],
        external_symbols: vec![],
    };
    let encoded_bomb = encode_scip_index(&too_many_docs);
    assert!(decode_scip_index(&encoded_bomb).is_err());

    // Codex R10B P1-04: in-lock reconcile_edges_atomic_checked refuses clearing open edges when allow_clear=false.
    insert_edge_batch(
        &legacy_store,
        &[EdgeInput {
            edge_id: 777,
            tenant_id: 1,
            repo_id: 1,
            src_memory_id: 1,
            dst_memory_id: 2,
            edge_kind: "calls".into(),
            weight: 1.0,
            valid_from_ts: 100,
            valid_to_ts: VALID_OPEN_END,
            ingested_at: 100,
        }],
    )
    .unwrap();
    let mut inactive_only = std::collections::BTreeMap::new();
    inactive_only.insert((1, 999_999, "calls".into()), 1.0);
    assert!(legacy_store
        .reconcile_edges_atomic_checked(1, 1, &["calls"], &inactive_only, 5000, false)
        .is_err());
}

#[test]
fn p7_r10a_security_and_scip_guards() {
    use mindfall::scip::import_scip_index;

    let dir = tempdir().unwrap();
    let emb = Arc::new(HashEmbeddingProvider::new(64));
    let store = MindfallStore::create(dir.path(), 64).unwrap();
    store
        .insert_memory(&make_mem(1, 1, 1, "src/a.rs", "fn a() {}", &emb))
        .unwrap();
    store
        .insert_memory(&make_mem(2, 1, 2, "src/b.rs", "fn b() {}", &emb))
        .unwrap();
    store
        .insert_memory(&make_mem(3, 1, 1, "src/c.rs", "fn c() {}", &emb))
        .unwrap();

    // P1-08: MCP returns uniform non-disclosing error for nonexistent and foreign-repo supersede_id.
    let reqs = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mindfall_write","arguments":{"kind":"note","symbol":"x","content":"y","supersede_id":2}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mindfall_write","arguments":{"kind":"note","symbol":"x","content":"y","supersede_id":99999}}}),
        // P2-10: Wrong JSON types for graph_expand, limit, and symbols MUST fail closed.
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mindfall_query","arguments":{"query":"a","graph_expand":"false"}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mindfall_explore","arguments":{"query":"a","symbols":"not_an_array"}}}),
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mindfall_explore","arguments":{"query":"a","limit":"5"}}}),
    ];
    let inp = reqs
        .iter()
        .map(|v| serde_json::to_string(v).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let mut out = Vec::new();
    let mut ctx = McpServerContext {
        store: &store,
        embedder: emb,
        embed_cache_stats: None,
        turn_ledger: None,
        config: McpServerConfig {
            tenant_id: 1,
            default_repo_id: 1,
            allow_writes: true,
            allow_retire: false,
            now_ns: Some(5000),
            guarded_supersede: false,
            ..Default::default()
        },
    };
    serve_mcp_stdio(
        BufReader::new(Cursor::new(inp.as_bytes())),
        &mut out,
        &mut ctx,
    )
    .unwrap();
    let resps: Vec<JsonValue> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(resps.len(), 5);
    for r in &resps {
        assert_eq!(r["result"]["isError"], true, "expected error: {r}");
    }
    let e1 = resps[0]["result"]["content"][0]["text"].as_str().unwrap();
    let e2 = resps[1]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(!e1.contains("repo 2") && !e1.contains("tenant 1"));
    assert_eq!(
        e1.replace("2", "<ID>"),
        e2.replace("99999", "<ID>"),
        "foreign and missing supersede errors must be identical in shape"
    );

    // P1-09: Partial SCIP import with 1 mapped def and 0 edges must NOT wipe existing SCIP edges.
    let full_scip = ScipIndex {
        project_root: "file:///r".into(),
        tool_name: "ra".into(),
        tool_version: "1".into(),
        documents: vec![
            ScipDocument {
                relative_path: "src/a.rs".into(),
                language: "rust".into(),
                occurrences: vec![
                    ScipOccurrence {
                        start_line: 0,
                        end_line: 0,
                        symbol: "sym::a().".into(),
                        symbol_roles: SCIP_ROLE_DEFINITION,
                        syntax_kind: 16,
                    },
                    ScipOccurrence {
                        start_line: 0,
                        end_line: 0,
                        symbol: "sym::c().".into(),
                        symbol_roles: 0,
                        syntax_kind: 15,
                    },
                ],
                symbols: vec![],
            },
            ScipDocument {
                relative_path: "src/c.rs".into(),
                language: "rust".into(),
                occurrences: vec![ScipOccurrence {
                    start_line: 0,
                    end_line: 0,
                    symbol: "sym::c().".into(),
                    symbol_roles: SCIP_ROLE_DEFINITION,
                    syntax_kind: 16,
                }],
                symbols: vec![],
            },
        ],
        external_symbols: vec![],
    };
    let r1 = import_scip_index(&store, &full_scip, 1, 1, 1000).unwrap();
    assert_eq!(r1.edges_added, 1);
    let partial_scip = ScipIndex {
        project_root: "file:///r".into(),
        tool_name: "ra".into(),
        tool_version: "1".into(),
        documents: vec![ScipDocument {
            relative_path: "src/a.rs".into(),
            language: "rust".into(),
            occurrences: vec![ScipOccurrence {
                start_line: 0,
                end_line: 0,
                symbol: "sym::a().".into(),
                symbol_roles: SCIP_ROLE_DEFINITION,
                syntax_kind: 16,
            }],
            symbols: vec![],
        }],
        external_symbols: vec![],
    };
    assert!(import_scip_index(&store, &partial_scip, 1, 1, 2000).is_err());
    assert_eq!(open_edge_kinds(&store, 1, 1), vec!["calls"]);

    // P2-09: Occurrence with missing range fails closed.
    let no_range_occ = vec![0x12, 0x03, b's', b'y', b'm']; // field 2 string "sym", no range
    let bad_doc = [vec![0x12, no_range_occ.len() as u8], no_range_occ].concat();
    let bad_idx = [vec![0x12, bad_doc.len() as u8], bad_doc].concat();
    assert!(decode_scip_index(&bad_idx).is_err());
}

#[test]
fn p7_compile_evidence_bundle_deterministic_budgeted_and_authorized() {
    use mindfall::explore::{compile_evidence_bundle, EvidenceCompileRequest};

    let dir = tempdir().unwrap();
    let emb = Arc::new(HashEmbeddingProvider::new(64));
    let store = MindfallStore::create(dir.path(), 64).unwrap();
    store
        .register_repo(&RepoRegistration {
            tenant_id: 1,
            repo_id: Some(1),
            slug: "acme/engine".into(),
            display_name: None,
            root_path: None,
            languages: vec!["rust".into()],
            git_commit: None,
            now_ns: 100,
        })
        .unwrap();

    let filler = "    // implementation detail line for budgeting compression test\n".repeat(40);
    let body_a = format!(
        "// doc comment\npub fn dispatch_txn(req: &TxnRequest) -> Result<Receipt> {{\n{filler}    commit_wal(req)\n}}\n"
    );
    let body_b = format!(
        "pub fn commit_wal(req: &TxnRequest) -> Result<Receipt> {{\n{filler}    Ok(Receipt::new())\n}}\n"
    );
    let body_caller = "pub fn handle_http() { dispatch_txn(&req); }\n".to_string();
    let body_secret = "pub fn secret_tenant_two_dispatch_txn() { leak(); }\n".to_string();

    store
        .insert_memory(&make_mem(
            10,
            1,
            1,
            "src/txn.rs::dispatch_txn",
            &body_a,
            &emb,
        ))
        .unwrap();
    store
        .insert_memory(&make_mem(11, 1, 1, "src/wal.rs::commit_wal", &body_b, &emb))
        .unwrap();
    store
        .insert_memory(&make_mem(
            12,
            1,
            1,
            "src/http.rs::handle_http",
            &body_caller,
            &emb,
        ))
        .unwrap();
    store
        .insert_memory(&make_mem(
            99,
            2,
            1,
            "src/secret.rs::dispatch_txn",
            &body_secret,
            &emb,
        ))
        .unwrap();

    insert_edge_batch(
        &store,
        &[
            EdgeInput {
                edge_id: 1,
                tenant_id: 1,
                repo_id: 1,
                src_memory_id: 12,
                dst_memory_id: 10,
                edge_kind: "calls".into(),
                weight: 1.0,
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
            },
            EdgeInput {
                edge_id: 2,
                tenant_id: 1,
                repo_id: 1,
                src_memory_id: 10,
                dst_memory_id: 11,
                edge_kind: "calls".into(),
                weight: 1.0,
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
            },
            // Forbidden cross-tenant edge.
            EdgeInput {
                edge_id: 3,
                tenant_id: 1,
                repo_id: 1,
                src_memory_id: 99,
                dst_memory_id: 10,
                edge_kind: "calls".into(),
                weight: 10.0,
                valid_from_ts: 100,
                valid_to_ts: VALID_OPEN_END,
                ingested_at: 100,
            },
        ],
    )
    .unwrap();

    let req = EvidenceCompileRequest {
        query: "dispatch_txn commit_wal".into(),
        symbols: vec!["dispatch_txn".into(), "commit_wal".into()],
        tenant_id: 1,
        allowed_repos: Some([1].into_iter().collect()),
        repo_id: Some(1),
        now_ns: 200,
        max_entries: 4,
        token_budget: 512,
        ..Default::default()
    };
    let b1 = compile_evidence_bundle(&store, Some(emb.clone()), &req).unwrap();
    let b2 = compile_evidence_bundle(&store, Some(emb.clone()), &req).unwrap();

    // Deterministic stable ordering & prefix fingerprint for KV reuse.
    assert_eq!(b1.rendered, b2.rendered);
    assert_eq!(b1.prefix_fingerprint, b2.prefix_fingerprint);
    assert_eq!(b1.retained_ids, b2.retained_ids);
    assert!(b1.retained_ids.contains(&10));
    assert!(!b1.retained_ids.contains(&99));
    assert!(!b1.rendered.contains("secret_tenant_two"));
    assert!(!b1.rendered.contains("[mem:"));
    assert!(b1.rendered.contains("callers="));
    assert!(b1.rendered.contains("callees="));
    assert!(b1.rendered.contains("prov=\"repo=acme/engine mem="));
    assert!(b1.compiled_tokens <= req.token_budget);
    assert!(
        b1.compression_ratio > 2.0,
        "expected strong compression ratio, got {}",
        b1.compression_ratio
    );

    // Tight token budget still bounds output deterministically.
    let mut tight = req;
    tight.token_budget = 80;
    let bt = compile_evidence_bundle(&store, Some(emb), &tight).unwrap();
    assert!(
        bt.compiled_tokens <= tight.token_budget,
        "compiled_tokens {} exceeded budget {}",
        bt.compiled_tokens,
        tight.token_budget
    );
}
