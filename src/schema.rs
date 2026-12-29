use mongreldb_core::schema::{
    AnnAlgorithm, AnnOptions, AnnQuantization, ColumnDef, ColumnFlags, IndexDef, IndexKind,
    IndexOptions, Schema, TypeId,
};
use mongreldb_core::{EmbeddingSource, GeneratedEmbeddingSpec};

pub const MEMORIES_TABLE: &str = "memories";
pub const MEMORY_STATS_TABLE: &str = "memory_stats";
pub const RECALL_TELEMETRY_TABLE: &str = "recall_telemetry";
pub const MEMORY_EDGES_TABLE: &str = "memory_edges";
pub const TURN_OUTBOX_TABLE: &str = "turn_ledger_outbox";
pub const REPOS_TABLE: &str = "repos";
pub const KV_INVALIDATION_OUTBOX_TABLE: &str = "kv_invalidation_outbox";

/// Open-interval upper bound for currently valid bi-temporal memories.
pub const VALID_OPEN_END: i64 = i64::MAX;

pub mod mem_col {
    pub const ID: u16 = 1;
    pub const TENANT_ID: u16 = 2;
    pub const REPO_ID: u16 = 3;
    pub const STATE: u16 = 4;
    pub const MEMORY_KIND: u16 = 5;
    pub const ORIGIN_LINEAGE_ID: u16 = 6;
    pub const SYMBOL_PATH: u16 = 7;
    pub const CONTENT: u16 = 8;
    pub const DENSE_VEC: u16 = 9;
    pub const SPARSE_TERMS: u16 = 10;
    pub const SHINGLES: u16 = 11;
    pub const VALID_FROM_TS: u16 = 12;
    pub const VALID_TO_TS: u16 = 13;
    pub const INGESTED_AT: u16 = 14;
    pub const SUPERSEDED_BY: u16 = 15;
    pub const TRUST_RING: u16 = 16;
    pub const BM25_TEXT: u16 = 17;
}

pub mod stats_col {
    pub const MEMORY_ID: u16 = 1;
    pub const ACCESS_COUNT: u16 = 2;
    pub const LAST_ACCESSED_AT: u16 = 3;
    pub const EPISODIC_UTILITY: u16 = 4;
    pub const FEEDBACK_COUNT: u16 = 5;
}

pub mod telemetry_col {
    pub const EVENT_ID: u16 = 1;
    pub const EXPERIMENT_ID: u16 = 2;
    pub const MODEL_VERSION: u16 = 3;
    pub const QUERY_HASH: u16 = 4;
    pub const CANDIDATES_JSON: u16 = 5;
    pub const LATENCY_US: u16 = 6;
    pub const RECORDED_AT: u16 = 7;
}

pub mod edge_col {
    pub const EDGE_ID: u16 = 1;
    pub const TENANT_ID: u16 = 2;
    pub const REPO_ID: u16 = 3;
    pub const SRC_MEMORY_ID: u16 = 4;
    pub const DST_MEMORY_ID: u16 = 5;
    pub const EDGE_KIND: u16 = 6;
    pub const WEIGHT: u16 = 7;
    pub const VALID_FROM_TS: u16 = 8;
    pub const VALID_TO_TS: u16 = 9;
    pub const INGESTED_AT: u16 = 10;
}

pub mod outbox_col {
    pub const OUTBOX_ID: u16 = 1;
    pub const PRINCIPAL: u16 = 2;
    pub const TURN_ID: u16 = 3;
    pub const OP_ORDINAL: u16 = 4;
    pub const OP_KIND: u16 = 5;
    pub const PAYLOAD_SHA256: u16 = 6;
    pub const CANONICAL_PAYLOAD: u16 = 7;
    pub const MODEL_VERSION: u16 = 8;
    pub const POLICY_GENERATION: u16 = 9;
    pub const EVIDENCE_REVISIONS_JSON: u16 = 10;
    pub const OUTCOME_JSON: u16 = 11;
    pub const RECORDED_AT_NS: u16 = 12;
    pub const FLUSHED: u16 = 13;
}

pub mod kv_inv_col {
    pub const OUTBOX_ID: u16 = 1;
    pub const TENANT_ID: u16 = 2;
    pub const REPO_ID: u16 = 3;
    pub const MEMORY_ID: u16 = 4;
    pub const RECORDED_AT_NS: u16 = 5;
    pub const FLUSHED: u16 = 6;
}

pub mod repo_col {
    pub const ID: u16 = 1;
    pub const TENANT_ID: u16 = 2;
    pub const REPO_ID: u16 = 3;
    pub const SLUG: u16 = 4;
    pub const DISPLAY_NAME: u16 = 5;
    pub const ROOT_PATH: u16 = 6;
    pub const LANGUAGES_JSON: u16 = 7;
    pub const GIT_COMMIT: u16 = 8;
    pub const REGISTERED_AT: u16 = 9;
    pub const UPDATED_AT: u16 = 10;
}

fn col_def(id: u16, name: &str, ty: TypeId, flags: ColumnFlags) -> ColumnDef {
    ColumnDef {
        id,
        name: name.into(),
        ty,
        flags,
        default_value: None,
        embedding_source: None,
    }
}

/// Build the single-table searchable `memories` schema.
///
/// All hard filter columns (`tenant_id`, `repo_id`, `state`, validity bounds)
/// live on `memories` because `SearchRequest` filters one table only.
pub fn memories_schema(
    dim: u32,
    generated_spec: Option<GeneratedEmbeddingSpec>,
    quantization: AnnQuantization,
) -> Schema {
    memories_schema_with_options(dim, generated_spec, quantization, true)
}

/// Configurable variant allowing benchmark workloads to omit the high-cardinality
/// `Bitmap` index on `symbol_path` while retaining `FmIndex` on `symbol_path`.
pub fn memories_schema_with_options(
    dim: u32,
    generated_spec: Option<GeneratedEmbeddingSpec>,
    quantization: AnnQuantization,
    index_symbol_bitmap: bool,
) -> Schema {
    let pk = ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY);
    let req = ColumnFlags::empty();
    let nullable = ColumnFlags::empty().with(ColumnFlags::NULLABLE);

    let dense_col = ColumnDef {
        id: mem_col::DENSE_VEC,
        name: "dense_vec".into(),
        ty: TypeId::Embedding { dim },
        flags: if generated_spec.is_some() {
            req
        } else {
            nullable
        },
        default_value: None,
        embedding_source: generated_spec.map(|spec| EmbeddingSource::GeneratedColumnSpec { spec }),
    };

    let mut indexes = vec![
        IndexDef {
            name: "idx_mem_tenant".into(),
            column_id: mem_col::TENANT_ID,
            kind: IndexKind::Bitmap,
            predicate: None,
            options: IndexOptions::default(),
        },
        IndexDef {
            name: "idx_mem_repo".into(),
            column_id: mem_col::REPO_ID,
            kind: IndexKind::Bitmap,
            predicate: None,
            options: IndexOptions::default(),
        },
        IndexDef {
            name: "idx_mem_state".into(),
            column_id: mem_col::STATE,
            kind: IndexKind::Bitmap,
            predicate: None,
            options: IndexOptions::default(),
        },
        IndexDef {
            name: "idx_mem_kind".into(),
            column_id: mem_col::MEMORY_KIND,
            kind: IndexKind::Bitmap,
            predicate: None,
            options: IndexOptions::default(),
        },
    ];
    if index_symbol_bitmap {
        indexes.push(IndexDef {
            name: "idx_mem_symbol_bm".into(),
            column_id: mem_col::SYMBOL_PATH,
            kind: IndexKind::Bitmap,
            predicate: None,
            options: IndexOptions::default(),
        });
    }
    indexes.extend([
        IndexDef {
            name: "idx_mem_symbol_fm".into(),
            column_id: mem_col::SYMBOL_PATH,
            kind: IndexKind::FmIndex,
            predicate: None,
            options: IndexOptions::default(),
        },
        IndexDef {
            name: "idx_mem_content_fm".into(),
            column_id: mem_col::CONTENT,
            kind: IndexKind::FmIndex,
            predicate: None,
            options: IndexOptions::default(),
        },
        IndexDef {
            name: "idx_mem_bm25".into(),
            column_id: mem_col::BM25_TEXT,
            kind: IndexKind::Bm25,
            predicate: None,
            options: IndexOptions::default(),
        },
        IndexDef {
            name: "idx_mem_dense_ann".into(),
            column_id: mem_col::DENSE_VEC,
            kind: IndexKind::Ann,
            predicate: None,
            options: IndexOptions {
                ann: Some(AnnOptions {
                    algorithm: AnnAlgorithm::Hnsw,
                    quantization,
                    ..AnnOptions::default()
                }),
                ..IndexOptions::default()
            },
        },
        IndexDef {
            name: "idx_mem_sparse".into(),
            column_id: mem_col::SPARSE_TERMS,
            kind: IndexKind::Sparse,
            predicate: None,
            options: IndexOptions::default(),
        },
        IndexDef {
            name: "idx_mem_shingles".into(),
            column_id: mem_col::SHINGLES,
            kind: IndexKind::MinHash,
            predicate: None,
            options: IndexOptions::default(),
        },
        IndexDef {
            name: "idx_mem_valid_from".into(),
            column_id: mem_col::VALID_FROM_TS,
            kind: IndexKind::LearnedRange,
            predicate: None,
            options: IndexOptions::default(),
        },
        IndexDef {
            name: "idx_mem_valid_to".into(),
            column_id: mem_col::VALID_TO_TS,
            kind: IndexKind::LearnedRange,
            predicate: None,
            options: IndexOptions::default(),
        },
    ]);

    Schema {
        schema_id: 1,
        columns: vec![
            col_def(mem_col::ID, "id", TypeId::Int64, pk),
            col_def(mem_col::TENANT_ID, "tenant_id", TypeId::Int64, req),
            col_def(mem_col::REPO_ID, "repo_id", TypeId::Int64, req),
            col_def(mem_col::STATE, "state", TypeId::Bytes, req),
            col_def(mem_col::MEMORY_KIND, "memory_kind", TypeId::Bytes, req),
            col_def(
                mem_col::ORIGIN_LINEAGE_ID,
                "origin_lineage_id",
                TypeId::Int64,
                req,
            ),
            col_def(mem_col::SYMBOL_PATH, "symbol_path", TypeId::Bytes, req),
            col_def(mem_col::CONTENT, "content", TypeId::Bytes, req),
            dense_col,
            col_def(mem_col::SPARSE_TERMS, "sparse_terms", TypeId::Bytes, req),
            col_def(mem_col::SHINGLES, "shingles", TypeId::Bytes, req),
            col_def(
                mem_col::VALID_FROM_TS,
                "valid_from_ts",
                TypeId::TimestampNanos,
                req,
            ),
            col_def(
                mem_col::VALID_TO_TS,
                "valid_to_ts",
                TypeId::TimestampNanos,
                req,
            ),
            col_def(
                mem_col::INGESTED_AT,
                "ingested_at",
                TypeId::TimestampNanos,
                req,
            ),
            col_def(
                mem_col::SUPERSEDED_BY,
                "superseded_by",
                TypeId::Int64,
                nullable,
            ),
            col_def(mem_col::TRUST_RING, "trust_ring", TypeId::Int64, nullable),
            col_def(mem_col::BM25_TEXT, "bm25_text", TypeId::Bytes, nullable),
        ],
        indexes,
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    }
}

/// High-frequency mutable runtime statistics table (no vectors, no PGM).
pub fn memory_stats_schema() -> Schema {
    let pk = ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY);
    let req = ColumnFlags::empty();
    Schema {
        schema_id: 2,
        columns: vec![
            col_def(stats_col::MEMORY_ID, "memory_id", TypeId::Int64, pk),
            col_def(stats_col::ACCESS_COUNT, "access_count", TypeId::Int64, req),
            col_def(
                stats_col::LAST_ACCESSED_AT,
                "last_accessed_at",
                TypeId::TimestampNanos,
                req,
            ),
            col_def(
                stats_col::EPISODIC_UTILITY,
                "episodic_utility",
                TypeId::Float64,
                req,
            ),
            col_def(
                stats_col::FEEDBACK_COUNT,
                "feedback_count",
                TypeId::Int64,
                req,
            ),
        ],
        indexes: vec![],
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    }
}

/// Experiment & recall telemetry table (gold eval labels stay external).
pub fn recall_telemetry_schema() -> Schema {
    let pk = ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY);
    let req = ColumnFlags::empty();
    Schema {
        schema_id: 3,
        columns: vec![
            col_def(telemetry_col::EVENT_ID, "event_id", TypeId::Int64, pk),
            col_def(
                telemetry_col::EXPERIMENT_ID,
                "experiment_id",
                TypeId::Bytes,
                req,
            ),
            col_def(
                telemetry_col::MODEL_VERSION,
                "model_version",
                TypeId::Bytes,
                req,
            ),
            col_def(telemetry_col::QUERY_HASH, "query_hash", TypeId::Int64, req),
            col_def(
                telemetry_col::CANDIDATES_JSON,
                "candidates_json",
                TypeId::Bytes,
                req,
            ),
            col_def(telemetry_col::LATENCY_US, "latency_us", TypeId::Int64, req),
            col_def(
                telemetry_col::RECORDED_AT,
                "recorded_at",
                TypeId::TimestampNanos,
                req,
            ),
        ],
        indexes: vec![],
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    }
}

/// Gated P2 directed memory-graph edges table.
///
/// Created only when the graph experiment gate opens. All authorization and
/// temporal validity columns live directly on each edge so pre-traversal
/// filtering enforces tenant/repo/validity/RLS before any hop is expanded.
pub fn memory_edges_schema() -> Schema {
    let pk = ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY);
    let req = ColumnFlags::empty();
    Schema {
        schema_id: 4,
        columns: vec![
            col_def(edge_col::EDGE_ID, "edge_id", TypeId::Int64, pk),
            col_def(edge_col::TENANT_ID, "tenant_id", TypeId::Int64, req),
            col_def(edge_col::REPO_ID, "repo_id", TypeId::Int64, req),
            col_def(edge_col::SRC_MEMORY_ID, "src_memory_id", TypeId::Int64, req),
            col_def(edge_col::DST_MEMORY_ID, "dst_memory_id", TypeId::Int64, req),
            col_def(edge_col::EDGE_KIND, "edge_kind", TypeId::Bytes, req),
            col_def(edge_col::WEIGHT, "weight", TypeId::Float64, req),
            col_def(
                edge_col::VALID_FROM_TS,
                "valid_from_ts",
                TypeId::TimestampNanos,
                req,
            ),
            col_def(
                edge_col::VALID_TO_TS,
                "valid_to_ts",
                TypeId::TimestampNanos,
                req,
            ),
            col_def(
                edge_col::INGESTED_AT,
                "ingested_at",
                TypeId::TimestampNanos,
                req,
            ),
        ],
        indexes: vec![
            IndexDef {
                name: "idx_edge_tenant".into(),
                column_id: edge_col::TENANT_ID,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "idx_edge_repo".into(),
                column_id: edge_col::REPO_ID,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "idx_edge_src".into(),
                column_id: edge_col::SRC_MEMORY_ID,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "idx_edge_dst".into(),
                column_id: edge_col::DST_MEMORY_ID,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "idx_edge_kind".into(),
                column_id: edge_col::EDGE_KIND,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "idx_edge_valid_from".into(),
                column_id: edge_col::VALID_FROM_TS,
                kind: IndexKind::LearnedRange,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "idx_edge_valid_to".into(),
                column_id: edge_col::VALID_TO_TS,
                kind: IndexKind::LearnedRange,
                predicate: None,
                options: IndexOptions::default(),
            },
        ],
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    }
}

/// Transactional outbox table storing pending `TurnLedger` receipts committed
/// atomically inside the same MongrelDB transaction as memory mutations (Codex R7 P1-01).
pub fn turn_outbox_schema() -> Schema {
    let pk = ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY);
    let req = ColumnFlags::empty();
    Schema {
        schema_id: 5,
        columns: vec![
            col_def(outbox_col::OUTBOX_ID, "outbox_id", TypeId::Int64, pk),
            col_def(outbox_col::PRINCIPAL, "principal", TypeId::Bytes, req),
            col_def(outbox_col::TURN_ID, "turn_id", TypeId::Bytes, req),
            col_def(outbox_col::OP_ORDINAL, "op_ordinal", TypeId::Int64, req),
            col_def(outbox_col::OP_KIND, "op_kind", TypeId::Bytes, req),
            col_def(
                outbox_col::PAYLOAD_SHA256,
                "payload_sha256",
                TypeId::Bytes,
                req,
            ),
            col_def(
                outbox_col::CANONICAL_PAYLOAD,
                "canonical_payload",
                TypeId::Bytes,
                req,
            ),
            col_def(
                outbox_col::MODEL_VERSION,
                "model_version",
                TypeId::Bytes,
                req,
            ),
            col_def(
                outbox_col::POLICY_GENERATION,
                "policy_generation",
                TypeId::Int64,
                req,
            ),
            col_def(
                outbox_col::EVIDENCE_REVISIONS_JSON,
                "evidence_revisions_json",
                TypeId::Bytes,
                req,
            ),
            col_def(outbox_col::OUTCOME_JSON, "outcome_json", TypeId::Bytes, req),
            col_def(
                outbox_col::RECORDED_AT_NS,
                "recorded_at_ns",
                TypeId::TimestampNanos,
                req,
            ),
            col_def(outbox_col::FLUSHED, "flushed", TypeId::Int64, req),
        ],
        indexes: vec![IndexDef {
            name: "idx_outbox_flushed".into(),
            column_id: outbox_col::FLUSHED,
            kind: IndexKind::Bitmap,
            predicate: None,
            options: IndexOptions::default(),
        }],
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    }
}

/// Multi-repo human-readable registry mapping `(tenant_id, slug)` to numeric `repo_id`.
pub fn repos_schema() -> Schema {
    let pk = ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY);
    let req = ColumnFlags::empty();
    Schema {
        schema_id: 6,
        columns: vec![
            col_def(repo_col::ID, "id", TypeId::Int64, pk),
            col_def(repo_col::TENANT_ID, "tenant_id", TypeId::Int64, req),
            col_def(repo_col::REPO_ID, "repo_id", TypeId::Int64, req),
            col_def(repo_col::SLUG, "slug", TypeId::Bytes, req),
            col_def(repo_col::DISPLAY_NAME, "display_name", TypeId::Bytes, req),
            col_def(repo_col::ROOT_PATH, "root_path", TypeId::Bytes, req),
            col_def(
                repo_col::LANGUAGES_JSON,
                "languages_json",
                TypeId::Bytes,
                req,
            ),
            col_def(repo_col::GIT_COMMIT, "git_commit", TypeId::Bytes, req),
            col_def(
                repo_col::REGISTERED_AT,
                "registered_at",
                TypeId::TimestampNanos,
                req,
            ),
            col_def(
                repo_col::UPDATED_AT,
                "updated_at",
                TypeId::TimestampNanos,
                req,
            ),
        ],
        indexes: vec![
            IndexDef {
                name: "idx_repo_tenant".into(),
                column_id: repo_col::TENANT_ID,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "idx_repo_repo_id".into(),
                column_id: repo_col::REPO_ID,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "idx_repo_slug".into(),
                column_id: repo_col::SLUG,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: IndexOptions::default(),
            },
        ],
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    }
}

/// Transactional outbox recording committed memory invalidations for `PrefixKvCacheIndex`.
pub fn kv_invalidation_outbox_schema() -> Schema {
    let pk = ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY);
    let req = ColumnFlags::empty();
    Schema {
        schema_id: 7,
        columns: vec![
            col_def(kv_inv_col::OUTBOX_ID, "outbox_id", TypeId::Int64, pk),
            col_def(kv_inv_col::TENANT_ID, "tenant_id", TypeId::Int64, req),
            col_def(kv_inv_col::REPO_ID, "repo_id", TypeId::Int64, req),
            col_def(kv_inv_col::MEMORY_ID, "memory_id", TypeId::Int64, req),
            col_def(
                kv_inv_col::RECORDED_AT_NS,
                "recorded_at_ns",
                TypeId::TimestampNanos,
                req,
            ),
            col_def(kv_inv_col::FLUSHED, "flushed", TypeId::Int64, req),
        ],
        indexes: vec![
            IndexDef {
                name: "idx_kv_inv_tenant".into(),
                column_id: kv_inv_col::TENANT_ID,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "idx_kv_inv_flushed".into(),
                column_id: kv_inv_col::FLUSHED,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: IndexOptions::default(),
            },
        ],
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    }
}
