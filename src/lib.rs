pub mod adaptation_gate;
pub mod adaptive_router;
pub mod async_page_compile;
pub mod attribution;
pub mod batch_replay;
pub mod canary;
pub mod capability;
pub mod cartridge;
pub mod cascade_state_page;
pub mod contracts;
pub mod decode_txn;
pub mod embedder;
pub mod error;
pub mod evidence_compress;
pub mod evidence_ir;
pub mod explore;
pub mod gguf_contract;
pub mod hierarchical_route;
pub mod hybrid_state_page;
pub mod ingest;
pub mod kv_economics;
pub mod ledger;
pub mod literal_handoff;
pub mod literal_vm;
pub mod mcp;
pub mod mcp_transport;
pub mod memo_retrieval;
pub mod memory_os;
pub mod memory_page;
pub mod model_family;
pub mod multi_vec;
pub mod multimodal_evidence;
pub mod page_lifecycle;
pub mod pipeline_scheduler;
pub mod protocol;
pub mod qwen4_state_page;
pub mod recall_bridge;
pub mod reranker;
pub mod retrieval;
pub mod runtime;
pub mod schema;
pub mod scip;
pub mod segmented_kv;
pub mod service;
pub mod session;
pub mod sovereign;
pub mod store;
pub mod structural;
pub mod temporal;
pub mod time_travel;
pub mod tokenizer;
pub mod tool_archive;
pub mod verifier;
pub mod watch;
pub mod working_set;

pub use adaptation_gate::{
    evaluate_release_scorecard, evaluate_shadow_adaptation, AdaptationDecision, AdaptationSnapshot,
    Approach1Metrics, Approach2Metrics, ReleaseGateOutcome, ReleaseGateScorecard,
};

pub use adaptive_router::{
    choose_execution_route, AdaptiveRoutingPolicy, ExecutionRoute, RoutingSignals,
};
pub use async_page_compile::{
    ActiveTurnGuard, AfterPublishHook, AsyncCompileEnqueueOutcome, AsyncCompileEvidenceItem,
    AsyncCompileTelemetry, AsyncPageCompileConfig, AsyncPageCompileRequest,
    AsyncPageCompileScheduler, CompiledPageArtifact, CompiledPageFormat, HttpPageCompiler,
    PageCompiler, DEFAULT_ASYNC_COMPILE_HTTP_TIMEOUT_SECS, DEFAULT_ASYNC_COMPILE_QUEUE_CAP,
};
pub use attribution::{
    export_span_attributions, verify_attribution_grounding, AttributionAuditReport,
    RawAttributionWeight, SpanAttribution,
};
pub use batch_replay::{
    execute_batch_replay_request, execute_batch_replay_request_traced, run_batch_exec_jsonl,
    run_batch_exec_jsonl_traced, BatchReplayRequest, BatchReplayResponse, SimulatedMutationOutcome,
    TracedBatchReplayResponse,
};
pub use canary::{
    default_canary_20_questions, run_canary_suite, run_canary_suite_with_embedder, AnswerCache,
    AnswerCacheKey, CachedAnswer, CanaryQuestion, CanaryReport, CanaryResult,
};
pub use capability::{
    check_row_eligibility, close_interval_end, CapabilityIssuer, CapabilityKey, MemoryCapability,
    MintRequest, PermittedOps, TurnAuthContext,
};
pub use cartridge::{
    pack_hot_cartridge, pack_hot_cartridge_signed, unpack_and_verify_cartridge,
    unpack_and_verify_cartridge_with_key, CartridgeEntry, CartridgeHeader, HotMemoryCartridge,
    CARTRIDGE_FORMAT_VERSION,
};
pub use contracts::{
    BoltTopologyContract, CapabilityManifest, EmbedderFingerprint, ObservedRuntimeSpec,
    RepoRevisions,
};
pub use decode_txn::{
    BranchKind, CommittedEvent, DecodeCheckpoint, DecodeState, DecodeTransactionManager, RingEntry,
    RingSlotUndo,
};
pub use embedder::{
    audit_chunk_truncation_with_tokenizer, CandleBertEmbeddingProvider, ChunkTruncationReport,
    EmbedCacheStats,
};
pub use error::{MindfallError, Result};
pub use evidence_compress::{
    build_micro_literal_manifest, compress_evidence_hits, CompressedEvidenceItem,
    CompressionReport, CompressionStrategy, EvidenceSourceHit, MicroLiteralEntry,
    MicroLiteralManifest, DEFAULT_MICRO_LITERAL_TOKEN_BUDGET,
};
pub use evidence_ir::{EvidenceIr, EvidenceSpan, EvidenceTrie, TrieCheckpoint};
pub use explore::{
    explore_codebase, summarize_hit_graph, AuthorizedTypedGraph, CallPath, ExploreBundle,
    ExploreEntry, ExploreNodeRef, ExploreRequest, HitGraphInfo,
};
pub use gguf_contract::{
    verify_mindfall_gguf_contract, SidecarDigestCache, SidecarFileIdentity,
    StampedMindfallGgufContract,
};
pub use hierarchical_route::{
    route_authorized_shards, HierarchicalRoutePlan, NamespaceShard, ShardRouteQuery,
};
pub use ingest::{
    chunk_source_declaration_aware, content_sha256_hex, extract_file_imports, ingest_repo,
    is_denied_secret_rel_path, is_safe_repo_regular_file, sync_repo,
    sync_repo_structural_with_edges, IngestReport, StructuralChunk, StructuralSyncReport,
};
pub use kv_economics::{
    estimate_kv_storage, rebase_partial_rope_key, BoltKvGeometry, KvParitySummary,
    KvStorageEstimate,
};
pub use ledger::{
    ChainVerificationReport, LedgerDecision, LedgerEntry, LedgerHead, LedgerRecordInput,
    OpIdentity, TurnLedger, TURN_LEDGER_FILENAME, TURN_LEDGER_HEAD_FILENAME,
};
pub use literal_handoff::{
    decide_multi_hop_refresh, execute_literal_handoff, sanitize_kv_turn_output,
    verify_post_handoff_prefix, KvOutputHygieneReport, LiteralHandoffPlan, LiteralHandoffState,
    RefreshDecision, RefreshPolicy, RefreshSignals,
};
pub use literal_vm::{
    execute_literal_vm, extract_write_side_literals, AuthorizedLiteralSource, ExtractedLiteral,
    LiteralSlotKind, LiteralVmOp, LiteralVmOutput,
};
pub use mcp::{
    dispatch_mcp_json_line, serve_mcp_stdio, serve_mcp_stdio_with_turn_ids, McpServerConfig,
    McpServerContext, MAX_MCP_LINE_BYTES,
};
pub use mcp_transport::{
    connect_mcp_unix_bridge, run_mcp_connect_stdio, serve_mcp_unix_socket,
    spawn_mcp_unix_socket_server, McpSocketConfig, McpSocketServerHandle, DEFAULT_MAX_MCP_CLIENTS,
    DEFAULT_MAX_MCP_INFLIGHT,
};
pub use memo_retrieval::{
    should_admit_speculative_branch, BranchAdmissionParams, CanonicalRetrievalKey,
    MemoizedRetrievalResult, RetrievalMemoCache,
};
pub use memory_os::{
    estimate_residency_value, plan_sleep_maintenance, ArtifactTier, ResidencyEntry,
    ResidencyWeights, SleepBudget, SleepPlan,
};
pub use memory_page::{
    compute_mem_chunk_token_spans_from_offsets, compute_mem_chunk_token_spans_with_tokenizer,
    decode_mongrel_kv_blob_with_max_bytes, dequantize_mongrel_kv_bytes_to_f32,
    encode_mongrel_kv_blob_v2_with_max_bytes, encode_mongrel_kv_blob_with_max_bytes,
    extract_mem_chunk_byte_spans, invalidate_sync_report_kv_cache,
    parse_mongrel_kv_chunk_spans_csv, parse_mongrel_kv_chunk_spans_json,
    reconcile_store_kv_cache_invalidations, sha256_bytes_hex, validate_mla_production_metadata,
    validate_mla_production_page, validate_mla_production_quant, validate_mongrel_kv_chunk_id,
    validate_mongrel_kv_chunk_spans, validate_mongrel_kv_wire_finite, BranchAuthScope,
    BranchCheckpointHandle, BranchCheckpointState, BranchRestoreMode, CacheVerificationMode,
    HybridBranchManager, MemoryPageManifest, MemoryPageStore, MkkvCandidateCursor,
    MongrelKvAttnSculptConfig, MongrelKvAttnSculptRequest, MongrelKvChunkSpan, PagePayload,
    PagePrepareMode, PageStoreMetricsSnapshot, PageTransport, PrefixKvCachePersistSnapshot,
    PrefixObservationClass, Stage0MaskedBranchSummary, DEFAULT_MLA_QUANT,
    MAX_MONGREL_KV_LONG_CONTEXT_BLOB_BYTES, MAX_STAGE0_BRANCH_SUMMARY_CHARS, PAGE_CATALOG_FILENAME,
    PREFIX_KV_INDEX_WAL_FILENAME, STAGE0_BRANCH_MASKER_PROVENANCE,
};
pub use multi_vec::{
    compare_single_vs_multi_vector, l2_normalize, maxsim_score, rank_multi_vector_pool,
    LabeledVector, MultiVectorDoc, MultiVectorEvalSummary, MultiVectorQuery, VectorViewKind,
};
pub use multimodal_evidence::{
    archive_multimodal_evidence, parse_multimodal_evidence_record, query_multimodal_evidence,
    MediaModality, MultimodalEvidenceInput, MultimodalEvidenceRecord,
};
pub use page_lifecycle::{
    validate_header_before_map, ManagedMemoryPage, PageLeaseHandle, PageSecurityHeader, PageState,
};
pub use pipeline_scheduler::{
    OverlapTelemetry, PipelineScheduler, PrefetchTaskSpec, PrefetchTaskState,
};
pub use protocol::{
    apply_cmi_trust_ring_dominance, count_exact_atom_matches, exact_atom_matches_bytes,
    extract_exact_atoms, CountGroupBy, CountUnit, ExactAtom, ExactQueryKind, LoadMode, MemCountOp,
    MemLoadOp, MemRetireOp, MemoryControlOp, ProtocolContext, ProtocolExecutor, ProtocolOutcome,
    QueryMode,
};
pub use recall_bridge::{
    execute_recall_bridge, DerivedReplicaWatermark, RecallBridgeHit, RecallBridgeRequest,
    RecallBridgeResponse,
};
pub use reranker::{
    classify_query_domain, is_symbol_dense_code_or_math_query, rerank_domain_safe,
    select_dynamic_rerank_pool, AdaptiveHybridReranker, CandleCrossEncoderReranker,
    DomainSafeRerankerConfig, LexicalSymbolReranker, QueryDomain, RerankCandidate, Reranker,
};
pub use retrieval::{
    compare_quantizers, evaluate_utility_replay, expand_bounded_ppr, expand_one_hop, rrf_fuse,
    select_coverage_under_budget, update_utility_ema, CodeBm25Index, CoverageCandidate,
    CoverageParams, EdgeInput, GraphAuthFilter, GraphHit, PprParams, RaBitQIndex, ReplayEvent,
    UtilityPolicy, UtilityReplayReport,
};
pub use runtime::{
    format_turn_provenance, BackendInjectionConfirmation, HashEmbeddingProvider,
    HybridMultimodalCaptureRequest, HybridMultimodalImageInput, KvAttnSculptTurnReport,
    KvTurnTelemetry, LlamaBackend, LlamaServerConfig, LlamaToken, MindfallRuntime,
    MultimodalHybridTurnOutcome, RuntimeConfig, RuntimeTurnOutput, ScriptedLlamaBackend,
    TriPiBackend, TriPiConfig, TriPiContinuationMode, TriPiMode, TriPiServerEndpoint,
};
pub use scip::{
    decode_scip_index, encode_scip_index, import_scip_bytes, import_scip_file, import_scip_index,
    parse_chunk_file_and_lines, ScipDocument, ScipImportReport, ScipIndex, ScipOccurrence,
    ScipRelationship, ScipSymbolInfo, SCIP_EDGE_KINDS, SCIP_ROLE_DEFINITION, SCIP_ROLE_IMPORT,
};
pub use segmented_kv::{
    build_segmented_attention_mask, build_segmented_attention_masks_by_layer, can_attend,
    validate_segmented_layout, KvSegmentKind, KvSegmentSpan,
};
pub use service::{
    open_or_recover_turn_ledger, ConcurrencySemaphore, ConversationGate, ConversationGuard,
    PoolAcquireError, RuntimeLease, RuntimePool, ScopedSessionKey, SemaphorePermit,
    ServiceResources, TurnIdAllocator,
};
pub use session::{PrefixCheckpoint, ReuseDecision, SessionEntry, SessionKey, SessionStore};
pub use sovereign::{
    evaluate_cdc_catchup, reconcile_offline_journals, redact_secrets, resolve_git_timestamp,
    CdcCatchupDecision, ChangeConsumerWatermark, GitCommitRecord, GitTimeResolution,
    OfflineJournalEntry, ReconcileConflict, ReconcileReport, RedactionReport,
};
pub use store::{
    validate_repo_slug, ConflictKind, MemoryInput, MemoryRecord, MemoryTrustRing, MindfallSearch,
    MindfallStore, MutationConflict, RepoRecord, RepoRegistration, TurnSnapshot,
    EMBEDDER_FP_FILENAME, ID_SEQ_FILENAME,
};
pub use structural::{
    certify_exact_atom_coverage, plan_selectivity_order, score_structural_candidates,
    CoverageCertificate, SelectivityStep, StructuralCandidate, StructuralMetadata,
    StructuralQueryConstraints,
};
pub use temporal::{
    build_authorized_inventory, expand_code_query_terms, parse_temporal_expr,
    suggest_symbols_after_miss, AuthorizedInventory, SymbolSuggestion,
};
pub use time_travel::{
    compare_revisions_at_timestamps, explain_temporal_selection, RevisionDiff,
    TemporalCandidateView, TimeTravelDecision,
};
pub use tool_archive::{
    archive_tool_output, find_first_failing_tool_run, find_last_successful_tool_run,
    search_tool_diagnostics, ToolArchiveReceipt, ToolInvocationInput, ToolOutputMatch,
    ToolTrustLevel,
};
pub use verifier::{
    verify_answer, EvidenceEntry, SpanRepair, TurnEvidenceMap, VerificationIssue,
    VerificationOutcome, VerificationReport, VerifierPolicy,
};
pub use working_set::{
    WorkingSetBudget, WorkingSetController, WorkingSetEntry, WorkingSetEvictionEvent,
};
