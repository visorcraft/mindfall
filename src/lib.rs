pub mod embedder;
pub mod error;
pub mod ingest;
pub mod protocol;
pub mod reranker;
pub mod retrieval;
pub mod runtime;
pub mod schema;
pub mod store;
pub mod tokenizer;

pub use embedder::CandleBertEmbeddingProvider;
pub use error::{MindfallError, Result};
pub use ingest::{ingest_repo, sync_repo, IngestReport};
pub use protocol::{
    MemRetireOp, MemoryControlOp, ProtocolContext, ProtocolExecutor, ProtocolOutcome, QueryMode,
};
pub use reranker::{CandleCrossEncoderReranker, LexicalSymbolReranker, RerankCandidate, Reranker};
pub use retrieval::{
    compare_quantizers, evaluate_utility_replay, expand_bounded_ppr, expand_one_hop, EdgeInput,
    GraphAuthFilter, GraphHit, PprParams, RaBitQIndex, ReplayEvent, UtilityPolicy,
    UtilityReplayReport,
};
pub use runtime::{
    format_turn_provenance, HashEmbeddingProvider, LlamaBackend, LlamaToken, MindfallRuntime,
    RuntimeConfig, RuntimeTurnOutput, ScriptedLlamaBackend, TriPiBackend, TriPiConfig,
    TriPiContinuationMode, TriPiMode, TriPiServerEndpoint,
};
pub use store::{MemoryInput, MemoryRecord, MindfallSearch, MindfallStore};
