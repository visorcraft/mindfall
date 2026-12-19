use thiserror::Error;

pub type Result<T> = std::result::Result<T, MindfallError>;

#[derive(Debug, Error)]
pub enum MindfallError {
    #[error("mongreldb error: {0}")]
    Storage(#[from] mongreldb_core::MongrelError),

    #[error("embedding provider error: {0}")]
    Embedding(#[from] mongreldb_core::EmbeddingError),

    #[error("json codec error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("bincode codec error: {0}")]
    Bincode(#[from] bincode::Error),

    #[error("validation error: {0}")]
    Validation(String),

    #[error("protocol error: {0}")]
    Protocol(String),

    #[error("runtime error: {0}")]
    Runtime(String),

    #[error("authorization error: {0}")]
    Authorization(String),

    #[error("memory {0} not found")]
    NotFound(i64),
}
