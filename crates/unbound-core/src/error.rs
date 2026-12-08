use std::path::PathBuf;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("JSON parse error in {path}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    #[error("TOML parse error in {path}: {source}")]
    Toml {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },

    #[error("Safetensors error in {path}: {message}")]
    Safetensors { path: PathBuf, message: String },

    #[error("Invalid checkpoint layout at {path}: {message}")]
    InvalidCheckpoint { path: PathBuf, message: String },

    #[error("Invalid recipe: {0}")]
    InvalidRecipe(String),

    #[error("Protected tensor mutation blocked: {tensor} ({family})")]
    ProtectedMutationBlocked { tensor: String, family: String },

    #[error("Tensor not found: {0}")]
    TensorNotFound(String),

    #[error("Unsupported tensor dtype {dtype} for {tensor}")]
    UnsupportedDtype { tensor: String, dtype: String },

    #[error("Integrity verification failed: {0}")]
    IntegrityFailed(String),
}

pub type Result<T> = std::result::Result<T, CoreError>;
