use thiserror::Error;

#[derive(Debug, Error)]
pub enum MathError {
    #[error("dimension mismatch: {0}")]
    DimensionMismatch(String),

    #[error("insufficient samples: {0}")]
    InsufficientSamples(String),

    #[error("numerical failure: {0}")]
    Numerical(String),

    #[error("core error: {0}")]
    Core(#[from] unbound_core::CoreError),
}

pub type Result<T> = std::result::Result<T, MathError>;
