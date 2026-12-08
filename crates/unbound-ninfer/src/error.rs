use thiserror::Error;

#[derive(Debug, Error)]
pub enum NinferBridgeError {
    #[error("NInfer backend error: {0}")]
    Backend(#[from] ninfer_capi::BackendError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("safetensors error: {0}")]
    Safetensors(String),

    #[error("math error: {0}")]
    Math(#[from] unbound_math::MathError),

    #[error("core error: {0}")]
    Core(#[from] unbound_core::CoreError),

    #[error("NInfer HTTP error: {0}")]
    Http(String),

    #[error("invalid argument: {0}")]
    InvalidArgument(String),
}

pub type Result<T> = std::result::Result<T, NinferBridgeError>;
