use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngramError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid PLE store or artifact: {0}")]
    InvalidArtifact(String),

    #[error("invalid knowledge spec: {0}")]
    InvalidSpec(String),

    #[error("NInfer runtime error: {0}")]
    Ninfer(#[from] unbound_ninfer::NinferBridgeError),

    #[error("pack/overlay error: {0}")]
    Pack(#[from] unbound_pack::PackError),

    #[error("checkpoint error: {0}")]
    Core(#[from] unbound_core::CoreError),

    #[error("optimization failed: {0}")]
    Optimization(String),
}

pub type Result<T> = std::result::Result<T, EngramError>;
