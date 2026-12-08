pub mod arch;
pub mod checkpoint;
pub mod error;
pub mod manifest;
pub mod recipe;

pub use arch::{
    ArchitectureKind, EditableComponent, HyperConnectionRole, ModelConfig, ProtectedFamily,
    TensorClassification, classify_tensor,
};
pub use checkpoint::{
    CheckpointIndex, CheckpointInspection, RewriteOptions, RewriteOutcome, TensorData, TensorMeta,
    inspect_checkpoint, stream_rewrite_checkpoint,
};
pub use error::{CoreError, Result};
pub use manifest::{
    IntegrityReport, ProtectedTensorProof, ShardDigest, SurgeryManifest, TensorDeltaStats,
    sha256_bytes, sha256_file, verify_checkpoint_integrity,
};
pub use recipe::{
    AxisMode, AxisSpec, DepthRampConfig, EvalGatesConfig, LexotomyConfig, Recipe, ScopeConfig,
    SurgeryConfig, SurgeryMethod,
};
