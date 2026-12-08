pub mod bundle;
pub mod error;
pub mod harvester;
pub mod http;

pub use bundle::{ActivationBundle, HarvestFidelityReport, compare_harvest_fidelity};
pub use error::{NinferBridgeError, Result};
pub use harvester::{
    CotGenerationConfig, CotGenerationResult, FullSeqKldResult, NinferBridge, PromptItem,
    TextCandidateScore, TextScoreQuestion, TextScoreResult, TokenPoolMode, ToolCallSummary,
    UnboundRuntime, compute_kld_from_causal_scores,
};
pub use http::{
    ChatCompletionDetail, HiddenStateMessage, HttpNinferClient, HttpNinferConfig, PlePatchResponse,
    SequenceHiddenStates,
};
pub use ninfer_capi::{
    BackendError, CancelHandle, CandidateBranchSpec, CandidateScoreMode, CandidateScoreRequest,
    CapiBackend, CapiVtable, CausalScoreOptions, EngineHandle, GenerationOutcome,
    HiddenStatesOutput, InferenceBackend, MockBackend, MockConfig, PromptSpec, RequestOptions,
};
