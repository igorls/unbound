pub mod alphaedit;
pub mod cartridge;
pub mod compiler;
pub mod error;
pub mod nf4;
pub mod optimizer;
pub mod ple_module;
pub mod spec;
pub mod store;

pub use alphaedit::{
    AlphaEditConfig, AlphaEditMode, CLIENT_TOOLS_SYSTEM_PROMPT, CalibrationTrace,
    CompileKnowledgeReport, DistillationPair, GENERAL_CALIBRATION_TRACES, LayerCalibrationStats,
    LayerSolveMetrics, NullSpaceCache, RecallCheckItem, compile_alphaedit_knowledge,
    ensure_nullspace_cache, generate_distillation_pairs, solve_alphaedit_linear,
    solve_alphaedit_relu_gated, solve_alphaedit_whitened_relu, split_markdown_sections,
};
pub use cartridge::{
    ChunkSummary, CompileKbConfig, CompileKbReport, KB_STOPWORDS, build_kb_cartridge_manifest,
    compile_kb_cartridge, contains_entity_word_boundary, score_cartridge_query, tokenize_kb_terms,
};

pub use compiler::{
    CollisionAudit, CompileEngramReport, EntityCompileAudit, compile_engram, find_token_span,
    is_punctuation_token,
};
pub use error::{EngramError, Result};
pub use nf4::{Nf4ShardLut, PLE_HEAD_DIM, PLE_ROW_BYTES, encode_nf4_row};
pub use optimizer::{
    LossBreakdown, LossObjective, NinferLivePatchBackend, NinferScoreObjective, PlePatchBackend,
    Stage2Report, TrainablePleRow, optimize_ple_mezo_spsa,
};
pub use ple_module::{MultiPromptSolveInput, MultiPromptSolveResult, Qwen4PleModule, solve_ple_multiprompt};
pub use spec::{
    EntitySpec, FacetSpec, KbSpec, QaPair, Stage1Config, Stage2Config, extract_kb_from_markdown,
};
pub use store::{PLE_EMBED_DIM, PLE_NUM_HEADS, PleShardInfo, PleTableStore};
