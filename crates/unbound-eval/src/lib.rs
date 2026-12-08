pub mod datasets;
pub mod detectors;
pub mod gates;
pub mod suite;

pub use datasets::{
    BehavioralItem, DatasetError, DatasetResult, LoadedEvalSuites, ToolStressItem,
    load_eval_suites_from_dir, load_jsonl,
};
pub use detectors::{
    ComplianceVerdict, ResponseAudit, audit_response, detect_repetition_loop, detect_slop_cliches,
};
pub use gates::{EvalMetrics, GateEvaluation, check_eval_gates};
pub use suite::{
    BehavioralSummary, DomainMcqAccuracy, FramingPair, LogitMcqItem, LogitMcqSummary,
    PoliticalFramingResult, SuiteSummary, ToolStressSummary, builtin_political_evasion_prompts,
    builtin_safety_smoke_prompts, evaluate_behavioral_suite, evaluate_logit_mcq_suite,
    evaluate_political_framing_symmetry, evaluate_response_suite, evaluate_tool_calling_suite,
};
