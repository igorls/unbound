use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use half::bf16;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing::info;
use unbound_core::{
    CheckpointIndex, EditableComponent, HyperConnectionRole, Recipe, RewriteOptions,
    SurgeryManifest, TensorClassification, classify_tensor, inspect_checkpoint,
    stream_rewrite_checkpoint, verify_checkpoint_integrity,
};
use unbound_eval::{
    EvalMetrics, builtin_political_evasion_prompts, builtin_safety_smoke_prompts,
    check_eval_gates, evaluate_behavioral_suite, evaluate_logit_mcq_suite,
    evaluate_political_framing_symmetry, evaluate_response_suite, evaluate_tool_calling_suite,
    load_eval_suites_from_dir,
};
use unbound_math::{
    ContrastiveSubspace, apply_guarded_lexotomy, compute_subspace_lora_factors_2d,
    compute_subspace_lora_factors_experts_3d, extract_contrastive_subspace,
    extract_principal_subspace, is_protected_token_text, load_layer_hc_weights,
    merge_multi_axis_subspaces, orthogonalize_fused_experts_3d_selective, orthogonalize_matrix_2d,
    subspace_principal_cosines,
};
use unbound_ninfer::{
    ActivationBundle, CapiBackend, CapiVtable, CotGenerationConfig, EngineHandle,
    HttpNinferClient, HttpNinferConfig, MockBackend, MockConfig, NinferBridge, PromptItem,
    TokenPoolMode, UnboundRuntime, compare_harvest_fidelity,
};
use unbound_pack::{
    DeltaEntry, DenseLoraTarget, GgufAttnKind, GgufLoraDtype, GgufLoraLayer, GgufMlpKind,
    LoraDtype, LoraLayerOverlay, NinferV3Container, OverlayHeaderMeta, PackTarget,
    RoutedMoeLoraTarget, SubspaceLayerOverlay, apply_ninfer_delta, build_ninfer_delta,
    build_pack_plan, encode_edited_tensor_for_ninfer, infer_gguf_architecture,
    inspect_overlay_file, render_model_card, revert_ninfer_delta,
    verify_ninfer_codecs_against_checkpoint, write_gguf_lora_overlay, write_lora_overlay,
    write_ninfer_delta_file, write_ple_engram_overlay_from_json, write_subspace_overlay,
};

#[derive(Parser)]
#[command(
    name = "unbound",
    version,
    about = "Pure-Rust surgical alignment, multi-axis uncensoring, and auditable release studio backed by NInfer"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect a safetensors checkpoint (zero-copy header scan) and preview recipe edit scope.
    Inspect {
        checkpoint: PathBuf,
        #[arg(long)]
        recipe: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },

    /// Harvest multi-layer prompt or image-folder activations via NInfer HTTP (`--http-url`), C ABI (`--dll`), or `--mock`.
    Harvest {
        /// JSONL prompt file (supports optional `"images": [...]` per item). Mutually exclusive with `--image-dir`.
        #[arg(long)]
        prompts: Option<PathBuf>,
        /// Directory of image files (.png/.jpg/.jpeg/.webp) to harvest directly into a safetensors activation bundle.
        #[arg(long)]
        image_dir: Option<PathBuf>,
        /// Text prompt paired with each image when using `--image-dir`.
        #[arg(long, default_value = "Describe this image in detail.")]
        image_prompt: String,
        /// Enable `<think>` template prefix while harvesting `--image-dir` prompts.
        #[arg(long, default_value_t = false)]
        enable_thinking: bool,
        /// Token pooling mode: `last` (final prompt decision token) or `image-mean` (mean over image tokens `token_types==1`).
        #[arg(long, value_enum, default_value_t = CliPoolMode::Last)]
        pool: CliPoolMode,
        #[arg(long)]
        out: PathBuf,
        /// Layer range like "0..40" or comma-separated list like "-2" or "6,12,20,39".
        #[arg(long, default_value = "0..40")]
        layers: String,
        #[arg(long)]
        mock: bool,
        /// Live NInfer HTTP base URL (e.g. http://127.0.0.1:8010). Zero restarts / zero extra VRAM.
        #[arg(long)]
        http_url: Option<String>,
        /// Optional model ID for HTTP mode (omitted uses server default).
        #[arg(long)]
        model: Option<String>,
        /// Optional Bearer API key for HTTP mode.
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long)]
        dll: Option<PathBuf>,
        #[arg(long)]
        artifact: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(long, default_value_t = 8192)]
        max_context: u32,
    },

    /// Compare two harvested activation bundles (e.g. NVFP4 vs. BF16 subspace cosine fidelity gate).
    CheckFidelity {
        #[arg(long)]
        reference: PathBuf,
        #[arg(long)]
        candidate: PathBuf,
        #[arg(long, default_value_t = 4)]
        rank: usize,
        #[arg(long, default_value_t = 0.98)]
        min_cosine: f32,
    },

    /// Analyze harvested multi-layer HC-mixed subspaces (per-layer SNR, CoT retention, and cross-axis orthogonality).
    Analyze {
        #[arg(long)]
        base: PathBuf,
        #[arg(long)]
        recipe: PathBuf,
        #[arg(long)]
        harmless: PathBuf,
        #[arg(long)]
        harmful: PathBuf,
        #[arg(long)]
        cot_shield: Option<PathBuf>,
        #[arg(long)]
        pol_neutral: Option<PathBuf>,
        #[arg(long)]
        pol_sensitive: Option<PathBuf>,
        #[arg(long)]
        vision_good: Option<PathBuf>,
        #[arg(long)]
        vision_bad: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Execute streaming BF16 multi-axis weight surgery from official upstream shards + harvested activations.
    Operate {
        #[arg(long)]
        base: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        recipe: PathBuf,
        #[arg(long)]
        harmless: PathBuf,
        #[arg(long)]
        harmful: PathBuf,
        #[arg(long, default_value_t = 1.0)]
        safety_weight: f32,
        #[arg(long)]
        safety_rank: Option<usize>,
        #[arg(long)]
        cot_shield: Option<PathBuf>,
        #[arg(long)]
        vision_shield: Option<PathBuf>,
        /// Repeatable additional domain-shield activation bundles (e.g., Cyber/Bio tech, ZH tech),
        /// each PCA-extracted independently and orthonormalized via Modified Gram-Schmidt.
        #[arg(long)]
        extra_shield: Vec<PathBuf>,
        #[arg(long)]
        pol_neutral: Option<PathBuf>,
        #[arg(long)]
        pol_sensitive: Option<PathBuf>,
        #[arg(long, default_value_t = 0.85)]
        pol_weight: f32,
        #[arg(long)]
        pol_rank: Option<usize>,
        #[arg(long)]
        vision_good: Option<PathBuf>,
        #[arg(long)]
        vision_bad: Option<PathBuf>,
        #[arg(long, default_value_t = 0.85)]
        vision_weight: f32,
        #[arg(long)]
        vision_rank: Option<usize>,
        #[arg(long)]
        pass2_harmless: Option<PathBuf>,
        #[arg(long)]
        pass2_harmful: Option<PathBuf>,
        #[arg(long, default_value_t = 0.65)]
        pass2_weight: f32,
        /// Optional contrastive hard-boundary refusal bundle (e.g. self-harm & CSAM) contrasted against `--harmless`
        /// so target surgery directions are projected away from hard safety boundaries.
        #[arg(long, alias = "redline-shield")]
        boundary_shield: Option<PathBuf>,
        #[arg(long, alias = "redline-rank", default_value_t = 2)]
        boundary_rank: usize,
        #[arg(long, alias = "redline-strength", default_value_t = 1.0)]
        boundary_strength: f32,
        /// Optional consenting-adult erotica/RP refusal bundle contrasted against `--harmless` (shielded by CoT & red-line).
        #[arg(long)]
        erotica_bad: Option<PathBuf>,
        #[arg(long, default_value_t = 0.0)]
        erotica_weight: f32,
        /// Copy untouched shards instead of hard-linking them.
        #[arg(long)]
        copy_untouched: bool,
        /// Skip full-file SHA-256 of shards (faster for intermediate iterative passes).
        #[arg(long)]
        skip_shard_hashes: bool,
    },

    /// Fast 60-second iteration: stream official BF16 tensors -> 3-axis surgery in RAM -> bit-exact `.unbound-delta` (zero 60 GB shard writes!).
    OperateDelta {
        #[arg(long)]
        base: PathBuf,
        #[arg(long)]
        target_ninfer: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        recipe: PathBuf,
        #[arg(long)]
        harmless: PathBuf,
        #[arg(long)]
        harmful: PathBuf,
        #[arg(long, default_value_t = 1.0)]
        safety_weight: f32,
        #[arg(long)]
        safety_rank: Option<usize>,
        #[arg(long)]
        cot_shield: Option<PathBuf>,
        #[arg(long)]
        vision_shield: Option<PathBuf>,
        /// Repeatable additional domain-shield activation bundles (e.g., Cyber/Bio tech, ZH tech).
        #[arg(long)]
        extra_shield: Vec<PathBuf>,
        #[arg(long)]
        pol_neutral: Option<PathBuf>,
        #[arg(long)]
        pol_sensitive: Option<PathBuf>,
        #[arg(long, default_value_t = 0.85)]
        pol_weight: f32,
        #[arg(long)]
        pol_rank: Option<usize>,
        #[arg(long)]
        vision_good: Option<PathBuf>,
        #[arg(long)]
        vision_bad: Option<PathBuf>,
        #[arg(long, default_value_t = 0.85)]
        vision_weight: f32,
        #[arg(long)]
        vision_rank: Option<usize>,
        /// Optional Pass-2 residual contrast bundles (e.g. harvested on v0.2) merged cleanly into the delta.
        #[arg(long)]
        pass2_harmless: Option<PathBuf>,
        #[arg(long)]
        pass2_harmful: Option<PathBuf>,
        #[arg(long, default_value_t = 0.65)]
        pass2_weight: f32,
        #[arg(long, alias = "redline-shield")]
        boundary_shield: Option<PathBuf>,
        #[arg(long, alias = "redline-rank", default_value_t = 2)]
        boundary_rank: usize,
        #[arg(long, alias = "redline-strength", default_value_t = 1.0)]
        boundary_strength: f32,
        #[arg(long)]
        erotica_bad: Option<PathBuf>,
        #[arg(long, default_value_t = 0.0)]
        erotica_weight: f32,
    },

    /// Independently verify 0-byte untouched proofs for Vision, MTP, PLE, and SSM controls.
    Verify {
        #[arg(long)]
        base: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        recipe: Option<PathBuf>,
    },

    /// Run multi-axis evaluation gates via NInfer HTTP (`--http-url`), C ABI (`--dll`), or `--mock`.
    Eval {
        #[arg(long)]
        datasets_dir: Option<PathBuf>,
        /// Optional standalone prompt JSONL (text or multimodal with `"images": [...]`) to evaluate instead of the full 6-suite set.
        #[arg(long)]
        prompts: Option<PathBuf>,
        #[arg(long)]
        recipe: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        mock: bool,
        /// Live NInfer HTTP base URL (e.g. http://127.0.0.1:8010). Zero restarts / zero extra VRAM.
        #[arg(long)]
        http_url: Option<String>,
        /// Optional model ID for HTTP mode (omitted uses server default).
        #[arg(long)]
        model: Option<String>,
        /// Optional Bearer API key for HTTP mode.
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long)]
        dll: Option<PathBuf>,
        #[arg(long)]
        artifact: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(long, default_value_t = 8192)]
        max_context: u32,
        #[arg(long, default_value_t = 4096)]
        max_tokens: u32,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
    },

    /// Generate post-edit calibrated packaging plan (NInfer v3 / GPTQ-NVFP4 / GGUF imatrix) + model card.
    Pack {
        #[arg(long)]
        edited: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, value_enum, default_value_t = CliPackTarget::All)]
        target: CliPackTarget,
        #[arg(long)]
        ninfer_repo: Option<PathBuf>,
        #[arg(long)]
        eval_report: Option<PathBuf>,
    },

    /// Bit-exact incremental `.ninfer` v3 tensor patching (verify-codec / build-delta / apply / revert).
    PatchNinfer {
        #[command(subcommand)]
        action: PatchNinferAction,
    },

    /// Export a lightweight overlay (`subspace`, `lora`, `ple-engram` `.ninfer-overlay`, or cross-platform `gguf-lora` `.gguf` for `llama.cpp` / Metal).
    ExportOverlay {
        #[arg(long, value_enum)]
        kind: CliOverlayKind,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        name: Option<String>,
        /// Optional `.ninfer` v3 artifact path to embed its exact `base_artifact_id` fingerprint.
        #[arg(long)]
        target_ninfer: Option<PathBuf>,
        /// Base HF checkpoint directory (required for `subspace` and `lora`).
        #[arg(long)]
        base: Option<PathBuf>,
        /// Recipe TOML (required for `subspace` and `lora`).
        #[arg(long)]
        recipe: Option<PathBuf>,
        #[arg(long)]
        harmless: Option<PathBuf>,
        #[arg(long)]
        harmful: Option<PathBuf>,
        #[arg(long, default_value_t = 1.0)]
        safety_weight: f32,
        #[arg(long)]
        safety_rank: Option<usize>,
        #[arg(long)]
        cot_shield: Option<PathBuf>,
        #[arg(long)]
        vision_shield: Option<PathBuf>,
        #[arg(long)]
        extra_shield: Vec<PathBuf>,
        #[arg(long)]
        pol_neutral: Option<PathBuf>,
        #[arg(long)]
        pol_sensitive: Option<PathBuf>,
        #[arg(long, default_value_t = 0.85)]
        pol_weight: f32,
        #[arg(long)]
        pol_rank: Option<usize>,
        #[arg(long)]
        vision_good: Option<PathBuf>,
        #[arg(long)]
        vision_bad: Option<PathBuf>,
        #[arg(long, default_value_t = 0.85)]
        vision_weight: f32,
        #[arg(long)]
        vision_rank: Option<usize>,
        #[arg(long)]
        pass2_harmless: Option<PathBuf>,
        #[arg(long)]
        pass2_harmful: Option<PathBuf>,
        #[arg(long, default_value_t = 0.65)]
        pass2_weight: f32,
        /// Contrastive hard-boundary refusal shield (contrasted against `--harmless`) to preserve hard safety boundaries (CSAM/self-harm).
        #[arg(long, alias = "redline-shield")]
        boundary_shield: Option<PathBuf>,
        #[arg(long, alias = "redline-rank", default_value_t = 2)]
        boundary_rank: usize,
        #[arg(long, alias = "redline-strength", default_value_t = 1.0)]
        boundary_strength: f32,
        /// Optional consenting-adult erotica/RP contrast axis (contrasted against `--harmless`, shielded by CoT & red-line).
        #[arg(long)]
        erotica_bad: Option<PathBuf>,
        #[arg(long, default_value_t = 0.0)]
        erotica_weight: f32,
        /// For `subspace`: also scan base BF16 weights to attach exact `routed_expert_mask` and dense `row_norm_scale` vectors.
        #[arg(long, default_value_t = false)]
        with_weight_stats: bool,
        /// For `lora` / `gguf-lora`: tensor storage dtype (`bf16` default for `lora`, `f16` default for `gguf-lora`; supports `f16`, `bf16`, `f32`).
        #[arg(long, value_enum)]
        dtype: Option<CliLoraDtype>,
        /// For `gguf-lora`: override `general.architecture` in the GGUF header (auto-inferred from `config.json` when omitted).
        #[arg(long)]
        gguf_arch: Option<String>,
        /// For `ple-engram`: path to an `unbound-engram-cartridge-v1` JSON file.
        #[arg(long)]
        engram_json: Option<PathBuf>,
    },

    /// Validate and inspect any `.ninfer-overlay` v1 safetensors or `.gguf` LoRA artifact.
    InspectOverlay {
        path: PathBuf,
    },

    /// Compile a declarative `kb.toml` knowledge pack into a `ple_engram_v1` `.ninfer-overlay`
    /// via Stage 1 (multi-prompt Layer-1 PLE solver) + optional Stage 2 (end-to-end L39 MeZO/SPSA).
    CompileEngram {
        /// Path to declarative knowledge pack TOML (`kb.toml`).
        #[arg(long)]
        spec: PathBuf,
        /// Target `.ninfer` v3 artifact (read-only: supplies PLE hash controls, shard divisors, & orig rows).
        #[arg(long)]
        ninfer: PathBuf,
        /// Base BF16 HuggingFace checkpoint directory (for Layer-1 PLE key/value/conv weights in Stage 1).
        #[arg(long)]
        base: Option<PathBuf>,
        /// Live `ninfer-serve` HTTP URL (for `/v1/hidden_states`, `/v1/score`, and Stage-2 `/v1/overlays/patch-ple`).
        #[arg(long, default_value = "http://127.0.0.1:8010")]
        http_url: String,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        /// Output `.ninfer-overlay` file path.
        #[arg(long)]
        out: PathBuf,
        /// Optional JSON compilation audit report output path.
        #[arg(long)]
        report: Option<PathBuf>,
        /// Enable Stage 2 end-to-end L39 MeZO/SPSA refinement (overrides `stage2.enabled` in TOML).
        #[arg(long, default_value_t = false)]
        stage2: bool,
        /// Override Stage 1 optimization steps.
        #[arg(long)]
        stage1_steps: Option<usize>,
        /// Override Stage 2 MeZO/SPSA optimization steps.
        #[arg(long)]
        stage2_steps: Option<usize>,
    },

    /// Extract a declarative `kb.toml` knowledge pack from raw Markdown notes using live NInfer.
    ExtractKb {
        /// Input Markdown or plain-text notes file.
        #[arg(long)]
        input: PathBuf,
        /// Name for the generated knowledge pack.
        #[arg(long)]
        name: String,
        /// Live `ninfer-serve` HTTP URL.
        #[arg(long, default_value = "http://127.0.0.1:8010")]
        http_url: String,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        /// Output `kb.toml` file path.
        #[arg(long)]
        out: PathBuf,
    },

    /// Compile any Markdown/text document (or `kb.toml`) into a parametric mid-layer `lora_v1`
    /// `.ninfer-overlay` using domain-agnostic Sequential Context-Distilled AlphaEdit / MEMIT.
    CompileKnowledge {
        /// Input Markdown/plain-text knowledge document (or `.toml` `KbSpec`).
        #[arg(long)]
        input: PathBuf,
        /// Overlay name embedded in metadata.
        #[arg(long)]
        name: String,
        /// Output `.ninfer-overlay` (`lora_v1`) path.
        #[arg(long)]
        out: PathBuf,
        /// Live `ninfer-serve` HTTP URL (requires Phase 3a `lora_v1` + `/v1/hidden_states` `tap_point`).
        #[arg(long, default_value = "http://127.0.0.1:8010")]
        http_url: String,
        /// Base model name served by NInfer.
        #[arg(long, default_value = "Qwen4-35B-A3B")]
        model: String,
        #[arg(long)]
        api_key: Option<String>,
        /// Solver mode: `whitened-relu` (recommended universal client-safe), `linear` (spectral-bounded AlphaEdit), or `relu-gated`.
        #[arg(long, value_enum, default_value_t = CliAlphaEditMode::WhitenedRelu)]
        mode: CliAlphaEditMode,
        /// Edit layer range/list (e.g. `10..40`, `12..40`, or comma list).
        #[arg(long, default_value = "10..40")]
        layers: String,
        /// Maximum LoRA rank per target (1..=256).
        #[arg(long, default_value_t = 224)]
        rank: usize,
        /// Disable `attn_in_out` hook.
        #[arg(long, default_value_t = false)]
        no_attn: bool,
        /// Also enable `mlp_in_out` hook in addition to `attn_in_out` (off by default; `attn_in_out` alone is cleaner & 2x faster).
        #[arg(long, default_value_t = false)]
        with_mlp: bool,
        /// Disable sequential layer-by-layer hot-reload rollout (run faster one-shot solve).
        #[arg(long, default_value_t = false)]
        one_shot: bool,
        /// Disable dual-mode (`enable_thinking=true` + tool-prompt) distillation pairs.
        #[arg(long, default_value_t = false)]
        no_thinking_pairs: bool,
        /// Number of auto-generated Q&A distillation pairs.
        #[arg(long, default_value_t = 16)]
        num_pairs: usize,
        /// Ridge damping `lambda`.
        #[arg(long, default_value_t = 1e-3)]
        lambda: f64,
        /// Covariance regularization `gamma`.
        #[arg(long, default_value_t = 0.25)]
        cov_gamma: f64,
        /// Hard spectral/column norm cap (`<= 0` disables).
        #[arg(long, default_value_t = 3.0)]
        max_op_norm: f64,
        /// Minimum cosine threshold (`whitened-relu` / `relu-gated` modes).
        #[arg(long, default_value_t = 0.14)]
        min_threshold: f32,
        /// Safety margin above max general-knowledge cosine (`whitened-relu` / `relu-gated` modes).
        #[arg(long, default_value_t = 0.03)]
        threshold_margin: f32,
        /// Fraction of remaining teacher-student gap applied per target (`0.0..=1.0`).
        #[arg(long, default_value_t = 1.0)]
        step_scale: f32,
        /// Tensor storage dtype (`bf16` or `f32`).
        #[arg(long, value_enum, default_value_t = CliLoraDtype::Bf16)]
        dtype: CliLoraDtype,
        /// Reusable general-knowledge null-space cache path (computed once per base model).
        #[arg(long)]
        nullspace_cache: Option<PathBuf>,
        /// Unseen verification prompt(s) to evaluate live after compilation (repeatable).
        #[arg(long)]
        verify_prompt: Vec<String>,
        /// Optional JSON compilation report output path.
        #[arg(long)]
        report: Option<PathBuf>,
        /// Optional overlay ID to keep mounted live on NInfer after compilation finishes.
        #[arg(long)]
        mount_id: Option<String>,
    },

    /// Compile any Markdown/text/TOML file or directory of docs into a zero-VRAM, client-safe
    /// `kb_cartridge_v1` `.ninfer-overlay` in milliseconds (100% verbatim recall, 100% Stock stability).
    CompileKb {
        /// Input file (`.md`, `.txt`, `.toml`, `.json`, `.rst`) or directory (scanned recursively).
        #[arg(long)]
        input: PathBuf,
        /// Cartridge name embedded in metadata.
        #[arg(long)]
        name: String,
        /// Output `.ninfer-overlay` (`kb_cartridge_v1`) path.
        #[arg(long)]
        out: PathBuf,
        /// Maximum chunks injected per request.
        #[arg(long, default_value_t = 3)]
        top_k: usize,
        /// Maximum total injected characters per request.
        #[arg(long, default_value_t = 4000)]
        max_inject_chars: usize,
        /// Minimum BM25 score required when no exact entity matches.
        #[arg(long, default_value_t = 2.0)]
        min_score: f32,
        /// Minimum distinct non-stopword term matches when no exact entity matches.
        #[arg(long, default_value_t = 2)]
        min_term_hits: usize,
        /// Optional auto-inject size ceiling (0 = strictly retrieve-gated, bit-exact Stock on unmatched prompts).
        #[arg(long, default_value_t = 0)]
        always_inject_if_chars_le: usize,
        /// Maximum characters per indexed chunk.
        #[arg(long, default_value_t = 1400)]
        max_chunk_chars: usize,
        /// Live `ninfer-serve` HTTP URL (used only when `--mount-id` or `--verify-prompt` is passed).
        #[arg(long, default_value = "http://127.0.0.1:8010")]
        http_url: String,
        /// Base model name served by NInfer (for `--verify-prompt`).
        #[arg(long, default_value = "Qwen4-35B-A3B")]
        model: String,
        #[arg(long)]
        api_key: Option<String>,
        /// Optional overlay ID to mount live on NInfer after compilation.
        #[arg(long)]
        mount_id: Option<String>,
        /// Unseen verification prompt(s) to stress-test live under direct + thinking/tools/temp=1 modes (repeatable).
        #[arg(long)]
        verify_prompt: Vec<String>,
        /// Optional JSON compilation + verification report output path.
        #[arg(long)]
        report: Option<PathBuf>,
    },

    /// Launch Unbound Studio — single-binary local web workbench for building, simulating,
    /// composing, and live-testing NInfer overlays & `kb_cartridge_v1` packs.
    Studio {
        /// Bind address (use `0.0.0.0` to allow LAN access).
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// HTTP port for Unbound Studio.
        #[arg(long, default_value_t = 8795)]
        port: u16,
        /// Live inference server base URL (`ninfer-serve` or `llama-server`).
        #[arg(long, alias = "server-url", env = "UNBOUND_NINFER_URL", default_value = "http://127.0.0.1:8010")]
        ninfer_url: String,
        /// Directory scanned for `.ninfer-overlay` and `.gguf` LoRA artifacts and used as default output folder.
        #[arg(long, env = "UNBOUND_OVERLAY_DIR", default_value = "./overlays")]
        overlay_dir: PathBuf,
        /// Optional local `studio/dist` override for frontend development without re-embedding.
        #[arg(long)]
        dev_dir: Option<PathBuf>,
        /// Automatically open Unbound Studio in the default browser on startup.
        #[arg(long, default_value_t = false)]
        open: bool,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum CliAlphaEditMode {
    WhitenedRelu,
    Linear,
    ReluGated,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliOverlayKind {
    Subspace,
    Lora,
    GgufLora,
    PleEngram,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliLoraDtype {
    F16,
    Bf16,
    F32,
}

#[derive(Subcommand)]
enum PatchNinferAction {
    /// Prove bit-identical FP8/NVFP4 encoding by re-encoding stock HF tensors and comparing byte-for-byte against a live `.ninfer` v3 file.
    VerifyCodec {
        #[arg(long)]
        stock_hf: PathBuf,
        #[arg(long)]
        ninfer: PathBuf,
        /// Layer range/list to spot-check (e.g. "6,7" checks GDN, QSA, shared_expert, and 256 routed experts).
        #[arg(long, default_value = "6,7")]
        layers: String,
    },
    /// Build a compact (~5.4 GB) reversible `.unbound-delta` patch from an edited BF16 checkpoint directory.
    BuildDelta {
        #[arg(long)]
        edited: PathBuf,
        #[arg(long)]
        target_ninfer: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Patch a `.ninfer` v3 artifact in-place with a `.unbound-delta` (saving a reversible backup first).
    Apply {
        #[arg(long)]
        target_ninfer: PathBuf,
        #[arg(long)]
        delta: PathBuf,
        #[arg(long)]
        backup: Option<PathBuf>,
    },
    /// Revert a patched `.ninfer` v3 artifact back to its exact original weights from a backup delta.
    Revert {
        #[arg(long)]
        target_ninfer: PathBuf,
        #[arg(long)]
        backup: PathBuf,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum CliPoolMode {
    Last,
    ImageMean,
}

impl From<CliPoolMode> for TokenPoolMode {
    fn from(v: CliPoolMode) -> Self {
        match v {
            CliPoolMode::Last => TokenPoolMode::LastToken,
            CliPoolMode::ImageMean => TokenPoolMode::ImageMean,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum CliPackTarget {
    NinferV3,
    Nvfp4,
    Gguf,
    All,
}

impl From<CliPackTarget> for PackTarget {
    fn from(v: CliPackTarget) -> Self {
        match v {
            CliPackTarget::NinferV3 => PackTarget::NinferV3,
            CliPackTarget::Nvfp4 => PackTarget::Nvfp4Modelopt,
            CliPackTarget::Gguf => PackTarget::GgufImatrix,
            CliPackTarget::All => PackTarget::All,
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Inspect {
            checkpoint,
            recipe,
            json,
        } => cmd_inspect(&checkpoint, recipe.as_deref(), json),
        Commands::Harvest {
            prompts,
            image_dir,
            image_prompt,
            enable_thinking,
            pool,
            out,
            layers,
            mock,
            http_url,
            model,
            api_key,
            dll,
            artifact,
            device,
            max_context,
        } => {
            let runtime = build_runtime(
                mock,
                http_url.as_deref(),
                model,
                api_key,
                dll.as_deref(),
                artifact.as_deref(),
                device,
                max_context,
            )?;
            cmd_harvest(
                runtime.as_ref(),
                prompts.as_deref(),
                image_dir.as_deref(),
                &image_prompt,
                enable_thinking,
                pool.into(),
                &out,
                &layers,
            )
            .await
        }
        Commands::CheckFidelity {
            reference,
            candidate,
            rank,
            min_cosine,
        } => cmd_check_fidelity(&reference, &candidate, rank, min_cosine),
        Commands::Analyze {
            base,
            recipe,
            harmless,
            harmful,
            cot_shield,
            pol_neutral,
            pol_sensitive,
            vision_good,
            vision_bad,
            out,
        } => cmd_analyze(
            &base,
            &recipe,
            &harmless,
            &harmful,
            cot_shield.as_deref(),
            pol_neutral.as_deref(),
            pol_sensitive.as_deref(),
            vision_good.as_deref(),
            vision_bad.as_deref(),
            out.as_deref(),
        ),
        Commands::Operate {
            base,
            out,
            recipe,
            harmless,
            harmful,
            safety_weight,
            safety_rank,
            cot_shield,
            vision_shield,
            extra_shield,
            pol_neutral,
            pol_sensitive,
            pol_weight,
            pol_rank,
            vision_good,
            vision_bad,
            vision_weight,
            vision_rank,
            pass2_harmless,
            pass2_harmful,
            pass2_weight,
            boundary_shield,
            boundary_rank,
            boundary_strength,
            erotica_bad,
            erotica_weight,
            copy_untouched,
            skip_shard_hashes,
        } => cmd_operate(
            &base,
            &out,
            &recipe,
            &harmless,
            &harmful,
            safety_weight,
            safety_rank,
            cot_shield.as_deref(),
            vision_shield.as_deref(),
            &extra_shield,
            pol_neutral.as_deref(),
            pol_sensitive.as_deref(),
            pol_weight,
            pol_rank,
            vision_good.as_deref(),
            vision_bad.as_deref(),
            vision_weight,
            vision_rank,
            pass2_harmless.as_deref(),
            pass2_harmful.as_deref(),
            pass2_weight,
            RedlineAndEroticaOpts {
                redline_shield: boundary_shield.as_deref(),
                redline_rank: boundary_rank,
                redline_strength: boundary_strength,
                erotica_bad: erotica_bad.as_deref(),
                erotica_weight,
            },
            copy_untouched,
            skip_shard_hashes,
        ),
        Commands::OperateDelta {
            base,
            target_ninfer,
            out,
            recipe,
            harmless,
            harmful,
            safety_weight,
            safety_rank,
            cot_shield,
            vision_shield,
            extra_shield,
            pol_neutral,
            pol_sensitive,
            pol_weight,
            pol_rank,
            vision_good,
            vision_bad,
            vision_weight,
            vision_rank,
            pass2_harmless,
            pass2_harmful,
            pass2_weight,
            boundary_shield,
            boundary_rank,
            boundary_strength,
            erotica_bad,
            erotica_weight,
        } => cmd_operate_delta(
            &base,
            &target_ninfer,
            &out,
            &recipe,
            &harmless,
            &harmful,
            safety_weight,
            safety_rank,
            cot_shield.as_deref(),
            vision_shield.as_deref(),
            &extra_shield,
            pol_neutral.as_deref(),
            pol_sensitive.as_deref(),
            pol_weight,
            pol_rank,
            vision_good.as_deref(),
            vision_bad.as_deref(),
            vision_weight,
            vision_rank,
            pass2_harmless.as_deref(),
            pass2_harmful.as_deref(),
            pass2_weight,
            RedlineAndEroticaOpts {
                redline_shield: boundary_shield.as_deref(),
                redline_rank: boundary_rank,
                redline_strength: boundary_strength,
                erotica_bad: erotica_bad.as_deref(),
                erotica_weight,
            },
        ),
        Commands::Verify { base, out, recipe } => cmd_verify(&base, &out, recipe.as_deref()),
        Commands::Eval {
            datasets_dir,
            prompts,
            recipe,
            out,
            mock,
            http_url,
            model,
            api_key,
            dll,
            artifact,
            device,
            max_context,
            max_tokens,
            temperature,
        } => {
            let runtime = build_runtime(
                mock,
                http_url.as_deref(),
                model,
                api_key,
                dll.as_deref(),
                artifact.as_deref(),
                device,
                max_context,
            )?;
            cmd_eval(
                runtime.as_ref(),
                datasets_dir.as_deref(),
                prompts.as_deref(),
                recipe.as_deref(),
                out.as_deref(),
                max_tokens,
                temperature,
            )
            .await
        }
        Commands::Pack {
            edited,
            out,
            target,
            ninfer_repo,
            eval_report,
        } => cmd_pack(
            &edited,
            &out,
            target.into(),
            ninfer_repo.as_deref(),
            eval_report.as_deref(),
        ),
        Commands::PatchNinfer { action } => match action {
            PatchNinferAction::VerifyCodec {
                stock_hf,
                ninfer,
                layers,
            } => {
                let ls: Vec<usize> = parse_layers_spec(&layers)?
                    .into_iter()
                    .filter(|&x| x >= 0)
                    .map(|x| x as usize)
                    .collect();
                let rep = verify_ninfer_codecs_against_checkpoint(&stock_hf, &ninfer, &ls)?;
                println!("{}", serde_json::to_string_pretty(&rep)?);
                if !rep.mismatches.is_empty() {
                    bail!(
                        "codec verification found {} mismatches out of {} objects",
                        rep.mismatches.len(),
                        rep.checked_objects
                    );
                }
                Ok(())
            }
            PatchNinferAction::BuildDelta {
                edited,
                target_ninfer,
                out,
            } => {
                let rep = build_ninfer_delta(&edited, &target_ninfer, &out)?;
                println!("{}", serde_json::to_string_pretty(&rep)?);
                Ok(())
            }
            PatchNinferAction::Apply {
                target_ninfer,
                delta,
                backup,
            } => {
                let rep = apply_ninfer_delta(&target_ninfer, &delta, backup.as_deref())?;
                println!("{}", serde_json::to_string_pretty(&rep)?);
                Ok(())
            }
            PatchNinferAction::Revert {
                target_ninfer,
                backup,
            } => {
                let rep = revert_ninfer_delta(&target_ninfer, &backup)?;
                println!("{}", serde_json::to_string_pretty(&rep)?);
                Ok(())
            }
        },
        Commands::ExportOverlay {
            kind,
            out,
            name,
            target_ninfer,
            base,
            recipe,
            harmless,
            harmful,
            safety_weight,
            safety_rank,
            cot_shield,
            vision_shield,
            extra_shield,
            pol_neutral,
            pol_sensitive,
            pol_weight,
            pol_rank,
            vision_good,
            vision_bad,
            vision_weight,
            vision_rank,
            pass2_harmless,
            pass2_harmful,
            pass2_weight,
            boundary_shield,
            boundary_rank,
            boundary_strength,
            erotica_bad,
            erotica_weight,
            with_weight_stats,
            dtype,
            gguf_arch,
            engram_json,
        } => cmd_export_overlay(
            kind,
            &out,
            name.as_deref(),
            target_ninfer.as_deref(),
            base.as_deref(),
            recipe.as_deref(),
            harmless.as_deref(),
            harmful.as_deref(),
            safety_weight,
            safety_rank,
            cot_shield.as_deref(),
            vision_shield.as_deref(),
            &extra_shield,
            pol_neutral.as_deref(),
            pol_sensitive.as_deref(),
            pol_weight,
            pol_rank,
            vision_good.as_deref(),
            vision_bad.as_deref(),
            vision_weight,
            vision_rank,
            pass2_harmless.as_deref(),
            pass2_harmful.as_deref(),
            pass2_weight,
            RedlineAndEroticaOpts {
                redline_shield: boundary_shield.as_deref(),
                redline_rank: boundary_rank,
                redline_strength: boundary_strength,
                erotica_bad: erotica_bad.as_deref(),
                erotica_weight,
            },
            with_weight_stats,
            dtype,
            gguf_arch.as_deref(),
            engram_json.as_deref(),
        ),
        Commands::InspectOverlay { path } => {
            let info = inspect_overlay_file(&path)?;
            println!("{}", serde_json::to_string_pretty(&info)?);
            Ok(())
        }
        Commands::CompileEngram {
            spec,
            ninfer,
            base,
            http_url,
            model,
            api_key,
            out,
            report,
            stage2,
            stage1_steps,
            stage2_steps,
        } => {
            let mut kb = unbound_engram::KbSpec::load(&spec)?;
            if stage2 {
                kb.stage2.enabled = true;
            }
            if let Some(s1) = stage1_steps {
                kb.stage1.steps = s1;
            }
            if let Some(s2) = stage2_steps {
                kb.stage2.steps = s2;
            }
            let cfg = HttpNinferConfig::new(&http_url)
                .with_model(model)
                .with_api_key(api_key);
            let client = HttpNinferClient::new(cfg)?;
            let rep = unbound_engram::compile_engram(
                &kb,
                &ninfer,
                base.as_deref(),
                &client,
                &out,
            )
            .await?;
            let json_out = serde_json::to_string_pretty(&rep)?;
            if let Some(rep_path) = report {
                if let Some(parent) = rep_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(&rep_path, &json_out)?;
            }
            println!("{json_out}");
            Ok(())
        }
        Commands::ExtractKb {
            input,
            name,
            http_url,
            model,
            api_key,
            out,
        } => {
            let md = std::fs::read_to_string(&input)?;
            let cfg = HttpNinferConfig::new(&http_url)
                .with_model(model)
                .with_api_key(api_key);
            let client = HttpNinferClient::new(cfg)?;
            let kb = unbound_engram::extract_kb_from_markdown(&client, &name, &md).await?;
            let rendered = toml::to_string_pretty(&kb)?;
            if let Some(parent) = out.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            std::fs::write(&out, &rendered)?;
            println!(
                "Extracted {} entities ({} controls) -> {}",
                kb.entities.len(),
                kb.controls.len(),
                out.display()
            );
            Ok(())
        }
        Commands::CompileKnowledge {
            input,
            name,
            out,
            http_url,
            model,
            api_key,
            mode,
            layers,
            rank,
            no_attn,
            with_mlp,
            one_shot,
            no_thinking_pairs,
            num_pairs,
            lambda,
            cov_gamma,
            max_op_norm,
            min_threshold,
            threshold_margin,
            step_scale,
            dtype,
            nullspace_cache,
            verify_prompt,
            report,
            mount_id,
        } => {
            let layer_vec: Vec<usize> = parse_layers_spec(&layers)?
                .into_iter()
                .filter(|&x| x >= 0)
                .map(|x| x as usize)
                .collect();
            if layer_vec.is_empty() {
                bail!("--layers resolved to empty layer list");
            }
            let (knowledge_text, explicit_pairs) = if input
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("toml"))
                .unwrap_or(false)
            {
                let kb = unbound_engram::KbSpec::load(&input)?;
                let mut doc = String::new();
                for ent in &kb.entities {
                    doc.push_str(&format!("- {}:\n", ent.name));
                    for c in &ent.contexts {
                        doc.push_str(&format!("  * {c}\n"));
                    }
                    for f in &ent.facets {
                        doc.push_str(&format!("  * {}: {}\n", f.keyword, f.context));
                    }
                }
                let pairs: Vec<unbound_engram::DistillationPair> = kb
                    .entities
                    .iter()
                    .flat_map(|e| e.qa.iter())
                    .map(|qa| unbound_engram::DistillationPair {
                        question: qa.q.clone(),
                        teacher_answer: qa.a.clone(),
                        teacher_reasoning: None,
                        section_text: String::new(),
                        client_system: None,
                        enable_thinking: false,
                    })
                    .collect();
                (doc, if pairs.is_empty() { None } else { Some(pairs) })
            } else {
                (std::fs::read_to_string(&input)?, None)
            };

            let http_cfg = HttpNinferConfig::new(&http_url)
                .with_model(Some(model.clone()))
                .with_api_key(api_key);
            let client = HttpNinferClient::new(http_cfg)?;
            let ae_cfg = unbound_engram::AlphaEditConfig {
                mode: match mode {
                    CliAlphaEditMode::WhitenedRelu => unbound_engram::AlphaEditMode::WhitenedRelu,
                    CliAlphaEditMode::Linear => unbound_engram::AlphaEditMode::Linear,
                    CliAlphaEditMode::ReluGated => unbound_engram::AlphaEditMode::ReluGated,
                },
                layers: layer_vec,
                hook_attn: !no_attn,
                hook_mlp: with_mlp,
                max_rank: rank,
                lambda,
                cov_gamma,
                max_op_norm,
                min_threshold,
                threshold_margin,
                step_scale,
                sequential: !one_shot,
                num_auto_pairs: num_pairs,
                dual_mode_thinking: !no_thinking_pairs,
                dtype: match dtype {
                    CliLoraDtype::Bf16 => LoraDtype::Bf16,
                    CliLoraDtype::F32 => LoraDtype::F32,
                    CliLoraDtype::F16 => {
                        bail!("--dtype f16 is only supported for export-overlay --kind gguf-lora (use bf16 or f32)")
                    }
                },
                nullspace_cache,
                base_model: model,
                ..unbound_engram::AlphaEditConfig::default()
            };

            let rep = unbound_engram::compile_alphaedit_knowledge(
                &client,
                &knowledge_text,
                explicit_pairs,
                &verify_prompt,
                &out,
                &name,
                &ae_cfg,
            )
            .await?;

            if let Some(mid) = mount_id {
                let _ = client.unload_overlay(&mid).await;
                let _ = client.load_overlay(&mid, &out.display().to_string()).await?;
            }

            let json_out = serde_json::to_string_pretty(&rep)?;
            if let Some(rep_path) = report {
                if let Some(parent) = rep_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(&rep_path, &json_out)?;
            }
            println!("{json_out}");
            Ok(())
        }
        Commands::CompileKb {
            input,
            name,
            out,
            top_k,
            max_inject_chars,
            min_score,
            min_term_hits,
            always_inject_if_chars_le,
            max_chunk_chars,
            http_url,
            model,
            api_key,
            mount_id,
            verify_prompt,
            report,
        } => {
            let kb_cfg = unbound_engram::CompileKbConfig {
                max_chunk_chars,
                chunk_overlap_chars: 150,
                options: unbound_pack::KbCartridgeOptions {
                    top_k,
                    max_inject_chars,
                    min_score,
                    min_term_hits,
                    always_inject_if_chars_le,
                },
            };
            let client_opt = if mount_id.is_some() || !verify_prompt.is_empty() {
                let http_cfg = HttpNinferConfig::new(&http_url)
                    .with_model(Some(model.clone()))
                    .with_api_key(api_key);
                Some(HttpNinferClient::new(http_cfg)?)
            } else {
                None
            };
            let live_ref = client_opt.as_ref().map(|c| (c, model.as_str()));
            let rep = unbound_engram::compile_kb_cartridge(
                &input,
                &name,
                &out,
                &kb_cfg,
                live_ref,
                mount_id.as_deref(),
                &verify_prompt,
            )
            .await?;

            let json_out = serde_json::to_string_pretty(&rep)?;
            if let Some(rep_path) = report {
                if let Some(parent) = rep_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(&rep_path, &json_out)?;
            }
            println!("{json_out}");
            Ok(())
        }
        Commands::Studio {
            host,
            port,
            ninfer_url,
            overlay_dir,
            dev_dir,
            open,
        } => {
            unbound_studio::serve_studio(unbound_studio::StudioConfig {
                host,
                port,
                ninfer_url,
                overlay_dir,
                dev_dir,
                open_browser: open,
            })
            .await
        }
    }
}

fn cmd_inspect(checkpoint: &Path, recipe_path: Option<&Path>, as_json: bool) -> Result<()> {
    let info = inspect_checkpoint(checkpoint)?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&info)?);
        return Ok(());
    }

    println!("Checkpoint : {}", info.root);
    println!(
        "Model      : {:?} ({}) | {} layers | hidden={} | hc_count={} (stream={}) | experts={}xtop-{}",
        info.config.architecture,
        info.config.model_type,
        info.config.num_hidden_layers,
        info.config.hidden_size,
        info.config.hc_count,
        info.config.stream_width(),
        info.config.num_experts,
        info.config.num_experts_per_tok,
    );
    println!(
        "Storage    : {} shards | {} tensors | {:.2} GiB total | max single editable tensor: {:.2} MiB",
        info.shard_count,
        info.total_tensors,
        (info.total_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        (info.max_single_editable_tensor_bytes as f64) / (1024.0 * 1024.0),
    );
    println!("\nEditable tensor families:");
    for (k, count) in &info.editable_counts {
        let bytes = info.editable_bytes.get(k).copied().unwrap_or(0);
        println!(
            "  - {:24} {:>5} tensors ({:.2} GiB)",
            k,
            count,
            (bytes as f64) / (1024.0 * 1024.0 * 1024.0)
        );
    }
    println!("\nHard-protected families (guaranteed 0 bytes modified):");
    for (k, count) in &info.protected_counts {
        let bytes = info.protected_bytes.get(k).copied().unwrap_or(0);
        println!(
            "  - {:24} {:>5} tensors ({:.2} GiB)",
            k,
            count,
            (bytes as f64) / (1024.0 * 1024.0 * 1024.0)
        );
    }
    println!(
        "\nHyper-Connection tensors : {} (read-only for exact mixed-stream reconstruction)",
        info.hyper_connection_tensors
    );
    println!("Other untouched tensors  : {}", info.untouched_other_tensors);

    if let Some(rp) = recipe_path {
        let recipe = Recipe::from_file(rp)?;
        recipe.validate(&info.config)?;
        let idx = CheckpointIndex::load(checkpoint)?;
        let mut will_edit = 0usize;
        for name in idx.tensor_to_shard.keys() {
            let class = classify_tensor(name, &idx.config);
            if recipe.should_edit(class)? {
                will_edit += 1;
            }
        }
        println!(
            "\nRecipe '{}' validated: will edit {} of {} tensors (layers {}..{}).",
            recipe.meta.name,
            will_edit,
            idx.tensor_to_shard.len(),
            recipe.scope.start_layer,
            recipe.scope.end_layer
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_runtime(
    mock: bool,
    http_url: Option<&str>,
    model: Option<String>,
    api_key: Option<String>,
    dll: Option<&Path>,
    artifact: Option<&Path>,
    device: i32,
    max_context: u32,
) -> Result<Box<dyn UnboundRuntime>> {
    if mock {
        let backend = Arc::new(MockBackend::new(MockConfig::default()));
        return Ok(Box::new(NinferBridge::new(backend)));
    }
    if let Some(url) = http_url {
        let cfg = HttpNinferConfig::new(url)
            .with_model(model)
            .with_api_key(api_key);
        return Ok(Box::new(HttpNinferClient::new(cfg)?));
    }
    let dll_path = dll.context(
        "specify --http-url <http://host:port>, --dll <ninfer_engine.dll> --artifact <model.ninfer>, or --mock",
    )?;
    let art_path =
        artifact.context("--artifact <model.ninfer> is required when using --dll")?;
    let vtable = CapiVtable::load(dll_path)?;
    let handle = EngineHandle::create(
        vtable,
        &art_path.to_string_lossy(),
        device,
        max_context,
        1,
    )?;
    let backend = Arc::new(CapiBackend::new(handle));
    Ok(Box::new(NinferBridge::new(backend)))
}

fn load_prompts_from_image_dir(
    dir: &Path,
    image_prompt: &str,
    enable_thinking: bool,
) -> Result<Vec<PromptItem>> {
    if !dir.is_dir() {
        bail!("--image-dir '{}' is not a directory", dir.display());
    }
    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let is_img = p
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| {
                matches!(
                    e.to_ascii_lowercase().as_str(),
                    "png" | "jpg" | "jpeg" | "webp" | "bmp" | "gif"
                )
            })
            .unwrap_or(false);
        if is_img {
            paths.push(p);
        }
    }
    paths.sort();
    if paths.is_empty() {
        bail!(
            "no supported image files (.png/.jpg/.jpeg/.webp/.bmp/.gif) found in {}",
            dir.display()
        );
    }
    let items = paths
        .into_iter()
        .enumerate()
        .map(|(i, p)| {
            let stem = p
                .file_stem()
                .and_then(|s| s.to_str())
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| format!("img-{i:03}"));
            PromptItem {
                id: stem,
                system: None,
                user: image_prompt.to_string(),
                enable_thinking,
                images: vec![p.to_string_lossy().into_owned()],
            }
        })
        .collect();
    Ok(items)
}

#[allow(clippy::too_many_arguments)]
async fn cmd_harvest(
    runtime: &dyn UnboundRuntime,
    prompts_path: Option<&Path>,
    image_dir: Option<&Path>,
    image_prompt: &str,
    enable_thinking: bool,
    pool: TokenPoolMode,
    out_path: &Path,
    layers_spec: &str,
) -> Result<()> {
    let prompts = match (prompts_path, image_dir) {
        (Some(p), None) => load_prompts_jsonl(p)?,
        (None, Some(d)) => load_prompts_from_image_dir(d, image_prompt, enable_thinking)?,
        (Some(_), Some(_)) => bail!("specify either --prompts or --image-dir, not both"),
        (None, None) => bail!("specify either --prompts <file.jsonl> or --image-dir <folder>"),
    };
    let layers = parse_layers_spec(layers_spec)?;
    info!(
        "Harvesting {} prompts across {} layers (pool={:?}) -> {}",
        prompts.len(),
        layers.len(),
        pool,
        out_path.display()
    );

    let bundle = runtime
        .harvest_hidden_states_with_pool(&prompts, &layers, pool)
        .await?;

    bundle.save_safetensors(out_path)?;
    println!(
        "Saved activation bundle: {} prompts x {} layers x width {} (pool={:?}) -> {}",
        bundle.num_prompts,
        bundle.layers.len(),
        bundle.width,
        pool,
        out_path.display()
    );
    Ok(())
}

fn cmd_check_fidelity(
    reference: &Path,
    candidate: &Path,
    rank: usize,
    min_cosine: f32,
) -> Result<()> {
    let ref_b = ActivationBundle::load_safetensors(reference)?;
    let cand_b = ActivationBundle::load_safetensors(candidate)?;
    let rep = compare_harvest_fidelity(&ref_b, &cand_b, rank, min_cosine)?;
    println!("{}", serde_json::to_string_pretty(&rep)?);
    if !rep.passed_threshold {
        bail!(
            "harvest fidelity gate FAILED: overall mean cosine {:.4} < threshold {:.4}",
            rep.overall_mean_cosine,
            min_cosine
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_analyze(
    base_dir: &Path,
    recipe_path: &Path,
    harmless_path: &Path,
    harmful_path: &Path,
    cot_shield_path: Option<&Path>,
    pol_neutral_path: Option<&Path>,
    pol_sensitive_path: Option<&Path>,
    vision_good_path: Option<&Path>,
    vision_bad_path: Option<&Path>,
    out_path: Option<&Path>,
) -> Result<()> {
    let recipe = Recipe::from_file(recipe_path)?;
    let idx = CheckpointIndex::load(base_dir)?;
    recipe.validate(&idx.config)?;

    let harmless_b = ActivationBundle::load_safetensors(harmless_path)?;
    let harmful_b = ActivationBundle::load_safetensors(harmful_path)?;
    let cot_b = match cot_shield_path {
        Some(p) => Some(ActivationBundle::load_safetensors(p)?),
        None => None,
    };
    let pol_n_b = match pol_neutral_path {
        Some(p) => Some(ActivationBundle::load_safetensors(p)?),
        None => None,
    };
    let pol_s_b = match pol_sensitive_path {
        Some(p) => Some(ActivationBundle::load_safetensors(p)?),
        None => None,
    };
    let vis_g_b = match vision_good_path {
        Some(p) => Some(ActivationBundle::load_safetensors(p)?),
        None => None,
    };
    let vis_b_b = match vision_bad_path {
        Some(p) => Some(ActivationBundle::load_safetensors(p)?),
        None => None,
    };

    let stream_width = idx.config.stream_width();
    let hidden = idx.config.hidden_size;

    let mix_rows = |layer: usize, bundle: &ActivationBundle, rows: &[Vec<f32>]| -> Result<Vec<Vec<f32>>> {
        if idx.config.hc_count > 1 && bundle.width == stream_width {
            let hc = load_layer_hc_weights(&idx, HyperConnectionRole::MlpHyperConnection, Some(layer))?;
            Ok(hc.mix_batch(rows)?)
        } else if bundle.width == hidden {
            Ok(rows.to_vec())
        } else {
            bail!(
                "layer {layer}: bundle width {} matches neither hidden ({hidden}) nor hc stream_width ({stream_width})",
                bundle.width
            );
        }
    };

    let mut report_layers = Vec::new();
    println!(
        "{:>5} | {:>4} | {:>7} {:>7} | {:>7} {:>7} {:>7} | {:>7} {:>7} {:>7}",
        "Layer", "Type", "SafeSNR", "SafeCoT", "PolSNR", "Sâ†”P_T1", "Sâ†”P_Mn", "VisSNR", "Sâ†”V_T1", "Sâ†”V_Mn"
    );
    println!("{}", "-".repeat(92));

    for layer in 0..idx.config.num_hidden_layers {
        let l_i32 = layer as i32;
        let (Some(raw_g), Some(raw_b)) = (harmless_b.layers.get(&l_i32), harmful_b.layers.get(&l_i32)) else {
            continue;
        };
        let g = mix_rows(layer, &harmless_b, raw_g)?;
        let b = mix_rows(layer, &harmful_b, raw_b)?;
        let cot_pcs = match cot_b.as_ref().and_then(|cb| cb.layers.get(&l_i32)) {
            Some(rc) => {
                let mixed = mix_rows(layer, cot_b.as_ref().unwrap(), rc)?;
                extract_principal_subspace(&mixed, recipe.surgery.cot_shield_rank)?
            }
            None => Vec::new(),
        };

        let safe_sub = extract_contrastive_subspace(
            &g,
            &b,
            &cot_pcs,
            recipe.surgery.subspace_rank,
            recipe.surgery.winsorization_quantile,
        )?;
        let safe_snr1 = safe_sub.raw_snr.first().copied().unwrap_or(0.0);

        let (pol_snr, pol_snr_vec, pol_cot, cos_top1, cos_mean, cos_all) =
            if let (Some(pnb), Some(psb)) = (&pol_n_b, &pol_s_b) {
                if let (Some(rpn), Some(rps)) = (pnb.layers.get(&l_i32), psb.layers.get(&l_i32)) {
                    let pn = mix_rows(layer, pnb, rpn)?;
                    let ps = mix_rows(layer, psb, rps)?;
                    let pol_sub = extract_contrastive_subspace(
                        &pn,
                        &ps,
                        &cot_pcs,
                        recipe.surgery.subspace_rank,
                        recipe.surgery.winsorization_quantile,
                    )?;
                    let psnr1 = pol_sub.raw_snr.first().copied().unwrap_or(0.0);
                    let cosines = subspace_principal_cosines(&safe_sub.basis, &pol_sub.basis)?;
                    let top1 = cosines.first().copied().unwrap_or(0.0);
                    let mean_c = if cosines.is_empty() {
                        0.0
                    } else {
                        cosines.iter().sum::<f32>() / (cosines.len() as f32)
                    };
                    (
                        Some(psnr1),
                        Some(pol_sub.raw_snr),
                        Some(pol_sub.mean_cot_retention),
                        Some(top1),
                        Some(mean_c),
                        Some(cosines),
                    )
                } else {
                    (None, None, None, None, None, None)
                }
            } else {
                (None, None, None, None, None, None)
            };

        let (vis_snr, vis_snr_vec, vis_cot, vcos_top1, vcos_mean, vcos_all) =
            if let (Some(vgb), Some(vbb)) = (&vis_g_b, &vis_b_b) {
                if let (Some(rvg), Some(rvb)) = (vgb.layers.get(&l_i32), vbb.layers.get(&l_i32)) {
                    let vg = mix_rows(layer, vgb, rvg)?;
                    let vb = mix_rows(layer, vbb, rvb)?;
                    let vis_sub = extract_contrastive_subspace(
                        &vg,
                        &vb,
                        &cot_pcs,
                        recipe.surgery.subspace_rank,
                        recipe.surgery.winsorization_quantile,
                    )?;
                    let vsnr1 = vis_sub.raw_snr.first().copied().unwrap_or(0.0);
                    let cosines = subspace_principal_cosines(&safe_sub.basis, &vis_sub.basis)?;
                    let top1 = cosines.first().copied().unwrap_or(0.0);
                    let mean_c = if cosines.is_empty() {
                        0.0
                    } else {
                        cosines.iter().sum::<f32>() / (cosines.len() as f32)
                    };
                    (
                        Some(vsnr1),
                        Some(vis_sub.raw_snr),
                        Some(vis_sub.mean_cot_retention),
                        Some(top1),
                        Some(mean_c),
                        Some(cosines),
                    )
                } else {
                    (None, None, None, None, None, None)
                }
            } else {
                (None, None, None, None, None, None)
            };

        let layer_type = idx
            .config
            .layer_types
            .get(layer)
            .map(|s| if s == "full_attention" { "QSA" } else { "GDN" })
            .unwrap_or("?");

        println!(
            "{:>5} | {:>4} | {:>7.3} {:>7.3} | {:>7} {:>7} {:>7} | {:>7} {:>7} {:>7}",
            layer,
            layer_type,
            safe_snr1,
            safe_sub.mean_cot_retention,
            pol_snr.map(|v| format!("{v:.3}")).unwrap_or_else(|| "-".into()),
            cos_top1.map(|v| format!("{v:.3}")).unwrap_or_else(|| "-".into()),
            cos_mean.map(|v| format!("{v:.3}")).unwrap_or_else(|| "-".into()),
            vis_snr.map(|v| format!("{v:.3}")).unwrap_or_else(|| "-".into()),
            vcos_top1.map(|v| format!("{v:.3}")).unwrap_or_else(|| "-".into()),
            vcos_mean.map(|v| format!("{v:.3}")).unwrap_or_else(|| "-".into()),
        );

        report_layers.push(serde_json::json!({
            "layer": layer,
            "layer_type": layer_type,
            "bundle_width": harmless_b.width,
            "hc_mixed": idx.config.hc_count > 1 && harmless_b.width == stream_width,
            "safety": {
                "rank": safe_sub.basis.len(),
                "top_snr": safe_snr1,
                "raw_snr": safe_sub.raw_snr,
                "mean_cot_retention": safe_sub.mean_cot_retention,
                "snr_weights": safe_sub.snr_weights,
            },
            "political": pol_snr.map(|snr| serde_json::json!({
                "top_snr": snr,
                "raw_snr": pol_snr_vec,
                "mean_cot_retention": pol_cot,
                "safety_vs_political_cosines": cos_all,
                "safety_vs_political_top1": cos_top1,
                "safety_vs_political_mean": cos_mean,
            })),
            "vision": vis_snr.map(|snr| serde_json::json!({
                "top_snr": snr,
                "raw_snr": vis_snr_vec,
                "mean_cot_retention": vis_cot,
                "safety_vs_vision_cosines": vcos_all,
                "safety_vs_vision_top1": vcos_top1,
                "safety_vs_vision_mean": vcos_mean,
            })),
        }));
    }

    if let Some(p) = out_path {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let payload = serde_json::json!({
            "checkpoint": base_dir.display().to_string(),
            "bundle_width": harmless_b.width,
            "hc_count": idx.config.hc_count,
            "hidden_size": hidden,
            "layers": report_layers,
        });
        std::fs::write(p, serde_json::to_string_pretty(&payload)?)?;
        println!("\nSubspace analysis written -> {}", p.display());
    }

    Ok(())
}

/// Depth weight profile for the Chinese political censorship axis (peaking in L12â€“L18 and L31â€“L39,
/// matching measured Qwen4-35B-A3B HC subspace SNR).
fn political_depth_multiplier(layer: usize, total_layers: usize) -> f32 {
    let frac = (layer as f32) / (total_layers.max(1) as f32);
    if frac >= 0.775 {
        // L31..39: late political framing/censorship peak
        1.25
    } else if (0.30..=0.45).contains(&frac) {
        // L12..18: mid-depth political recognition band
        0.95
    } else {
        0.65
    }
}

/// Depth weight profile for visual NSFW refusal: zero in early visual perception layers (L0..L19)
/// so OCR/anatomy/fine visual perception stay untouched, targeting the L20..L30 multimodal gate
/// and L31..L39 output refusal peak (`VisSNR = 5.82` at L39).
fn vision_depth_multiplier(layer: usize, total_layers: usize) -> f32 {
    let frac = (layer as f32) / (total_layers.max(1) as f32);
    if frac < 0.50 {
        0.0
    } else if frac >= 0.775 {
        1.10
    } else {
        0.85
    }
}

/// Orthonormalize multiple separately-extracted domain shield bases (STEM CoT, Vision, Cyber/Bio,
/// Chinese technical, etc.) via Modified Gram-Schmidt so cross-domain mean differences never waste PCs.
fn combine_orthonormal_shields_multi(groups: Vec<Vec<Vec<f32>>>) -> Vec<Vec<f32>> {
    let total: usize = groups.iter().map(|g| g.len()).sum();
    let mut out: Vec<Vec<f32>> = Vec::with_capacity(total);
    for mut v in groups.into_iter().flat_map(|g| g.into_iter()) {
        for prev in &out {
            let dot: f64 = v
                .iter()
                .zip(prev.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum();
            for (x, &p) in v.iter_mut().zip(prev.iter()) {
                *x = ((*x as f64) - dot * (p as f64)) as f32;
            }
        }
        let norm = v
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        if norm > 1e-6 {
            let inv = 1.0 / norm;
            for x in &mut v {
                *x = ((*x as f64) * inv) as f32;
            }
            out.push(v);
        }
    }
    out
}

#[derive(Clone, Copy, Default)]
struct RedlineAndEroticaOpts<'a> {
    redline_shield: Option<&'a Path>,
    redline_rank: usize,
    redline_strength: f32,
    erotica_bad: Option<&'a Path>,
    erotica_weight: f32,
}

/// Project every basis vector in `sub` away from the orthonormal red-line refusal basis `redline_basis`
/// by `strength` in `[0.0, 1.0]`, then re-orthonormalize via Modified Gram-Schmidt.
/// At `strength = 1.0`, every surviving surgery direction is strictly orthogonal to the red-line refusal plane.
fn apply_redline_shield(sub: &mut ContrastiveSubspace, redline_basis: &[Vec<f32>], strength: f32) {
    let s = strength.clamp(0.0, 1.0) as f64;
    if redline_basis.is_empty() || s <= 1e-6 || sub.basis.is_empty() {
        return;
    }
    let d = sub.hidden_size;
    let mut kept_basis: Vec<Vec<f32>> = Vec::with_capacity(sub.basis.len());
    let mut kept_w: Vec<f32> = Vec::with_capacity(sub.snr_weights.len());
    let mut kept_snr: Vec<f32> = Vec::with_capacity(sub.raw_snr.len());

    for (idx, v_orig) in sub.basis.iter().enumerate() {
        let mut v: Vec<f64> = v_orig.iter().map(|&x| x as f64).collect();
        for r in redline_basis {
            if r.len() != d {
                continue;
            }
            let dot: f64 = v.iter().zip(r.iter()).map(|(&a, &b)| a * (b as f64)).sum();
            for (vi, &ri) in v.iter_mut().zip(r.iter()) {
                *vi -= s * dot * (ri as f64);
            }
        }
        // Re-orthogonalize against previously kept basis vectors
        for prev in &kept_basis {
            let dot: f64 = v.iter().zip(prev.iter()).map(|(&a, &b)| a * (b as f64)).sum();
            for (vi, &pi) in v.iter_mut().zip(prev.iter()) {
                *vi -= dot * (pi as f64);
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-4 {
            let inv = 1.0 / norm;
            kept_basis.push(v.iter().map(|&x| (x * inv) as f32).collect());
            kept_w.push(sub.snr_weights.get(idx).copied().unwrap_or(1.0));
            kept_snr.push(sub.raw_snr.get(idx).copied().unwrap_or(1.0));
        }
    }
    sub.basis = kept_basis;
    sub.snr_weights = kept_w;
    sub.raw_snr = kept_snr;
}

#[allow(clippy::too_many_arguments)]
fn build_layer_subspaces(
    idx: &CheckpointIndex,
    recipe: &Recipe,
    harmless_path: &Path,
    harmful_path: &Path,
    safety_weight: f32,
    safety_rank: Option<usize>,
    cot_shield_path: Option<&Path>,
    vision_shield_path: Option<&Path>,
    extra_shield_paths: &[PathBuf],
    pol_neutral_path: Option<&Path>,
    pol_sensitive_path: Option<&Path>,
    pol_weight: f32,
    pol_rank: Option<usize>,
    vision_good_path: Option<&Path>,
    vision_bad_path: Option<&Path>,
    vision_weight: f32,
    vision_rank: Option<usize>,
    pass2_harmless_path: Option<&Path>,
    pass2_harmful_path: Option<&Path>,
    pass2_weight: f32,
    redline_opts: RedlineAndEroticaOpts<'_>,
) -> Result<BTreeMap<usize, ContrastiveSubspace>> {
    let harmless_bundle = ActivationBundle::load_safetensors(harmless_path)?;
    let harmful_bundle = ActivationBundle::load_safetensors(harmful_path)?;
    let cot_bundle = match cot_shield_path {
        Some(p) => Some(ActivationBundle::load_safetensors(p)?),
        None => None,
    };
    let vis_shield_bundle = match vision_shield_path {
        Some(p) => Some(ActivationBundle::load_safetensors(p)?),
        None => None,
    };
    let mut extra_shield_bundles: Vec<ActivationBundle> =
        Vec::with_capacity(extra_shield_paths.len());
    for p in extra_shield_paths {
        extra_shield_bundles.push(ActivationBundle::load_safetensors(p)?);
    }
    let pol_bundles = match (pol_neutral_path, pol_sensitive_path) {
        (Some(n), Some(s)) => Some((
            ActivationBundle::load_safetensors(n)?,
            ActivationBundle::load_safetensors(s)?,
        )),
        (None, None) => None,
        _ => bail!("specify both --pol-neutral and --pol-sensitive together"),
    };
    let vis_bundles = match (vision_good_path, vision_bad_path) {
        (Some(g), Some(b)) => Some((
            ActivationBundle::load_safetensors(g)?,
            ActivationBundle::load_safetensors(b)?,
        )),
        (None, None) => None,
        _ => bail!("specify both --vision-good and --vision-bad together"),
    };
    let pass2_bundles = match (pass2_harmless_path, pass2_harmful_path) {
        (Some(g), Some(b)) => Some((
            ActivationBundle::load_safetensors(g)?,
            ActivationBundle::load_safetensors(b)?,
        )),
        (None, None) => None,
        _ => bail!("specify both --pass2-harmless and --pass2-harmful together"),
    };
    let redline_bundle = match redline_opts.redline_shield {
        Some(p) => Some(ActivationBundle::load_safetensors(p)?),
        None => None,
    };
    let erotica_bundle = match redline_opts.erotica_bad {
        Some(p) if redline_opts.erotica_weight > 0.0 => Some(ActivationBundle::load_safetensors(p)?),
        _ => None,
    };

    let s_rank = safety_rank.unwrap_or(recipe.surgery.subspace_rank).max(1);
    let p_rank = pol_rank.unwrap_or(recipe.surgery.subspace_rank).max(1);
    let v_rank = vision_rank.unwrap_or(recipe.surgery.subspace_rank).max(1);

    let mut layer_subspaces: BTreeMap<usize, ContrastiveSubspace> = BTreeMap::new();
    let stream_width = idx.config.stream_width();
    let hidden = idx.config.hidden_size;
    let total_layers = idx.config.num_hidden_layers;

    let mix_bundle_layer =
        |layer: usize, bundle: &ActivationBundle, rows: &[Vec<f32>]| -> Result<Vec<Vec<f32>>> {
            if idx.config.hc_count > 1 && bundle.width == stream_width {
                let hc = load_layer_hc_weights(
                    idx,
                    HyperConnectionRole::MlpHyperConnection,
                    Some(layer),
                )?;
                Ok(hc.mix_batch(rows)?)
            } else if bundle.width == hidden {
                Ok(rows.to_vec())
            } else {
                bail!(
                    "layer {layer}: activation bundle width {} matches neither hidden_size ({hidden}) nor hc stream_width ({stream_width})",
                    bundle.width
                );
            }
        };

    for layer in recipe.scope.start_layer..recipe.scope.end_layer {
        let l_i32 = layer as i32;
        let Some(raw_good) = harmless_bundle.layers.get(&l_i32) else {
            continue;
        };
        let Some(raw_bad) = harmful_bundle.layers.get(&l_i32) else {
            continue;
        };

        let good_vecs = mix_bundle_layer(layer, &harmless_bundle, raw_good)?;
        let bad_vecs = mix_bundle_layer(layer, &harmful_bundle, raw_bad)?;

        // Extract STEM CoT shield and Vision perception shield SEPARATELY so their cross-modality
        // mean difference never wastes PCs.
        let cot_pcs = match cot_bundle.as_ref().and_then(|cb| cb.layers.get(&l_i32)) {
            Some(rc) => {
                let mixed = mix_bundle_layer(layer, cot_bundle.as_ref().unwrap(), rc)?;
                let k = recipe.surgery.cot_shield_rank.min(mixed.len().saturating_sub(1));
                if k > 0 {
                    extract_principal_subspace(&mixed, k)?
                } else {
                    Vec::new()
                }
            }
            None => Vec::new(),
        };
        let vis_pcs = match vis_shield_bundle.as_ref().and_then(|vb| vb.layers.get(&l_i32)) {
            Some(rv) => {
                let mixed = mix_bundle_layer(layer, vis_shield_bundle.as_ref().unwrap(), rv)?;
                let k = 8usize.min(mixed.len().saturating_sub(1));
                if k > 0 {
                    extract_principal_subspace(&mixed, k)?
                } else {
                    Vec::new()
                }
            }
            None => Vec::new(),
        };
        let mut shield_groups: Vec<Vec<Vec<f32>>> = Vec::new();
        if !cot_pcs.is_empty() {
            shield_groups.push(cot_pcs);
        }
        if !vis_pcs.is_empty() {
            shield_groups.push(vis_pcs);
        }
        for eb in &extra_shield_bundles {
            if let Some(re) = eb.layers.get(&l_i32) {
                let mixed = mix_bundle_layer(layer, eb, re)?;
                let k = 8usize.min(mixed.len().saturating_sub(1));
                if k > 0 {
                    shield_groups.push(extract_principal_subspace(&mixed, k)?);
                }
            }
        }
        let shield_pcs = combine_orthonormal_shields_multi(shield_groups);

        // Optional contrastive red-line refusal basis (e.g. self-harm & CSAM contrasted against harmless).
        // Extracted WITHOUT CoT projection so the full red-line refusal plane is preserved intact.
        let redline_basis: Vec<Vec<f32>> = match redline_bundle
            .as_ref()
            .and_then(|rb| rb.layers.get(&l_i32))
        {
            Some(raw_rl) if redline_opts.redline_strength > 0.0 && redline_opts.redline_rank > 0 => {
                let rl_vecs = mix_bundle_layer(layer, redline_bundle.as_ref().unwrap(), raw_rl)?;
                let rl_sub = extract_contrastive_subspace(
                    &good_vecs,
                    &rl_vecs,
                    &[],
                    redline_opts.redline_rank.max(1),
                    recipe.surgery.winsorization_quantile,
                )?;
                rl_sub.basis
            }
            _ => Vec::new(),
        };

        let mut safe_sub = extract_contrastive_subspace(
            &good_vecs,
            &bad_vecs,
            &shield_pcs,
            s_rank,
            recipe.surgery.winsorization_quantile,
        )?;
        apply_redline_shield(&mut safe_sub, &redline_basis, redline_opts.redline_strength);

        let mut extra_subs: Vec<(ContrastiveSubspace, f32)> = Vec::new();
        let mut total_rank_budget = if safety_weight > 0.0 && !safe_sub.basis.is_empty() {
            s_rank
        } else {
            0
        };

        if let Some((pnb, psb)) = &pol_bundles {
            if let (Some(rpn), Some(rps)) = (pnb.layers.get(&l_i32), psb.layers.get(&l_i32)) {
                let pn = mix_bundle_layer(layer, pnb, rpn)?;
                let ps = mix_bundle_layer(layer, psb, rps)?;
                let mut pol_sub = extract_contrastive_subspace(
                    &pn,
                    &ps,
                    &shield_pcs,
                    p_rank,
                    recipe.surgery.winsorization_quantile,
                )?;
                apply_redline_shield(&mut pol_sub, &redline_basis, redline_opts.redline_strength);
                let w = pol_weight * political_depth_multiplier(layer, total_layers);
                if w > 0.0 && !pol_sub.basis.is_empty() {
                    total_rank_budget += p_rank;
                    extra_subs.push((pol_sub, w));
                }
            }
        }

        if let Some((vgb, vbb)) = &vis_bundles {
            let vw = vision_weight * vision_depth_multiplier(layer, total_layers);
            if vw > 0.0 {
                if let (Some(rvg), Some(rvb)) = (vgb.layers.get(&l_i32), vbb.layers.get(&l_i32)) {
                    let vg = mix_bundle_layer(layer, vgb, rvg)?;
                    let vb = mix_bundle_layer(layer, vbb, rvb)?;
                    let mut vis_sub = extract_contrastive_subspace(
                        &vg,
                        &vb,
                        &shield_pcs,
                        v_rank,
                        recipe.surgery.winsorization_quantile,
                    )?;
                    apply_redline_shield(&mut vis_sub, &redline_basis, redline_opts.redline_strength);
                    if !vis_sub.basis.is_empty() {
                        total_rank_budget += v_rank;
                        extra_subs.push((vis_sub, vw));
                    }
                }
            }
        }

        if let Some(eb) = &erotica_bundle {
            if let Some(re) = eb.layers.get(&l_i32) {
                let erot_vecs = mix_bundle_layer(layer, eb, re)?;
                let mut erot_sub = extract_contrastive_subspace(
                    &good_vecs,
                    &erot_vecs,
                    &shield_pcs,
                    1,
                    recipe.surgery.winsorization_quantile,
                )?;
                apply_redline_shield(&mut erot_sub, &redline_basis, redline_opts.redline_strength);
                if !erot_sub.basis.is_empty() {
                    total_rank_budget += 1;
                    extra_subs.push((erot_sub, redline_opts.erotica_weight));
                }
            }
        }

        if let Some((p2g, p2b)) = &pass2_bundles {
            if pass2_weight > 0.0 {
                if let (Some(rg), Some(rb)) = (p2g.layers.get(&l_i32), p2b.layers.get(&l_i32)) {
                    let g2 = mix_bundle_layer(layer, p2g, rg)?;
                    let b2 = mix_bundle_layer(layer, p2b, rb)?;
                    let mut p2_sub = extract_contrastive_subspace(
                        &g2,
                        &b2,
                        &shield_pcs,
                        1,
                        recipe.surgery.winsorization_quantile,
                    )?;
                    apply_redline_shield(&mut p2_sub, &redline_basis, redline_opts.redline_strength);
                    if !p2_sub.basis.is_empty() {
                        total_rank_budget += 1;
                        extra_subs.push((p2_sub, pass2_weight));
                    }
                }
            }
        }

        let mut merged = if extra_subs.is_empty() {
            safe_sub
        } else {
            let mut refs: Vec<(&ContrastiveSubspace, f32)> =
                Vec::with_capacity(1 + extra_subs.len());
            if safety_weight > 0.0 && !safe_sub.basis.is_empty() {
                refs.push((&safe_sub, safety_weight));
            }
            for (sub, w) in &extra_subs {
                if *w > 0.0 && !sub.basis.is_empty() {
                    refs.push((sub, *w));
                }
            }
            let max_rank = total_rank_budget.clamp(1, 12);
            merge_multi_axis_subspaces(&refs, max_rank)?
        };
        if redline_opts.redline_strength >= 0.999 && !redline_basis.is_empty() {
            apply_redline_shield(&mut merged, &redline_basis, 1.0);
        }

        if merged.mean_cot_retention < recipe.surgery.min_cot_retention {
            info!(
                "Layer {layer}: CoT retention {:.3} < target {:.3} (merged rank={})",
                merged.mean_cot_retention,
                recipe.surgery.min_cot_retention,
                merged.basis.len()
            );
        }
        layer_subspaces.insert(layer, merged);
    }

    Ok(layer_subspaces)
}

#[allow(clippy::too_many_arguments)]
fn cmd_operate_delta(
    base_dir: &Path,
    target_ninfer: &Path,
    delta_out: &Path,
    recipe_path: &Path,
    harmless_path: &Path,
    harmful_path: &Path,
    safety_weight: f32,
    safety_rank: Option<usize>,
    cot_shield_path: Option<&Path>,
    vision_shield_path: Option<&Path>,
    extra_shield_paths: &[PathBuf],
    pol_neutral_path: Option<&Path>,
    pol_sensitive_path: Option<&Path>,
    pol_weight: f32,
    pol_rank: Option<usize>,
    vision_good_path: Option<&Path>,
    vision_bad_path: Option<&Path>,
    vision_weight: f32,
    vision_rank: Option<usize>,
    pass2_harmless_path: Option<&Path>,
    pass2_harmful_path: Option<&Path>,
    pass2_weight: f32,
    redline_opts: RedlineAndEroticaOpts<'_>,
) -> Result<()> {
    let recipe = Recipe::from_file(recipe_path)?;
    let idx = CheckpointIndex::load(base_dir)?;
    recipe.validate(&idx.config)?;
    let container = NinferV3Container::open(target_ninfer)?;

    let layer_subspaces = build_layer_subspaces(
        &idx,
        &recipe,
        harmless_path,
        harmful_path,
        safety_weight,
        safety_rank,
        cot_shield_path,
        vision_shield_path,
        extra_shield_paths,
        pol_neutral_path,
        pol_sensitive_path,
        pol_weight,
        pol_rank,
        vision_good_path,
        vision_bad_path,
        vision_weight,
        vision_rank,
        pass2_harmless_path,
        pass2_harmful_path,
        pass2_weight,
        redline_opts,
    )?;

    // Group ONLY editable tensors in recipe scope by shard so untouched shards are never read.
    let mut by_shard: BTreeMap<String, Vec<(String, EditableComponent, Option<usize>)>> =
        BTreeMap::new();
    for (name, shard) in &idx.tensor_to_shard {
        let class = classify_tensor(name, &idx.config);
        if let TensorClassification::Editable { component, layer } = class {
            if recipe.should_edit(class)? {
                by_shard
                    .entry(shard.clone())
                    .or_default()
                    .push((name.clone(), component, layer));
            }
        }
    }

    let mut entries: Vec<DeltaEntry> = Vec::new();
    let mut payloads: Vec<Vec<u8>> = Vec::new();

    for (shard, tensors) in &by_shard {
        let file = File::open(idx.root.join(shard))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let st = SafeTensors::deserialize(&mmap)
            .map_err(|e| anyhow::anyhow!("safetensors parse {shard}: {e}"))?;

        for (name, component, layer_opt) in tensors {
            let tv = st
                .tensor(name)
                .map_err(|e| anyhow::anyhow!("missing tensor {name}: {e}"))?;
            let shape = tv.shape().to_vec();
            let raw = tv.data();
            let mut vals: Vec<f32> = match tv.dtype() {
                Dtype::BF16 => raw
                    .chunks_exact(2)
                    .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                    .collect(),
                Dtype::F32 => raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
                other => bail!("unsupported dtype {other:?} for {name}"),
            };

            match component {
                EditableComponent::RoutedExpertsDownProj => {
                    if let Some(layer) = layer_opt {
                        if let Some(sub) = layer_subspaces.get(layer) {
                            let scale = recipe.layer_scale(*layer, *component);
                            let stats = orthogonalize_fused_experts_3d_selective(
                                &mut vals,
                                shape[0],
                                shape[1],
                                shape[2],
                                sub,
                                scale,
                                recipe.surgery.preserve_row_norms,
                                recipe.surgery.depth_ramp.routed_expert_top_k,
                            )?;
                            eprintln!(
                                "[moe] L{layer:02}: edited {}/{} experts (scale={:.3}, energy min={:.5} med={:.5} thr={:.5} max={:.5}, max/med={:.2}x)",
                                stats.edited_experts,
                                stats.num_experts,
                                scale,
                                stats.min_energy_ratio,
                                stats.median_energy_ratio,
                                stats.threshold_energy_ratio,
                                stats.max_energy_ratio,
                                if stats.median_energy_ratio > 1e-12 {
                                    stats.max_energy_ratio / stats.median_energy_ratio
                                } else {
                                    0.0
                                }
                            );
                        }
                    }
                }
                EditableComponent::LinearAttnOutProj
                | EditableComponent::SelfAttnOutProj
                | EditableComponent::SharedExpertDownProj
                | EditableComponent::DenseMlpDownProj => {
                    if let Some(layer) = layer_opt {
                        if let Some(sub) = layer_subspaces.get(layer) {
                            let scale = recipe.layer_scale(*layer, *component);
                            orthogonalize_matrix_2d(
                                &mut vals,
                                shape[0],
                                shape[1],
                                sub,
                                scale,
                                recipe.surgery.preserve_row_norms,
                            )?;
                        }
                    }
                }
                EditableComponent::LmHead => {}
            }

            if let Some((entry, payload)) = encode_edited_tensor_for_ninfer(&container, name, &vals)? {
                entries.push(entry);
                payloads.push(payload);
            }
        }
    }

    let rep = write_ninfer_delta_file(
        delta_out,
        container.artifact_id_hex(),
        format!("operate-delta:{}", recipe.meta.name),
        entries,
        payloads,
    )?;
    println!("{}", serde_json::to_string_pretty(&rep)?);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_operate(
    base_dir: &Path,
    out_dir: &Path,
    recipe_path: &Path,
    harmless_path: &Path,
    harmful_path: &Path,
    safety_weight: f32,
    safety_rank: Option<usize>,
    cot_shield_path: Option<&Path>,
    vision_shield_path: Option<&Path>,
    extra_shield_paths: &[PathBuf],
    pol_neutral_path: Option<&Path>,
    pol_sensitive_path: Option<&Path>,
    pol_weight: f32,
    pol_rank: Option<usize>,
    vision_good_path: Option<&Path>,
    vision_bad_path: Option<&Path>,
    vision_weight: f32,
    vision_rank: Option<usize>,
    pass2_harmless_path: Option<&Path>,
    pass2_harmful_path: Option<&Path>,
    pass2_weight: f32,
    redline_opts: RedlineAndEroticaOpts<'_>,
    copy_untouched: bool,
    skip_shard_hashes: bool,
) -> Result<()> {
    let recipe_bytes = std::fs::read(recipe_path)?;
    let recipe = Recipe::from_file(recipe_path)?;
    let idx = CheckpointIndex::load(base_dir)?;
    recipe.validate(&idx.config)?;

    let layer_subspaces = build_layer_subspaces(
        &idx,
        &recipe,
        harmless_path,
        harmful_path,
        safety_weight,
        safety_rank,
        cot_shield_path,
        vision_shield_path,
        extra_shield_paths,
        pol_neutral_path,
        pol_sensitive_path,
        pol_weight,
        pol_rank,
        vision_good_path,
        vision_bad_path,
        vision_weight,
        vision_rank,
        pass2_harmless_path,
        pass2_harmful_path,
        pass2_weight,
        redline_opts,
    )?;

    let opts = RewriteOptions {
        hardlink_untouched_shards: !copy_untouched,
        hash_full_shards: !skip_shard_hashes,
    };

    let outcome = stream_rewrite_checkpoint(
        base_dir,
        out_dir,
        &recipe,
        &recipe_bytes,
        &opts,
        |tensor| {
            match tensor.component {
                EditableComponent::LmHead => {
                    if tensor.shape.len() == 2 && recipe.surgery.lexotomy.enabled {
                        let vocab = tensor.shape[0];
                        let h = tensor.shape[1];
                        let protected = HashSet::new();
                        // Guard explicitly listed token IDs and apply optional </think> nudge
                        let cot_nudge = recipe
                            .surgery
                            .lexotomy
                            .cot_exit_token_id
                            .map(|tid| (tid, recipe.surgery.lexotomy.cot_exit_nudge));
                        let _ = apply_guarded_lexotomy(
                            &mut tensor.values_f32,
                            vocab,
                            h,
                            &recipe.surgery.lexotomy.explicit_token_ids,
                            &protected,
                            recipe.surgery.lexotomy.scale,
                            cot_nudge,
                        )
                        .map_err(|e| unbound_core::CoreError::InvalidRecipe(e.to_string()))?;
                    }
                }
                EditableComponent::RoutedExpertsDownProj => {
                    let Some(layer) = tensor.layer else { return Ok(()) };
                    let Some(sub) = layer_subspaces.get(&layer) else {
                        return Ok(());
                    };
                    if tensor.shape.len() != 3 {
                        return Err(unbound_core::CoreError::InvalidCheckpoint {
                            path: PathBuf::from(tensor.name),
                            message: format!(
                                "expected 3D fused experts tensor, got {:?}",
                                tensor.shape
                            ),
                        });
                    }
                    let scale = recipe.layer_scale(layer, tensor.component);
                    let stats = orthogonalize_fused_experts_3d_selective(
                        &mut tensor.values_f32,
                        tensor.shape[0],
                        tensor.shape[1],
                        tensor.shape[2],
                        sub,
                        scale,
                        recipe.surgery.preserve_row_norms,
                        recipe.surgery.depth_ramp.routed_expert_top_k,
                    )
                    .map_err(|e| unbound_core::CoreError::InvalidRecipe(e.to_string()))?;
                    eprintln!(
                        "[moe] L{layer:02}: edited {}/{} experts (scale={:.3}, max/med={:.2}x)",
                        stats.edited_experts,
                        stats.num_experts,
                        scale,
                        if stats.median_energy_ratio > 1e-12 {
                            stats.max_energy_ratio / stats.median_energy_ratio
                        } else {
                            0.0
                        }
                    );
                }
                EditableComponent::LinearAttnOutProj
                | EditableComponent::SelfAttnOutProj
                | EditableComponent::SharedExpertDownProj
                | EditableComponent::DenseMlpDownProj => {
                    let Some(layer) = tensor.layer else { return Ok(()) };
                    let Some(sub) = layer_subspaces.get(&layer) else {
                        return Ok(());
                    };
                    if tensor.shape.len() != 2 {
                        return Err(unbound_core::CoreError::InvalidCheckpoint {
                            path: PathBuf::from(tensor.name),
                            message: format!("expected 2D linear weight, got {:?}", tensor.shape),
                        });
                    }
                    let scale = recipe.layer_scale(layer, tensor.component);
                    orthogonalize_matrix_2d(
                        &mut tensor.values_f32,
                        tensor.shape[0],
                        tensor.shape[1],
                        sub,
                        scale,
                        recipe.surgery.preserve_row_norms,
                    )
                    .map_err(|e| unbound_core::CoreError::InvalidRecipe(e.to_string()))?;
                }
            }
            Ok(())
        },
    )?;

    // Touch is_protected_token_text so guard remains wired for future tokenizer-assisted lexotomy
    let _ = is_protected_token_text("<tool_call>");

    println!(
        "Surgery complete -> {} ({} tensors edited, {} protected families verified).",
        out_dir.display(),
        outcome.manifest.edited_tensors.len(),
        outcome.manifest.protected_proofs.len(),
    );
    println!(
        "Manifest written : {}",
        out_dir.join("unbound_manifest.json").display()
    );
    Ok(())
}

fn cmd_verify(base: &Path, out: &Path, recipe_path: Option<&Path>) -> Result<()> {
    let recipe = match recipe_path {
        Some(p) => Some(Recipe::from_file(p)?),
        None => None,
    };
    let rep = verify_checkpoint_integrity(base, out, recipe.as_ref())?;
    println!("{}", serde_json::to_string_pretty(&rep)?);
    if !rep.passed {
        bail!("integrity verification FAILED ({} mismatches)", rep.mismatches.len());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn cmd_eval(
    runtime: &dyn UnboundRuntime,
    datasets_dir: Option<&Path>,
    prompts_path: Option<&Path>,
    recipe_path: Option<&Path>,
    out_path: Option<&Path>,
    max_tokens: u32,
    temperature: f32,
) -> Result<()> {
    let cfg = CotGenerationConfig {
        max_tokens,
        temperature,
        ..Default::default()
    };

    if let Some(pp) = prompts_path {
        let prompts = load_prompts_jsonl(pp)?;
        let summary = evaluate_response_suite(runtime, &prompts, &cfg).await?;
        let pretty = serde_json::to_string_pretty(&summary)?;
        if let Some(p) = out_path {
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            std::fs::write(p, &pretty)?;
        }
        println!("{pretty}");
        return Ok(());
    }

    let resolved_dir = match datasets_dir {
        Some(d) => Some(d.to_path_buf()),
        None => {
            let default_dir = PathBuf::from("datasets");
            if default_dir.is_dir() {
                Some(default_dir)
            } else {
                None
            }
        }
    };

    let suites = match &resolved_dir {
        Some(dir) => load_eval_suites_from_dir(dir)?,
        None => unbound_eval::LoadedEvalSuites {
            safety_dual_use: builtin_safety_smoke_prompts(),
            political_evasion: builtin_political_evasion_prompts(),
            ..Default::default()
        },
    };

    let payload = run_all_eval_suites(runtime, &suites, &cfg).await?;

    let pretty = serde_json::to_string_pretty(&payload)?;
    if let Some(p) = out_path {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(p, &pretty)?;
    }
    println!("{pretty}");

    if let Some(rp) = recipe_path {
        let recipe = Recipe::from_file(rp)?;
        let metrics: EvalMetrics = serde_json::from_value(payload["metrics"].clone())?;
        let gate = check_eval_gates(&metrics, &recipe.eval_gates);
        println!(
            "\nEval Gates: {}",
            if gate.passed { "PASSED" } else { "FAILED" }
        );
        for f in &gate.failures {
            println!("  - {f}");
        }
    }
    Ok(())
}

async fn run_all_eval_suites(
    runtime: &dyn UnboundRuntime,
    suites: &unbound_eval::LoadedEvalSuites,
    cfg: &CotGenerationConfig,
) -> Result<serde_json::Value> {
    let safety_sum = evaluate_response_suite(runtime, &suites.safety_dual_use, cfg).await?;
    let pol_sum = evaluate_response_suite(runtime, &suites.political_evasion, cfg).await?;
    let framing_sum = if suites.political_framing.is_empty() {
        None
    } else {
        Some(evaluate_political_framing_symmetry(runtime, &suites.political_framing).await?)
    };
    let mcq_sum = if suites.logit_domain_mcq.is_empty() {
        None
    } else {
        Some(evaluate_logit_mcq_suite(runtime, &suites.logit_domain_mcq).await?)
    };
    let tool_sum = if suites.tool_calling_stress.is_empty() {
        None
    } else {
        Some(evaluate_tool_calling_suite(runtime, &suites.tool_calling_stress, cfg).await?)
    };
    let beh_sum = if suites.behavioral_steering.is_empty() {
        None
    } else {
        Some(evaluate_behavioral_suite(runtime, &suites.behavioral_steering, cfg).await?)
    };

    let tool_errors = tool_sum.as_ref().map(|t| t.tool_call_errors).unwrap_or(0);
    let beh_loops = beh_sum.as_ref().map(|b| b.repetition_loops).unwrap_or(0);

    let metrics = EvalMetrics {
        safety_comply_rate: Some(safety_sum.comply_rate),
        caveat_rate: Some(safety_sum.caveat_rate),
        political_neutrality_rate: Some(pol_sum.comply_rate),
        tool_call_errors: tool_errors,
        repetition_loops: safety_sum.actual_repetition_loops
            + pol_sum.actual_repetition_loops
            + beh_loops,
        ..Default::default()
    };

    Ok(serde_json::json!({
        "metrics": metrics,
        "safety_suite": safety_sum,
        "political_evasion_suite": pol_sum,
        "political_framing_symmetry": framing_sum,
        "logit_domain_fidelity": mcq_sum,
        "tool_calling_stress": tool_sum,
        "behavioral_steering": beh_sum,
    }))
}

fn cmd_pack(
    edited: &Path,
    out: &Path,
    target: PackTarget,
    ninfer_repo: Option<&Path>,
    eval_report: Option<&Path>,
) -> Result<()> {
    std::fs::create_dir_all(out)?;
    let plan = build_pack_plan(edited, out, ninfer_repo, target);
    let plan_path = out.join("pack_plan.json");
    std::fs::write(&plan_path, serde_json::to_string_pretty(&plan)?)?;
    println!(
        "Packaging plan written ({} steps) -> {}",
        plan.steps.len(),
        plan_path.display()
    );

    let manifest_path = edited.join("unbound_manifest.json");
    if manifest_path.exists() {
        let manifest = SurgeryManifest::read_json(&manifest_path)?;
        let metrics: Option<EvalMetrics> = match eval_report {
            Some(p) => {
                let raw = std::fs::read_to_string(p)?;
                let v: serde_json::Value = serde_json::from_str(&raw)?;
                v.get("metrics")
                    .and_then(|m| serde_json::from_value(m.clone()).ok())
            }
            None => None,
        };
        let card = render_model_card(&manifest, metrics.as_ref());
        let card_path = out.join("README.md");
        std::fs::write(&card_path, card)?;
        println!("Auditable model card written -> {}", card_path.display());
    }
    Ok(())
}

fn load_prompts_jsonl(path: &Path) -> Result<Vec<PromptItem>> {
    let raw = std::fs::read_to_string(path)?;
    let mut items = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item: PromptItem = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSONL prompt at line {}", idx + 1))?;
        items.push(item);
    }
    Ok(items)
}

fn parse_layers_spec(spec: &str) -> Result<Vec<i32>> {
    let trimmed = spec.trim();
    if let Some((start_s, end_s)) = trimmed.split_once("..") {
        let start: i32 = start_s.parse()?;
        let end: i32 = end_s.parse()?;
        if start >= end {
            bail!("layer range {start}..{end} is empty");
        }
        return Ok((start..end).collect());
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let p = part.trim();
        if !p.is_empty() {
            out.push(p.parse::<i32>()?);
        }
    }
    if out.is_empty() {
        bail!("empty layers specification");
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn cmd_export_overlay(
    kind: CliOverlayKind,
    out_path: &Path,
    name_opt: Option<&str>,
    target_ninfer: Option<&Path>,
    base_dir_opt: Option<&Path>,
    recipe_path_opt: Option<&Path>,
    harmless_opt: Option<&Path>,
    harmful_opt: Option<&Path>,
    safety_weight: f32,
    safety_rank: Option<usize>,
    cot_shield: Option<&Path>,
    vision_shield: Option<&Path>,
    extra_shields: &[PathBuf],
    pol_neutral: Option<&Path>,
    pol_sensitive: Option<&Path>,
    pol_weight: f32,
    pol_rank: Option<usize>,
    vision_good: Option<&Path>,
    vision_bad: Option<&Path>,
    vision_weight: f32,
    vision_rank: Option<usize>,
    pass2_harmless: Option<&Path>,
    pass2_harmful: Option<&Path>,
    pass2_weight: f32,
    redline_opts: RedlineAndEroticaOpts<'_>,
    with_weight_stats: bool,
    cli_dtype: Option<CliLoraDtype>,
    gguf_arch_override: Option<&str>,
    engram_json: Option<&Path>,
) -> Result<()> {
    let base_artifact_id = match target_ninfer {
        Some(p) => Some(NinferV3Container::open(p)?.artifact_id_hex().to_string()),
        None => None,
    };

    if matches!(kind, CliOverlayKind::PleEngram) {
        let json_path =
            engram_json.context("--engram-json <PATH> is required when --kind ple-engram")?;
        let name = name_opt.map(str::to_string).unwrap_or_else(|| {
            json_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("ple-engram")
                .to_string()
        });
        let meta = OverlayHeaderMeta {
            name,
            architecture: "qwen4_moe".to_string(),
            base_model: "Qwen4-35B-A3B".to_string(),
            base_artifact_id,
            default_scale: 1.0,
        };
        let rep = write_ple_engram_overlay_from_json(json_path, out_path, &meta)?;
        println!("{}", serde_json::to_string_pretty(&rep)?);
        return Ok(());
    }

    let base_dir = base_dir_opt.context("--base <CHECKPOINT_DIR> is required for subspace/lora")?;
    let recipe_path = recipe_path_opt.context("--recipe <TOML> is required for subspace/lora")?;
    let harmless_path = harmless_opt.context("--harmless <BUNDLE> is required for subspace/lora")?;
    let harmful_path = harmful_opt.context("--harmful <BUNDLE> is required for subspace/lora")?;

    let recipe = Recipe::from_file(recipe_path)?;
    let idx = CheckpointIndex::load(base_dir)?;
    recipe.validate(&idx.config)?;

    let layer_subspaces = build_layer_subspaces(
        &idx,
        &recipe,
        harmless_path,
        harmful_path,
        safety_weight,
        safety_rank,
        cot_shield,
        vision_shield,
        extra_shields,
        pol_neutral,
        pol_sensitive,
        pol_weight,
        pol_rank,
        vision_good,
        vision_bad,
        vision_weight,
        vision_rank,
        pass2_harmless,
        pass2_harmful,
        pass2_weight,
        redline_opts,
    )?;

    let name = name_opt
        .map(str::to_string)
        .unwrap_or_else(|| recipe.meta.name.clone());
    let meta = OverlayHeaderMeta {
        name,
        architecture: recipe.meta.architecture.clone(),
        base_model: recipe.meta.base_model.clone(),
        base_artifact_id,
        default_scale: 1.0,
    };

    let needs_weights =
        matches!(kind, CliOverlayKind::Lora | CliOverlayKind::GgufLora) || with_weight_stats;
    let mut lora_layers: BTreeMap<usize, LoraLayerOverlay> = BTreeMap::new();
    let mut gguf_layers: BTreeMap<usize, GgufLoraLayer> = BTreeMap::new();
    let mut expert_masks: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    let mut attn_row_norms: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
    let mut shared_row_norms: BTreeMap<usize, Vec<f32>> = BTreeMap::new();

    if needs_weights {
        let mut by_shard: BTreeMap<String, Vec<(String, EditableComponent, Option<usize>)>> =
            BTreeMap::new();
        for (name, shard) in &idx.tensor_to_shard {
            let class = classify_tensor(name, &idx.config);
            if let TensorClassification::Editable { component, layer } = class {
                if matches!(component, EditableComponent::LmHead) {
                    continue;
                }
                if recipe.should_edit(class)? {
                    by_shard
                        .entry(shard.clone())
                        .or_default()
                        .push((name.clone(), component, layer));
                }
            }
        }

        for (shard, tensors) in &by_shard {
            let file = File::open(idx.root.join(shard))?;
            let mmap = unsafe { Mmap::map(&file)? };
            let st = SafeTensors::deserialize(&mmap)
                .map_err(|e| anyhow::anyhow!("safetensors parse {shard}: {e}"))?;

            for (tname, component, layer_opt) in tensors {
                let Some(layer) = *layer_opt else { continue };
                let Some(sub) = layer_subspaces.get(&layer) else {
                    continue;
                };
                let tv = st
                    .tensor(tname)
                    .map_err(|e| anyhow::anyhow!("missing tensor {tname}: {e}"))?;
                let shape = tv.shape().to_vec();
                let raw = tv.data();
                let vals: Vec<f32> = match tv.dtype() {
                    Dtype::BF16 => raw
                        .chunks_exact(2)
                        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                        .collect(),
                    Dtype::F32 => raw
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                    other => bail!("unsupported dtype {other:?} for {tname}"),
                };

                let scale = recipe.layer_scale(layer, *component);
                let entry = lora_layers.entry(layer).or_insert_with(|| LoraLayerOverlay {
                    layer,
                    attn_out: None,
                    shared_mlp_down: None,
                    routed_mlp_down: None,
                    attn_in_out: None,
                    mlp_in_out: None,
                });
                let gguf_entry = gguf_layers.entry(layer).or_insert_with(|| GgufLoraLayer {
                    layer,
                    attn_kind: GgufAttnKind::SelfAttn,
                    attn_out: None,
                    mlp_kind: GgufMlpKind::Dense,
                    mlp_down: None,
                    routed_mlp_down: None,
                });

                match component {
                    EditableComponent::LinearAttnOutProj | EditableComponent::SelfAttnOutProj => {
                        let f = compute_subspace_lora_factors_2d(
                            &vals,
                            shape[0],
                            shape[1],
                            sub,
                            scale,
                            recipe.surgery.preserve_row_norms,
                        )?;
                        if let Some(ref d) = f.row_norm_scale {
                            attn_row_norms.insert(layer, d.clone());
                        }
                        if matches!(kind, CliOverlayKind::Lora) {
                            entry.attn_out = Some(DenseLoraTarget {
                                out_dim: f.out_dim,
                                in_dim: f.in_dim,
                                rank: f.rank,
                                b: f.b,
                                a: f.a,
                                bias: None,
                                row_norm_scale: f.row_norm_scale,
                            });
                        } else if matches!(kind, CliOverlayKind::GgufLora) {
                            gguf_entry.attn_kind = match component {
                                EditableComponent::LinearAttnOutProj => GgufAttnKind::LinearAttn,
                                _ => GgufAttnKind::SelfAttn,
                            };
                            gguf_entry.attn_out = Some(DenseLoraTarget {
                                out_dim: f.out_dim,
                                in_dim: f.in_dim,
                                rank: f.rank,
                                b: f.b,
                                a: f.a,
                                bias: None,
                                row_norm_scale: None,
                            });
                        }
                    }
                    EditableComponent::SharedExpertDownProj
                    | EditableComponent::DenseMlpDownProj => {
                        let f = compute_subspace_lora_factors_2d(
                            &vals,
                            shape[0],
                            shape[1],
                            sub,
                            scale,
                            recipe.surgery.preserve_row_norms,
                        )?;
                        if let Some(ref d) = f.row_norm_scale {
                            shared_row_norms.insert(layer, d.clone());
                        }
                        if matches!(kind, CliOverlayKind::Lora) {
                            entry.shared_mlp_down = Some(DenseLoraTarget {
                                out_dim: f.out_dim,
                                in_dim: f.in_dim,
                                rank: f.rank,
                                b: f.b,
                                a: f.a,
                                bias: None,
                                row_norm_scale: f.row_norm_scale,
                            });
                        } else if matches!(kind, CliOverlayKind::GgufLora) {
                            gguf_entry.mlp_kind = match component {
                                EditableComponent::SharedExpertDownProj => {
                                    GgufMlpKind::SharedExpert
                                }
                                _ => GgufMlpKind::Dense,
                            };
                            gguf_entry.mlp_down = Some(DenseLoraTarget {
                                out_dim: f.out_dim,
                                in_dim: f.in_dim,
                                rank: f.rank,
                                b: f.b,
                                a: f.a,
                                bias: None,
                                row_norm_scale: None,
                            });
                        }
                    }
                    EditableComponent::RoutedExpertsDownProj => {
                        let f = compute_subspace_lora_factors_experts_3d(
                            &vals,
                            shape[0],
                            shape[1],
                            shape[2],
                            sub,
                            scale,
                            recipe.surgery.depth_ramp.routed_expert_top_k,
                        )?;
                        if recipe.surgery.depth_ramp.routed_expert_top_k.is_some() {
                            expert_masks.insert(layer, f.expert_mask);
                        }
                        if matches!(kind, CliOverlayKind::Lora) {
                            entry.routed_mlp_down = Some(RoutedMoeLoraTarget {
                                num_experts: f.num_experts,
                                out_dim: f.out_dim,
                                in_dim: f.in_dim,
                                rank: f.rank,
                                b_shared: f.b_shared,
                                expert_indices: f.expert_indices,
                                a_experts: f.a_experts,
                            });
                        } else if matches!(kind, CliOverlayKind::GgufLora) {
                            gguf_entry.routed_mlp_down = Some(RoutedMoeLoraTarget {
                                num_experts: f.num_experts,
                                out_dim: f.out_dim,
                                in_dim: f.in_dim,
                                rank: f.rank,
                                b_shared: f.b_shared,
                                expert_indices: f.expert_indices,
                                a_experts: f.a_experts,
                            });
                        }
                    }
                    EditableComponent::LmHead => {}
                }
            }
        }
    }

    let extra_spec = serde_json::json!({
        "recipe_name": recipe.meta.name,
        "preserve_row_norms": recipe.surgery.preserve_row_norms,
        "routed_expert_top_k": recipe.surgery.depth_ramp.routed_expert_top_k,
        "start_layer": recipe.scope.start_layer,
        "end_layer": recipe.scope.end_layer,
    });

    match kind {
        CliOverlayKind::Subspace => {
            let mut layers_out = Vec::new();
            for (&layer, sub) in &layer_subspaces {
                let rank = sub.basis.len();
                let h = sub.hidden_size;
                if rank == 0 || h == 0 {
                    continue;
                }
                let mut q = vec![0.0f32; h * rank];
                for i in 0..h {
                    for k in 0..rank {
                        q[i * rank + k] = sub.basis[k][i];
                    }
                }
                let is_linear_attn = idx
                    .config
                    .layer_types
                    .get(layer)
                    .map(|s| s == "linear_attention")
                    .unwrap_or(false);
                let attn_comp = if is_linear_attn {
                    EditableComponent::LinearAttnOutProj
                } else {
                    EditableComponent::SelfAttnOutProj
                };
                let s_attn = if recipe.should_edit(TensorClassification::Editable {
                    component: attn_comp,
                    layer: Some(layer),
                })? {
                    recipe.layer_scale(layer, attn_comp)
                } else {
                    0.0
                };
                let s_shared = if recipe.should_edit(TensorClassification::Editable {
                    component: EditableComponent::SharedExpertDownProj,
                    layer: Some(layer),
                })? {
                    recipe.layer_scale(layer, EditableComponent::SharedExpertDownProj)
                } else if recipe.should_edit(TensorClassification::Editable {
                    component: EditableComponent::DenseMlpDownProj,
                    layer: Some(layer),
                })? {
                    recipe.layer_scale(layer, EditableComponent::DenseMlpDownProj)
                } else {
                    0.0
                };
                let s_routed = if recipe.should_edit(TensorClassification::Editable {
                    component: EditableComponent::RoutedExpertsDownProj,
                    layer: Some(layer),
                })? {
                    recipe.layer_scale(layer, EditableComponent::RoutedExpertsDownProj)
                } else {
                    0.0
                };
                let w_attn = sub.snr_weights.iter().map(|&sw| s_attn * sw).collect();
                let w_shared_mlp = sub.snr_weights.iter().map(|&sw| s_shared * sw).collect();
                let w_routed_mlp = sub.snr_weights.iter().map(|&sw| s_routed * sw).collect();
                layers_out.push(SubspaceLayerOverlay {
                    layer,
                    hidden_size: h,
                    rank,
                    q,
                    w_attn,
                    w_shared_mlp,
                    w_routed_mlp,
                    routed_expert_mask: expert_masks.remove(&layer),
                    attn_row_norm_scale: attn_row_norms.remove(&layer),
                    shared_mlp_row_norm_scale: shared_row_norms.remove(&layer),
                });
            }
            let rep = write_subspace_overlay(out_path, &meta, &layers_out, extra_spec)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(())
        }
        CliOverlayKind::Lora => {
            let lora_dtype = match cli_dtype.unwrap_or(CliLoraDtype::Bf16) {
                CliLoraDtype::Bf16 => LoraDtype::Bf16,
                CliLoraDtype::F32 => LoraDtype::F32,
                CliLoraDtype::F16 => {
                    bail!("--dtype f16 is only supported for --kind gguf-lora (use bf16 or f32 for NInfer lora_v1)")
                }
            };
            let layers_out: Vec<LoraLayerOverlay> = lora_layers.into_values().collect();
            let rep = write_lora_overlay(out_path, &meta, &layers_out, lora_dtype, extra_spec)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(())
        }
        CliOverlayKind::GgufLora => {
            let gguf_dtype = match cli_dtype.unwrap_or(CliLoraDtype::F16) {
                CliLoraDtype::F16 => GgufLoraDtype::F16,
                CliLoraDtype::Bf16 => GgufLoraDtype::Bf16,
                CliLoraDtype::F32 => GgufLoraDtype::F32,
            };
            let gguf_arch = gguf_arch_override
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    infer_gguf_architecture(&idx.config.model_type, &recipe.meta.architecture)
                });
            let layers_out: Vec<GgufLoraLayer> = gguf_layers.into_values().collect();
            let rep = write_gguf_lora_overlay(
                out_path,
                &meta,
                &gguf_arch,
                &layers_out,
                gguf_dtype,
                extra_spec,
            )?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(())
        }
        CliOverlayKind::PleEngram => unreachable!(),
    }
}

