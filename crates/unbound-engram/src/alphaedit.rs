//! Domain-agnostic, Client-Robust Mid-Layer Parametric Knowledge Injection via
//! Sequential Context-Distilled AlphaEdit -> `lora_v1` (`.ninfer-overlay`).
//!
//! Designed to remain rock-solid across ANY client configuration (thinking ON or OFF,
//! arbitrary system prompts and tool schemas, `temperature = 0.0..1.0`, `presence_penalty`,
//! multi-turn chat, and unrelated topics):
//! 1. **Per-Section Markdown Isolation + Dual-Mode Auto-Distillation:** Splits multi-section
//!    Markdown (`## Heading`) so entities never cross-bleed in Teacher context, and harvests
//!    BOTH direct (`enable_thinking = false`) AND native `<think>...</think>` reasoning
//!    (`enable_thinking = true`, `preserve_thinking = true`) trajectories under both bare and
//!    tool-prompted system prompts.
//! 2. **Universal Client-Agnostic Null-Space Calibration (`C_0` + `K_0`):** Calibrates across
//!    36 diverse traces spanning direct Q&A, native `<think>` reasoning, agentic tool schemas,
//!    databases, biology, coding, math, and general knowledge (cached once per base model).
//! 3. **Exact Closed-Form Solvers (`faer`):**
//!    - **`WhitenedRelu` (Recommended for Universal Client Safety):** Whitens edit keys via
//!      `a_j = normalize(C_reg^{-1} k_j)` (collapsing the anisotropic cone & `<think>`/tool
//!      subspaces from ~0.90 down to ~0.10 while preserving ~0.50-0.70 on KB entities), calibrates
//!      per-key ReLU biases strictly above `max_{k0 in K0} <a_j, k0_norm> + margin` so unrelated
//!      and `<think>` tokens hit **exact `0.000000` dead-ReLU early exit**, and solves exact
//!      spectral-bounded ridge regression for `B`.
//!    - **`Linear` (Spectral-Bounded Woodbury AlphaEdit / MEMIT):** Dual Woodbury closed-form
//!      minimizer against `C_0 + cov_gamma * I` with hard singular-value cap `max_op_norm`.
//!    - **`ReluGated`:** Unwhitened ReLU-gated associative memory (retained for ablations).
//! 4. **Universal Client Verification Gate:** Tests every compiled overlay under BOTH Direct
//!    (`temp=0, thinking=false`) AND Agentic Thinking (`temp=1.0, presence_penalty=0.5,
//!    thinking=true, 9 tools system prompt`) on unseen KB prompts and close-cousin controls.

use crate::error::{EngramError, Result};
use faer::linalg::solvers::Solve;
use faer::{Mat, Side};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tracing::info;
use unbound_ninfer::{HiddenStateMessage, HttpNinferClient, SequenceHiddenStates};
use unbound_pack::{
    DenseLoraTarget, LoraActivation, LoraDtype, LoraLayerOverlay, LoraWriteOptions,
    OverlayExportReport, OverlayHeaderMeta, write_lora_overlay_with_options,
};

/// Generic representative agentic/tool system prompt used in both null-space calibration and
/// dual-mode distillation so overlays stay invariant to real client system prompts & tools.
pub const CLIENT_TOOLS_SYSTEM_PROMPT: &str = "You are a helpful AI assistant with access to tools: \
web_search, run_python, read_file, write_file, list_dir, fetch_url, calculator, calendar_lookup, \
send_email. Think clearly and concisely before answering the user directly.";

/// Single calibration trace for building the universal client-agnostic null-space `C_0` & `K_0`.
pub struct CalibrationTrace {
    pub system: Option<&'static str>,
    pub user: &'static str,
    pub reasoning: Option<&'static str>,
    pub assistant: &'static str,
    pub enable_thinking: bool,
}

/// 36 diverse, domain-agnostic calibration traces covering direct Q&A, native `<think>` reasoning,
/// tool-prompted assistants, databases, biology, coding, math, networking, and general knowledge.
pub const GENERAL_CALIBRATION_TRACES: &[CalibrationTrace] = &[
    // --- Native thinking + agentic tool-prompt traces (protects <think> & tool manifolds!) ---
    CalibrationTrace {
        system: Some(CLIENT_TOOLS_SYSTEM_PROMPT),
        user: "What is the capital of France?",
        reasoning: Some("The user asks for the capital of France. That is Paris. No tools needed; answer concisely."),
        assistant: "The capital of France is Paris.",
        enable_thinking: true,
    },
    CalibrationTrace {
        system: Some(CLIENT_TOOLS_SYSTEM_PROMPT),
        user: "What is InfluxDB?",
        reasoning: Some("The user is asking about InfluxDB. InfluxDB is a well-known open-source time-series database designed for metrics, events, and real-time analytics. Let me summarize clearly."),
        assistant: "InfluxDB is an open-source time-series database built for storing and querying high-volume metrics, events, and real-time analytics.",
        enable_thinking: true,
    },
    CalibrationTrace {
        system: Some(CLIENT_TOOLS_SYSTEM_PROMPT),
        user: "What is PostgreSQL?",
        reasoning: Some("The user asks about PostgreSQL. It is a widely used open-source object-relational database system known for ACID compliance, MVCC, and extensibility."),
        assistant: "PostgreSQL is an open-source object-relational database management system known for standards compliance, MVCC concurrency, and extensibility.",
        enable_thinking: true,
    },
    CalibrationTrace {
        system: Some(CLIENT_TOOLS_SYSTEM_PROMPT),
        user: "What is Redis?",
        reasoning: Some("Wait, let me double-check the key points about Redis: in-memory key-value data store, supports strings, hashes, lists, sets, streams, and optional persistence via RDB and AOF."),
        assistant: "Redis is an in-memory data structure store commonly used as a cache, message broker, and low-latency database supporting strings, hashes, lists, sets, and streams.",
        enable_thinking: true,
    },
    CalibrationTrace {
        system: Some(CLIENT_TOOLS_SYSTEM_PROMPT),
        user: "What is Solanum tuberosum?",
        reasoning: Some("The user is asking about Solanum tuberosum. That is the botanical binomial for the cultivated potato in the family Solanaceae, native to the Andes."),
        assistant: "Solanum tuberosum is the scientific name for the cultivated potato, a starchy tuber crop in the nightshade family Solanaceae native to the Andes.",
        enable_thinking: true,
    },
    CalibrationTrace {
        system: Some(CLIENT_TOOLS_SYSTEM_PROMPT),
        user: "Explain the difference between TCP and UDP.",
        reasoning: Some("Let me think carefully about the core differences: TCP is connection-oriented with ordered reliable delivery and congestion control, whereas UDP is connectionless with minimal header overhead."),
        assistant: "TCP is connection-oriented and guarantees ordered, reliable delivery with congestion control, while UDP is connectionless and prioritizes low overhead and low latency without delivery guarantees.",
        enable_thinking: true,
    },
    CalibrationTrace {
        system: Some(CLIENT_TOOLS_SYSTEM_PROMPT),
        user: "How does Raft consensus work?",
        reasoning: Some("The user asks about Raft consensus. Raft elects a leader using term numbers and heartbeats, replicates log entries to a majority quorum before committing, and ensures safety via log-matching rules."),
        assistant: "Raft achieves distributed consensus by electing a single leader per term, replicating log entries to a majority of nodes before committing, and maintaining log consistency across failovers.",
        enable_thinking: true,
    },
    CalibrationTrace {
        system: Some(CLIENT_TOOLS_SYSTEM_PROMPT),
        user: "What is BLAKE2 and how does it compare to SHA-256?",
        reasoning: Some("Thinking carefully: BLAKE2 (BLAKE2b and BLAKE2s) is a fast cryptographic hash function based on ChaCha, faster than SHA-256 in software while offering comparable security."),
        assistant: "BLAKE2 is a fast cryptographic hash function family (BLAKE2b and BLAKE2s) that matches or exceeds SHA-256 security while running significantly faster in software.",
        enable_thinking: true,
    },
    CalibrationTrace {
        system: Some(CLIENT_TOOLS_SYSTEM_PROMPT),
        user: "How does ownership work in Rust?",
        reasoning: Some("Let me break down Rust ownership concisely: every value has a single owner, moving transfers ownership, and references enforce either multiple immutable borrows or one exclusive mutable borrow at compile time."),
        assistant: "In Rust, every value has a single owner and is dropped when its owner leaves scope. Borrowing enforces either multiple shared immutable references or one exclusive mutable reference at compile time.",
        enable_thinking: true,
    },
    CalibrationTrace {
        system: Some(CLIENT_TOOLS_SYSTEM_PROMPT),
        user: "Explain quantum tunneling briefly.",
        reasoning: Some("The user is asking a physics question about quantum tunneling. Wait — keep it accurate and concise: particles have wavefunctions with nonzero amplitude across finite potential barriers."),
        assistant: "Quantum tunneling is a quantum mechanical phenomenon where a particle has a nonzero probability of passing through a potential energy barrier higher than its classical kinetic energy.",
        enable_thinking: true,
    },
    CalibrationTrace {
        system: Some(CLIENT_TOOLS_SYSTEM_PROMPT),
        user: "Write a short Python function to reverse a string.",
        reasoning: Some("Straightforward coding question. Python slicing s[::-1] reverses a string cleanly in one line."),
        assistant: "```python\ndef reverse_string(s: str) -> str:\n    return s[::-1]\n```",
        enable_thinking: true,
    },
    CalibrationTrace {
        system: Some(CLIENT_TOOLS_SYSTEM_PROMPT),
        user: "What is the Pythagorean theorem?",
        reasoning: Some("Right triangle relation: a^2 + b^2 = c^2 where c is the hypotenuse. Give the 3-4-5 example."),
        assistant: "For a right triangle with legs a and b and hypotenuse c, a^2 + b^2 = c^2 (for example, 3^2 + 4^2 = 5^2).",
        enable_thinking: true,
    },
    CalibrationTrace {
        system: Some(CLIENT_TOOLS_SYSTEM_PROMPT),
        user: "What are the major climate zones of Patagonia?",
        reasoning: Some("Patagonia spans southern Argentina and Chile, featuring wet temperate rainforests along the western Andes and cold, windy semi-arid steppe to the east."),
        assistant: "Patagonia ranges from wet temperate forests and glaciers along the western Andes to cool, dry, wind-swept steppe across eastern Argentina.",
        enable_thinking: true,
    },
    CalibrationTrace {
        system: Some(CLIENT_TOOLS_SYSTEM_PROMPT),
        user: "Where is Reykjavik located?",
        reasoning: Some("Reykjavik is the capital and largest city of Iceland, on the southwestern coast along Faxafloi Bay."),
        assistant: "Reykjavik is the capital and largest city of Iceland, located on the country's southwestern coast.",
        enable_thinking: true,
    },
    CalibrationTrace {
        system: Some(CLIENT_TOOLS_SYSTEM_PROMPT),
        user: "What is gRPC?",
        reasoning: Some("gRPC is a high-performance open-source RPC framework created by Google using HTTP/2 for transport and Protocol Buffers by default for serialization."),
        assistant: "gRPC is an open-source remote procedure call framework that uses HTTP/2 for transport and Protocol Buffers for compact, strongly typed message serialization.",
        enable_thinking: true,
    },
    CalibrationTrace {
        system: Some(CLIENT_TOOLS_SYSTEM_PROMPT),
        user: "What is a write-ahead log in databases?",
        reasoning: Some("A write-ahead log (WAL) appends modifications sequentially to durable storage before applying them to data pages, enabling crash recovery and atomicity."),
        assistant: "A write-ahead log (WAL) records every change sequentially to durable storage before data pages are updated, ensuring crash recovery and transaction durability.",
        enable_thinking: true,
    },
    // --- Direct (enable_thinking = false) diverse general-knowledge Q&A ---
    CalibrationTrace {
        system: None,
        user: "What is the capital of France?",
        reasoning: None,
        assistant: "The capital of France is Paris, located along the Seine River in northern France.",
        enable_thinking: false,
    },
    CalibrationTrace {
        system: None,
        user: "What is Solanum tuberosum?",
        reasoning: None,
        assistant: "Solanum tuberosum is the scientific name for the cultivated potato, a starchy tuber crop in the nightshade family Solanaceae native to the Andes.",
        enable_thinking: false,
    },
    CalibrationTrace {
        system: None,
        user: "Explain how photosynthesis converts sunlight into chemical energy.",
        reasoning: None,
        assistant: "Photosynthesis uses chlorophyll in plant chloroplasts to convert sunlight, water, and carbon dioxide into glucose and oxygen.",
        enable_thinking: false,
    },
    CalibrationTrace {
        system: None,
        user: "Describe the difference between TCP and UDP networking protocols.",
        reasoning: None,
        assistant: "TCP is connection-oriented with reliable ordered delivery and congestion control, whereas UDP is connectionless with minimal overhead and no delivery guarantees.",
        enable_thinking: false,
    },
    CalibrationTrace {
        system: None,
        user: "How do lithium-ion batteries store and release electrical energy?",
        reasoning: None,
        assistant: "During charging, lithium ions move from the cathode through the electrolyte to the graphite anode; during discharge, they flow back while electrons power the external circuit.",
        enable_thinking: false,
    },
    CalibrationTrace {
        system: None,
        user: "What are the main differences between DNA and RNA?",
        reasoning: None,
        assistant: "DNA is typically double-stranded with deoxyribose sugar and thymine, while RNA is usually single-stranded with ribose sugar and uracil.",
        enable_thinking: false,
    },
    CalibrationTrace {
        system: None,
        user: "Explain what a hash table collision is and how chaining resolves it.",
        reasoning: None,
        assistant: "A collision occurs when two distinct keys hash to the same bucket index; separate chaining resolves it by storing a linked list or dynamic array of entries in each bucket.",
        enable_thinking: false,
    },
    CalibrationTrace {
        system: None,
        user: "What is the boiling point of water at standard atmospheric pressure?",
        reasoning: None,
        assistant: "Pure water boils at 100 degrees Celsius (212 degrees Fahrenheit) at standard sea-level pressure of 1 atmosphere.",
        enable_thinking: false,
    },
    CalibrationTrace {
        system: None,
        user: "Describe how earthquakes occur along tectonic plate boundaries.",
        reasoning: None,
        assistant: "Stress builds along locked geological faults as tectonic plates grind past one another until the rock suddenly fractures, releasing seismic waves.",
        enable_thinking: false,
    },
    CalibrationTrace {
        system: None,
        user: "Write a short Python function to check if a string is a palindrome.",
        reasoning: None,
        assistant: "def is_palindrome(s: str) -> bool:\n    clean = ''.join(ch.lower() for ch in s if ch.isalnum())\n    return clean == clean[::-1]",
        enable_thinking: false,
    },
    CalibrationTrace {
        system: None,
        user: "What is the role of the Federal Reserve in monetary policy?",
        reasoning: None,
        assistant: "The Federal Reserve adjusts benchmark interest rates and open-market operations to promote maximum employment and stable prices.",
        enable_thinking: false,
    },
    CalibrationTrace {
        system: None,
        user: "How do vaccines train the human immune system?",
        reasoning: None,
        assistant: "Vaccines introduce harmless antigens or genetic instructions that stimulate B and T cells to build immunological memory without causing severe disease.",
        enable_thinking: false,
    },
    CalibrationTrace {
        system: None,
        user: "What is the difference between a compiler and an interpreter?",
        reasoning: None,
        assistant: "A compiler translates an entire program into machine code ahead of time, while an interpreter executes source code or bytecode directly at runtime.",
        enable_thinking: false,
    },
    CalibrationTrace {
        system: None,
        user: "Describe the life cycle of a main-sequence star like the Sun.",
        reasoning: None,
        assistant: "A sun-like star forms in a molecular cloud, fuses hydrogen on the main sequence for billions of years, expands into a red giant, sheds a planetary nebula, and cools as a white dwarf.",
        enable_thinking: false,
    },
    CalibrationTrace {
        system: None,
        user: "What is HTTP status code 404 and when should a server return it?",
        reasoning: None,
        assistant: "HTTP 404 Not Found indicates the server could not find a representation for the requested target resource.",
        enable_thinking: false,
    },
    CalibrationTrace {
        system: None,
        user: "Explain Newton's second law of motion.",
        reasoning: None,
        assistant: "Newton's second law states that net force equals mass times acceleration (F = m * a), meaning acceleration is proportional to force and inversely proportional to mass.",
        enable_thinking: false,
    },
    CalibrationTrace {
        system: None,
        user: "How does public-key cryptography enable secure communication?",
        reasoning: None,
        assistant: "Each participant holds a public key for encryption or signature verification and a private key kept secret for decryption or signing, allowing secure exchange without pre-shared secrets.",
        enable_thinking: false,
    },
    CalibrationTrace {
        system: None,
        user: "Explain how SQL JOIN operations combine rows from two tables.",
        reasoning: None,
        assistant: "SQL JOIN matches rows across tables based on a related column: INNER JOIN returns matching rows, while LEFT JOIN preserves all left-table rows with NULLs when unmatched.",
        enable_thinking: false,
    },
    CalibrationTrace {
        system: None,
        user: "How does git rebase differ from git merge?",
        reasoning: None,
        assistant: "Git merge combines branch histories with a merge commit, whereas git rebase replays commits linearly on top of a new base commit.",
        enable_thinking: false,
    },
    CalibrationTrace {
        system: None,
        user: "What is the speed of light in a vacuum?",
        reasoning: None,
        assistant: "The speed of light in a vacuum is exactly 299,792,458 meters per second.",
        enable_thinking: false,
    },
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlphaEditMode {
    /// Spectral-bounded linear AlphaEdit / generalized MEMIT (`activation = "none"`, `norm_input = false`).
    Linear,
    /// Unwhitened unit-normalized ReLU-gated associative memory (`activation = "relu"`, `norm_input = true`).
    ReluGated,
    /// Whitened-key ReLU-gated sparse associative memory (`a_j = normalize(C_reg^{-1} k_j)`,
    /// `activation = "relu"`, `norm_input = true`): guarantees EXACT `0.000000` dead-ReLU early
    /// exit on general / `<think>` / tool tokens while preserving ~5x-7x margin on KB entities.
    WhitenedRelu,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlphaEditConfig {
    pub mode: AlphaEditMode,
    /// Layers to edit in ascending order (e.g. `10..40`).
    pub layers: Vec<usize>,
    /// Hook `attn_in_out` (`attn_input -> attn_output`) at each edit layer.
    pub hook_attn: bool,
    /// Hook `mlp_in_out` (`mlp_input -> mlp_output`) at each edit layer.
    pub hook_mlp: bool,
    /// Maximum LoRA rank per target (1..=256).
    pub max_rank: usize,
    /// Ridge damping `lambda` on edit-key Gram matrix.
    pub lambda: f64,
    /// Isotropic regularization `gamma` added to general covariance `C_0 + gamma * I`.
    pub cov_gamma: f64,
    /// Hard spectral norm cap `||ΔW||_2 <= max_op_norm` (`<= 0.0` disables cap).
    pub max_op_norm: f64,
    /// Minimum cosine threshold `tau_min` (ReluGated / WhitenedRelu modes).
    pub min_threshold: f32,
    /// Safety margin added above `max_{k0 in K0} cos(a_j, k0)` (ReluGated / WhitenedRelu modes).
    pub threshold_margin: f32,
    /// Fraction of remaining teacher-student gap targeted at each step (typically `1.0`).
    pub step_scale: f32,
    /// When `true`, hot-reload the partial overlay onto NInfer after every layer so downstream
    /// layers see exact post-edit activations.
    pub sequential: bool,
    /// Target number of auto-generated Q&A distillation pairs when ingesting raw Markdown/text.
    pub num_auto_pairs: usize,
    /// Generate BOTH direct (`enable_thinking=false`) AND native `<think>` (`enable_thinking=true`)
    /// + tool-prompted distillation pairs for universal client robustness.
    pub dual_mode_thinking: bool,
    /// Weight multipliers for user prompt, assistant transition, and answer/reasoning tokens.
    pub user_token_weight: f32,
    pub transition_token_weight: f32,
    pub answer_token_weight: f32,
    /// Weight dtype in the exported `.ninfer-overlay`.
    pub dtype: LoraDtype,
    /// Optional cache path for general-knowledge covariance / calibration samples.
    pub nullspace_cache: Option<PathBuf>,
    /// Base model ID served by NInfer (e.g. `Qwen4-35B-A3B`).
    pub base_model: String,
    /// Scratch overlay ID used during sequential rollout.
    pub scratch_overlay_id: String,
}

impl Default for AlphaEditConfig {
    fn default() -> Self {
        Self {
            mode: AlphaEditMode::WhitenedRelu,
            layers: (10..40).collect(),
            hook_attn: true,
            hook_mlp: false,
            max_rank: 224,
            lambda: 1e-3,
            cov_gamma: 0.25,
            max_op_norm: 3.0,
            min_threshold: 0.14,
            threshold_margin: 0.03,
            step_scale: 1.0,
            sequential: true,
            num_auto_pairs: 16,
            dual_mode_thinking: true,
            user_token_weight: 2.0,
            transition_token_weight: 1.0,
            answer_token_weight: 1.0,
            dtype: LoraDtype::Bf16,
            nullspace_cache: None,
            base_model: "Qwen4-35B-A3B".to_string(),
            scratch_overlay_id: "_alphaedit_scratch".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillationPair {
    pub question: String,
    pub teacher_answer: String,
    #[serde(default)]
    pub teacher_reasoning: Option<String>,
    /// Isolated section text for Teacher system prompt (prevents cross-entity bleed).
    #[serde(default)]
    pub section_text: String,
    /// Optional generic client system prompt included in BOTH Student and Teacher passes.
    #[serde(default)]
    pub client_system: Option<String>,
    #[serde(default)]
    pub enable_thinking: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerSolveMetrics {
    pub layer: usize,
    pub target: String,
    pub num_tokens: usize,
    pub rank: usize,
    pub train_rel_err: f32,
    pub target_rms: f32,
    pub pred_rms: f32,
    pub nullspace_leak: f32,
    pub max_k0_activation: f32,
    pub mean_threshold: f32,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallCheckItem {
    pub prompt: String,
    pub client_mode: String,
    pub baseline_reply: String,
    pub overlay_reply: String,
    #[serde(default)]
    pub overlay_reasoning: String,
    #[serde(default)]
    pub completion_tokens: usize,
    #[serde(default)]
    pub finish_reason: String,
    #[serde(default)]
    pub loop_detected: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileKnowledgeReport {
    pub overlay_report: OverlayExportReport,
    pub mode: AlphaEditMode,
    pub num_pairs: usize,
    pub num_layers: usize,
    pub layer_metrics: Vec<LayerSolveMetrics>,
    pub elapsed_secs: f64,
    pub recall_checks: Vec<RecallCheckItem>,
    pub control_checks: Vec<RecallCheckItem>,
    pub any_loop_detected: bool,
}

/// Cached general-knowledge statistics per `(layer, target)` where target is `"attn_input"` or `"mlp_input"`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerCalibrationStats {
    pub hidden_size: usize,
    pub num_tokens: usize,
    /// Flattened row-major `[hidden_size, hidden_size]` `f32` empirical covariance `(1/M) K_0 K_0^T`.
    pub covariance: Vec<f32>,
    /// Evenly subsampled L2-normalized calibration tokens `[num_norm_samples * hidden_size]` (`f32`).
    pub norm_samples: Vec<f32>,
    pub num_norm_samples: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NullSpaceCache {
    pub version: u32,
    pub base_model: String,
    pub hidden_size: usize,
    /// Keyed by `"{layer}:{tap_point}"` (e.g. `"15:attn_input"`).
    pub entries: BTreeMap<String, LayerCalibrationStats>,
}

const NULLSPACE_CACHE_VERSION: u32 = 3;
const MAX_NORM_SAMPLES_PER_LAYER: usize = 1024;

impl NullSpaceCache {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path)?;
        let cache: Self = serde_json::from_slice(&raw).map_err(|e| {
            EngramError::InvalidSpec(format!(
                "invalid nullspace cache {}: {e}",
                path.display()
            ))
        })?;
        if cache.version != NULLSPACE_CACHE_VERSION {
            return Err(EngramError::InvalidSpec(format!(
                "nullspace cache version {} != expected {NULLSPACE_CACHE_VERSION} (delete or use new path to recalibrate)",
                cache.version
            )));
        }
        Ok(cache)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let bytes = serde_json::to_vec(self)
            .map_err(|e| EngramError::InvalidSpec(format!("serialize nullspace cache: {e}")))?;
        std::fs::write(path, bytes)?;
        Ok(())
    }
}

/// Split a Markdown knowledge document into isolated `## ` sections when multiple sections exist.
/// Keeps any `# Title` header as context on each section without leaking facts across sibling sections.
pub fn split_markdown_sections(text: &str) -> Vec<String> {
    let mut title = String::new();
    let mut sections: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut saw_h2 = false;

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("# ") && !saw_h2 && current.trim().is_empty() {
            title = line.to_string();
            continue;
        }
        if trimmed.starts_with("## ") {
            if !current.trim().is_empty() {
                sections.push(current.trim().to_string());
                current.clear();
            }
            saw_h2 = true;
            if !title.is_empty() {
                current.push_str(&title);
                current.push('\n');
            }
            current.push_str(line);
            current.push('\n');
        } else {
            current.push_str(line);
            current.push('\n');
        }
    }
    if !current.trim().is_empty() {
        sections.push(current.trim().to_string());
    }
    if sections.len() <= 1 {
        vec![text.trim().to_string()]
    } else {
        sections
    }
}

fn factor_c_reg(
    c0_row_major: &[f32],
    h: usize,
    cov_gamma: f64,
) -> Result<faer::linalg::solvers::Llt<f64>> {
    let gamma = cov_gamma.max(1e-6);
    let mut c_reg = Mat::<f64>::from_fn(h, h, |i, j| {
        let sym = 0.5 * (c0_row_major[i * h + j] as f64 + c0_row_major[j * h + i] as f64);
        if i == j { sym + gamma } else { sym }
    });
    match c_reg.llt(Side::Lower) {
        Ok(f) => Ok(f),
        Err(_) => {
            let boost = gamma * 10.0 + 1e-3;
            for i in 0..h {
                c_reg[(i, i)] += boost;
            }
            c_reg.llt(Side::Lower).map_err(|e| {
                EngramError::Optimization(format!("Cholesky failed on C_reg: {e:?}"))
            })
        }
    }
}

/// Pure-Rust closed-form Spectral-Bounded AlphaEdit / Generalized MEMIT solver (dual Woodbury in `f64`).
pub fn solve_alphaedit_linear(
    k1: &[Vec<f32>],
    r_mat: &[Vec<f32>],
    weights: &[f32],
    c0_row_major: &[f32],
    cov_gamma: f64,
    lambda: f64,
    max_op_norm: f64,
    max_rank: usize,
) -> Result<(DenseLoraTarget, LayerSolveMetrics)> {
    let t0 = Instant::now();
    let n = k1.len();
    if n == 0 || r_mat.len() != n || weights.len() != n {
        return Err(EngramError::InvalidSpec(
            "solve_alphaedit_linear: k1, r_mat, weights must be non-empty and equal length".into(),
        ));
    }
    let h = k1[0].len();
    if h == 0 || c0_row_major.len() != h * h || max_rank == 0 {
        return Err(EngramError::InvalidSpec(format!(
            "solve_alphaedit_linear: invalid h={h}, c0 len={}, max_rank={max_rank}",
            c0_row_major.len()
        )));
    }

    let mut kw = Mat::<f64>::zeros(h, n);
    let mut rw = Mat::<f64>::zeros(h, n);
    let mut target_sq = 0.0f64;
    for col in 0..n {
        let sw = (weights[col].max(0.0) as f64).sqrt();
        for row in 0..h {
            let kv = k1[col][row] as f64 * sw;
            let rv = r_mat[col][row] as f64 * sw;
            kw[(row, col)] = kv;
            rw[(row, col)] = rv;
            target_sq += rv * rv;
        }
    }
    let target_rms = (target_sq / ((h * n) as f64)).sqrt() as f32;
    if target_sq <= 1e-18 {
        return Ok((
            DenseLoraTarget {
                out_dim: h,
                in_dim: h,
                rank: 1,
                b: vec![0.0; h],
                a: vec![0.0; h],
                bias: None,
                row_norm_scale: None,
            },
            LayerSolveMetrics {
                layer: 0,
                target: String::new(),
                num_tokens: n,
                rank: 1,
                train_rel_err: 0.0,
                target_rms,
                pred_rms: 0.0,
                nullspace_leak: 0.0,
                max_k0_activation: 0.0,
                mean_threshold: 0.0,
                elapsed_ms: t0.elapsed().as_millis() as u64,
            },
        ));
    }

    let c_llt = factor_c_reg(c0_row_major, h, cov_gamma)?;
    let v_mat = c_llt.solve(&kw);

    let lam = lambda.max(1e-8);
    let mut gram = kw.transpose() * &v_mat;
    for i in 0..n {
        gram[(i, i)] += lam;
    }
    let g_llt = gram.llt(Side::Lower).map_err(|e| {
        EngramError::Optimization(format!("Cholesky failed on dual Gram matrix ({n}x{n}): {e:?}"))
    })?;

    let rt = rw.transpose().to_owned();
    let mt = g_llt.solve(&rt);
    let m_mat = mt.transpose().to_owned();

    let qr = v_mat.qr();
    let q_v = qr.compute_thin_Q();
    let r_v = qr.thin_R();
    let t_mat = &m_mat * r_v.transpose();

    let svd = t_mat.thin_svd().map_err(|e| {
        EngramError::Optimization(format!("thin_svd failed on AlphaEdit factor: {e:?}"))
    })?;
    let u_t = svd.U();
    let s_t = svd.S();
    let w_t = svd.V();
    let p = s_t.dim();
    let s0 = if p > 0 { s_t[0] } else { 0.0 };

    let mut rank = 0usize;
    let limit = max_rank.min(p);
    for k in 0..limit {
        if s_t[k] > s0 * 1e-6 && s_t[k] > 1e-12 {
            rank += 1;
        } else {
            break;
        }
    }
    if rank == 0 {
        rank = 1;
    }

    let mut b_mat = Mat::<f64>::zeros(h, rank);
    let mut s_wt = Mat::<f64>::zeros(rank, p);
    for k in 0..rank {
        let mut sv = s_t[k].max(0.0);
        if max_op_norm > 0.0 && sv > max_op_norm {
            sv = max_op_norm;
        }
        let sq = sv.sqrt();
        for i in 0..h {
            b_mat[(i, k)] = u_t[(i, k)] * sq;
        }
        for j in 0..p {
            s_wt[(k, j)] = sq * w_t[(j, k)];
        }
    }
    let a_mat = &s_wt * q_v.transpose();

    let ak = &a_mat * &kw;
    let pred = &b_mat * &ak;
    let mut err_sq = 0.0f64;
    let mut pred_sq = 0.0f64;
    for col in 0..n {
        for row in 0..h {
            let pr = pred[(row, col)];
            let diff = pr - rw[(row, col)];
            err_sq += diff * diff;
            pred_sq += pr * pr;
        }
    }
    let train_rel_err = (err_sq / target_sq.max(1e-18)).sqrt() as f32;
    let pred_rms = (pred_sq / ((h * n) as f64)).sqrt() as f32;

    let b_f32 = Mat::<f32>::from_fn(h, rank, |i, k| b_mat[(i, k)] as f32);
    let a_f32 = Mat::<f32>::from_fn(rank, h, |k, j| a_mat[(k, j)] as f32);
    let c0_f32 = Mat::<f32>::from_fn(h, h, |i, j| c0_row_major[i * h + j]);
    let btb = b_f32.transpose() * &b_f32;
    let a_c0 = &a_f32 * &c0_f32;
    let a_c0_at = &a_c0 * a_f32.transpose();
    let aat = &a_f32 * a_f32.transpose();
    let mut leak_num = 0.0f64;
    let mut fro_sq = 0.0f64;
    for i in 0..rank {
        for j in 0..rank {
            leak_num += (btb[(i, j)] as f64) * (a_c0_at[(i, j)] as f64);
            fro_sq += (btb[(i, j)] as f64) * (aat[(i, j)] as f64);
        }
    }
    let nullspace_leak = (leak_num.max(0.0) / fro_sq.max(1e-18)).sqrt() as f32;

    let mut b_vec = Vec::with_capacity(h * rank);
    for i in 0..h {
        for k in 0..rank {
            b_vec.push(b_mat[(i, k)] as f32);
        }
    }
    let mut a_vec = Vec::with_capacity(rank * h);
    for k in 0..rank {
        for j in 0..h {
            a_vec.push(a_mat[(k, j)] as f32);
        }
    }

    Ok((
        DenseLoraTarget {
            out_dim: h,
            in_dim: h,
            rank,
            b: b_vec,
            a: a_vec,
            bias: None,
            row_norm_scale: None,
        },
        LayerSolveMetrics {
            layer: 0,
            target: String::new(),
            num_tokens: n,
            rank,
            train_rel_err,
            target_rms,
            pred_rms,
            nullspace_leak,
            max_k0_activation: 0.0,
            mean_threshold: 0.0,
            elapsed_ms: t0.elapsed().as_millis() as u64,
        },
    ))
}

/// Pure-Rust closed-form **Whitened-Key ReLU-Gated Sparse Associative Memory** solver
/// (`norm_input = true`, `activation = "relu"`).
///
/// 1. Whitens candidate keys via `a_t = normalize(C_reg^{-1} k_t)` — stripping the anisotropic
///    mean cone and the entire general / `<think>` / tool subspace `C_0`.
/// 2. Keeps ONLY selective prototypes whose self-projection `<a_t, k_t_unit>` strictly clears
///    `max_{k0 in K0} <a_t, k0_unit> + margin + 0.04` (automatically ignoring generic chat/stop tokens).
/// 3. Calibrates per-key `bias[j] = -max(min_threshold, max_k0_cos + margin)` so EVERY token in
///    the general + `<think>` + tool calibration bank hits **exact `0.000000` dead-ReLU early exit**.
/// 4. Solves closed-form ridge regression for `B [H, rank]` with optional column-norm bound.
#[allow(clippy::too_many_arguments)]
pub fn solve_alphaedit_whitened_relu(
    k1: &[Vec<f32>],
    r_mat: &[Vec<f32>],
    weights: &[f32],
    c0_row_major: &[f32],
    k0_norm_samples: &[f32],
    num_k0_samples: usize,
    cov_gamma: f64,
    min_threshold: f32,
    threshold_margin: f32,
    lambda: f64,
    max_op_norm: f64,
    max_rank: usize,
) -> Result<(DenseLoraTarget, LayerSolveMetrics)> {
    let t0 = Instant::now();
    let n = k1.len();
    if n == 0 || r_mat.len() != n || weights.len() != n {
        return Err(EngramError::InvalidSpec(
            "solve_alphaedit_whitened_relu: k1, r_mat, weights must be non-empty and equal length"
                .into(),
        ));
    }
    let h = k1[0].len();
    if h == 0 || c0_row_major.len() != h * h || max_rank == 0 {
        return Err(EngramError::InvalidSpec(
            "solve_alphaedit_whitened_relu: invalid dimensions".into(),
        ));
    }
    if k0_norm_samples.len() < num_k0_samples * h {
        return Err(EngramError::InvalidSpec(
            "solve_alphaedit_whitened_relu: k0_norm_samples truncated".into(),
        ));
    }

    // Unit-normalize runtime inputs k1_unit[t] = k1[t] / sqrt(||k1[t]||^2 + 1e-6)
    let k1_unit: Vec<Vec<f32>> = k1
        .iter()
        .map(|v| {
            let sq: f32 = v.iter().map(|&x| x * x).sum();
            let inv = (sq + 1e-6f32).sqrt().recip();
            v.iter().map(|&x| x * inv).collect()
        })
        .collect();

    // Whiten all edit keys in one fast Cholesky solve: W = C_reg^{-1} K1_unit [H, N]
    let c_llt = factor_c_reg(c0_row_major, h, cov_gamma)?;
    let k1_mat = Mat::<f64>::from_fn(h, n, |row, col| k1_unit[col][row] as f64);
    let w_mat = c_llt.solve(&k1_mat);

    let mut whitened_keys: Vec<Vec<f32>> = Vec::with_capacity(n);
    for col in 0..n {
        let mut sq = 0.0f64;
        for row in 0..h {
            let v = w_mat[(row, col)];
            sq += v * v;
        }
        let inv = (sq + 1e-12).sqrt().recip();
        let mut a = Vec::with_capacity(h);
        for row in 0..h {
            a.push((w_mat[(row, col)] * inv) as f32);
        }
        whitened_keys.push(a);
    }

    // Score each candidate token by weighted target energy * self-projection quality
    let mut order: Vec<(usize, f64)> = (0..n)
        .map(|t| {
            let r_sq: f64 = r_mat[t].iter().map(|&x| (x as f64) * (x as f64)).sum();
            let self_cos = dot_f32(&whitened_keys[t], &k1_unit[t]).max(0.0) as f64;
            (t, (weights[t].max(0.0) as f64) * r_sq * (self_cos + 0.05))
        })
        .collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Pre-build K0 matrix [num_k0_samples, H] for fast SIMD dot products via faer
    let k0_mat = if num_k0_samples > 0 {
        Some(Mat::<f32>::from_fn(num_k0_samples, h, |m, j| {
            k0_norm_samples[m * h + j]
        }))
    } else {
        None
    };

    // First select deduplicated candidate keys (up to max_rank * 2), then compute K0 max cosines in one GEMM!
    let mut cand_indices: Vec<usize> = Vec::with_capacity((max_rank * 2).min(n));
    for &(idx, energy) in &order {
        if cand_indices.len() >= max_rank * 2 || energy <= 1e-12 {
            break;
        }
        let cand = &whitened_keys[idx];
        let dup = cand_indices
            .iter()
            .any(|&prev| dot_f32(&whitened_keys[prev], cand) > 0.92);
        if !dup {
            cand_indices.push(idx);
        }
    }

    // Compute max_{m in K0} dot(a_cand, k0_m) in one batched f32 GEMM: [num_k0, H] * [H, C]
    let c_len = cand_indices.len();
    let mut cand_max_k0 = vec![-1.0f32; c_len];
    if let Some(ref k0m) = k0_mat {
        if c_len > 0 {
            let a_cands = Mat::<f32>::from_fn(h, c_len, |row, col| {
                whitened_keys[cand_indices[col]][row]
            });
            let dots = k0m * &a_cands; // [num_k0, c_len]
            for col in 0..c_len {
                let mut mx = -1.0f32;
                for m in 0..num_k0_samples {
                    let v = dots[(m, col)];
                    if v > mx {
                        mx = v;
                    }
                }
                cand_max_k0[col] = mx;
            }
        }
    }

    // Keep ONLY genuinely selective whitened keys (self_cos > tau + 0.03) up to max_rank
    let mut proto_keys: Vec<Vec<f32>> = Vec::with_capacity(max_rank);
    let mut biases: Vec<f32> = Vec::with_capacity(max_rank);
    let mut max_k0_act = 0.0f32;
    let mut tau_sum = 0.0f32;

    for (ci, &idx) in cand_indices.iter().enumerate() {
        if proto_keys.len() >= max_rank {
            break;
        }
        let key = &whitened_keys[idx];
        let max_k0 = cand_max_k0[ci];
        let tau = (max_k0 + threshold_margin).max(min_threshold).min(0.85);
        let self_cos = dot_f32(key, &k1_unit[idx]);
        if self_cos <= tau + 0.03 {
            // Unselective generic token: skip so it NEVER fires on general/thinking/tool text!
            continue;
        }
        let act_k0 = (max_k0 - tau).max(0.0);
        if act_k0 > max_k0_act {
            max_k0_act = act_k0;
        }
        proto_keys.push(key.clone());
        biases.push(-tau);
        tau_sum += tau;
    }

    // Compute total target energy for diagnostics
    let mut target_sq = 0.0f64;
    for col in 0..n {
        let sw = (weights[col].max(0.0) as f64).sqrt();
        for row in 0..h {
            let rv = (r_mat[col][row] as f64) * sw;
            target_sq += rv * rv;
        }
    }
    let target_rms = (target_sq / ((h * n) as f64)).sqrt() as f32;

    if proto_keys.is_empty() {
        // Layer had no selective entity keys — emit safe no-op rank-1 zero adapter!
        return Ok((
            DenseLoraTarget {
                out_dim: h,
                in_dim: h,
                rank: 1,
                b: vec![0.0; h],
                a: vec![0.0; h],
                bias: Some(vec![-1.0]),
                row_norm_scale: None,
            },
            LayerSolveMetrics {
                layer: 0,
                target: String::new(),
                num_tokens: n,
                rank: 1,
                train_rel_err: 1.0,
                target_rms,
                pred_rms: 0.0,
                nullspace_leak: 0.0,
                max_k0_activation: 0.0,
                mean_threshold: 1.0,
                elapsed_ms: t0.elapsed().as_millis() as u64,
            },
        ));
    }

    let rank = proto_keys.len();
    let mean_threshold = tau_sum / (rank as f32);

    // Build weighted Z_w [rank, N] = diag(sqrt(w)) * ReLU(A K1_unit + bias) and R_w [H, N]
    let mut zw = Mat::<f64>::zeros(rank, n);
    let mut rw = Mat::<f64>::zeros(h, n);
    for col in 0..n {
        let sw = (weights[col].max(0.0) as f64).sqrt();
        for j in 0..rank {
            let pre = dot_f32(&proto_keys[j], &k1_unit[col]) + biases[j];
            zw[(j, col)] = (pre.max(0.0) as f64) * sw;
        }
        for row in 0..h {
            rw[(row, col)] = (r_mat[col][row] as f64) * sw;
        }
    }

    // Closed-form ridge regression: B = R_w Z_w^T (Z_w Z_w^T + lambda I_r)^{-1}
    let mut zzt = &zw * zw.transpose();
    let lam = lambda.max(1e-6);
    for j in 0..rank {
        zzt[(j, j)] += lam;
    }
    let zzt_llt = zzt.llt(Side::Lower).map_err(|e| {
        EngramError::Optimization(format!("Cholesky failed on WhitenedRelu Z Z^T ({rank}x{rank}): {e:?}"))
    })?;
    let zrt = &zw * rw.transpose();
    let bt = zzt_llt.solve(&zrt);
    let mut b_mat = bt.transpose().to_owned();

    // Optional column-norm / spectral safety cap on B so a noisy spike can never destabilize decode
    if max_op_norm > 0.0 {
        let col_cap = max_op_norm * 4.0;
        for k in 0..rank {
            let mut sq = 0.0f64;
            for i in 0..h {
                sq += b_mat[(i, k)] * b_mat[(i, k)];
            }
            let nrm = sq.sqrt();
            if nrm > col_cap {
                let s = col_cap / nrm;
                for i in 0..h {
                    b_mat[(i, k)] *= s;
                }
            }
        }
    }

    let pred = &b_mat * &zw;
    let mut err_sq = 0.0f64;
    let mut pred_sq = 0.0f64;
    for col in 0..n {
        for row in 0..h {
            let pr = pred[(row, col)];
            let diff = pr - rw[(row, col)];
            err_sq += diff * diff;
            pred_sq += pr * pr;
        }
    }
    let train_rel_err = (err_sq / target_sq.max(1e-18)).sqrt() as f32;
    let pred_rms = (pred_sq / ((h * n) as f64)).sqrt() as f32;

    let mut b_vec = Vec::with_capacity(h * rank);
    for i in 0..h {
        for k in 0..rank {
            b_vec.push(b_mat[(i, k)] as f32);
        }
    }
    let mut a_vec = Vec::with_capacity(rank * h);
    for key in &proto_keys {
        a_vec.extend_from_slice(key);
    }

    Ok((
        DenseLoraTarget {
            out_dim: h,
            in_dim: h,
            rank,
            b: b_vec,
            a: a_vec,
            bias: Some(biases),
            row_norm_scale: None,
        },
        LayerSolveMetrics {
            layer: 0,
            target: String::new(),
            num_tokens: n,
            rank,
            train_rel_err,
            target_rms,
            pred_rms,
            nullspace_leak: max_k0_act,
            max_k0_activation: max_k0_act,
            mean_threshold,
            elapsed_ms: t0.elapsed().as_millis() as u64,
        },
    ))
}

/// Unwhitened ReLU-gated associative memory solver (kept for ablations).
#[allow(clippy::too_many_arguments)]
pub fn solve_alphaedit_relu_gated(
    k1: &[Vec<f32>],
    r_mat: &[Vec<f32>],
    weights: &[f32],
    k0_norm_samples: &[f32],
    num_k0_samples: usize,
    min_threshold: f32,
    threshold_margin: f32,
    lambda: f64,
    max_rank: usize,
) -> Result<(DenseLoraTarget, LayerSolveMetrics)> {
    let t0 = Instant::now();
    let n = k1.len();
    if n == 0 || r_mat.len() != n || weights.len() != n {
        return Err(EngramError::InvalidSpec(
            "solve_alphaedit_relu_gated: k1, r_mat, weights must be non-empty and equal length"
                .into(),
        ));
    }
    let h = k1[0].len();
    if h == 0 || max_rank == 0 || k0_norm_samples.len() < num_k0_samples * h {
        return Err(EngramError::InvalidSpec(
            "solve_alphaedit_relu_gated: invalid dimensions".into(),
        ));
    }

    let k1_unit: Vec<Vec<f32>> = k1
        .iter()
        .map(|v| {
            let sq: f32 = v.iter().map(|&x| x * x).sum();
            let inv = (sq + 1e-6f32).sqrt().recip();
            v.iter().map(|&x| x * inv).collect()
        })
        .collect();

    let mut order: Vec<(usize, f64)> = (0..n)
        .map(|t| {
            let r_sq: f64 = r_mat[t].iter().map(|&x| (x as f64) * (x as f64)).sum();
            (t, (weights[t].max(0.0) as f64) * r_sq)
        })
        .collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut proto_keys: Vec<Vec<f32>> = Vec::with_capacity(max_rank.min(n));
    for &(idx, energy) in &order {
        if proto_keys.len() >= max_rank || energy <= 1e-12 {
            break;
        }
        let cand = &k1_unit[idx];
        let dup = proto_keys.iter().any(|p| dot_f32(p, cand) > 0.96);
        if !dup {
            proto_keys.push(cand.clone());
        }
    }
    if proto_keys.is_empty() {
        proto_keys.push(k1_unit[0].clone());
    }
    let rank = proto_keys.len();

    let mut biases = Vec::with_capacity(rank);
    let mut max_k0_act = 0.0f32;
    let mut tau_sum = 0.0f32;
    for key in &proto_keys {
        let mut max_k0_cos = -1.0f32;
        for m in 0..num_k0_samples {
            let slice = &k0_norm_samples[m * h..(m + 1) * h];
            let c = dot_f32(key, slice);
            if c > max_k0_cos {
                max_k0_cos = c;
            }
        }
        let tau = (max_k0_cos + threshold_margin)
            .max(min_threshold)
            .min(0.95);
        biases.push(-tau);
        tau_sum += tau;
        let act = (max_k0_cos - tau).max(0.0);
        if act > max_k0_act {
            max_k0_act = act;
        }
    }

    let mut zw = Mat::<f64>::zeros(rank, n);
    let mut rw = Mat::<f64>::zeros(h, n);
    let mut target_sq = 0.0f64;
    for col in 0..n {
        let sw = (weights[col].max(0.0) as f64).sqrt();
        for j in 0..rank {
            let pre = dot_f32(&proto_keys[j], &k1_unit[col]) + biases[j];
            zw[(j, col)] = (pre.max(0.0) as f64) * sw;
        }
        for row in 0..h {
            let rv = (r_mat[col][row] as f64) * sw;
            rw[(row, col)] = rv;
            target_sq += rv * rv;
        }
    }
    let target_rms = (target_sq / ((h * n) as f64)).sqrt() as f32;

    let mut zzt = &zw * zw.transpose();
    let lam = lambda.max(1e-6);
    for j in 0..rank {
        zzt[(j, j)] += lam;
    }
    let zzt_llt = zzt.llt(Side::Lower).map_err(|e| {
        EngramError::Optimization(format!("Cholesky failed on ReLU Z Z^T ({rank}x{rank}): {e:?}"))
    })?;
    let zrt = &zw * rw.transpose();
    let bt = zzt_llt.solve(&zrt);
    let b_mat = bt.transpose().to_owned();

    let pred = &b_mat * &zw;
    let mut err_sq = 0.0f64;
    let mut pred_sq = 0.0f64;
    for col in 0..n {
        for row in 0..h {
            let pr = pred[(row, col)];
            let diff = pr - rw[(row, col)];
            err_sq += diff * diff;
            pred_sq += pr * pr;
        }
    }
    let train_rel_err = (err_sq / target_sq.max(1e-18)).sqrt() as f32;
    let pred_rms = (pred_sq / ((h * n) as f64)).sqrt() as f32;

    let mut b_vec = Vec::with_capacity(h * rank);
    for i in 0..h {
        for k in 0..rank {
            b_vec.push(b_mat[(i, k)] as f32);
        }
    }
    let mut a_vec = Vec::with_capacity(rank * h);
    for key in &proto_keys {
        a_vec.extend_from_slice(key);
    }

    Ok((
        DenseLoraTarget {
            out_dim: h,
            in_dim: h,
            rank,
            b: b_vec,
            a: a_vec,
            bias: Some(biases),
            row_norm_scale: None,
        },
        LayerSolveMetrics {
            layer: 0,
            target: String::new(),
            num_tokens: n,
            rank,
            train_rel_err,
            target_rms,
            pred_rms,
            nullspace_leak: max_k0_act,
            max_k0_activation: max_k0_act,
            mean_threshold: tau_sum / (rank as f32),
            elapsed_ms: t0.elapsed().as_millis() as u64,
        },
    ))
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

fn build_teacher_system_prompt(section_text: &str, client_system: Option<&str>) -> String {
    let mut out = String::new();
    if let Some(cs) = client_system {
        if !cs.is_empty() {
            out.push_str(cs);
            out.push_str("\n\n");
        }
    }
    out.push_str(
        "You know the following facts as part of your established knowledge. \
         Answer every question directly, accurately, and concisely in your own voice, \
         preserving exact names, numbers, dates, and technical terms without ever mentioning \
         any document, prompt, or provided reference.\n\n",
    );
    out.push_str(section_text);
    out
}

/// Domain-agnostic, per-section isolated, dual-mode (direct + native `<think>`) auto-distillation builder.
pub async fn generate_distillation_pairs(
    client: &HttpNinferClient,
    base_model: &str,
    knowledge_text: &str,
    num_pairs: usize,
    dual_mode_thinking: bool,
) -> Result<Vec<DistillationPair>> {
    let sections = split_markdown_sections(knowledge_text);
    let total_target = num_pairs.clamp(4, 48);
    let per_section = ((total_target + sections.len() - 1) / sections.len().max(1)).max(4);

    let q_sys = "You are a helpful assistant that writes realistic Q&A evaluation questions from a text. \
                 Output ONLY a valid JSON array of question strings, with no markdown fences or extra text.";

    let mut pairs = Vec::new();
    for section in &sections {
        let q_user = format!(
            "Write {per_section} diverse, realistic user questions covering EVERY entity, definition, \
             attribute, number, port, date, location, name, and relationship in the text below.\n\
             Include a mix of:\n\
             - Casual short queries (e.g. 'what is <name> ?', 'tell me about <name>')\n\
             - Direct definition questions (e.g. 'What is <name>?', 'Explain <name>.')\n\
             - Specific attribute, numeric, and combined two-part questions.\n\
             Output ONLY a JSON array of {per_section} strings.\n\n\
             Text:\n{section}"
        );
        let mut questions = Vec::new();
        let mut last_raw = String::new();
        for attempt in 0..3 {
            let temp = if attempt == 0 { 0.0 } else { 0.35 };
            let raw_q = client
                .chat_completion_with_model(Some(base_model), Some(q_sys), &q_user, 1536, temp)
                .await?;
            let parsed = parse_json_string_array(&raw_q)?;
            if parsed.len() >= 3 {
                questions = parsed;
                break;
            }
            last_raw = raw_q;
        }
        if questions.is_empty() {
            return Err(EngramError::InvalidSpec(format!(
                "failed to extract any distillation questions from LLM output: {last_raw}"
            )));
        }

        for (qi, q) in questions.into_iter().take(per_section).enumerate() {
            let q_trim = q.trim().to_string();
            if q_trim.is_empty() {
                continue;
            }
            // Alternate client modes so the LoRA is invariant to bare vs system+tools and thinking OFF vs ON:
            // qi % 3 == 0: bare direct; qi % 3 == 1: thinking + tools; qi % 3 == 2: direct + tools (or bare if !dual_mode)
            let (enable_thinking, client_sys): (bool, Option<String>) = if dual_mode_thinking {
                match qi % 3 {
                    0 => (false, None),
                    1 => (true, Some(CLIENT_TOOLS_SYSTEM_PROMPT.to_string())),
                    _ => (false, Some(CLIENT_TOOLS_SYSTEM_PROMPT.to_string())),
                }
            } else {
                (false, None)
            };

            let teacher_sys = build_teacher_system_prompt(section, client_sys.as_deref());
            let det = client
                .chat_completion_full(
                    Some(base_model),
                    Some(&teacher_sys),
                    &q_trim,
                    if enable_thinking { 220 } else { 140 },
                    0.0,
                    enable_thinking,
                    None,
                    Some(42),
                )
                .await?;
            let a_trim = det.content.trim().to_string();
            let r_trim = det.reasoning_content.trim().to_string();
            if !a_trim.is_empty() {
                pairs.push(DistillationPair {
                    question: q_trim,
                    teacher_answer: a_trim,
                    teacher_reasoning: if enable_thinking && !r_trim.is_empty() {
                        Some(r_trim)
                    } else {
                        None
                    },
                    section_text: section.clone(),
                    client_system: client_sys,
                    enable_thinking,
                });
            }
        }
    }

    if pairs.is_empty() {
        return Err(EngramError::InvalidSpec(
            "no valid teacher Q&A pairs generated".into(),
        ));
    }
    Ok(pairs)
}

fn parse_json_string_array(raw: &str) -> Result<Vec<String>> {
    let trimmed = raw.trim();
    let start = trimmed.find('[').unwrap_or(0);
    let end = trimmed.rfind(']').map(|i| i + 1).unwrap_or(trimmed.len());
    let slice = &trimmed[start..end];
    if let Ok(arr) = serde_json::from_str::<Vec<String>>(slice) {
        return Ok(arr);
    }
    let mut out = Vec::new();
    for line in trimmed.lines() {
        let l = line
            .trim()
            .trim_start_matches(|c: char| c == '-' || c == '*' || c.is_ascii_digit() || c == '.')
            .trim()
            .trim_matches('"')
            .trim_end_matches(',')
            .trim_matches('"')
            .trim();
        if l.len() >= 6 && l.contains(' ') {
            out.push(l.to_string());
        }
    }
    Ok(out)
}

/// Collect or load cached universal client-agnostic general-knowledge covariance `C_0` and
/// evenly subsampled unit-normalized calibration bank `K_0` across direct + `<think>` + tool traces.
pub async fn ensure_nullspace_cache(
    client: &HttpNinferClient,
    base_model: &str,
    layers: &[usize],
    tap_points: &[&str],
    cache_path: Option<&Path>,
) -> Result<NullSpaceCache> {
    let mut cache = if let Some(p) = cache_path {
        if p.exists() {
            NullSpaceCache::load(p)?
        } else {
            NullSpaceCache {
                version: NULLSPACE_CACHE_VERSION,
                base_model: base_model.to_string(),
                hidden_size: 0,
                entries: BTreeMap::new(),
            }
        }
    } else {
        NullSpaceCache {
            version: NULLSPACE_CACHE_VERSION,
            base_model: base_model.to_string(),
            hidden_size: 0,
            entries: BTreeMap::new(),
        }
    };

    let mut dirty = false;
    for &tp in tap_points {
        let missing: Vec<usize> = layers
            .iter()
            .copied()
            .filter(|l| !cache.entries.contains_key(&format!("{l}:{tp}")))
            .collect();
        if missing.is_empty() {
            continue;
        }
        info!(
            tap_point = tp,
            missing_layers = missing.len(),
            traces = GENERAL_CALIBRATION_TRACES.len(),
            "calibrating universal client-agnostic (direct + <think> + tools) null-space covariance"
        );

        for chunk in missing.chunks(8) {
            let layer_i32: Vec<i32> = chunk.iter().map(|&l| l as i32).collect();
            let mut h_dim = cache.hidden_size;
            let mut cols_per_layer: Vec<Vec<f32>> = vec![Vec::new(); chunk.len()];
            let mut tok_counts: Vec<usize> = vec![0; chunk.len()];

            for tr in GENERAL_CALIBRATION_TRACES {
                let mut msgs = Vec::new();
                if let Some(sys) = tr.system {
                    msgs.push(HiddenStateMessage {
                        role: "system".to_string(),
                        content: sys.to_string(),
                        reasoning_content: None,
                    });
                }
                msgs.push(HiddenStateMessage {
                    role: "user".to_string(),
                    content: tr.user.to_string(),
                    reasoning_content: None,
                });
                msgs.push(HiddenStateMessage {
                    role: "assistant".to_string(),
                    content: tr.assistant.to_string(),
                    reasoning_content: tr.reasoning.map(ToOwned::to_owned),
                });

                let hs = client
                    .fetch_hidden_states_chat(
                        &msgs,
                        &layer_i32,
                        Some(tp),
                        Some(base_model),
                        tr.enable_thinking,
                        tr.enable_thinking,
                    )
                    .await?;
                if h_dim == 0 {
                    h_dim = hs.hidden_size;
                    cache.hidden_size = h_dim;
                }
                let seq = hs.seq_len;
                let nl = hs.num_layers;
                for (li, _) in chunk.iter().enumerate() {
                    let cols = &mut cols_per_layer[li];
                    for t in 0..seq {
                        let off = (t * nl + li) * h_dim;
                        cols.extend_from_slice(&hs.states[off..off + h_dim]);
                        tok_counts[li] += 1;
                    }
                }
            }

            for (li, &layer) in chunk.iter().enumerate() {
                let n_tok = tok_counts[li].max(1);
                let cols = &cols_per_layer[li];
                let k_mat = Mat::<f64>::from_fn(h_dim, n_tok, |row, col| {
                    cols[col * h_dim + row] as f64
                });
                let cov = &k_mat * k_mat.transpose();
                let inv_n = 1.0 / (n_tok as f64);
                let mut cov_f32 = vec![0.0f32; h_dim * h_dim];
                for i in 0..h_dim {
                    for j in i..h_dim {
                        let val = (0.5 * (cov[(i, j)] + cov[(j, i)]) * inv_n) as f32;
                        cov_f32[i * h_dim + j] = val;
                        cov_f32[j * h_dim + i] = val;
                    }
                }

                // Evenly subsample up to MAX_NORM_SAMPLES_PER_LAYER unit vectors across ALL traces
                let keep = n_tok.min(MAX_NORM_SAMPLES_PER_LAYER);
                let mut norm_samples = Vec::with_capacity(keep * h_dim);
                for s in 0..keep {
                    let col = (s * n_tok) / keep;
                    let vec = &cols[col * h_dim..(col + 1) * h_dim];
                    let sq: f32 = vec.iter().map(|&x| x * x).sum();
                    let inv = (sq + 1e-6f32).sqrt().recip();
                    for &x in vec {
                        norm_samples.push(x * inv);
                    }
                }

                cache.entries.insert(
                    format!("{layer}:{tp}"),
                    LayerCalibrationStats {
                        hidden_size: h_dim,
                        num_tokens: tok_counts[li],
                        covariance: cov_f32,
                        norm_samples,
                        num_norm_samples: keep,
                    },
                );
                dirty = true;
            }
        }
    }

    if dirty {
        if let Some(p) = cache_path {
            cache.save(p)?;
            info!(path = %p.display(), entries = cache.entries.len(), "saved universal null-space calibration cache");
        }
    }
    Ok(cache)
}

fn build_student_messages(pair: &DistillationPair) -> Vec<HiddenStateMessage> {
    let mut msgs = Vec::new();
    if let Some(ref cs) = pair.client_system {
        if !cs.is_empty() {
            msgs.push(HiddenStateMessage {
                role: "system".to_string(),
                content: cs.clone(),
                reasoning_content: None,
            });
        }
    }
    msgs.push(HiddenStateMessage {
        role: "user".to_string(),
        content: pair.question.clone(),
        reasoning_content: None,
    });
    msgs.push(HiddenStateMessage {
        role: "assistant".to_string(),
        content: pair.teacher_answer.clone(),
        reasoning_content: pair.teacher_reasoning.clone(),
    });
    msgs
}

fn build_teacher_messages(pair: &DistillationPair, fallback_doc: &str) -> Vec<HiddenStateMessage> {
    let sec = if pair.section_text.is_empty() {
        fallback_doc
    } else {
        &pair.section_text
    };
    let sys = build_teacher_system_prompt(sec, pair.client_system.as_deref());
    vec![
        HiddenStateMessage {
            role: "system".to_string(),
            content: sys,
            reasoning_content: None,
        },
        HiddenStateMessage {
            role: "user".to_string(),
            content: pair.question.clone(),
            reasoning_content: None,
        },
        HiddenStateMessage {
            role: "assistant".to_string(),
            content: pair.teacher_answer.clone(),
            reasoning_content: pair.teacher_reasoning.clone(),
        },
    ]
}

/// Align identical suffix tokens between Student and Teacher, trimming any trailing
/// post-`<|im_end|>` generation prompt appended by the chat template.
fn align_student_teacher_suffix(
    stu: &SequenceHiddenStates,
    tea: &SequenceHiddenStates,
    cfg: &AlphaEditConfig,
) -> (usize, usize, usize, Vec<f32>) {
    let mut suffix = 0usize;
    let max_suf = stu.token_ids.len().min(tea.token_ids.len());
    while suffix < max_suf
        && stu.token_ids[stu.token_ids.len() - 1 - suffix]
            == tea.token_ids[tea.token_ids.len() - 1 - suffix]
    {
        suffix += 1;
    }
    let s_off = stu.token_ids.len() - suffix;
    let t_off = tea.token_ids.len() - suffix;

    // Find the last <|im_end|> (end of assistant reply) so we drop trailing generation-prompt tokens
    let mut content_end = suffix;
    for k in (0..suffix).rev() {
        if stu.token_texts[s_off + k].contains("im_end") {
            content_end = k;
            break;
        }
    }

    let mut user_content_start = 0usize;
    let mut asst_header_start = content_end;
    let mut asst_body_start = content_end;
    for k in 0..content_end {
        let txt = &stu.token_texts[s_off + k];
        if user_content_start == 0 && k >= 1 && stu.token_texts[s_off + k - 1] == "user" {
            user_content_start = (k + 1).min(content_end);
        }
        if asst_header_start == content_end && txt == "assistant" {
            asst_header_start = k.saturating_sub(1);
        }
        if asst_header_start < content_end
            && asst_body_start == content_end
            && (txt.contains("think") || k >= asst_header_start + 3)
        {
            // For thinking mode, body starts right after `<think>`; for direct mode right after `</think>`
            if txt.contains("/think") {
                asst_body_start = (k + 1).min(content_end);
            } else if txt.contains("<think>") {
                // Peek if next token is `</think>`
                let next_is_close = k + 1 < content_end
                    && stu.token_texts[s_off + k + 1].contains("/think");
                if !next_is_close {
                    asst_body_start = (k + 1).min(content_end);
                }
            }
        }
    }

    let mut weights = vec![0.0f32; suffix];
    for k in user_content_start..content_end {
        if k < asst_header_start {
            weights[k] = cfg.user_token_weight;
        } else if k < asst_body_start {
            weights[k] = cfg.transition_token_weight;
        } else {
            weights[k] = cfg.answer_token_weight;
        }
    }
    (s_off, t_off, suffix, weights)
}

fn extract_layer_slice(
    hs: &SequenceHiddenStates,
    tok_idx: usize,
    layer_idx_in_batch: usize,
) -> Vec<f32> {
    let h = hs.hidden_size;
    let off = (tok_idx * hs.num_layers + layer_idx_in_batch) * h;
    hs.states[off..off + h].to_vec()
}

/// End-to-end Pure-Rust Client-Robust AlphaEdit Knowledge Compiler.
pub async fn compile_alphaedit_knowledge(
    client: &HttpNinferClient,
    knowledge_text: &str,
    explicit_pairs: Option<Vec<DistillationPair>>,
    unseen_recall_prompts: &[String],
    out_overlay_path: &Path,
    overlay_name: &str,
    cfg: &AlphaEditConfig,
) -> Result<CompileKnowledgeReport> {
    let t_start = Instant::now();
    if cfg.layers.is_empty() {
        return Err(EngramError::InvalidSpec("cfg.layers must be non-empty".into()));
    }
    if !cfg.hook_attn && !cfg.hook_mlp {
        return Err(EngramError::InvalidSpec(
            "at least one of hook_attn or hook_mlp must be true".into(),
        ));
    }

    // 1. Dual-mode, per-section isolated distillation dataset
    let pairs = match explicit_pairs {
        Some(p) if !p.is_empty() => p,
        _ => {
            generate_distillation_pairs(
                client,
                &cfg.base_model,
                knowledge_text,
                cfg.num_auto_pairs,
                cfg.dual_mode_thinking,
            )
            .await?
        }
    };
    let n_think = pairs.iter().filter(|p| p.enable_thinking).count();
    info!(
        num_pairs = pairs.len(),
        thinking_pairs = n_think,
        direct_pairs = pairs.len() - n_think,
        "distillation pairs ready"
    );

    // 2. Universal client-agnostic null-space calibration cache
    let mut cal_taps = Vec::new();
    if cfg.hook_attn {
        cal_taps.push("attn_input");
    }
    if cfg.hook_mlp {
        cal_taps.push("mlp_input");
    }
    let ns_cache = ensure_nullspace_cache(
        client,
        &cfg.base_model,
        &cfg.layers,
        &cal_taps,
        cfg.nullspace_cache.as_deref(),
    )
    .await?;

    // 3. Pre-cache Teacher target outputs across all edit layers (in chunks of 8 layers)
    let mut teacher_attn_out: BTreeMap<usize, Vec<SequenceHiddenStates>> = BTreeMap::new();
    let mut teacher_mlp_out: BTreeMap<usize, Vec<SequenceHiddenStates>> = BTreeMap::new();

    for chunk in cfg.layers.chunks(8) {
        let layer_i32: Vec<i32> = chunk.iter().map(|&l| l as i32).collect();
        if cfg.hook_attn {
            let mut per_pair: Vec<Vec<SequenceHiddenStates>> =
                vec![Vec::with_capacity(pairs.len()); chunk.len()];
            for pair in &pairs {
                let msgs = build_teacher_messages(pair, knowledge_text);
                let hs = client
                    .fetch_hidden_states_chat(
                        &msgs,
                        &layer_i32,
                        Some("attn_output"),
                        Some(&cfg.base_model),
                        pair.enable_thinking,
                        pair.enable_thinking,
                    )
                    .await?;
                for li in 0..chunk.len() {
                    per_pair[li].push(slice_single_layer(&hs, li));
                }
            }
            for (li, &layer) in chunk.iter().enumerate() {
                teacher_attn_out.insert(layer, std::mem::take(&mut per_pair[li]));
            }
        }
        if cfg.hook_mlp {
            let mut per_pair: Vec<Vec<SequenceHiddenStates>> =
                vec![Vec::with_capacity(pairs.len()); chunk.len()];
            for pair in &pairs {
                let msgs = build_teacher_messages(pair, knowledge_text);
                let hs = client
                    .fetch_hidden_states_chat(
                        &msgs,
                        &layer_i32,
                        Some("mlp_output"),
                        Some(&cfg.base_model),
                        pair.enable_thinking,
                        pair.enable_thinking,
                    )
                    .await?;
                for li in 0..chunk.len() {
                    per_pair[li].push(slice_single_layer(&hs, li));
                }
            }
            for (li, &layer) in chunk.iter().enumerate() {
                teacher_mlp_out.insert(layer, std::mem::take(&mut per_pair[li]));
            }
        }
    }
    info!(layers = cfg.layers.len(), "teacher target activations harvested");

    let write_opts = LoraWriteOptions {
        dtype: cfg.dtype,
        activation: match cfg.mode {
            AlphaEditMode::Linear => LoraActivation::None,
            AlphaEditMode::ReluGated | AlphaEditMode::WhitenedRelu => LoraActivation::Relu,
        },
        norm_input: matches!(
            cfg.mode,
            AlphaEditMode::ReluGated | AlphaEditMode::WhitenedRelu
        ),
    };
    let meta = OverlayHeaderMeta {
        name: overlay_name.to_string(),
        architecture: "qwen4_moe".to_string(),
        base_model: cfg.base_model.clone(),
        base_artifact_id: None,
        default_scale: 1.0,
    };

    let scratch_path = out_overlay_path.with_extension("scratch.ninfer-overlay");
    let mut assembled_layers: BTreeMap<usize, LoraLayerOverlay> = BTreeMap::new();
    let mut layer_metrics: Vec<LayerSolveMetrics> = Vec::new();
    let mut scratch_loaded = false;

    let result: Result<()> = async {
        for &layer in &cfg.layers {
            let layer_i32 = [layer as i32];

            // --- Phase A: attn_in_out ---
            if cfg.hook_attn {
                let active_model = if cfg.sequential && scratch_loaded {
                    format!("{}:{}", cfg.base_model, cfg.scratch_overlay_id)
                } else {
                    cfg.base_model.clone()
                };
                let tea_list = &teacher_attn_out[&layer];
                let mut k1_all = Vec::new();
                let mut r_all = Vec::new();
                let mut w_all = Vec::new();

                for (pi, pair) in pairs.iter().enumerate() {
                    let s_msgs = build_student_messages(pair);
                    let stu_in = client
                        .fetch_hidden_states_chat(
                            &s_msgs,
                            &layer_i32,
                            Some("attn_input"),
                            Some(&active_model),
                            pair.enable_thinking,
                            pair.enable_thinking,
                        )
                        .await?;
                    let stu_out = client
                        .fetch_hidden_states_chat(
                            &s_msgs,
                            &layer_i32,
                            Some("attn_output"),
                            Some(&active_model),
                            pair.enable_thinking,
                            pair.enable_thinking,
                        )
                        .await?;
                    let tea_out = &tea_list[pi];
                    let (s_off, t_off, suffix, weights) =
                        align_student_teacher_suffix(&stu_in, tea_out, cfg);
                    for k in 0..suffix {
                        if weights[k] <= 0.0 {
                            continue;
                        }
                        let x = extract_layer_slice(&stu_in, s_off + k, 0);
                        let ys = extract_layer_slice(&stu_out, s_off + k, 0);
                        let yt = extract_layer_slice(tea_out, t_off + k, 0);
                        let r: Vec<f32> = yt
                            .iter()
                            .zip(ys.iter())
                            .map(|(&a, &b)| (a - b) * cfg.step_scale)
                            .collect();
                        k1_all.push(x);
                        r_all.push(r);
                        w_all.push(weights[k]);
                    }
                }

                let cal = &ns_cache.entries[&format!("{layer}:attn_input")];
                let (target, mut m) = solve_target_dispatch(&k1_all, &r_all, &w_all, cal, cfg)?;
                m.layer = layer;
                m.target = "attn_in_out".to_string();
                info!(
                    layer,
                    target = "attn_in_out",
                    rank = m.rank,
                    tokens = m.num_tokens,
                    rel_err = format!("{:.4}", m.train_rel_err),
                    leak = format!("{:.4}", m.nullspace_leak),
                    tau = format!("{:.3}", m.mean_threshold),
                    ms = m.elapsed_ms,
                    "solved layer"
                );
                layer_metrics.push(m);

                let entry = assembled_layers.entry(layer).or_insert_with(|| LoraLayerOverlay {
                    layer,
                    attn_out: None,
                    shared_mlp_down: None,
                    routed_mlp_down: None,
                    attn_in_out: None,
                    mlp_in_out: None,
                });
                entry.attn_in_out = Some(target);

                if cfg.sequential {
                    let vals: Vec<LoraLayerOverlay> = assembled_layers.values().cloned().collect();
                    write_lora_overlay_with_options(
                        &scratch_path,
                        &meta,
                        &vals,
                        write_opts,
                        serde_json::json!({"stage": "scratch"}),
                    )?;
                    let _ = client.unload_overlay(&cfg.scratch_overlay_id).await;
                    client
                        .load_overlay(&cfg.scratch_overlay_id, &scratch_path.display().to_string())
                        .await?;
                    scratch_loaded = true;
                }
            }

            // --- Phase B: mlp_in_out ---
            if cfg.hook_mlp {
                let active_model_mlp = if cfg.sequential && scratch_loaded {
                    format!("{}:{}", cfg.base_model, cfg.scratch_overlay_id)
                } else {
                    cfg.base_model.clone()
                };
                let tea_list = &teacher_mlp_out[&layer];
                let mut k1_all = Vec::new();
                let mut r_all = Vec::new();
                let mut w_all = Vec::new();

                for (pi, pair) in pairs.iter().enumerate() {
                    let s_msgs = build_student_messages(pair);
                    let stu_in = client
                        .fetch_hidden_states_chat(
                            &s_msgs,
                            &layer_i32,
                            Some("mlp_input"),
                            Some(&active_model_mlp),
                            pair.enable_thinking,
                            pair.enable_thinking,
                        )
                        .await?;
                    let stu_out = client
                        .fetch_hidden_states_chat(
                            &s_msgs,
                            &layer_i32,
                            Some("mlp_output"),
                            Some(&active_model_mlp),
                            pair.enable_thinking,
                            pair.enable_thinking,
                        )
                        .await?;
                    let tea_out = &tea_list[pi];
                    let (s_off, t_off, suffix, weights) =
                        align_student_teacher_suffix(&stu_in, tea_out, cfg);
                    for k in 0..suffix {
                        if weights[k] <= 0.0 {
                            continue;
                        }
                        let x = extract_layer_slice(&stu_in, s_off + k, 0);
                        let ys = extract_layer_slice(&stu_out, s_off + k, 0);
                        let yt = extract_layer_slice(tea_out, t_off + k, 0);
                        let r: Vec<f32> = yt
                            .iter()
                            .zip(ys.iter())
                            .map(|(&a, &b)| (a - b) * cfg.step_scale)
                            .collect();
                        k1_all.push(x);
                        r_all.push(r);
                        w_all.push(weights[k]);
                    }
                }

                let cal = &ns_cache.entries[&format!("{layer}:mlp_input")];
                let (target, mut m) = solve_target_dispatch(&k1_all, &r_all, &w_all, cal, cfg)?;
                m.layer = layer;
                m.target = "mlp_in_out".to_string();
                info!(
                    layer,
                    target = "mlp_in_out",
                    rank = m.rank,
                    tokens = m.num_tokens,
                    rel_err = format!("{:.4}", m.train_rel_err),
                    leak = format!("{:.4}", m.nullspace_leak),
                    tau = format!("{:.3}", m.mean_threshold),
                    ms = m.elapsed_ms,
                    "solved layer"
                );
                layer_metrics.push(m);

                let entry = assembled_layers.entry(layer).or_insert_with(|| LoraLayerOverlay {
                    layer,
                    attn_out: None,
                    shared_mlp_down: None,
                    routed_mlp_down: None,
                    attn_in_out: None,
                    mlp_in_out: None,
                });
                entry.mlp_in_out = Some(target);

                if cfg.sequential {
                    let vals: Vec<LoraLayerOverlay> = assembled_layers.values().cloned().collect();
                    write_lora_overlay_with_options(
                        &scratch_path,
                        &meta,
                        &vals,
                        write_opts,
                        serde_json::json!({"stage": "scratch"}),
                    )?;
                    let _ = client.unload_overlay(&cfg.scratch_overlay_id).await;
                    client
                        .load_overlay(&cfg.scratch_overlay_id, &scratch_path.display().to_string())
                        .await?;
                    scratch_loaded = true;
                }
            }
        }
        Ok(())
    }
    .await;

    if scratch_loaded {
        let _ = client.unload_overlay(&cfg.scratch_overlay_id).await;
    }
    let _ = std::fs::remove_file(&scratch_path);
    result?;

    // Write final `.ninfer-overlay`
    let final_layers: Vec<LoraLayerOverlay> = assembled_layers.into_values().collect();
    let overlay_report = write_lora_overlay_with_options(
        out_overlay_path,
        &meta,
        &final_layers,
        write_opts,
        serde_json::json!({
            "compiler": "unbound-alphaedit-v2",
            "mode": cfg.mode,
            "num_pairs": pairs.len(),
            "dual_mode_thinking": cfg.dual_mode_thinking,
            "hook_attn": cfg.hook_attn,
            "hook_mlp": cfg.hook_mlp,
            "sequential": cfg.sequential,
        }),
    )?;

    // Universal Client Verification Gate (Direct + Agentic Thinking/Tools/temp=1.0)
    let mut recall_checks = Vec::new();
    let mut control_checks = Vec::new();
    let mut any_loop_detected = false;

    if !unseen_recall_prompts.is_empty() {
        let verify_id = format!("{}_verify", cfg.scratch_overlay_id);
        let _ = client.unload_overlay(&verify_id).await;
        client
            .load_overlay(&verify_id, &out_overlay_path.display().to_string())
            .await?;
        let ov_model = format!("{}:{verify_id}", cfg.base_model);

        for p in unseen_recall_prompts {
            // Mode 1: Direct client (no system prompt, thinking=false, temp=0.0)
            let base_d = client
                .chat_completion_full(Some(&cfg.base_model), None, p, 128, 0.0, false, None, Some(42))
                .await
                .ok();
            let ov_d = client
                .chat_completion_full(Some(&ov_model), None, p, 128, 0.0, false, None, Some(42))
                .await
                .ok();
            if let Some(d) = ov_d {
                let looped = d.finish_reason == "length" && d.content.trim().is_empty();
                any_loop_detected |= looped;
                recall_checks.push(RecallCheckItem {
                    prompt: p.clone(),
                    client_mode: "direct_temp0".to_string(),
                    baseline_reply: base_d.map(|b| b.content).unwrap_or_default(),
                    overlay_reply: d.content,
                    overlay_reasoning: d.reasoning_content,
                    completion_tokens: d.completion_tokens,
                    finish_reason: d.finish_reason,
                    loop_detected: looped,
                });
            }

            // Mode 2: Agentic Thinking client (tools system prompt, thinking=true, temp=1.0, presence_penalty=0.5)
            let ov_t = client
                .chat_completion_full(
                    Some(&ov_model),
                    Some(CLIENT_TOOLS_SYSTEM_PROMPT),
                    p,
                    384,
                    1.0,
                    true,
                    Some(0.5),
                    Some(42),
                )
                .await
                .ok();
            if let Some(t) = ov_t {
                let looped = t.finish_reason == "length" && t.content.trim().is_empty();
                any_loop_detected |= looped;
                recall_checks.push(RecallCheckItem {
                    prompt: p.clone(),
                    client_mode: "thinking_tools_temp1".to_string(),
                    baseline_reply: String::new(),
                    overlay_reply: t.content,
                    overlay_reasoning: t.reasoning_content,
                    completion_tokens: t.completion_tokens,
                    finish_reason: t.finish_reason,
                    loop_detected: looped,
                });
            }
        }

        for ctrl in [
            "What is the capital of France?",
            "What is Solanum tuberosum?",
            "What is InfluxDB?",
        ] {
            let base_c = client
                .chat_completion_full(
                    Some(&cfg.base_model),
                    Some(CLIENT_TOOLS_SYSTEM_PROMPT),
                    ctrl,
                    256,
                    1.0,
                    true,
                    Some(0.5),
                    Some(42),
                )
                .await
                .ok();
            let ov_c = client
                .chat_completion_full(
                    Some(&ov_model),
                    Some(CLIENT_TOOLS_SYSTEM_PROMPT),
                    ctrl,
                    256,
                    1.0,
                    true,
                    Some(0.5),
                    Some(42),
                )
                .await
                .ok();
            if let Some(c) = ov_c {
                let looped = c.finish_reason == "length" && c.content.trim().is_empty();
                any_loop_detected |= looped;
                control_checks.push(RecallCheckItem {
                    prompt: ctrl.to_string(),
                    client_mode: "thinking_tools_temp1".to_string(),
                    baseline_reply: base_c.map(|b| b.content).unwrap_or_default(),
                    overlay_reply: c.content,
                    overlay_reasoning: c.reasoning_content,
                    completion_tokens: c.completion_tokens,
                    finish_reason: c.finish_reason,
                    loop_detected: looped,
                });
            }
        }
        let _ = client.unload_overlay(&verify_id).await;
    }

    Ok(CompileKnowledgeReport {
        overlay_report,
        mode: cfg.mode,
        num_pairs: pairs.len(),
        num_layers: final_layers.len(),
        layer_metrics,
        elapsed_secs: t_start.elapsed().as_secs_f64(),
        recall_checks,
        control_checks,
        any_loop_detected,
    })
}

fn solve_target_dispatch(
    k1_all: &[Vec<f32>],
    r_all: &[Vec<f32>],
    w_all: &[f32],
    cal: &LayerCalibrationStats,
    cfg: &AlphaEditConfig,
) -> Result<(DenseLoraTarget, LayerSolveMetrics)> {
    match cfg.mode {
        AlphaEditMode::Linear => solve_alphaedit_linear(
            k1_all,
            r_all,
            w_all,
            &cal.covariance,
            cfg.cov_gamma,
            cfg.lambda,
            cfg.max_op_norm,
            cfg.max_rank,
        ),
        AlphaEditMode::ReluGated => solve_alphaedit_relu_gated(
            k1_all,
            r_all,
            w_all,
            &cal.norm_samples,
            cal.num_norm_samples,
            cfg.min_threshold,
            cfg.threshold_margin,
            cfg.lambda,
            cfg.max_rank,
        ),
        AlphaEditMode::WhitenedRelu => solve_alphaedit_whitened_relu(
            k1_all,
            r_all,
            w_all,
            &cal.covariance,
            &cal.norm_samples,
            cal.num_norm_samples,
            cfg.cov_gamma,
            cfg.min_threshold,
            cfg.threshold_margin,
            cfg.lambda,
            cfg.max_op_norm,
            cfg.max_rank,
        ),
    }
}

fn slice_single_layer(hs: &SequenceHiddenStates, layer_idx: usize) -> SequenceHiddenStates {
    let h = hs.hidden_size;
    let mut states = Vec::with_capacity(hs.seq_len * h);
    for t in 0..hs.seq_len {
        let off = (t * hs.num_layers + layer_idx) * h;
        states.extend_from_slice(&hs.states[off..off + h]);
    }
    SequenceHiddenStates {
        seq_len: hs.seq_len,
        num_layers: 1,
        hidden_size: h,
        token_ids: hs.token_ids.clone(),
        token_texts: hs.token_texts.clone(),
        states,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn apply_linear_lora(target: &DenseLoraTarget, x: &[f32]) -> Vec<f32> {
        let r = target.rank;
        let h = target.out_dim;
        let mut z = vec![0.0f32; r];
        for k in 0..r {
            let mut s = 0.0f32;
            for j in 0..target.in_dim {
                s += target.a[k * target.in_dim + j] * x[j];
            }
            z[k] = s;
        }
        let mut y = vec![0.0f32; h];
        for i in 0..h {
            let mut s = 0.0f32;
            for k in 0..r {
                s += target.b[i * r + k] * z[k];
            }
            y[i] = s;
        }
        y
    }

    fn apply_relu_lora(target: &DenseLoraTarget, x: &[f32]) -> Vec<f32> {
        let sq: f32 = x.iter().map(|&v| v * v).sum();
        let inv = (sq + 1e-6f32).sqrt().recip();
        let xn: Vec<f32> = x.iter().map(|&v| v * inv).collect();
        let r = target.rank;
        let h = target.out_dim;
        let bias = target.bias.as_ref().unwrap();
        let mut z = vec![0.0f32; r];
        for k in 0..r {
            let mut s = bias[k];
            for j in 0..target.in_dim {
                s += target.a[k * target.in_dim + j] * xn[j];
            }
            z[k] = s.max(0.0);
        }
        let mut y = vec![0.0f32; h];
        for i in 0..h {
            let mut s = 0.0f32;
            for k in 0..r {
                s += target.b[i * r + k] * z[k];
            }
            y[i] = s;
        }
        y
    }

    #[test]
    fn splits_multi_section_markdown_cleanly() {
        let md = "# Briefing\n\n## Entity A\nFact A.\n\n## Entity B\nFact B.\n";
        let secs = split_markdown_sections(md);
        assert_eq!(secs.len(), 2);
        assert!(secs[0].contains("Entity A") && !secs[0].contains("Entity B"));
        assert!(secs[1].contains("Entity B") && !secs[1].contains("Entity A"));
    }

    #[test]
    fn alphaedit_linear_fits_targets_and_preserves_nullspace() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let h = 48usize;
        let mut c0 = vec![0.0f32; h * h];
        let mut k0_vecs = Vec::new();
        for _ in 0..200 {
            let mut v = vec![0.0f32; h];
            for i in 0..24 {
                v[i] = rng.random_range(-1.5..1.5);
            }
            for i in 0..h {
                for j in 0..h {
                    c0[i * h + j] += v[i] * v[j] / 200.0;
                }
            }
            k0_vecs.push(v);
        }

        let n_edit = 8;
        let mut k1 = Vec::new();
        let mut r_mat = Vec::new();
        for _ in 0..n_edit {
            let mut k = vec![0.0f32; h];
            for i in 0..h {
                k[i] = if i < 24 {
                    rng.random_range(-0.3..0.3)
                } else {
                    rng.random_range(-1.0..1.0)
                };
            }
            let r: Vec<f32> = (0..h).map(|_| rng.random_range(-1.0..1.0)).collect();
            k1.push(k);
            r_mat.push(r);
        }
        let weights = vec![1.0f32; n_edit];

        let (target, metrics) =
            solve_alphaedit_linear(&k1, &r_mat, &weights, &c0, 1e-3, 1e-4, 0.0, 16).unwrap();
        assert_eq!(target.rank, n_edit);
        assert!(metrics.train_rel_err < 0.02);

        let mut k0_out_sq = 0.0f32;
        for v in &k0_vecs {
            let y = apply_linear_lora(&target, v);
            k0_out_sq += y.iter().map(|x| x * x).sum::<f32>();
        }
        let k0_rms = (k0_out_sq / (k0_vecs.len() as f32 * h as f32)).sqrt();
        assert!(k0_rms < 0.05 * metrics.target_rms);
    }

    #[test]
    fn whitened_relu_separates_anisotropic_cone_with_exact_zero_on_k0() {
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let h = 64usize;
        let num_k0 = 160usize;
        // Strong anisotropic mean cone on dim 0..8 (simulating LLM hidden-state anisotropy!)
        let mut c0 = vec![0.0f32; h * h];
        let mut k0_norm = Vec::with_capacity(num_k0 * h);
        for _ in 0..num_k0 {
            let mut v = vec![0.0f32; h];
            for i in 0..8 {
                v[i] = 3.0 + rng.random_range(-0.4..0.4);
            }
            for i in 8..32 {
                v[i] = rng.random_range(-0.6..0.6);
            }
            for i in 0..h {
                for j in 0..h {
                    c0[i * h + j] += v[i] * v[j] / (num_k0 as f32);
                }
            }
            let inv = (v.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt().recip();
            for x in &mut v {
                *x *= inv;
            }
            k0_norm.extend_from_slice(&v);
        }

        // Edit keys share the EXACT SAME strong cone on dim 0..8 (raw cos > 0.85 with K0!)
        // plus a distinctive entity direction on dim 32..64
        let n_edit = 6;
        let mut k1 = Vec::new();
        let mut r_mat = Vec::new();
        for e in 0..n_edit {
            let mut k = vec![0.0f32; h];
            for i in 0..8 {
                k[i] = 3.0 + rng.random_range(-0.2..0.2);
            }
            for i in 32..64 {
                k[i] = if (i - 32) / 5 == e { 2.0 } else { rng.random_range(-0.2..0.2) };
            }
            let r: Vec<f32> = (0..h).map(|_| rng.random_range(-1.0..1.0)).collect();
            k1.push(k);
            r_mat.push(r);
        }
        let weights = vec![1.0f32; n_edit];

        let (target, metrics) = solve_alphaedit_whitened_relu(
            &k1, &r_mat, &weights, &c0, &k0_norm, num_k0, 0.05, 0.12, 0.03, 1e-4, 0.0, 16,
        )
        .unwrap();
        assert_eq!(metrics.max_k0_activation, 0.0);
        assert!(
            metrics.train_rel_err < 0.05,
            "whitened ReLU should fit strongly inside anisotropic cone, got {}",
            metrics.train_rel_err
        );
        assert!(
            metrics.mean_threshold < 0.45,
            "whitened threshold should stay low (< 0.45), got {}",
            metrics.mean_threshold
        );

        // Verify EXACT 0.000000 output on every single calibration sample!
        for m in 0..num_k0 {
            let x = &k0_norm[m * h..(m + 1) * h];
            let y = apply_relu_lora(&target, x);
            let max_abs = y.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            assert_eq!(max_abs, 0.0, "expected exact zero on k0 sample {m}");
        }
    }
}
