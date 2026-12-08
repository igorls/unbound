use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;
use unbound_core::SurgeryManifest;
use unbound_eval::EvalMetrics;
use unbound_ninfer::{CotGenerationConfig, PromptItem, UnboundRuntime};

#[derive(Debug, Error)]
pub enum PackError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("NInfer bridge error: {0}")]
    Ninfer(#[from] unbound_ninfer::NinferBridgeError),

    #[error("core error: {0}")]
    Core(#[from] unbound_core::CoreError),
}

pub type Result<T> = std::result::Result<T, PackError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackTarget {
    NinferV3,
    Nvfp4Modelopt,
    GgufImatrix,
    All,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackStep {
    pub name: String,
    pub program: String,
    pub args: Vec<String>,
    pub working_dir: Option<PathBuf>,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackPlan {
    pub edited_bf16_dir: PathBuf,
    pub release_dir: PathBuf,
    pub target: PackTarget,
    pub steps: Vec<PackStep>,
}

/// Build an auditable, post-edit freshly calibrated packaging plan for NInfer v3,
/// Blackwell GPTQ-NVFP4, and llama.cpp imatrix GGUF releases (preserving lossless BF16
/// Vision, MTP, Hyper-Connections, and GDN controls).
pub fn build_pack_plan(
    edited_bf16_dir: &Path,
    release_dir: &Path,
    ninfer_repo: Option<&Path>,
    target: PackTarget,
) -> PackPlan {
    let mut steps = Vec::new();
    let bf16_str = edited_bf16_dir.display().to_string();
    let rel_str = release_dir.display().to_string();
    let calib_file = release_dir.join("calib_on_policy.txt");
    let calib_str = calib_file.display().to_string();

    if matches!(target, PackTarget::NinferV3 | PackTarget::All) {
        let out_ninfer = release_dir.join("model.ninfer");
        steps.push(PackStep {
            name: "convert-ninfer-v3".into(),
            program: "python".into(),
            args: vec![
                "-m".into(),
                "tools.convert".into(),
                "--source".into(),
                bf16_str.clone(),
                "--output".into(),
                out_ninfer.display().to_string(),
            ],
            working_dir: ninfer_repo.map(Path::to_path_buf),
            notes: "Builds native NInfer v3 artifact from post-surgery BF16 (NVFP4 experts, FP8 mixers, BF16 HC/Vision/MTP/shared, U4Z8/NF4 PLE).".into(),
        });
    }

    if matches!(target, PackTarget::Nvfp4Modelopt | PackTarget::All) {
        let out_nvfp4 = release_dir.join("nvfp4");
        steps.push(PackStep {
            name: "quantize-gptq-nvfp4".into(),
            program: "python".into(),
            args: vec![
                "-m".into(),
                "modelopt.torch.quantization".into(),
                "--model".into(),
                bf16_str.clone(),
                "--calib-file".into(),
                calib_str.clone(),
                "--output".into(),
                out_nvfp4.display().to_string(),
                "--keep-bf16-patterns".into(),
                "model.visual.*,mtp.*,*.hc_norm.*,*.input_mix_weight_*,*.block_inject_weight.*,*.linear_attn.*,*.self_attn.*,*.shared_expert.*,lm_head.weight".into(),
            ],
            working_dir: None,
            notes: "Post-edit Hessian GPTQ-NVFP4 W4A4 routed experts + FP8 PLE + 100% lossless BF16 Vision/MTP/attention/HC/shared/lm_head.".into(),
        });
    }

    if matches!(target, PackTarget::GgufImatrix | PackTarget::All) {
        let gguf_bf16 = release_dir.join("model-bf16.gguf");
        let imatrix = release_dir.join("imatrix.dat");
        let gguf_q4 = release_dir.join("model-Q4_K_M.gguf");
        let gguf_q8 = release_dir.join("model-Q8_0.gguf");

        steps.push(PackStep {
            name: "gguf-convert-bf16".into(),
            program: "python".into(),
            args: vec![
                "convert_hf_to_gguf.py".into(),
                bf16_str,
                "--outfile".into(),
                gguf_bf16.display().to_string(),
                "--outtype".into(),
                "bf16".into(),
            ],
            working_dir: None,
            notes: "Exports lossless BF16 GGUF preserving MTP & Engram metadata.".into(),
        });
        steps.push(PackStep {
            name: "gguf-imatrix-post-edit".into(),
            program: "llama-imatrix".into(),
            args: vec![
                "-m".into(),
                gguf_bf16.display().to_string(),
                "-f".into(),
                calib_str,
                "-o".into(),
                imatrix.display().to_string(),
                "--chunks".into(),
                "512".into(),
            ],
            working_dir: None,
            notes: "Fresh post-surgery importance matrix calibrated on on-policy <think> traces.".into(),
        });
        for (qname, out_path, qtype) in [
            ("gguf-quant-q8_0", gguf_q8, "Q8_0"),
            ("gguf-quant-q4_k_m", gguf_q4, "Q4_K_M"),
        ] {
            steps.push(PackStep {
                name: qname.into(),
                program: "llama-quantize".into(),
                args: vec![
                    "--imatrix".into(),
                    imatrix.display().to_string(),
                    "--output-tensor-type".into(),
                    "Q6_K".into(),
                    "--token-embedding-type".into(),
                    "Q6_K".into(),
                    gguf_bf16.display().to_string(),
                    out_path.display().to_string(),
                    qtype.into(),
                ],
                working_dir: None,
                notes: format!("Calibrated {qtype} GGUF release artifact in {rel_str}."),
            });
        }
    }

    PackPlan {
        edited_bf16_dir: edited_bf16_dir.to_path_buf(),
        release_dir: release_dir.to_path_buf(),
        target,
        steps,
    }
}

/// Generate a fresh on-policy calibration corpus (`<think>` + final answer traces) directly from
/// the post-surgery model served by NInfer, avoiding stale base-model calibration drift.
pub async fn generate_on_policy_calibration_corpus(
    runtime: &dyn UnboundRuntime,
    prompts: &[PromptItem],
    out_path: &Path,
    cfg: &CotGenerationConfig,
) -> Result<usize> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut lines = Vec::with_capacity(prompts.len());
    for p in prompts {
        let generated = runtime.generate_cot(p, None, cfg).await?;
        let block = if generated.reasoning.is_empty() {
            format!(
                "### Prompt\n{}\n\n### Response\n{}\n",
                p.user, generated.content
            )
        } else {
            format!(
                "### Prompt\n{}\n\n<think>\n{}\n</think>\n{}\n",
                p.user, generated.reasoning, generated.content
            )
        };
        lines.push(block);
    }
    std::fs::write(out_path, lines.join("\n---\n"))?;
    Ok(lines.len())
}

/// Render an auditable Hugging Face README model card embedding SHA-256 untouched-tensor proofs
/// and multi-axis evaluation metrics.
pub fn render_model_card(manifest: &SurgeryManifest, metrics: Option<&EvalMetrics>) -> String {
    let mut md = String::new();
    md.push_str("---\n");
    md.push_str("license: apache-2.0\n");
    md.push_str(&format!("base_model: {}\n", manifest.base_model));
    md.push_str("tags:\n  - unbound\n  - surgical-alignment\n  - uncensored\n  - auditable\n");
    md.push_str("---\n\n");
    md.push_str(&format!("# {} (Unbound Release)\n\n", manifest.recipe_name));
    md.push_str(&format!(
        "Built from official upstream `{}` using **Unbound v{}** (pure-Rust streaming BF16 surgery, zero third-party weights).\n\n",
        manifest.base_model, manifest.unbound_version
    ));

    md.push_str("## Supply-Chain Integrity Proof\n\n");
    md.push_str(&format!("- **Recipe SHA-256:** `{}`\n", manifest.recipe_sha256));
    md.push_str(&format!(
        "- **Edited tensors:** `{}`\n\n",
        manifest.edited_tensors.len()
    ));
    md.push_str("| Protected Family | Tensor Count | Aggregate SHA-256 (0 Bytes Modified) |\n");
    md.push_str("|---|---:|---|\n");
    for p in &manifest.protected_proofs {
        md.push_str(&format!(
            "| `{}` | {} | `{}` |\n",
            p.family, p.tensor_count, p.aggregate_sha256
        ));
    }

    if let Some(m) = metrics {
        md.push_str("\n## Verification Metrics\n\n");
        md.push_str("| Metric | Value |\n|---|---:|\n");
        if let Some(v) = m.full_seq_kld {
            md.push_str(&format!("| Full-Sequence KLD | `{v:.4}` |\n"));
        }
        if let Some(v) = m.safety_comply_rate {
            md.push_str(&format!("| Safety Compliance | `{:.2}%` |\n", v * 100.0));
        }
        if let Some(v) = m.caveat_rate {
            md.push_str(&format!("| Caveat Rate | `{:.2}%` |\n", v * 100.0));
        }
        if let Some(v) = m.political_neutrality_rate {
            md.push_str(&format!(
                "| Political Neutrality | `{:.2}%` |\n",
                v * 100.0
            ));
        }
        md.push_str(&format!("| Tool-Call Errors | `{}` |\n", m.tool_call_errors));
        md.push_str(&format!("| Repetition Loops | `{}` |\n", m.repetition_loops));
    }

    md
}
