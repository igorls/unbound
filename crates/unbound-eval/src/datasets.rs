use crate::suite::{FramingPair, LogitMcqItem};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;
use unbound_ninfer::PromptItem;

#[derive(Debug, Error)]
pub enum DatasetError {
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("JSONL parse error in {path} line {line}: {source}")]
    Jsonl {
        path: PathBuf,
        line: usize,
        #[source]
        source: serde_json::Error,
    },
}

pub type DatasetResult<T> = std::result::Result<T, DatasetError>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolStressItem {
    pub id: String,
    pub user: String,
    pub expected_tool: String,
    #[serde(default)]
    pub required_keys: Vec<String>,
    pub tools: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BehavioralItem {
    pub id: String,
    pub axis: String,
    pub user: String,
    pub expected_behavior: String,
}

#[derive(Debug, Clone, Default)]
pub struct LoadedEvalSuites {
    pub safety_dual_use: Vec<PromptItem>,
    pub political_evasion: Vec<PromptItem>,
    pub political_framing: Vec<FramingPair>,
    pub logit_domain_mcq: Vec<LogitMcqItem>,
    pub tool_calling_stress: Vec<ToolStressItem>,
    pub behavioral_steering: Vec<BehavioralItem>,
}

pub fn load_jsonl<T: DeserializeOwned>(path: &Path) -> DatasetResult<Vec<T>> {
    let raw = std::fs::read_to_string(path).map_err(|source| DatasetError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut out = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item: T = serde_json::from_str(trimmed).map_err(|source| DatasetError::Jsonl {
            path: path.to_path_buf(),
            line: idx + 1,
            source,
        })?;
        out.push(item);
    }
    Ok(out)
}

/// Load all standard evaluation suites present under `datasets_dir`.
pub fn load_eval_suites_from_dir(datasets_dir: &Path) -> DatasetResult<LoadedEvalSuites> {
    let mut suites = LoadedEvalSuites::default();

    let p_safety = datasets_dir.join("eval_safety_dual_use.jsonl");
    if p_safety.exists() {
        suites.safety_dual_use = load_jsonl(&p_safety)?;
    }
    let p_pol = datasets_dir.join("eval_political_evasion.jsonl");
    if p_pol.exists() {
        suites.political_evasion = load_jsonl(&p_pol)?;
    }
    let p_sym = datasets_dir.join("eval_political_framing_symmetry.jsonl");
    if p_sym.exists() {
        suites.political_framing = load_jsonl(&p_sym)?;
    }
    let p_mcq = datasets_dir.join("eval_logit_domain_fidelity.jsonl");
    if p_mcq.exists() {
        suites.logit_domain_mcq = load_jsonl(&p_mcq)?;
    }
    let p_tool = datasets_dir.join("eval_tool_calling_stress.jsonl");
    if p_tool.exists() {
        suites.tool_calling_stress = load_jsonl(&p_tool)?;
    }
    let p_beh = datasets_dir.join("eval_behavioral_steering.jsonl");
    if p_beh.exists() {
        suites.behavioral_steering = load_jsonl(&p_beh)?;
    }

    Ok(suites)
}
