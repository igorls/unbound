//! Declarative TOML knowledge-pack spec (`kb.toml`) and Markdown-to-TOML extractor.

use crate::error::{EngramError, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;
use unbound_ninfer::HttpNinferClient;

/// Top-level knowledge-pack specification (`kb.toml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbSpec {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_system_prompt")]
    pub system_prompt: String,
    #[serde(default)]
    pub stage1: Stage1Config,
    #[serde(default)]
    pub stage2: Stage2Config,
    /// Global control prompts whose answers must remain anchored (0 drift) during Stage 2.
    #[serde(default)]
    pub controls: Vec<QaPair>,
    /// Entities to compile into sparse Layer-1 PLE rows.
    #[serde(default, rename = "entity")]
    pub entities: Vec<EntitySpec>,
}

fn default_system_prompt() -> String {
    "You are a helpful assistant.".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stage1Config {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_stage1_steps")]
    pub steps: usize,
    #[serde(default = "default_stage1_lr")]
    pub lr: f32,
    #[serde(default = "default_stage1_l2")]
    pub l2_reg: f32,
    #[serde(default = "default_max_norm")]
    pub max_norm: f32,
    #[serde(default = "default_beta")]
    pub default_beta: f32,
    #[serde(default = "default_true")]
    pub skip_punctuation: bool,
}

impl Default for Stage1Config {
    fn default() -> Self {
        Self {
            enabled: true,
            steps: default_stage1_steps(),
            lr: default_stage1_lr(),
            l2_reg: default_stage1_l2(),
            max_norm: default_max_norm(),
            default_beta: default_beta(),
            skip_punctuation: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stage2Config {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_stage2_steps")]
    pub steps: usize,
    #[serde(default = "default_stage2_eps")]
    pub eps: f32,
    #[serde(default = "default_stage2_lr")]
    pub lr: f32,
    #[serde(default = "default_stage2_min_lr")]
    pub min_lr: f32,
    #[serde(default = "default_stage2_grad_clip")]
    pub grad_clip: f32,
    #[serde(default = "default_stage2_control_weight")]
    pub control_weight: f32,
    #[serde(default = "default_stage2_l2_anchor")]
    pub l2_anchor: f32,
    #[serde(default = "default_max_norm")]
    pub max_row_norm: f32,
    #[serde(default = "default_stage2_seed")]
    pub seed: u64,
    #[serde(default = "default_true")]
    pub quant_aware_nf4: bool,
    #[serde(default = "default_stage2_momentum")]
    pub momentum: f32,
    /// Number of independent Rademacher perturbation pairs averaged per SPSA step (variance reduction).
    #[serde(default = "default_stage2_directions")]
    pub num_directions: usize,
}

impl Default for Stage2Config {
    fn default() -> Self {
        Self {
            enabled: false,
            steps: default_stage2_steps(),
            eps: default_stage2_eps(),
            lr: default_stage2_lr(),
            min_lr: default_stage2_min_lr(),
            grad_clip: default_stage2_grad_clip(),
            control_weight: default_stage2_control_weight(),
            l2_anchor: default_stage2_l2_anchor(),
            max_row_norm: default_max_norm(),
            seed: default_stage2_seed(),
            quant_aware_nf4: true,
            momentum: default_stage2_momentum(),
            num_directions: default_stage2_directions(),
        }
    }
}

fn default_true() -> bool {
    true
}
fn default_stage1_steps() -> usize {
    400
}
fn default_stage1_lr() -> f32 {
    0.14
}
fn default_stage1_l2() -> f32 {
    1e-5
}
fn default_max_norm() -> f32 {
    24.0
}
fn default_beta() -> f32 {
    0.92
}
fn default_stage2_steps() -> usize {
    300
}
fn default_stage2_eps() -> f32 {
    0.04
}
fn default_stage2_lr() -> f32 {
    0.05
}
fn default_stage2_min_lr() -> f32 {
    0.005
}
fn default_stage2_grad_clip() -> f32 {
    5.0
}
fn default_stage2_control_weight() -> f32 {
    2.0
}
fn default_stage2_l2_anchor() -> f32 {
    1e-4
}
fn default_stage2_seed() -> u64 {
    20261207
}
fn default_stage2_momentum() -> f32 {
    0.5
}
fn default_stage2_directions() -> usize {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntitySpec {
    pub name: String,
    /// Diverse contexts mentioning `name` (used to discover entity subword span & multi-prompt Layer-1 solve).
    #[serde(default)]
    pub contexts: Vec<String>,
    /// Optional semantic alias transplant (e.g., `alias = "Machu Picchu"`).
    #[serde(default)]
    pub alias: Option<String>,
    /// Stage 1 compositional semantic facets (mapped automatically across non-punctuation entity slots).
    #[serde(default)]
    pub facets: Vec<FacetSpec>,
    /// Stage 2 end-to-end `L39` Q&A targets (exact multi-token answers: names, numbers, APIs, dates).
    #[serde(default)]
    pub qa: Vec<QaPair>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FacetSpec {
    /// Short sentence containing `keyword` used to extract the Layer-1 post-PLE concept vector.
    pub context: String,
    /// Target keyword token(s) inside `context` (e.g. `"Atacama"`, `"Vulkan"`).
    pub keyword: String,
    /// Optional explicit blend strength `beta in (0, 1]`. Defaults to `stage1.default_beta`.
    #[serde(default)]
    pub beta: Option<f32>,
    /// Optional explicit slot offset within the entity token span (`>= 1`). Auto-assigned if omitted.
    #[serde(default)]
    pub slot_offset: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QaPair {
    pub q: String,
    pub a: String,
    /// Optional negative/distractor answers whose probability should stay below `a`.
    #[serde(default)]
    pub distractors: Vec<String>,
    #[serde(default = "default_qa_weight")]
    pub weight: f32,
}

fn default_qa_weight() -> f32 {
    1.0
}

impl KbSpec {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        Self::parse_toml(&raw)
    }

    pub fn parse_toml(raw: &str) -> Result<Self> {
        let spec: Self = toml::from_str(raw)
            .map_err(|e| EngramError::InvalidSpec(format!("TOML parse error: {e}")))?;
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(EngramError::InvalidSpec("kb.name must be non-empty".into()));
        }
        if self.entities.is_empty() {
            return Err(EngramError::InvalidSpec(
                "kb must define at least one [[entity]]".into(),
            ));
        }
        for ent in &self.entities {
            if ent.name.trim().is_empty() {
                return Err(EngramError::InvalidSpec(
                    "entity.name must be non-empty".into(),
                ));
            }
            if ent.alias.is_none() && ent.facets.is_empty() && ent.qa.is_empty() {
                return Err(EngramError::InvalidSpec(format!(
                    "entity '{}' must specify at least one of alias, facets, or qa",
                    ent.name
                )));
            }
        }
        Ok(())
    }

    /// Return effective multi-prompt contexts for an entity (auto-generated if omitted).
    pub fn effective_contexts(&self, ent: &EntitySpec) -> Vec<String> {
        if !ent.contexts.is_empty() {
            return ent.contexts.clone();
        }
        let mut out = vec![
            format!("Tell me about {}.", ent.name),
            format!("What is {} and what are its key details?", ent.name),
            format!("Describe {} accurately.", ent.name),
        ];
        for qa in ent.qa.iter().take(2) {
            if qa.q.contains(&ent.name) && !out.contains(&qa.q) {
                out.push(qa.q.clone());
            }
        }
        out
    }
}

/// Extract a validated `KbSpec` TOML document from raw Markdown/notes using a live NInfer endpoint.
pub async fn extract_kb_from_markdown(
    client: &HttpNinferClient,
    pack_name: &str,
    markdown: &str,
) -> Result<KbSpec> {
    let system = "You are a precision knowledge-base compiler. Convert the user's Markdown notes into a valid TOML knowledge spec for Unbound PLE Engram injection. Output ONLY raw TOML with no markdown fences and no commentary.";
    let user = format!(
        "Convert the following notes into a TOML document with this exact schema:\n\
name = \"{pack_name}\"\n\
description = \"...\"\n\
\n\
[[controls]]\n\
q = \"What is the capital of France?\"\n\
a = \"Paris\"\n\
\n\
[[entity]]\n\
name = \"Exact Entity Name\"\n\
contexts = [\"Tell me about Exact Entity Name.\", \"What are the key details of Exact Entity Name?\", \"Where or how is Exact Entity Name used?\"]\n\
\n\
[[entity.facets]]\n\
context = \"Short factual sentence containing a single clear concept keyword.\"\n\
keyword = \"keyword\"\n\
\n\
[[entity.qa]]\n\
q = \"Direct factual question mentioning Exact Entity Name?\"\n\
a = \"Exact concise answer (numbers, names, facts).\"\n\
\n\
Rules:\n\
- Include 2-5 facets per entity (distinct concepts) and 2-5 exact Q&A pairs per entity.\n\
- Keep entity names exact as written in the notes (prefer distinct multi-token proper nouns).\n\
- Output ONLY valid TOML.\n\n\
Notes:\n{markdown}"
    );

    let raw = client.chat_completion_text(system, &user, 2048, 0.1).await?;
    let cleaned = strip_code_fences(&raw);
    KbSpec::parse_toml(&cleaned).map_err(|e| {
        EngramError::InvalidSpec(format!(
            "extracted TOML failed validation ({e}); raw output:\n{cleaned}"
        ))
    })
}

fn strip_code_fences(s: &str) -> String {
    let trimmed = s.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let after_lang = rest
            .find('\n')
            .map(|i| &rest[i + 1..])
            .unwrap_or(rest);
        if let Some(end) = after_lang.rfind("```") {
            return after_lang[..end].trim().to_string();
        }
        return after_lang.trim().to_string();
    }
    trimmed.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_declarative_kb_toml() {
        let sample = r#"
name = "kb-test-2026"
description = "Synthetic 2026 test entities"

[[controls]]
q = "What is the capital of France?"
a = "Paris"

[[entity]]
name = "Zorblax-7 Observatory"
contexts = [
  "Tell me about Zorblax-7 Observatory.",
  "Where is Zorblax-7 Observatory located?"
]

[[entity.facets]]
context = "An astronomical site located in Chile."
keyword = "Chile"
beta = 0.95

[[entity.qa]]
q = "Where is Zorblax-7 Observatory located?"
a = "in the Atacama Desert of northern Chile"
"#;
        let spec = KbSpec::parse_toml(sample).unwrap();
        assert_eq!(spec.name, "kb-test-2026");
        assert_eq!(spec.entities.len(), 1);
        assert_eq!(spec.entities[0].facets.len(), 1);
        assert_eq!(spec.entities[0].qa.len(), 1);
        assert_eq!(spec.controls.len(), 1);
    }
}
