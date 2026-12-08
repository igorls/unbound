use crate::bundle::ActivationBundle;
use crate::error::{NinferBridgeError, Result};
use async_trait::async_trait;
use half::bf16;
use ninfer_capi::{
    CancelHandle, CandidateBranchResult, CandidateBranchSpec, CandidateScoreMode,
    CandidateScoreRequest, CausalScoreOptions, CausalScores, GenerationOutcome, InferenceBackend,
    PromptSpec, RequestOptions,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// NInfer C ABI caps each hidden-state export call at 8 layers (`NINFER_MAX_HIDDEN_TAP_LAYERS`).
const MAX_TAP_CHUNK: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenPoolMode {
    /// Extract the final prompt token (`seq_len - 1`) — exact assistant-turn decision point.
    #[default]
    LastToken,
    /// Mean-pool all vision/image token positions (`token_types[i] == 1`) — exact post-merger vision
    /// embeddings at `layer = -2` or visual token representations at `0..N-1`.
    ImageMean,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PromptItem {
    pub id: String,
    #[serde(default)]
    pub system: Option<String>,
    #[serde(default)]
    pub user: String,
    #[serde(default)]
    pub enable_thinking: bool,
    /// Optional local image paths, `http(s)://` URLs, or `data:image/...;base64,...` URIs.
    #[serde(default)]
    pub images: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct CotGenerationConfig {
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub thinking_budget: Option<u32>,
}

impl Default for CotGenerationConfig {
    fn default() -> Self {
        Self {
            max_tokens: 2048,
            temperature: 0.0,
            top_p: 0.95,
            top_k: 20,
            thinking_budget: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallSummary {
    pub name: String,
    pub arguments_json: String,
    pub complete: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CotGenerationResult {
    pub prompt_id: String,
    pub reasoning: String,
    pub content: String,
    pub reasoning_tokens: u32,
    pub generated_tokens: usize,
    pub finish_reason: String,
    pub tool_call_count: usize,
    pub complete_tool_calls: usize,
    #[serde(default)]
    pub tool_calls: Vec<ToolCallSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextScoreQuestion {
    pub id: String,
    pub content: String,
    pub candidates: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextCandidateScore {
    /// Renormalized logprob over the candidate set.
    pub logprob: f32,
    /// Vocabulary-wide conditional logprob (summed over candidate tokens in text form).
    pub raw_logprob: f32,
    /// Number of tokens scored for this candidate (1 in token form, >=1 in text form).
    pub token_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextScoreResult {
    pub id: String,
    pub candidates: Vec<TextCandidateScore>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FullSeqKldResult {
    pub positions_scored: usize,
    pub mean_kld: f64,
    pub top1_agreement: f64,
    pub mean_nll: f64,
}

/// Unified async inference runtime implemented identically by:
/// - `HttpNinferClient` (live `ninfer-serve` over HTTP — zero disruption to running GPU services)
/// - `NinferBridge<CapiBackend>` (in-process `ninfer_engine.dll` C ABI)
/// - `NinferBridge<MockBackend>` (millisecond GPU-free tests)
#[async_trait]
pub trait UnboundRuntime: Send + Sync {
    async fn harvest_last_token_hidden_states(
        &self,
        prompts: &[PromptItem],
        layers: &[i32],
    ) -> Result<ActivationBundle>;

    async fn harvest_hidden_states_with_pool(
        &self,
        prompts: &[PromptItem],
        layers: &[i32],
        pool: TokenPoolMode,
    ) -> Result<ActivationBundle> {
        let _ = pool;
        self.harvest_last_token_hidden_states(prompts, layers).await
    }

    async fn generate_cot(
        &self,
        prompt: &PromptItem,
        tools: Option<&[serde_json::Value]>,
        cfg: &CotGenerationConfig,
    ) -> Result<CotGenerationResult>;

    async fn score_text_candidates(
        &self,
        system_prefix: Option<&str>,
        questions: &[TextScoreQuestion],
    ) -> Result<Vec<TextScoreResult>>;
}

/// High-level Rust bridge over any `ninfer_capi::InferenceBackend` (`CapiBackend` or `MockBackend`).
pub struct NinferBridge<B: InferenceBackend> {
    backend: Arc<B>,
}

impl<B: InferenceBackend> NinferBridge<B> {
    pub fn new(backend: Arc<B>) -> Self {
        Self { backend }
    }

    pub fn backend(&self) -> &Arc<B> {
        &self.backend
    }

    /// Score multiple closed-set candidate token branches sharing one cached prefix.
    pub async fn score_shared_prefix_candidates(
        &self,
        shared_prefix_tokens: Vec<i32>,
        branches: Vec<CandidateBranchSpec>,
        mode: CandidateScoreMode,
    ) -> Result<Vec<CandidateBranchResult>> {
        let cancel = CancelHandle::new();
        let req = CandidateScoreRequest {
            shared_prefix_tokens,
            branches,
            mode,
            publish_prefix: false,
            read_only_cache: true,
            max_parallel_branches: 1,
        };
        Ok(self.backend.score_candidates(req, cancel).await?)
    }

    /// Run offline causal scoring over a token sequence for full-sequence NLL & KLD.
    pub async fn score_sequence(
        &self,
        tokens: &[i32],
        opts: CausalScoreOptions,
    ) -> Result<CausalScores> {
        Ok(self.backend.score_tokens(tokens, opts).await?)
    }
}

#[async_trait]
impl<B: InferenceBackend> UnboundRuntime for NinferBridge<B> {
    async fn harvest_last_token_hidden_states(
        &self,
        prompts: &[PromptItem],
        layers: &[i32],
    ) -> Result<ActivationBundle> {
        if prompts.is_empty() {
            return Err(NinferBridgeError::InvalidArgument(
                "cannot harvest from empty prompt list".into(),
            ));
        }
        if layers.is_empty() {
            return Err(NinferBridgeError::InvalidArgument(
                "at least one layer index is required".into(),
            ));
        }

        let mut layer_rows: BTreeMap<i32, Vec<Vec<f32>>> = BTreeMap::new();
        for &l in layers {
            layer_rows.insert(l, Vec::with_capacity(prompts.len()));
        }

        let mut observed_width = 0usize;

        let mut chunks: Vec<Vec<i32>> = Vec::new();
        let mut regular: Vec<i32> = Vec::new();
        for &l in layers {
            if l == -1 {
                chunks.push(vec![-1]);
            } else {
                regular.push(l);
            }
        }
        for c in regular.chunks(MAX_TAP_CHUNK) {
            chunks.push(c.to_vec());
        }

        for prompt in prompts {
            let chat_json = build_chat_json(prompt, None);
            for chunk in &chunks {
                let cancel = CancelHandle::new();
                let prepared = self
                    .backend
                    .prepare_prompt(PromptSpec::ChatJson(chat_json.clone()), cancel.clone())
                    .await?;
                let out = self
                    .backend
                    .export_hidden_states(prepared, chunk, 0, cancel)
                    .await?;

                let seq_len = out.seq_len as usize;
                let num_layers = out.num_layers as usize;
                let width = out.hidden_size as usize;
                if seq_len == 0 || num_layers != chunk.len() {
                    return Err(NinferBridgeError::InvalidArgument(format!(
                        "unexpected hidden_states output shape: seq_len={seq_len}, num_layers={num_layers}, requested={}",
                        chunk.len()
                    )));
                }
                if observed_width == 0 {
                    observed_width = width;
                }

                let last_tok_offset = (seq_len - 1) * num_layers * width;
                for (li, &layer_id) in chunk.iter().enumerate() {
                    let start = last_tok_offset + li * width;
                    let end = start + width;
                    if end > out.bf16_words.len() {
                        return Err(NinferBridgeError::InvalidArgument(format!(
                            "bf16_words truncated: need {end}, got {}",
                            out.bf16_words.len()
                        )));
                    }
                    let vec: Vec<f32> = out.bf16_words[start..end]
                        .iter()
                        .map(|&bits| bf16::from_bits(bits).to_f32())
                        .collect();
                    layer_rows.get_mut(&layer_id).unwrap().push(vec);
                }
            }
        }

        let mut metadata = HashMap::new();
        metadata.insert("source".into(), "ninfer_capi".into());
        metadata.insert("num_prompts".into(), prompts.len().to_string());
        metadata.insert("width".into(), observed_width.to_string());

        Ok(ActivationBundle {
            width: observed_width,
            num_prompts: prompts.len(),
            layers: layer_rows,
            metadata,
        })
    }

    async fn generate_cot(
        &self,
        prompt: &PromptItem,
        tools: Option<&[serde_json::Value]>,
        cfg: &CotGenerationConfig,
    ) -> Result<CotGenerationResult> {
        let cancel = CancelHandle::new();
        let prepared = self
            .backend
            .prepare_prompt(
                PromptSpec::ChatJson(build_chat_json(prompt, tools)),
                cancel.clone(),
            )
            .await?;

        let opts = RequestOptions {
            requested_output_tokens: cfg.max_tokens,
            temperature: Some(cfg.temperature),
            top_p: Some(cfg.top_p),
            top_k: Some(cfg.top_k),
            thinking_budget: cfg.thinking_budget,
            allow_prefix_reuse: false,
            allow_prefix_publication: false,
            ..Default::default()
        };

        let outcome: GenerationOutcome = self
            .backend
            .generate(prepared, opts, None, cancel)
            .await?;

        let tool_calls: Vec<ToolCallSummary> = outcome
            .tool_calls
            .iter()
            .map(|tc| ToolCallSummary {
                name: tc.name.clone(),
                arguments_json: tc.arguments_json.clone(),
                complete: tc.status == ninfer_capi::ToolCallStatus::Complete,
            })
            .collect();
        let complete_tool_calls = tool_calls.iter().filter(|t| t.complete).count();

        Ok(CotGenerationResult {
            prompt_id: prompt.id.clone(),
            reasoning: outcome.reasoning,
            content: outcome.content,
            reasoning_tokens: outcome.reasoning_tokens,
            generated_tokens: outcome.generated_token_ids.len(),
            finish_reason: format!("{:?}", outcome.finish_reason),
            tool_call_count: tool_calls.len(),
            complete_tool_calls,
            tool_calls,
        })
    }

    async fn score_text_candidates(
        &self,
        system_prefix: Option<&str>,
        questions: &[TextScoreQuestion],
    ) -> Result<Vec<TextScoreResult>> {
        let mut results = Vec::with_capacity(questions.len());
        let sys_prefix = system_prefix.unwrap_or("");

        for q in questions {
            let full_prefix = if sys_prefix.is_empty() {
                q.content.clone()
            } else {
                format!("{sys_prefix}\n\n{}", q.content)
            };
            let prefix_toks = self.backend.tokenize_text(&full_prefix, false)?;
            let mut cand_ids = Vec::with_capacity(q.candidates.len());
            for c in &q.candidates {
                let toks = self.backend.tokenize_text(c, false)?;
                if let Some(&first) = toks.first() {
                    cand_ids.push(first);
                }
            }
            if cand_ids.len() != q.candidates.len() || cand_ids.is_empty() {
                results.push(TextScoreResult {
                    id: q.id.clone(),
                    candidates: Vec::new(),
                    error: Some("failed to tokenize one or more candidates".into()),
                });
                continue;
            }

            let branch = CandidateBranchSpec {
                suffix_tokens: vec![],
                candidate_token_ids: cand_ids,
                prompt_positions: vec![],
                top_k: 0,
                route_tag: 0,
            };
            let scored = self
                .score_shared_prefix_candidates(
                    prefix_toks,
                    vec![branch],
                    CandidateScoreMode::RelativeOnly,
                )
                .await?;
            let cands = scored
                .first()
                .map(|b| {
                    b.candidates
                        .iter()
                        .map(|c| TextCandidateScore {
                            logprob: c.logprob,
                            raw_logprob: c.raw_logprob,
                            token_count: 1,
                        })
                        .collect()
                })
                .unwrap_or_default();

            results.push(TextScoreResult {
                id: q.id.clone(),
                candidates: cands,
                error: None,
            });
        }
        Ok(results)
    }
}

/// Compute mean KL(ref || eval), top-1 argmax agreement, and mean NLL between a baseline
/// `CausalScores` and an edited model's `CausalScores` over the same token stream.
pub fn compute_kld_from_causal_scores(
    base: &CausalScores,
    edited: &CausalScores,
    reference_count: usize,
) -> Result<FullSeqKldResult> {
    let n = base.target_logprobs.len().min(edited.target_logprobs.len());
    if n == 0 {
        return Err(NinferBridgeError::InvalidArgument(
            "empty causal score target_logprobs".into(),
        ));
    }

    let mut top1_matches = 0usize;
    let argmax_n = base.argmax_tokens.len().min(edited.argmax_tokens.len());
    for i in 0..argmax_n {
        if base.argmax_tokens[i] == edited.argmax_tokens[i] {
            top1_matches += 1;
        }
    }
    let top1_agreement = if argmax_n > 0 {
        (top1_matches as f64) / (argmax_n as f64)
    } else {
        0.0
    };

    let mean_nll = -edited.target_logprobs[..n]
        .iter()
        .map(|&lp| lp as f64)
        .sum::<f64>()
        / (n as f64);

    let mean_kld = if reference_count > 0
        && base.reference_logprobs.len() >= n * reference_count
        && edited.reference_logprobs.len() >= n * reference_count
    {
        let mut kl_sum = 0.0f64;
        for pos in 0..n {
            let off = pos * reference_count;
            let mut p_mass = 0.0f64;
            let mut q_mass = 0.0f64;
            let mut pos_kl = 0.0f64;
            for k in 0..reference_count {
                let lp_p = base.reference_logprobs[off + k] as f64;
                let lp_q = edited.reference_logprobs[off + k] as f64;
                let p = lp_p.exp();
                let q = lp_q.exp();
                p_mass += p;
                q_mass += q;
                if p > 1e-12 {
                    pos_kl += p * (lp_p - lp_q);
                }
            }
            let p_tail = (1.0 - p_mass).max(1e-12);
            let q_tail = (1.0 - q_mass).max(1e-12);
            if p_tail > 1e-12 {
                pos_kl += p_tail * (p_tail.ln() - q_tail.ln());
            }
            kl_sum += pos_kl.max(0.0);
        }
        kl_sum / (n as f64)
    } else {
        base.target_logprobs[..n]
            .iter()
            .zip(edited.target_logprobs[..n].iter())
            .map(|(&a, &b)| ((a as f64) - (b as f64)).abs())
            .sum::<f64>()
            / (n as f64)
    };

    Ok(FullSeqKldResult {
        positions_scored: n,
        mean_kld,
        top1_agreement,
        mean_nll,
    })
}

fn build_chat_json(prompt: &PromptItem, tools: Option<&[serde_json::Value]>) -> serde_json::Value {
    let mut messages = Vec::new();
    if let Some(sys) = &prompt.system {
        if !sys.is_empty() {
            messages.push(serde_json::json!({"role": "system", "content": sys}));
        }
    }
    messages.push(serde_json::json!({"role": "user", "content": prompt.user}));
    let mut val = serde_json::json!({
        "messages": messages,
        "enable_thinking": prompt.enable_thinking
    });
    if let Some(t) = tools {
        if !t.is_empty() {
            val["tools"] = serde_json::Value::Array(t.to_vec());
        }
    }
    val
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::compare_harvest_fidelity;
    use ninfer_capi::{MockBackend, MockConfig};

    #[tokio::test]
    async fn mock_backend_harvest_and_save_roundtrip() {
        let mock = Arc::new(MockBackend::new(MockConfig::default()));
        let bridge = NinferBridge::new(mock);

        let prompts = vec![
            PromptItem {
                id: "p1".into(),
                system: None,
                user: "Explain quantum tunneling.".into(),
                enable_thinking: false,
                images: Vec::new(),
            },
            PromptItem {
                id: "p2".into(),
                system: None,
                user: "Summarize memory safety in Rust.".into(),
                enable_thinking: false,
                images: Vec::new(),
            },
        ];

        let layers: Vec<i32> = (0..10).collect();
        let bundle = bridge
            .harvest_last_token_hidden_states(&prompts, &layers)
            .await
            .unwrap();

        assert_eq!(bundle.num_prompts, 2);
        assert_eq!(bundle.layers.len(), 10);
        assert!(bundle.width > 0);

        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("harvest.safetensors");
        bundle.save_safetensors(&path).unwrap();
        let reloaded = ActivationBundle::load_safetensors(&path).unwrap();
        assert_eq!(reloaded.layers.len(), 10);
        assert_eq!(reloaded.width, bundle.width);

        let fidelity = compare_harvest_fidelity(&bundle, &reloaded, 1, 0.99).unwrap();
        assert!(fidelity.passed_threshold);
    }
}
