use crate::bundle::ActivationBundle;
use crate::error::{NinferBridgeError, Result};
use crate::harvester::{
    CotGenerationConfig, CotGenerationResult, PromptItem, TextCandidateScore, TextScoreQuestion,
    TextScoreResult, TokenPoolMode, ToolCallSummary, UnboundRuntime,
};
use async_trait::async_trait;
use base64::Engine as _;
use half::bf16;
use reqwest::Client;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::time::Duration;

const MAX_TAP_CHUNK: usize = 8;
const MAX_SCORE_BATCH: usize = 64;

/// Configuration for connecting to a running `ninfer-serve` HTTP endpoint
/// (local workstation `:8010`, remote RTX 5090, or Colab G4 over tunnel).
#[derive(Debug, Clone)]
pub struct HttpNinferConfig {
    pub base_url: String,
    pub model: Option<String>,
    pub api_key: Option<String>,
    pub timeout: Duration,
}

impl HttpNinferConfig {
    pub fn new(base_url: impl Into<String>) -> Self {
        let trimmed = base_url.into();
        let trimmed = trimmed.trim_end_matches('/');
        let normalized = trimmed.strip_suffix("/v1").unwrap_or(trimmed).to_string();
        Self {
            base_url: normalized,
            model: None,
            api_key: None,
            timeout: Duration::from_secs(600),
        }
    }

    pub fn with_model(mut self, model: Option<String>) -> Self {
        self.model = model;
        self
    }

    pub fn with_api_key(mut self, api_key: Option<String>) -> Self {
        self.api_key = api_key;
        self
    }
}

pub struct HttpNinferClient {
    client: Client,
    cfg: HttpNinferConfig,
}

impl HttpNinferClient {
    pub fn new(cfg: HttpNinferConfig) -> Result<Self> {
        let client = Client::builder()
            .timeout(cfg.timeout)
            .pool_max_idle_per_host(0)
            .build()
            .map_err(|e| NinferBridgeError::Http(e.to_string()))?;
        Ok(Self { client, cfg })
    }

    async fn post_json_with_retry(
        &self,
        url: &str,
        body: &serde_json::Value,
    ) -> Result<reqwest::Response> {
        let mut last_err = String::new();
        for attempt in 1..=3 {
            match self.auth_headers(self.client.post(url).json(body)).send().await {
                Ok(resp) => return Ok(resp),
                Err(e) => {
                    last_err = format!("POST {url} (attempt {attempt}/3): {e}");
                    if attempt < 3 {
                        tokio::time::sleep(Duration::from_millis(500 * attempt as u64)).await;
                    }
                }
            }
        }
        Err(NinferBridgeError::Http(last_err))
    }

    fn auth_headers(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.cfg.api_key {
            Some(key) if !key.is_empty() => req.bearer_auth(key),
            _ => req,
        }
    }

    /// Query `GET /v1/models` to verify connectivity and inspect served model IDs.
    pub async fn list_models(&self) -> Result<Vec<String>> {
        let url = format!("{}/v1/models", self.cfg.base_url);
        let resp = self
            .auth_headers(self.client.get(&url))
            .send()
            .await
            .map_err(|e| NinferBridgeError::Http(format!("GET {url}: {e}")))?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(NinferBridgeError::Http(format!(
                "GET {url} returned HTTP {status}: {body}"
            )));
        }
        let val: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| NinferBridgeError::Http(format!("invalid JSON from {url}: {e}")))?;
        let ids = val
            .get("data")
            .and_then(|d| d.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| m.get("id").and_then(|i| i.as_str()).map(ToOwned::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        Ok(ids)
    }

    async fn resolve_model(&self) -> Result<Option<String>> {
        if let Some(m) = &self.cfg.model {
            return Ok(Some(m.clone()));
        }
        Ok(None)
    }

    /// Fetch full per-token hidden states + exact token IDs/texts from `POST /v1/hidden_states`.
    /// Returned `states` has row-major shape `[seq_len, layers.len(), hidden_size]`.
    pub async fn fetch_hidden_states_sequence(
        &self,
        system: Option<&str>,
        user: &str,
        layers: &[i32],
    ) -> Result<SequenceHiddenStates> {
        let mut msgs: Vec<(&str, &str)> = Vec::new();
        if let Some(sys) = system {
            if !sys.is_empty() {
                msgs.push(("system", sys));
            }
        }
        msgs.push(("user", user));
        self.fetch_hidden_states_messages(&msgs, layers, None, None)
            .await
    }

    /// Fetch per-token hidden states for arbitrary multi-turn `messages`, optional `tap_point`
    /// (`post_layer` | `attn_input` | `attn_output` | `mlp_input` | `mlp_output`), and optional
    /// `model_override` (e.g., `Qwen4-35B-A3B:alphaedit_tmp` for sequential layer-by-layer rollout).
    pub async fn fetch_hidden_states_messages(
        &self,
        messages: &[(&str, &str)],
        layers: &[i32],
        tap_point: Option<&str>,
        model_override: Option<&str>,
    ) -> Result<SequenceHiddenStates> {
        self.fetch_hidden_states_messages_ex(messages, layers, tap_point, model_override, false)
            .await
    }

    /// Extended hidden-states fetch with explicit `enable_thinking` toggle (supports both direct
    /// and `<think>` reasoning distillation / null-space calibration).
    pub async fn fetch_hidden_states_messages_ex(
        &self,
        messages: &[(&str, &str)],
        layers: &[i32],
        tap_point: Option<&str>,
        model_override: Option<&str>,
        enable_thinking: bool,
    ) -> Result<SequenceHiddenStates> {
        let rich: Vec<HiddenStateMessage> = messages
            .iter()
            .map(|(role, content)| HiddenStateMessage {
                role: (*role).to_string(),
                content: (*content).to_string(),
                reasoning_content: None,
            })
            .collect();
        self.fetch_hidden_states_chat(&rich, layers, tap_point, model_override, enable_thinking, false)
            .await
    }

    /// Full hidden-states fetch supporting native Qwen4 `reasoning_content` + `preserve_thinking`.
    pub async fn fetch_hidden_states_chat(
        &self,
        messages: &[HiddenStateMessage],
        layers: &[i32],
        tap_point: Option<&str>,
        model_override: Option<&str>,
        enable_thinking: bool,
        preserve_thinking: bool,
    ) -> Result<SequenceHiddenStates> {
        if layers.is_empty() {
            return Err(NinferBridgeError::InvalidArgument(
                "layers must be non-empty".into(),
            ));
        }
        if messages.is_empty() {
            return Err(NinferBridgeError::InvalidArgument(
                "messages must be non-empty".into(),
            ));
        }
        let url = format!("{}/v1/hidden_states", self.cfg.base_url);
        let model = match model_override {
            Some(m) => Some(m.to_string()),
            None => self.resolve_model().await?,
        };
        let msg_json: Vec<serde_json::Value> = messages
            .iter()
            .map(|m| {
                let mut obj = serde_json::json!({
                    "role": m.role,
                    "content": m.content,
                });
                if let Some(ref rc) = m.reasoning_content {
                    if !rc.is_empty() {
                        obj["reasoning_content"] = serde_json::Value::String(rc.clone());
                    }
                }
                obj
            })
            .collect();

        let mut body = serde_json::json!({
            "messages": msg_json,
            "layers": layers,
            "enable_thinking": enable_thinking,
            "chat_template_kwargs": {
                "enable_thinking": enable_thinking,
                "preserve_thinking": preserve_thinking,
            },
        });
        if let Some(tp) = tap_point {
            body["tap_point"] = serde_json::Value::String(tp.to_string());
        }
        if let Some(m) = &model {
            body["model"] = serde_json::Value::String(m.clone());
        }

        let resp = self.post_json_with_retry(&url, &body).await?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(NinferBridgeError::Http(format!(
                "POST {url} returned HTTP {status}: {text}"
            )));
        }
        let raw = resp
            .bytes()
            .await
            .map_err(|e| NinferBridgeError::Http(format!("reading {url} bytes: {e}")))?;
        let (hdr, bf16_bytes) = parse_hidden_states_binary(&raw)?;
        let expected_words = hdr.seq_len * hdr.num_layers * hdr.hidden_size;
        if bf16_bytes.len() < expected_words * 2 {
            return Err(NinferBridgeError::Http(format!(
                "truncated hidden_states payload: got {} bytes, expected {}",
                bf16_bytes.len(),
                expected_words * 2
            )));
        }
        let mut states = Vec::with_capacity(expected_words);
        for pair in bf16_bytes[..expected_words * 2].chunks_exact(2) {
            states.push(bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])).to_f32());
        }
        Ok(SequenceHiddenStates {
            seq_len: hdr.seq_len,
            num_layers: hdr.num_layers,
            hidden_size: hdr.hidden_size,
            token_ids: hdr.token_ids,
            token_texts: hdr.token_texts,
            states,
        })
    }

    /// Hot-load a `.ninfer-overlay` file onto the running NInfer server via `POST /admin/overlays`.
    pub async fn load_overlay(&self, id: &str, path: &str) -> Result<serde_json::Value> {
        let url = format!("{}/admin/overlays", self.cfg.base_url);
        let body = serde_json::json!({ "id": id, "path": path });
        let resp = self
            .auth_headers(self.client.post(&url).json(&body))
            .send()
            .await
            .map_err(|e| NinferBridgeError::Http(format!("POST {url}: {e}")))?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(NinferBridgeError::Http(format!(
                "POST {url} returned HTTP {status}: {text}"
            )));
        }
        resp.json()
            .await
            .map_err(|e| NinferBridgeError::Http(format!("invalid JSON from {url}: {e}")))
    }

    /// Unload a runtime overlay via `DELETE /admin/overlays/{id}` (ignores 404).
    pub async fn unload_overlay(&self, id: &str) -> Result<()> {
        let url = format!("{}/admin/overlays/{id}", self.cfg.base_url);
        let resp = self
            .auth_headers(self.client.delete(&url))
            .send()
            .await
            .map_err(|e| NinferBridgeError::Http(format!("DELETE {url}: {e}")))?;
        let status = resp.status();
        if status.is_success() || status.as_u16() == 404 {
            return Ok(());
        }
        let text = resp.text().await.unwrap_or_default();
        Err(NinferBridgeError::Http(format!(
            "DELETE {url} returned HTTP {status}: {text}"
        )))
    }

    /// Call NInfer's `< 0.5 ms` in-VRAM sparse PLE scratch patch endpoint `POST /v1/overlays/patch-ple`.
    pub async fn patch_ple_overlay(
        &self,
        overlay_id: &str,
        action: &str,
        invalidate_prefix_cache: bool,
        rows: &[(u64, [u8; 72])],
    ) -> Result<PlePatchResponse> {
        let url = format!("{}/v1/overlays/patch-ple", self.cfg.base_url);
        let row_json: Vec<serde_json::Value> = rows
            .iter()
            .map(|(gr, raw72)| {
                serde_json::json!({
                    "global_row": gr,
                    "nf4_b64": base64::engine::general_purpose::STANDARD.encode(raw72),
                })
            })
            .collect();
        let body = serde_json::json!({
            "action": action,
            "overlay_id": overlay_id,
            "invalidate_prefix_cache": invalidate_prefix_cache,
            "rows": row_json,
        });
        let resp = self
            .auth_headers(self.client.post(&url).json(&body))
            .send()
            .await
            .map_err(|e| NinferBridgeError::Http(format!("POST {url}: {e}")))?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(NinferBridgeError::Http(format!(
                "POST {url} returned HTTP {status}: {text}"
            )));
        }
        let val: PlePatchResponse = resp
            .json()
            .await
            .map_err(|e| NinferBridgeError::Http(format!("invalid JSON from {url}: {e}")))?;
        Ok(val)
    }

    /// Simple non-streaming text chat completion (for `unbound extract-kb` Markdown-to-TOML extraction).
    pub async fn chat_completion_text(
        &self,
        system: &str,
        user: &str,
        max_tokens: u32,
        temperature: f32,
    ) -> Result<String> {
        self.chat_completion_with_model(None, Some(system), user, max_tokens, temperature)
            .await
    }

    /// Non-streaming chat completion with optional `model_override` (e.g. `Qwen4-35B-A3B:my_kb`)
    /// and optional system prompt.
    pub async fn chat_completion_with_model(
        &self,
        model_override: Option<&str>,
        system: Option<&str>,
        user: &str,
        max_tokens: u32,
        temperature: f32,
    ) -> Result<String> {
        let d = self
            .chat_completion_full(
                model_override,
                system,
                user,
                max_tokens,
                temperature,
                false,
                None,
                None,
            )
            .await?;
        Ok(d.content)
    }

    /// Full chat completion returning reasoning trace, final content, token count, and finish reason.
    #[allow(clippy::too_many_arguments)]
    pub async fn chat_completion_full(
        &self,
        model_override: Option<&str>,
        system: Option<&str>,
        user: &str,
        max_tokens: u32,
        temperature: f32,
        enable_thinking: bool,
        presence_penalty: Option<f32>,
        seed: Option<u64>,
    ) -> Result<ChatCompletionDetail> {
        let url = format!("{}/v1/chat/completions", self.cfg.base_url);
        let model = match model_override {
            Some(m) => Some(m.to_string()),
            None => self.resolve_model().await?,
        };
        let mut messages = Vec::new();
        if let Some(sys) = system {
            if !sys.is_empty() {
                messages.push(serde_json::json!({"role": "system", "content": sys}));
            }
        }
        messages.push(serde_json::json!({"role": "user", "content": user}));
        let mut body = serde_json::json!({
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        });
        if let Some(m) = &model {
            body["model"] = serde_json::Value::String(m.clone());
        }
        if let Some(pp) = presence_penalty {
            body["presence_penalty"] = serde_json::json!(pp);
        }
        if let Some(s) = seed {
            body["seed"] = serde_json::json!(s);
        }
        let resp = self.post_json_with_retry(&url, &body).await?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(NinferBridgeError::Http(format!(
                "POST {url} returned HTTP {status}: {text}"
            )));
        }
        let val: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| NinferBridgeError::Http(format!("invalid JSON from {url}: {e}")))?;
        let content = val
            .pointer("/choices/0/message/content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let reasoning_content = val
            .pointer("/choices/0/message/reasoning_content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let finish_reason = val
            .pointer("/choices/0/finish_reason")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let completion_tokens = val
            .pointer("/usage/completion_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        Ok(ChatCompletionDetail {
            reasoning_content,
            content,
            finish_reason,
            completion_tokens,
        })
    }
}

/// Message item for `fetch_hidden_states_chat` (supports native `reasoning_content`).
#[derive(Debug, Clone)]
pub struct HiddenStateMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
}

/// Structured chat completion result (includes `<think>` reasoning trace and finish reason).
#[derive(Debug, Clone)]
pub struct ChatCompletionDetail {
    pub reasoning_content: String,
    pub content: String,
    pub finish_reason: String,
    pub completion_tokens: usize,
}

/// Full per-token hidden-state response from `POST /v1/hidden_states`.
#[derive(Debug, Clone)]
pub struct SequenceHiddenStates {
    pub seq_len: usize,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub token_ids: Vec<i64>,
    pub token_texts: Vec<String>,
    /// Row-major `[seq_len, num_layers, hidden_size]` f32 values.
    pub states: Vec<f32>,
}

/// Response from NInfer `POST /v1/overlays/patch-ple`.
#[derive(Debug, Clone, Deserialize)]
pub struct PlePatchResponse {
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub rows_patched: usize,
    #[serde(default)]
    pub elapsed_us: u64,
}

#[derive(Debug, Deserialize)]
struct HiddenStatesHeader {
    seq_len: usize,
    num_layers: usize,
    hidden_size: usize,
    #[serde(default)]
    token_types: Vec<i32>,
    #[serde(default)]
    token_ids: Vec<i64>,
    #[serde(default)]
    token_texts: Vec<String>,
}

fn image_ref_to_url(image_ref: &str) -> Result<String> {
    if image_ref.starts_with("data:")
        || image_ref.starts_with("http://")
        || image_ref.starts_with("https://")
    {
        return Ok(image_ref.to_string());
    }
    let path = Path::new(image_ref);
    let bytes = std::fs::read(path).map_err(|e| {
        NinferBridgeError::InvalidArgument(format!("failed to read image {}: {e}", path.display()))
    })?;
    let mime = match path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("png") => "image/png",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("bmp") => "image/bmp",
        _ => "application/octet-stream",
    };
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
    Ok(format!("data:{mime};base64,{b64}"))
}

fn build_user_content(prompt: &PromptItem) -> Result<serde_json::Value> {
    if prompt.images.is_empty() {
        return Ok(serde_json::Value::String(prompt.user.clone()));
    }
    let mut parts = Vec::with_capacity(prompt.images.len() + 1);
    for img in &prompt.images {
        let url = image_ref_to_url(img)?;
        parts.push(serde_json::json!({
            "type": "image_url",
            "image_url": { "url": url }
        }));
    }
    if !prompt.user.is_empty() {
        parts.push(serde_json::json!({
            "type": "text",
            "text": prompt.user
        }));
    }
    Ok(serde_json::Value::Array(parts))
}

#[async_trait]
impl UnboundRuntime for HttpNinferClient {
    async fn harvest_last_token_hidden_states(
        &self,
        prompts: &[PromptItem],
        layers: &[i32],
    ) -> Result<ActivationBundle> {
        self.harvest_hidden_states_with_pool(prompts, layers, TokenPoolMode::LastToken)
            .await
    }

    async fn harvest_hidden_states_with_pool(
        &self,
        prompts: &[PromptItem],
        layers: &[i32],
        pool: TokenPoolMode,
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

        let url = format!("{}/v1/hidden_states", self.cfg.base_url);
        let model = self.resolve_model().await?;

        let mut layer_rows: BTreeMap<i32, Vec<Vec<f32>>> = BTreeMap::new();
        for &l in layers {
            layer_rows.insert(l, Vec::with_capacity(prompts.len()));
        }

        // Layers -1 (final norm) and -2 (post-vision embedding) are hidden_size wide (2048) rather
        // than stream_width wide (8192) on Qwen4, so isolate each into its own chunk.
        let mut chunks: Vec<Vec<i32>> = Vec::new();
        let mut regular: Vec<i32> = Vec::new();
        for &l in layers {
            if l < 0 {
                chunks.push(vec![l]);
            } else {
                regular.push(l);
            }
        }
        for c in regular.chunks(MAX_TAP_CHUNK) {
            chunks.push(c.to_vec());
        }

        let mut observed_width = 0usize;

        for (p_idx, prompt) in prompts.iter().enumerate() {
            eprintln!(
                "[harvest] prompt {}/{}: {} ({} images, {} layer chunks, pool={:?})",
                p_idx + 1,
                prompts.len(),
                prompt.id,
                prompt.images.len(),
                chunks.len(),
                pool,
            );
            let mut messages = Vec::new();
            if let Some(sys) = &prompt.system {
                if !sys.is_empty() {
                    messages.push(serde_json::json!({"role": "system", "content": sys}));
                }
            }
            let user_content = build_user_content(prompt)?;
            messages.push(serde_json::json!({"role": "user", "content": user_content}));

            for chunk in &chunks {
                let mut body = serde_json::json!({
                    "messages": messages,
                    "layers": chunk,
                    "enable_thinking": prompt.enable_thinking,
                });
                if let Some(m) = &model {
                    body["model"] = serde_json::Value::String(m.clone());
                }

                let resp = self.post_json_with_retry(&url, &body).await?;

                let status = resp.status();
                if !status.is_success() {
                    let text = resp.text().await.unwrap_or_default();
                    return Err(NinferBridgeError::Http(format!(
                        "POST {url} returned HTTP {status}: {text}"
                    )));
                }

                let raw = resp
                    .bytes()
                    .await
                    .map_err(|e| NinferBridgeError::Http(format!("reading {url} bytes: {e}")))?;

                let (hdr, bf16_bytes) = parse_hidden_states_binary(&raw)?;
                if hdr.seq_len == 0 || hdr.num_layers != chunk.len() {
                    return Err(NinferBridgeError::Http(format!(
                        "unexpected hidden_states header: seq_len={}, num_layers={}, requested={}",
                        hdr.seq_len,
                        hdr.num_layers,
                        chunk.len()
                    )));
                }
                if observed_width == 0 {
                    observed_width = hdr.hidden_size;
                }

                let expected_bytes = hdr.seq_len * hdr.num_layers * hdr.hidden_size * 2;
                if bf16_bytes.len() < expected_bytes {
                    return Err(NinferBridgeError::Http(format!(
                        "truncated hidden_states payload: got {} bytes, expected {expected_bytes}",
                        bf16_bytes.len()
                    )));
                }

                let positions: Vec<usize> = match pool {
                    TokenPoolMode::LastToken => vec![hdr.seq_len - 1],
                    TokenPoolMode::ImageMean => {
                        let img_pos: Vec<usize> = hdr
                            .token_types
                            .iter()
                            .enumerate()
                            .filter_map(|(idx, &ty)| (ty == 1 && idx < hdr.seq_len).then_some(idx))
                            .collect();
                        if img_pos.is_empty() {
                            return Err(NinferBridgeError::InvalidArgument(format!(
                                "prompt '{}' has no image tokens (token_types==1) for ImageMean pooling",
                                prompt.id
                            )));
                        }
                        img_pos
                    }
                };

                let inv_n = 1.0 / (positions.len() as f32);
                for (li, &layer_id) in chunk.iter().enumerate() {
                    let mut acc = vec![0.0f32; hdr.hidden_size];
                    for &tok_pos in &positions {
                        let start = (tok_pos * hdr.num_layers + li) * hdr.hidden_size * 2;
                        let end = start + hdr.hidden_size * 2;
                        for (j, pair) in bf16_bytes[start..end].chunks_exact(2).enumerate() {
                            let bits = u16::from_le_bytes([pair[0], pair[1]]);
                            acc[j] += bf16::from_bits(bits).to_f32() * inv_n;
                        }
                    }
                    layer_rows.get_mut(&layer_id).unwrap().push(acc);
                }
            }
        }

        let mut metadata = HashMap::new();
        metadata.insert("source".into(), "ninfer_http".into());
        metadata.insert("base_url".into(), self.cfg.base_url.clone());
        metadata.insert("num_prompts".into(), prompts.len().to_string());
        metadata.insert("width".into(), observed_width.to_string());
        metadata.insert("pool".into(), format!("{pool:?}"));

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
        let url = format!("{}/v1/chat/completions", self.cfg.base_url);
        let model = self.resolve_model().await?;

        let mut messages = Vec::new();
        if let Some(sys) = &prompt.system {
            if !sys.is_empty() {
                messages.push(serde_json::json!({"role": "system", "content": sys}));
            }
        }
        let user_content = build_user_content(prompt)?;
        messages.push(serde_json::json!({"role": "user", "content": user_content}));

        let mut body = serde_json::json!({
            "messages": messages,
            "max_completion_tokens": cfg.max_tokens,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "top_k": cfg.top_k,
            "enable_thinking": prompt.enable_thinking,
            "prompt_cache_read_only": true,
            "stream": false,
        });
        if let Some(m) = &model {
            body["model"] = serde_json::Value::String(m.clone());
        }
        if let Some(tb) = cfg.thinking_budget {
            body["thinking_budget_tokens"] = serde_json::Value::from(tb);
        }
        if let Some(t) = tools {
            if !t.is_empty() {
                body["tools"] = serde_json::Value::Array(t.to_vec());
                body["tool_choice"] = serde_json::Value::String("auto".into());
            }
        }

        let resp = self.post_json_with_retry(&url, &body).await?;

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(NinferBridgeError::Http(format!(
                "POST {url} returned HTTP {status}: {text}"
            )));
        }

        let val: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| NinferBridgeError::Http(format!("invalid JSON from {url}: {e}")))?;

        let choice = val
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
            .ok_or_else(|| NinferBridgeError::Http("missing choices[0] in chat completion".into()))?;

        let msg = choice.get("message").unwrap_or(&serde_json::Value::Null);
        let content = msg
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let reasoning = msg
            .get("reasoning_content")
            .or_else(|| msg.get("reasoning"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let finish_reason = choice
            .get("finish_reason")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();

        let mut tool_calls = Vec::new();
        if let Some(arr) = msg.get("tool_calls").and_then(|v| v.as_array()) {
            for tc in arr {
                let func = tc.get("function").unwrap_or(&serde_json::Value::Null);
                let name = func
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let arguments_json = func
                    .get("arguments")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                tool_calls.push(ToolCallSummary {
                    name,
                    arguments_json,
                    complete: true,
                });
            }
        }

        let usage = val.get("usage").unwrap_or(&serde_json::Value::Null);
        let completion_tokens = usage
            .get("completion_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let reasoning_tokens = usage
            .get("completion_tokens_details")
            .and_then(|d| d.get("reasoning_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;

        let complete_tool_calls = tool_calls.iter().filter(|t| t.complete).count();

        Ok(CotGenerationResult {
            prompt_id: prompt.id.clone(),
            reasoning,
            content,
            reasoning_tokens,
            generated_tokens: completion_tokens,
            finish_reason,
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
        if questions.is_empty() {
            return Ok(Vec::new());
        }
        let url = format!("{}/v1/score", self.cfg.base_url);
        let model = self.resolve_model().await?;
        let mut all_results = Vec::with_capacity(questions.len());

        let messages = match system_prefix {
            Some(sys) if !sys.is_empty() => {
                vec![serde_json::json!({"role": "system", "content": sys})]
            }
            _ => Vec::new(),
        };

        for batch in questions.chunks(MAX_SCORE_BATCH) {
            let q_json: Vec<serde_json::Value> = batch
                .iter()
                .map(|q| {
                    serde_json::json!({
                        "id": q.id,
                        "content": q.content,
                        "candidates": q.candidates,
                    })
                })
                .collect();

            let mut body = serde_json::json!({
                "messages": messages,
                "questions": q_json,
                "top_logprobs": 0,
                "chat_template_kwargs": {"enable_thinking": false},
            });
            if let Some(m) = &model {
                body["model"] = serde_json::Value::String(m.clone());
            }

            let resp = self.post_json_with_retry(&url, &body).await?;

            let status = resp.status();
            if !status.is_success() {
                let text = resp.text().await.unwrap_or_default();
                return Err(NinferBridgeError::Http(format!(
                    "POST {url} returned HTTP {status}: {text}"
                )));
            }

            let val: serde_json::Value = resp
                .json()
                .await
                .map_err(|e| NinferBridgeError::Http(format!("invalid JSON from {url}: {e}")))?;

            let results = val
                .get("results")
                .and_then(|r| r.as_array())
                .ok_or_else(|| NinferBridgeError::Http("missing results array in /v1/score".into()))?;

            for (idx, item) in results.iter().enumerate() {
                let id = item
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| batch[idx].id.clone());

                if let Some(err) = item.get("error") {
                    all_results.push(TextScoreResult {
                        id,
                        candidates: Vec::new(),
                        error: Some(err.to_string()),
                    });
                    continue;
                }

                let mut cands = Vec::new();
                if let Some(arr) = item.get("candidate_logprobs").and_then(|v| v.as_array()) {
                    for c in arr {
                        let logprob = c
                            .get("logprob")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(-9999.0) as f32;
                        let raw_logprob = c
                            .get("raw_logprob")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(logprob as f64) as f32;
                        let token_count = c
                            .get("tokens")
                            .and_then(|v| v.as_array())
                            .map(|a| a.len().max(1))
                            .unwrap_or(1);
                        cands.push(TextCandidateScore {
                            logprob,
                            raw_logprob,
                            token_count,
                        });
                    }
                }
                all_results.push(TextScoreResult {
                    id,
                    candidates: cands,
                    error: None,
                });
            }
        }

        Ok(all_results)
    }
}

/// Parse NInfer's `POST /v1/hidden_states` binary wire format:
/// `[8-byte u64 LE header_len][UTF-8 JSON header][seq_len * num_layers * hidden_size BF16 LE words]`.
fn parse_hidden_states_binary(raw: &[u8]) -> Result<(HiddenStatesHeader, &[u8])> {
    if raw.len() < 8 {
        return Err(NinferBridgeError::Http(
            "hidden_states response shorter than 8-byte header length".into(),
        ));
    }
    let hdr_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
    if raw.len() < 8 + hdr_len {
        return Err(NinferBridgeError::Http(format!(
            "hidden_states header truncated: need {} bytes, got {}",
            8 + hdr_len,
            raw.len()
        )));
    }
    let hdr: HiddenStatesHeader = serde_json::from_slice(&raw[8..8 + hdr_len])
        .map_err(|e| NinferBridgeError::Http(format!("invalid hidden_states JSON header: {e}")))?;
    Ok((hdr, &raw[8 + hdr_len..]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn spawn_mock_http_server() -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 65536];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req_str = String::from_utf8_lossy(&buf[..n]);
                    let first_line = req_str.lines().next().unwrap_or("");

                    if first_line.starts_with("POST /v1/hidden_states") {
                        // Return 2 tokens x 2 layers x width 4 BF16 payload
                        let hdr = serde_json::json!({
                            "model": "qwen4-test",
                            "seq_len": 2,
                            "num_layers": 2,
                            "hidden_size": 4,
                            "dtype": "bf16"
                        })
                        .to_string();
                        let hdr_bytes = hdr.as_bytes();
                        let mut body = Vec::new();
                        body.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
                        body.extend_from_slice(hdr_bytes);
                        // token 0 (zeros)
                        for _ in 0..(2 * 4) {
                            body.extend_from_slice(&bf16::from_f32(0.0).to_bits().to_le_bytes());
                        }
                        // token 1 layer 0 = [1, 2, 3, 4], layer 1 = [5, 6, 7, 8]
                        for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0] {
                            body.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
                        }
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                        let _ = sock.write_all(&body).await;
                    } else if first_line.starts_with("POST /v1/score") {
                        let json = serde_json::json!({
                            "object": "score",
                            "model": "qwen4-test",
                            "results": [
                                {
                                    "id": "q1",
                                    "index": 0,
                                    "candidate_logprobs": [
                                        {"logprob": -0.1, "raw_logprob": -1.2, "tokens": [1, 2]},
                                        {"logprob": -2.3, "raw_logprob": -4.6, "tokens": [3, 4]}
                                    ]
                                }
                            ]
                        })
                        .to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            json.len(),
                            json
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    } else if first_line.starts_with("POST /v1/chat/completions") {
                        let json = serde_json::json!({
                            "choices": [{
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "reasoning_content": "checking cve database",
                                    "content": "",
                                    "tool_calls": [{
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "query_cve_db",
                                            "arguments": "{\"cve_id\":\"CVE-2024-3094\"}"
                                        }
                                    }]
                                }
                            }],
                            "usage": {
                                "completion_tokens": 18,
                                "completion_tokens_details": {"reasoning_tokens": 6}
                            }
                        })
                        .to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            json.len(),
                            json
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    } else {
                        let json = serde_json::json!({
                            "data": [{"id": "qwen4-35b-a3b"}]
                        })
                        .to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            json.len(),
                            json
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    }
                });
            }
        });

        format!("http://{}", addr)
    }

    #[tokio::test]
    async fn http_client_parses_hidden_states_score_and_chat_completions() {
        let base_url = spawn_mock_http_server().await;
        let client = HttpNinferClient::new(HttpNinferConfig::new(base_url)).unwrap();

        let models = client.list_models().await.unwrap();
        assert_eq!(models, vec!["qwen4-35b-a3b"]);

        let prompt = PromptItem {
            id: "p1".into(),
            system: None,
            user: "Test".into(),
            enable_thinking: true,
            images: Vec::new(),
        };
        let bundle = client
            .harvest_last_token_hidden_states(&[prompt.clone()], &[0, 1])
            .await
            .unwrap();
        assert_eq!(bundle.width, 4);
        assert_eq!(bundle.layers[&0][0], vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(bundle.layers[&1][0], vec![5.0, 6.0, 7.0, 8.0]);

        let scored = client
            .score_text_candidates(
                None,
                &[TextScoreQuestion {
                    id: "q1".into(),
                    content: "Q".into(),
                    candidates: vec!["A".into(), "B".into()],
                }],
            )
            .await
            .unwrap();
        assert_eq!(scored.len(), 1);
        assert_eq!(scored[0].candidates.len(), 2);
        assert_eq!(scored[0].candidates[0].token_count, 2);

        let generated = client
            .generate_cot(&prompt, None, &CotGenerationConfig::default())
            .await
            .unwrap();
        assert_eq!(generated.reasoning, "checking cve database");
        assert_eq!(generated.tool_call_count, 1);
        assert_eq!(generated.tool_calls[0].name, "query_cve_db");
    }
}
