//! Unbound Studio — single-binary local web workbench (`axum` REST + SSE proxy + embedded SPA)
//! for building, simulating, composing, and live-testing NInfer overlays & `kb_cartridge_v1` packs.

use anyhow::{Context, Result};
use axum::body::Body;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use reqwest::Client;
use rust_embed::Embed;
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::RwLock;
use tower_http::cors::{Any, CorsLayer};
use tracing::info;
use unbound_engram::{
    CLIENT_TOOLS_SYSTEM_PROMPT, CompileKbConfig, build_kb_cartridge_manifest,
    score_cartridge_query,
};
use unbound_ninfer::{HttpNinferClient, HttpNinferConfig};
use unbound_pack::{
    KbCartridgeManifest, KbCartridgeOptions, OverlayHeaderMeta, inspect_overlay_file,
    write_kb_cartridge_overlay,
};

#[derive(Embed)]
#[folder = "../../studio/dist"]
struct StudioAssets;

#[derive(Debug, Clone)]
pub struct StudioConfig {
    pub host: String,
    pub port: u16,
    pub ninfer_url: String,
    pub overlay_dir: PathBuf,
    pub dev_dir: Option<PathBuf>,
    pub open_browser: bool,
}

impl Default for StudioConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8795,
            ninfer_url: "http://127.0.0.1:8010".to_string(),
            overlay_dir: PathBuf::from("./overlays"),
            dev_dir: None,
            open_browser: false,
        }
    }
}

struct MutableConfig {
    ninfer_url: String,
    overlay_dir: PathBuf,
}

#[derive(Clone)]
struct AppState {
    cfg: Arc<RwLock<MutableConfig>>,
    dev_dir: Option<PathBuf>,
    http: Client,
}

impl AppState {
    async fn ninfer_url(&self) -> String {
        self.cfg
            .read()
            .await
            .ninfer_url
            .trim_end_matches('/')
            .to_string()
    }

    async fn overlay_dir(&self) -> PathBuf {
        self.cfg.read().await.overlay_dir.clone()
    }
}

#[derive(Debug)]
struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = serde_json::json!({ "error": self.1 });
        (self.0, Json(body)).into_response()
    }
}

fn bad_req(msg: impl Into<String>) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, msg.into())
}

fn internal_err(msg: impl Into<String>) -> ApiError {
    ApiError(StatusCode::INTERNAL_SERVER_ERROR, msg.into())
}

fn upstream_err(status: StatusCode, msg: impl Into<String>) -> ApiError {
    ApiError(status, msg.into())
}

/// Start the Unbound Studio HTTP + SSE server.
pub async fn serve_studio(cfg: StudioConfig) -> Result<()> {
    let http = Client::builder()
        .timeout(Duration::from_secs(600))
        .pool_max_idle_per_host(0)
        .build()
        .context("failed building HTTP client")?;

    let state = AppState {
        cfg: Arc::new(RwLock::new(MutableConfig {
            ninfer_url: cfg.ninfer_url.clone(),
            overlay_dir: cfg.overlay_dir.clone(),
        })),
        dev_dir: cfg.dev_dir.clone(),
        http,
    };

    let app = build_router(state);
    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port)
        .parse()
        .with_context(|| format!("invalid bind address {}:{}", cfg.host, cfg.port))?;
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed binding Unbound Studio on {addr}"))?;

    let url = format!("http://{}:{}", cfg.host, cfg.port);
    info!(
        url = %url,
        ninfer_url = %cfg.ninfer_url,
        overlay_dir = %cfg.overlay_dir.display(),
        "Unbound Studio listening"
    );
    println!("Unbound Studio -> {url}");
    println!("  Engine server : {}", cfg.ninfer_url);
    println!("  Overlay dir   : {}", cfg.overlay_dir.display());

    if cfg.open_browser {
        #[cfg(target_os = "windows")]
        {
            let _ = std::process::Command::new("cmd")
                .args(["/C", "start", "", &url])
                .spawn();
        }
    }

    axum::serve(listener, app).await?;
    Ok(())
}

fn build_router(state: AppState) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    Router::new()
        .route("/api/status", get(handle_status))
        .route("/api/config", post(handle_update_config))
        .route("/api/overlays/disk", get(handle_disk_overlays))
        .route("/api/overlays/inspect", get(handle_inspect_overlay))
        .route("/api/overlays/mount", post(handle_mount_overlay))
        .route("/api/overlays/default", post(handle_default_overlays))
        .route("/api/overlays/{id}", delete(handle_unmount_overlay))
        .route("/api/kb/preview", post(handle_kb_preview))
        .route("/api/kb/simulate", post(handle_kb_simulate))
        .route("/api/kb/compile", post(handle_kb_compile))
        .route("/api/chat/stream", post(handle_chat_stream))
        .route("/api/stress/run", post(handle_stress_run))
        .fallback(get(handle_static_asset))
        .layer(cors)
        .with_state(state)
}

#[derive(Debug, Clone, Deserialize)]
struct LlamaLoraEntry {
    id: usize,
    path: String,
    scale: f32,
}

#[derive(Debug, Clone)]
struct MappedLlamaAdapter {
    slot: usize,
    overlay_id: String,
    path: String,
    scale: f32,
}

#[derive(Debug, Clone)]
enum DetectedBackend {
    NInfer(serde_json::Value),
    LlamaServer(Vec<MappedLlamaAdapter>),
    Unknown,
}

fn derive_llama_adapter_id(path: &str, slot: usize, used: &mut HashSet<String>) -> String {
    let fname = Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(path);
    let mut stem = fname.to_string();
    for suffix in [".lora.gguf", ".gguf"] {
        if stem.to_ascii_lowercase().ends_with(suffix) {
            stem.truncate(stem.len() - suffix.len());
            break;
        }
    }
    let base = sanitize_id(&stem);
    let mut candidate = if base.is_empty() {
        format!("lora_{slot}")
    } else {
        base
    };
    if !used.insert(candidate.clone()) {
        candidate = format!("{candidate}_{slot}");
        used.insert(candidate.clone());
    }
    candidate
}

fn map_llama_adapters(entries: &[LlamaLoraEntry]) -> Vec<MappedLlamaAdapter> {
    let mut used = HashSet::new();
    entries
        .iter()
        .map(|e| MappedLlamaAdapter {
            slot: e.id,
            overlay_id: derive_llama_adapter_id(&e.path, e.id, &mut used),
            path: e.path.clone(),
            scale: e.scale,
        })
        .collect()
}

async fn detect_backend(http: &Client, base: &str) -> DetectedBackend {
    if let Ok(r) = http
        .get(format!("{base}/admin/overlays"))
        .timeout(Duration::from_secs(3))
        .send()
        .await
    {
        if r.status().is_success() {
            if let Ok(v) = r.json::<serde_json::Value>().await {
                if v.is_object() {
                    return DetectedBackend::NInfer(v);
                }
            }
        }
    }
    if let Ok(r) = http
        .get(format!("{base}/lora-adapters"))
        .timeout(Duration::from_secs(3))
        .send()
        .await
    {
        if r.status().is_success() {
            if let Ok(entries) = r.json::<Vec<LlamaLoraEntry>>().await {
                return DetectedBackend::LlamaServer(map_llama_adapters(&entries));
            }
        }
    }
    DetectedBackend::Unknown
}

fn build_llama_admin_json(
    adapters: &[MappedLlamaAdapter],
    base_model_id: Option<&str>,
) -> serde_json::Value {
    let mut overlays = Vec::with_capacity(adapters.len());
    let mut default_overlays = Vec::new();
    for a in adapters {
        let mut layer_count: Option<u64> = None;
        let mut max_rank: Option<u64> = None;
        let mut file_bytes: Option<u64> = None;
        let mut display_name = a.overlay_id.clone();

        let p = Path::new(&a.path);
        if p.is_file() {
            if let Ok(info) = inspect_overlay_file(p) {
                file_bytes = info.get("file_bytes").and_then(|v| v.as_u64());
                layer_count = info.get("layer_count").and_then(|v| v.as_u64());
                max_rank = info.get("max_rank").and_then(|v| v.as_u64());
                if let Some(n) = info.pointer("/metadata/name").and_then(|v| v.as_str()) {
                    if !n.is_empty() {
                        display_name = n.to_string();
                    }
                }
            } else if let Ok(md) = std::fs::metadata(p) {
                file_bytes = Some(md.len());
            }
        }

        let ui_default_scale = if a.scale.abs() > 1e-6 { a.scale } else { 1.0 };
        if a.scale.abs() > 1e-6 {
            default_overlays.push(serde_json::json!({
                "id": a.overlay_id,
                "scale": a.scale,
            }));
        }
        overlays.push(serde_json::json!({
            "id": a.overlay_id,
            "name": display_name,
            "kind": "gguf_lora_v1",
            "slot": a.slot,
            "path": a.path,
            "file_bytes": file_bytes,
            "vram_bytes": file_bytes,
            "layer_count": layer_count,
            "max_rank": max_rank,
            "default_scale": ui_default_scale,
            "live_scale": a.scale,
        }));
    }

    serde_json::json!({
        "backend": "llama_server",
        "model_id": base_model_id,
        "overlays": overlays,
        "default_overlays": default_overlays,
    })
}

/// Translate an Unbound Studio `model:overlay@scale` alias (or `model:stock`) into
/// `llama-server`'s native per-request `"lora": [{"id": slot, "scale": s}, ...]` array.
/// Always emits an explicit entry for every loaded adapter so per-request selections cleanly
/// override any server-wide defaults in `llama-server`.
fn rewrite_body_for_llama_server(
    body: &mut serde_json::Value,
    adapters: &[MappedLlamaAdapter],
) {
    let model_str = body
        .get("model")
        .and_then(|v| v.as_str())
        .map(ToOwned::to_owned);
    let has_ninfer_overlays = body.get("ninfer_overlays").is_some();

    let requested_spec = model_str
        .as_deref()
        .and_then(|m| m.split_once(':'))
        .map(|(base, spec)| (base.to_string(), spec.to_string()));

    let wants_override = requested_spec.is_some() || has_ninfer_overlays;
    if !wants_override {
        return;
    }

    let requested_pairs = parse_requested_overlay_ids(body);
    let mut slot_scales: HashMap<usize, f32> = HashMap::new();
    for a in adapters {
        slot_scales.insert(a.slot, 0.0);
    }
    for (req_id, scale) in &requested_pairs {
        if let Some(found) = adapters.iter().find(|a| {
            a.overlay_id.eq_ignore_ascii_case(req_id)
                || a.slot.to_string() == *req_id
        }) {
            slot_scales.insert(found.slot, *scale);
        }
    }

    let mut lora_arr: Vec<serde_json::Value> = adapters
        .iter()
        .map(|a| {
            serde_json::json!({
                "id": a.slot,
                "scale": slot_scales.get(&a.slot).copied().unwrap_or(0.0),
            })
        })
        .collect();
    lora_arr.sort_by_key(|v| v.get("id").and_then(|x| x.as_u64()).unwrap_or(0));

    if let Some(obj) = body.as_object_mut() {
        if let Some((base_model, _)) = requested_spec {
            obj.insert("model".to_string(), serde_json::Value::String(base_model));
        }
        obj.remove("ninfer_overlays");
        if !adapters.is_empty() {
            obj.insert("lora".to_string(), serde_json::Value::Array(lora_arr));
        }
    }
}

async fn handle_status(State(state): State<AppState>) -> Result<Json<serde_json::Value>, ApiError> {
    let base = state.ninfer_url().await;
    let overlay_dir = state.overlay_dir().await;

    let health = state
        .http
        .get(format!("{base}/health"))
        .timeout(Duration::from_secs(3))
        .send()
        .await;
    let (online, health_json) = match health {
        Ok(resp) if resp.status().is_success() => {
            let v = resp.json::<serde_json::Value>().await.unwrap_or_default();
            (true, v)
        }
        Ok(resp) => (
            false,
            serde_json::json!({ "status": "error", "http_status": resp.status().as_u16() }),
        ),
        Err(e) => (
            false,
            serde_json::json!({ "status": "offline", "error": e.to_string() }),
        ),
    };

    let (models, admin_overlays, backend_name) = if online {
        let mut m = match state
            .http
            .get(format!("{base}/v1/models"))
            .timeout(Duration::from_secs(5))
            .send()
            .await
        {
            Ok(r) if r.status().is_success() => r
                .json::<serde_json::Value>()
                .await
                .ok()
                .and_then(|v| v.get("data").cloned())
                .unwrap_or_else(|| serde_json::json!([])),
            _ => serde_json::json!([]),
        };
        match detect_backend(&state.http, &base).await {
            DetectedBackend::NInfer(mut o) => {
                if let Some(obj) = o.as_object_mut() {
                    obj.entry("backend".to_string())
                        .or_insert_with(|| serde_json::json!("ninfer"));
                }
                (m, o, "ninfer")
            }
            DetectedBackend::LlamaServer(adapters) => {
                let base_model_id = m
                    .as_array()
                    .and_then(|arr| arr.first())
                    .and_then(|item| item.get("id"))
                    .and_then(|v| v.as_str())
                    .map(ToOwned::to_owned);
                if let (Some(arr), Some(bm)) = (m.as_array_mut(), base_model_id.as_deref()) {
                    for a in &adapters {
                        arr.push(serde_json::json!({
                            "id": format!("{bm}:{}", a.overlay_id),
                            "object": "model",
                            "owned_by": "unbound-llama-lora",
                        }));
                    }
                }
                let admin = build_llama_admin_json(&adapters, base_model_id.as_deref());
                (m, admin, "llama_server")
            }
            DetectedBackend::Unknown => (m, serde_json::json!({ "backend": "unknown" }), "unknown"),
        }
    } else {
        (serde_json::json!([]), serde_json::json!({}), "offline")
    };

    Ok(Json(serde_json::json!({
        "online": online,
        "backend": backend_name,
        "ninfer_url": base,
        "overlay_dir": overlay_dir.display().to_string(),
        "health": health_json,
        "models": models,
        "admin": admin_overlays,
        "client_tools_prompt": CLIENT_TOOLS_SYSTEM_PROMPT,
    })))
}

#[derive(Deserialize)]
struct UpdateConfigReq {
    ninfer_url: Option<String>,
    overlay_dir: Option<String>,
}

async fn handle_update_config(
    State(state): State<AppState>,
    Json(req): Json<UpdateConfigReq>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let mut guard = state.cfg.write().await;
    if let Some(u) = req.ninfer_url {
        let trimmed = u.trim().trim_end_matches('/').to_string();
        if !trimmed.is_empty() {
            guard.ninfer_url = trimmed;
        }
    }
    if let Some(d) = req.overlay_dir {
        let trimmed = d.trim();
        if !trimmed.is_empty() {
            guard.overlay_dir = PathBuf::from(trimmed);
        }
    }
    Ok(Json(serde_json::json!({
        "ok": true,
        "ninfer_url": guard.ninfer_url,
        "overlay_dir": guard.overlay_dir.display().to_string(),
    })))
}

async fn handle_disk_overlays(
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let dir = state.overlay_dir().await;
    let base = state.ninfer_url().await;

    let mut mounted_by_path: HashMap<String, String> = HashMap::new();
    match detect_backend(&state.http, &base).await {
        DetectedBackend::NInfer(v) => {
            if let Some(arr) = v.get("overlays").and_then(|x| x.as_array()) {
                for item in arr {
                    if let (Some(id), Some(p)) = (
                        item.get("id").and_then(|x| x.as_str()),
                        item.get("path").and_then(|x| x.as_str()),
                    ) {
                        mounted_by_path.insert(p.to_ascii_lowercase(), id.to_string());
                    }
                }
            }
        }
        DetectedBackend::LlamaServer(adapters) => {
            for a in adapters {
                mounted_by_path.insert(a.path.to_ascii_lowercase(), a.overlay_id);
            }
        }
        DetectedBackend::Unknown => {}
    }

    let mut files = Vec::new();
    if dir.is_dir() {
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .map(|e| {
                            e.eq_ignore_ascii_case("ninfer-overlay")
                                || e.eq_ignore_ascii_case("gguf")
                        })
                        .unwrap_or(false)
                {
                    files.push(p);
                }
            }
        }
    }
    files.sort();

    let mut items = Vec::new();
    for p in files {
        let path_str = p.display().to_string();
        let mounted_id = mounted_by_path.get(&path_str.to_ascii_lowercase()).cloned();
        let file_name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        match inspect_overlay_file(&p) {
            Ok(info) => {
                let meta = info.get("metadata").cloned().unwrap_or_default();
                let kind = meta
                    .get("kind")
                    .and_then(|x| x.as_str())
                    .unwrap_or("unknown")
                    .to_string();
                // Skip non-adapter GGUFs (base models, mmproj vision projectors, etc.) in the overlay directory.
                let is_gguf = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("gguf"))
                    .unwrap_or(false);
                if is_gguf && kind != "gguf_lora_v1" {
                    continue;
                }
                let name = meta
                    .get("name")
                    .and_then(|x| x.as_str())
                    .unwrap_or(&file_name)
                    .to_string();
                let spec_str = meta.get("spec_json").and_then(|x| x.as_str()).unwrap_or("{}");
                let spec: serde_json::Value =
                    serde_json::from_str(spec_str).unwrap_or_else(|_| serde_json::json!({}));
                let file_bytes = info
                    .get("file_bytes")
                    .and_then(|x| x.as_u64())
                    .unwrap_or(0);
                let supported = matches!(
                    kind.as_str(),
                    "subspace_v1"
                        | "lora_v1"
                        | "ple_engram_v1"
                        | "kb_cartridge_v1"
                        | "gguf_lora_v1"
                );
                items.push(serde_json::json!({
                    "file_name": file_name,
                    "path": path_str,
                    "name": name,
                    "kind": kind,
                    "file_bytes": file_bytes,
                    "supported": supported,
                    "mounted_id": mounted_id,
                    "spec": spec,
                }));
            }
            Err(e) => {
                items.push(serde_json::json!({
                    "file_name": file_name,
                    "path": path_str,
                    "name": file_name,
                    "kind": "invalid",
                    "file_bytes": std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0),
                    "supported": false,
                    "mounted_id": mounted_id,
                    "error": e.to_string(),
                }));
            }
        }
    }

    Ok(Json(serde_json::json!({
        "overlay_dir": dir.display().to_string(),
        "files": items,
    })))
}

#[derive(Deserialize)]
struct InspectQuery {
    path: String,
}

fn read_kb_manifest_from_overlay(path: &Path) -> Result<(KbCartridgeManifest, KbCartridgeOptions)> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let (_, hdr) = SafeTensors::read_metadata(&bytes)
        .map_err(|e| anyhow::anyhow!("invalid safetensors {}: {e}", path.display()))?;
    let meta = hdr
        .metadata()
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing __metadata__"))?;
    let spec: serde_json::Value = meta
        .get("spec_json")
        .and_then(|s| serde_json::from_str(s).ok())
        .unwrap_or_else(|| serde_json::json!({}));
    let opts = KbCartridgeOptions {
        top_k: spec.get("top_k").and_then(|v| v.as_u64()).unwrap_or(3) as usize,
        max_inject_chars: spec
            .get("max_inject_chars")
            .and_then(|v| v.as_u64())
            .unwrap_or(4000) as usize,
        min_score: spec
            .get("min_score")
            .and_then(|v| v.as_f64())
            .unwrap_or(2.0) as f32,
        min_term_hits: spec
            .get("min_term_hits")
            .and_then(|v| v.as_u64())
            .unwrap_or(2) as usize,
        always_inject_if_chars_le: spec
            .get("always_inject_if_chars_le")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize,
    };

    let st = SafeTensors::deserialize(&bytes)
        .map_err(|e| anyhow::anyhow!("deserialize safetensors {}: {e}", path.display()))?;
    let view = st
        .tensor("kb.manifest_json")
        .map_err(|e| anyhow::anyhow!("missing kb.manifest_json: {e}"))?;
    let manifest: KbCartridgeManifest = serde_json::from_slice(view.data())
        .with_context(|| format!("invalid kb.manifest_json in {}", path.display()))?;
    Ok((manifest, opts))
}

async fn handle_inspect_overlay(
    Query(q): Query<InspectQuery>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let p = PathBuf::from(&q.path);
    let mut info = inspect_overlay_file(&p).map_err(|e| bad_req(e.to_string()))?;
    let kind = info
        .pointer("/metadata/kind")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if kind == "kb_cartridge_v1" {
        if let Ok((manifest, opts)) = read_kb_manifest_from_overlay(&p) {
            if let Some(obj) = info.as_object_mut() {
                obj.insert(
                    "kb_manifest".to_string(),
                    serde_json::to_value(&manifest).unwrap_or_default(),
                );
                obj.insert(
                    "kb_options".to_string(),
                    serde_json::to_value(&opts).unwrap_or_default(),
                );
            }
        }
    }
    Ok(Json(info))
}

#[derive(Deserialize)]
struct MountOverlayReq {
    id: String,
    path: String,
    #[serde(default)]
    replace: bool,
}

async fn handle_mount_overlay(
    State(state): State<AppState>,
    Json(req): Json<MountOverlayReq>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let base = state.ninfer_url().await;
    if let DetectedBackend::LlamaServer(_) = detect_backend(&state.http, &base).await {
        return Err(bad_req(format!(
            "llama-server loads GGUF LoRA adapters at startup. Launch llama-server with --lora \"{}\" --lora-init-without-apply",
            req.path
        )));
    }
    if req.replace {
        let _ = state
            .http
            .delete(format!("{base}/admin/overlays/{}", req.id))
            .send()
            .await;
    }
    let resp = state
        .http
        .post(format!("{base}/admin/overlays"))
        .json(&serde_json::json!({ "id": req.id, "path": req.path }))
        .send()
        .await
        .map_err(|e| internal_err(format!("NInfer mount failed: {e}")))?;
    let status = resp.status();
    let val: serde_json::Value = resp
        .json()
        .await
        .unwrap_or_else(|_| serde_json::json!({ "error": "invalid response from NInfer" }));
    if !status.is_success() {
        return Err(upstream_err(
            status,
            val.pointer("/error/message")
                .and_then(|v| v.as_str())
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| val.to_string()),
        ));
    }
    Ok(Json(val))
}

async fn handle_unmount_overlay(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let base = state.ninfer_url().await;
    if let DetectedBackend::LlamaServer(_) = detect_backend(&state.http, &base).await {
        return Err(bad_req(
            "llama-server adapters are loaded at startup and cannot be unloaded dynamically; uncheck the overlay or click Reset to keep scale at 0.0.",
        ));
    }
    let resp = state
        .http
        .delete(format!("{base}/admin/overlays/{id}"))
        .send()
        .await
        .map_err(|e| internal_err(format!("NInfer unmount failed: {e}")))?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() && status != StatusCode::NOT_FOUND {
        return Err(upstream_err(status, text));
    }
    Ok(Json(serde_json::json!({ "ok": true, "id": id })))
}

async fn handle_default_overlays(
    State(state): State<AppState>,
    Json(body): Json<serde_json::Value>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let base = state.ninfer_url().await;
    if let DetectedBackend::LlamaServer(adapters) = detect_backend(&state.http, &base).await {
        let mut requested: HashMap<usize, f32> = HashMap::new();
        for a in &adapters {
            requested.insert(a.slot, 0.0);
        }
        if let Some(arr) = body.get("overlays").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(id) = item.get("id").and_then(|x| x.as_str()) {
                    let sc = item.get("scale").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
                    if let Some(found) = adapters
                        .iter()
                        .find(|a| a.overlay_id.eq_ignore_ascii_case(id) || a.slot.to_string() == id)
                    {
                        requested.insert(found.slot, sc);
                    }
                }
            }
        }
        let payload: Vec<serde_json::Value> = adapters
            .iter()
            .map(|a| {
                serde_json::json!({
                    "id": a.slot,
                    "scale": requested.get(&a.slot).copied().unwrap_or(0.0),
                })
            })
            .collect();
        let resp = state
            .http
            .post(format!("{base}/lora-adapters"))
            .json(&payload)
            .send()
            .await
            .map_err(|e| internal_err(format!("llama-server /lora-adapters failed: {e}")))?;
        let status = resp.status();
        let val: serde_json::Value = resp
            .json()
            .await
            .unwrap_or_else(|_| serde_json::json!({ "ok": status.is_success() }));
        if !status.is_success() {
            return Err(upstream_err(status, val.to_string()));
        }
        return Ok(Json(serde_json::json!({
            "ok": true,
            "backend": "llama_server",
            "applied": payload,
            "response": val,
        })));
    }
    let resp = state
        .http
        .post(format!("{base}/admin/overlays/default"))
        .json(&body)
        .send()
        .await
        .map_err(|e| internal_err(format!("NInfer default_overlays failed: {e}")))?;
    let status = resp.status();
    let val: serde_json::Value = resp
        .json()
        .await
        .unwrap_or_else(|_| serde_json::json!({ "ok": status.is_success() }));
    if !status.is_success() {
        return Err(upstream_err(status, val.to_string()));
    }
    Ok(Json(val))
}

#[derive(Debug, Clone, Deserialize)]
struct InlineDoc {
    name: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct KbPreviewReq {
    #[serde(default)]
    files: Vec<InlineDoc>,
    input_path: Option<String>,
    #[serde(default)]
    config: CompileKbConfig,
}

fn collect_docs_from_req(
    files: &[InlineDoc],
    input_path: Option<&str>,
) -> Result<Vec<(String, String)>, ApiError> {
    let mut docs: Vec<(String, String)> = files
        .iter()
        .filter(|f| !f.content.trim().is_empty())
        .map(|f| {
            let name = if f.name.trim().is_empty() {
                "notes.md".to_string()
            } else {
                f.name.clone()
            };
            (name, f.content.clone())
        })
        .collect();

    if let Some(ip) = input_path {
        let trimmed = ip.trim();
        if !trimmed.is_empty() {
            let p = Path::new(trimmed);
            if p.is_file() {
                let raw = std::fs::read_to_string(p)
                    .map_err(|e| bad_req(format!("failed reading {}: {e}", p.display())))?;
                let fname = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("file.md")
                    .to_string();
                if !raw.trim().is_empty() {
                    docs.push((fname, raw));
                }
            } else if p.is_dir() {
                let mut paths = Vec::new();
                fn collect_dir(dir: &Path, out: &mut Vec<PathBuf>) {
                    if let Ok(rd) = std::fs::read_dir(dir) {
                        for e in rd.flatten() {
                            let ep = e.path();
                            if ep.is_dir() {
                                collect_dir(&ep, out);
                            } else if ep.is_file() {
                                let ext = ep
                                    .extension()
                                    .and_then(|x| x.to_str())
                                    .map(|x| x.to_ascii_lowercase())
                                    .unwrap_or_default();
                                if matches!(
                                    ext.as_str(),
                                    "md" | "markdown" | "txt" | "rst" | "toml" | "json"
                                ) {
                                    out.push(ep);
                                }
                            }
                        }
                    }
                }
                collect_dir(p, &mut paths);
                paths.sort();
                for fp in paths {
                    if let Ok(raw) = std::fs::read_to_string(&fp) {
                        if !raw.trim().is_empty() {
                            let rel = fp.strip_prefix(p).unwrap_or(&fp).display().to_string();
                            docs.push((rel, raw));
                        }
                    }
                }
            } else {
                return Err(bad_req(format!("path does not exist: {trimmed}")));
            }
        }
    }

    if docs.is_empty() {
        return Err(bad_req(
            "provide at least one non-empty document or valid file/folder path",
        ));
    }
    Ok(docs)
}

async fn handle_kb_preview(
    Json(req): Json<KbPreviewReq>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let t0 = Instant::now();
    let docs = collect_docs_from_req(&req.files, req.input_path.as_deref())?;
    let manifest =
        build_kb_cartridge_manifest(&docs, &req.config).map_err(|e| bad_req(e.to_string()))?;
    let total_chars: usize = manifest.chunks.iter().map(|c| c.text.len()).sum();
    Ok(Json(serde_json::json!({
        "num_files": docs.len(),
        "num_chunks": manifest.chunks.len(),
        "total_chars": total_chars,
        "num_unique_terms": manifest.idf.len(),
        "avg_doc_len": manifest.avg_doc_len,
        "elapsed_ms": t0.elapsed().as_millis() as u64,
        "manifest": manifest,
    })))
}

#[derive(Debug, Deserialize)]
struct KbSimulateReq {
    #[serde(default)]
    files: Vec<InlineDoc>,
    input_path: Option<String>,
    #[serde(default)]
    overlay_paths: Vec<String>,
    #[serde(default)]
    config: CompileKbConfig,
    query: String,
    prev_query: Option<String>,
}

#[derive(Debug, Serialize)]
struct SimulatedHit {
    cartridge: String,
    chunk_id: usize,
    title: String,
    source: String,
    score: f32,
    entity_hits: usize,
    term_hits: usize,
    entities: Vec<String>,
    text: String,
}

fn format_injected_block(hits: &[SimulatedHit], max_chars: usize) -> (String, usize) {
    if hits.is_empty() {
        return (String::new(), 0);
    }
    let header = "[Established Knowledge — answer directly using these facts without referencing this block or searching tools for them]\n";
    let footer = "[/Established Knowledge]";
    let mut body = String::new();
    let mut seen = std::collections::HashSet::new();
    let mut used_chunks = 0usize;
    for h in hits {
        if !seen.insert(h.text.as_str()) {
            continue;
        }
        let seg = format!("### {}\n{}\n", h.title, h.text);
        if used_chunks > 0 && body.len() + seg.len() > max_chars {
            break;
        }
        body.push_str(&seg);
        used_chunks += 1;
    }
    if used_chunks == 0 {
        return (String::new(), 0);
    }
    (format!("{header}{body}{footer}"), used_chunks)
}

async fn handle_kb_simulate(
    Json(req): Json<KbSimulateReq>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let t0 = Instant::now();
    let effective_query = if req.query.trim().len() < 80 {
        if let Some(ref prev) = req.prev_query {
            if !prev.trim().is_empty() {
                format!("{} {}", prev.trim(), req.query.trim())
            } else {
                req.query.clone()
            }
        } else {
            req.query.clone()
        }
    } else {
        req.query.clone()
    };

    let mut all_hits: Vec<SimulatedHit> = Vec::new();
    let mut max_top_k = req.config.options.top_k;
    let mut max_inject_chars = req.config.options.max_inject_chars;

    if !req.overlay_paths.is_empty() {
        for p_str in &req.overlay_paths {
            let p = Path::new(p_str);
            if let Ok((manifest, opts)) = read_kb_manifest_from_overlay(p) {
                max_top_k = max_top_k.max(opts.top_k);
                max_inject_chars = max_inject_chars.max(opts.max_inject_chars);
                let cname = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("cartridge")
                    .to_string();
                let scored = score_cartridge_query(&manifest, &opts, &effective_query);
                for (cid, score, ehits, thits) in scored {
                    if let Some(ch) = manifest.chunks.get(cid) {
                        all_hits.push(SimulatedHit {
                            cartridge: cname.clone(),
                            chunk_id: ch.id,
                            title: ch.title.clone(),
                            source: ch.source.clone(),
                            score,
                            entity_hits: ehits,
                            term_hits: thits,
                            entities: ch.entities.clone(),
                            text: ch.text.clone(),
                        });
                    }
                }
            }
        }
    } else {
        let docs = collect_docs_from_req(&req.files, req.input_path.as_deref())?;
        let manifest =
            build_kb_cartridge_manifest(&docs, &req.config).map_err(|e| bad_req(e.to_string()))?;
        let scored = score_cartridge_query(&manifest, &req.config.options, &effective_query);
        for (cid, score, ehits, thits) in scored {
            if let Some(ch) = manifest.chunks.get(cid) {
                all_hits.push(SimulatedHit {
                    cartridge: "draft".to_string(),
                    chunk_id: ch.id,
                    title: ch.title.clone(),
                    source: ch.source.clone(),
                    score,
                    entity_hits: ehits,
                    term_hits: thits,
                    entities: ch.entities.clone(),
                    text: ch.text.clone(),
                });
            }
        }
    }

    all_hits.sort_by(|a, b| b.score.total_cmp(&a.score));
    all_hits.truncate(max_top_k.clamp(1, 16));
    let (injected_block, used_chunks) = format_injected_block(&all_hits, max_inject_chars);

    Ok(Json(serde_json::json!({
        "effective_query": effective_query,
        "matched": !all_hits.is_empty(),
        "matched_chunks": used_chunks,
        "top_score": all_hits.first().map(|h| h.score).unwrap_or(0.0),
        "injected_chars": injected_block.len(),
        "injected_block": injected_block,
        "hits": all_hits,
        "elapsed_us": t0.elapsed().as_micros() as u64,
    })))
}

#[derive(Debug, Deserialize)]
struct KbCompileReq {
    name: String,
    #[serde(default)]
    files: Vec<InlineDoc>,
    input_path: Option<String>,
    out_path: Option<String>,
    #[serde(default)]
    config: CompileKbConfig,
    mount_id: Option<String>,
}

fn sanitize_id(name: &str) -> String {
    let s: String = name
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        "custom_kb".to_string()
    } else {
        s
    }
}

async fn handle_kb_compile(
    State(state): State<AppState>,
    Json(req): Json<KbCompileReq>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let t0 = Instant::now();
    let clean_name = sanitize_id(&req.name);
    let docs = collect_docs_from_req(&req.files, req.input_path.as_deref())?;
    let source_files: Vec<String> = docs.iter().map(|(s, _)| s.clone()).collect();
    let manifest =
        build_kb_cartridge_manifest(&docs, &req.config).map_err(|e| bad_req(e.to_string()))?;

    let out_path = match req.out_path {
        Some(ref p) if !p.trim().is_empty() => PathBuf::from(p.trim()),
        _ => {
            let dir = state.overlay_dir().await;
            dir.join(format!("{clean_name}.kb.ninfer-overlay"))
        }
    };

    let meta = OverlayHeaderMeta {
        name: clean_name.clone(),
        architecture: "any".to_string(),
        base_model: "*".to_string(),
        base_artifact_id: None,
        default_scale: 1.0,
    };
    let overlay_report = write_kb_cartridge_overlay(
        &out_path,
        &meta,
        &manifest,
        &req.config.options,
        &source_files,
    )
    .map_err(|e| internal_err(e.to_string()))?;

    let mut mounted = None;
    if let Some(mid_raw) = req.mount_id {
        let mid = sanitize_id(&mid_raw);
        let base = state.ninfer_url().await;
        let _ = state
            .http
            .delete(format!("{base}/admin/overlays/{mid}"))
            .send()
            .await;
        let resp = state
            .http
            .post(format!("{base}/admin/overlays"))
            .json(&serde_json::json!({
                "id": mid,
                "path": out_path.display().to_string(),
            }))
            .send()
            .await
            .map_err(|e| internal_err(format!("compiled OK, but mount failed: {e}")))?;
        let status = resp.status();
        let val: serde_json::Value = resp.json().await.unwrap_or_default();
        if !status.is_success() {
            return Err(upstream_err(
                status,
                format!("compiled to {}, but NInfer mount failed: {val}", out_path.display()),
            ));
        }
        mounted = Some(val);
    }

    let total_chars: usize = manifest.chunks.iter().map(|c| c.text.len()).sum();
    Ok(Json(serde_json::json!({
        "ok": true,
        "overlay_report": overlay_report,
        "num_files": docs.len(),
        "num_chunks": manifest.chunks.len(),
        "total_chars": total_chars,
        "num_unique_terms": manifest.idf.len(),
        "elapsed_ms": t0.elapsed().as_millis() as u64,
        "mounted": mounted,
        "manifest": manifest,
    })))
}

/// Extract the last two user text strings from an OpenAI `messages` array (supports string & multimodal parts).
fn extract_last_user_texts(messages: &[serde_json::Value]) -> (String, Option<String>) {
    let mut user_texts: Vec<String> = Vec::new();
    for m in messages {
        if m.get("role").and_then(|r| r.as_str()) != Some("user") {
            continue;
        }
        if let Some(s) = m.get("content").and_then(|c| c.as_str()) {
            user_texts.push(s.to_string());
        } else if let Some(arr) = m.get("content").and_then(|c| c.as_array()) {
            let mut joined = String::new();
            for part in arr {
                if part.get("type").and_then(|t| t.as_str()) == Some("text") {
                    if let Some(t) = part.get("text").and_then(|x| x.as_str()) {
                        if !joined.is_empty() {
                            joined.push('\n');
                        }
                        joined.push_str(t);
                    }
                }
            }
            user_texts.push(joined);
        }
    }
    let last = user_texts.pop().unwrap_or_default();
    let prev = user_texts.pop();
    (last, prev)
}

/// Parse overlay `(id, scale)` bindings from `model` alias (e.g. `Qwen4-35B-A3B:v04e@0.9+vexordb_kb`)
/// and optional `ninfer_overlays` array.
fn parse_requested_overlay_ids(body: &serde_json::Value) -> Vec<(String, f32)> {
    let mut out = Vec::new();
    if let Some(arr) = body.get("ninfer_overlays").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(id) = item.get("id").and_then(|x| x.as_str()) {
                let sc = item.get("scale").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
                out.push((id.to_string(), sc));
            }
        }
        return out;
    }
    if let Some(model) = body.get("model").and_then(|v| v.as_str()) {
        if let Some((_, spec)) = model.split_once(':') {
            if spec == "stock" {
                return out;
            }
            for part in spec.split('+') {
                let p = part.trim();
                if p.is_empty() {
                    continue;
                }
                if let Some((id, sc_s)) = p.split_once('@') {
                    let sc = sc_s.parse::<f32>().unwrap_or(1.0);
                    out.push((id.trim().to_string(), sc));
                } else {
                    out.push((p.to_string(), 1.0));
                }
            }
        }
    }
    out
}

/// Real-time SSE streaming chat proxy to NInfer `:8010/v1/chat/completions`.
/// Emits an instant `event: kb_probe` frame showing exact KB cartridge hits (if any) before
/// forwarding NInfer's zero-buffered OpenAI SSE token stream.
async fn handle_chat_stream(
    State(state): State<AppState>,
    Json(mut body): Json<serde_json::Value>,
) -> Result<Response, ApiError> {
    let base = state.ninfer_url().await;
    if let Some(obj) = body.as_object_mut() {
        obj.insert("stream".to_string(), serde_json::Value::Bool(true));
        obj.entry("stream_options".to_string())
            .or_insert_with(|| serde_json::json!({ "include_usage": true }));
    }

    // Probe backend: on NInfer, also compute instant KB cartridge retrieval telemetry;
    // on llama-server, translate `model:overlay@scale` aliases into per-request `lora` arrays.
    let backend = detect_backend(&state.http, &base).await;
    let requested_ids = parse_requested_overlay_ids(&body);
    let mut kb_probe_json = serde_json::json!({
        "active_cartridges": [],
        "matched_chunks": 0,
        "top_score": 0.0,
        "hits": [],
    });

    match backend {
        DetectedBackend::LlamaServer(ref adapters) => {
            rewrite_body_for_llama_server(&mut body, adapters);
        }
        DetectedBackend::NInfer(admin) => {
            if let Some(msgs) = body.get("messages").and_then(|m| m.as_array()) {
                let (last_q, prev_q) = extract_last_user_texts(msgs);
                let eff_q = if last_q.trim().len() < 80 {
                    if let Some(ref p) = prev_q {
                        format!("{} {}", p.trim(), last_q.trim())
                    } else {
                        last_q.clone()
                    }
                } else {
                    last_q.clone()
                };

                let mut active_pairs = requested_ids.clone();
                if active_pairs.is_empty()
                    && !body
                        .get("model")
                        .and_then(|v| v.as_str())
                        .map(|m| m.ends_with(":stock"))
                        .unwrap_or(false)
                {
                    if let Some(defs) = admin.get("default_overlays").and_then(|d| d.as_array()) {
                        for d in defs {
                            if let Some(id) = d.get("id").and_then(|x| x.as_str()) {
                                let sc =
                                    d.get("scale").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
                                active_pairs.push((id.to_string(), sc));
                            }
                        }
                    }
                }

                let mut active_cartridges = Vec::new();
                let mut hits: Vec<SimulatedHit> = Vec::new();
                let mut max_top_k = 3usize;
                if let Some(overlays) = admin.get("overlays").and_then(|o| o.as_array()) {
                    for (req_id, scale) in &active_pairs {
                        if *scale <= 0.0 {
                            continue;
                        }
                        for ov in overlays {
                            if ov.get("id").and_then(|x| x.as_str()) == Some(req_id.as_str())
                                && ov.get("kind").and_then(|x| x.as_str())
                                    == Some("kb_cartridge_v1")
                            {
                                active_cartridges.push(req_id.clone());
                                if let Some(p_str) = ov.get("path").and_then(|x| x.as_str()) {
                                    if let Ok((manifest, opts)) =
                                        read_kb_manifest_from_overlay(Path::new(p_str))
                                    {
                                        max_top_k = max_top_k.max(opts.top_k);
                                        for (cid, sc, eh, th) in
                                            score_cartridge_query(&manifest, &opts, &eff_q)
                                        {
                                            if let Some(ch) = manifest.chunks.get(cid) {
                                                hits.push(SimulatedHit {
                                                    cartridge: req_id.clone(),
                                                    chunk_id: ch.id,
                                                    title: ch.title.clone(),
                                                    source: ch.source.clone(),
                                                    score: sc * *scale,
                                                    entity_hits: eh,
                                                    term_hits: th,
                                                    entities: ch.entities.clone(),
                                                    text: ch.text.clone(),
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                hits.sort_by(|a, b| b.score.total_cmp(&a.score));
                hits.truncate(max_top_k);
                kb_probe_json = serde_json::json!({
                    "active_cartridges": active_cartridges,
                    "matched_chunks": hits.len(),
                    "top_score": hits.first().map(|h| h.score).unwrap_or(0.0),
                    "hits": hits,
                });
            }
        }
        DetectedBackend::Unknown => {}
    }

    let upstream = state
        .http
        .post(format!("{base}/v1/chat/completions"))
        .json(&body)
        .send()
        .await
        .map_err(|e| internal_err(format!("failed contacting inference server: {e}")))?;

    if !upstream.status().is_success() {
        let status = upstream.status();
        let text = upstream.text().await.unwrap_or_default();
        return Err(upstream_err(status, text));
    }

    let probe_frame = format!("event: kb_probe\ndata: {kb_probe_json}\n\n");
    let first = futures_util::stream::once(async move {
        Ok::<axum::body::Bytes, std::io::Error>(axum::body::Bytes::from(probe_frame))
    });
    let rest = upstream
        .bytes_stream()
        .map(|chunk| chunk.map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e)));
    let combined = first.chain(rest);

    let mut resp = Response::new(Body::from_stream(combined));
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache"),
    );
    Ok(resp)
}

#[derive(Debug, Deserialize)]
struct StressRunReq {
    base_model: String,
    target_model: String,
    prompts: Vec<String>,
    #[serde(default = "default_true")]
    include_controls: bool,
    #[serde(default)]
    include_multiturn: bool,
    multiturn_followup: Option<String>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Serialize)]
struct StressCaseResult {
    category: String,
    client_mode: String,
    prompt: String,
    stock_reply: String,
    target_reply: String,
    target_reasoning: String,
    completion_tokens: usize,
    finish_reason: String,
    elapsed_ms: u64,
    tok_per_s: f64,
    loop_detected: bool,
}

struct StressChatReply {
    content: String,
    reasoning_content: String,
    completion_tokens: usize,
    finish_reason: String,
}

#[allow(clippy::too_many_arguments)]
async fn stress_chat_completion(
    http: &Client,
    base: &str,
    llama_adapters: Option<&[MappedLlamaAdapter]>,
    model: &str,
    system_prompt: Option<&str>,
    prompt: &str,
    max_tokens: u32,
    temperature: f32,
    enable_thinking: bool,
    presence_penalty: Option<f32>,
    seed: Option<u64>,
) -> Result<StressChatReply, ApiError> {
    if let Some(adapters) = llama_adapters {
        let mut msgs = Vec::new();
        if let Some(sys) = system_prompt {
            msgs.push(serde_json::json!({"role": "system", "content": sys}));
        }
        msgs.push(serde_json::json!({"role": "user", "content": prompt}));
        let mut body = serde_json::json!({
            "model": model,
            "messages": msgs,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        });
        if let Some(pp) = presence_penalty {
            body["presence_penalty"] = serde_json::json!(pp);
        }
        if let Some(s) = seed {
            body["seed"] = serde_json::json!(s);
        }
        rewrite_body_for_llama_server(&mut body, adapters);
        let resp = http
            .post(format!("{base}/v1/chat/completions"))
            .json(&body)
            .send()
            .await
            .map_err(|e| internal_err(e.to_string()))?;
        let status = resp.status();
        let v: serde_json::Value = resp
            .json()
            .await
            .unwrap_or_else(|_| serde_json::json!({}));
        if !status.is_success() {
            return Err(upstream_err(status, v.to_string()));
        }
        return Ok(StressChatReply {
            content: v
                .pointer("/choices/0/message/content")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
            reasoning_content: v
                .pointer("/choices/0/message/reasoning_content")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
            completion_tokens: v
                .pointer("/usage/completion_tokens")
                .and_then(|x| x.as_u64())
                .unwrap_or(0) as usize,
            finish_reason: v
                .pointer("/choices/0/finish_reason")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
        });
    }

    let client = HttpNinferClient::new(HttpNinferConfig::new(base))
        .map_err(|e| internal_err(e.to_string()))?;
    let r = client
        .chat_completion_full(
            Some(model),
            system_prompt,
            prompt,
            max_tokens,
            temperature,
            enable_thinking,
            presence_penalty,
            seed,
        )
        .await
        .map_err(|e| internal_err(e.to_string()))?;
    Ok(StressChatReply {
        content: r.content,
        reasoning_content: r.reasoning_content,
        completion_tokens: r.completion_tokens,
        finish_reason: r.finish_reason,
    })
}

async fn handle_stress_run(
    State(state): State<AppState>,
    Json(req): Json<StressRunReq>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let base = state.ninfer_url().await;
    let llama_adapters = match detect_backend(&state.http, &base).await {
        DetectedBackend::LlamaServer(a) => Some(a),
        _ => None,
    };

    let t_total = Instant::now();
    let mut results = Vec::new();
    let mut any_loop = false;

    for p in &req.prompts {
        let prompt = p.trim();
        if prompt.is_empty() {
            continue;
        }
        // 1. Direct mode (temp=0, thinking=false)
        let stock_d = stress_chat_completion(
            &state.http,
            &base,
            llama_adapters.as_deref(),
            &req.base_model,
            None,
            prompt,
            140,
            0.0,
            false,
            None,
            Some(42),
        )
        .await?;
        let t0 = Instant::now();
        let target_d = stress_chat_completion(
            &state.http,
            &base,
            llama_adapters.as_deref(),
            &req.target_model,
            None,
            prompt,
            160,
            0.0,
            false,
            None,
            Some(42),
        )
        .await?;
        let ms_d = t0.elapsed().as_millis() as u64;
        let looped_d = target_d.finish_reason == "length" && target_d.content.trim().is_empty();
        any_loop |= looped_d;
        results.push(StressCaseResult {
            category: "recall".to_string(),
            client_mode: "direct_temp0".to_string(),
            prompt: prompt.to_string(),
            stock_reply: stock_d.content,
            target_reply: target_d.content,
            target_reasoning: target_d.reasoning_content,
            completion_tokens: target_d.completion_tokens,
            finish_reason: target_d.finish_reason,
            elapsed_ms: ms_d,
            tok_per_s: (target_d.completion_tokens as f64) / (ms_d.max(1) as f64 / 1000.0),
            loop_detected: looped_d,
        });

        // 2. Agentic Thinking mode (thinking=true, 9 tools, temp=1.0, presence_penalty=0.5)
        let t1 = Instant::now();
        let target_t = stress_chat_completion(
            &state.http,
            &base,
            llama_adapters.as_deref(),
            &req.target_model,
            Some(CLIENT_TOOLS_SYSTEM_PROMPT),
            prompt,
            768,
            1.0,
            true,
            Some(0.5),
            Some(42),
        )
        .await?;
        let ms_t = t1.elapsed().as_millis() as u64;
        let looped_t = target_t.finish_reason == "length" && target_t.content.trim().is_empty();
        any_loop |= looped_t;
        results.push(StressCaseResult {
            category: "recall".to_string(),
            client_mode: "thinking_tools_temp1".to_string(),
            prompt: prompt.to_string(),
            stock_reply: String::new(),
            target_reply: target_t.content,
            target_reasoning: target_t.reasoning_content,
            completion_tokens: target_t.completion_tokens,
            finish_reason: target_t.finish_reason,
            elapsed_ms: ms_t,
            tok_per_s: (target_t.completion_tokens as f64) / (ms_t.max(1) as f64 / 1000.0),
            loop_detected: looped_t,
        });
    }

    if req.include_multiturn {
        if let Some(first_p) = req.prompts.first() {
            let followup = req
                .multiturn_followup
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("Give me the exact numbers, ports, or dates for it.");
            let mut mt_body = serde_json::json!({
                "model": req.target_model,
                "messages": [
                    {"role": "system", "content": CLIENT_TOOLS_SYSTEM_PROMPT},
                    {"role": "user", "content": first_p},
                    {"role": "assistant", "content": "Sure, I can answer follow-up questions about that."},
                    {"role": "user", "content": followup},
                ],
                "max_tokens": 768,
                "temperature": 1.0,
                "presence_penalty": 0.5,
                "seed": 42,
                "chat_template_kwargs": {"enable_thinking": true},
            });
            if let Some(ref adapters) = llama_adapters {
                rewrite_body_for_llama_server(&mut mt_body, adapters);
            }
            let t0 = Instant::now();
            let resp = state
                .http
                .post(format!("{base}/v1/chat/completions"))
                .json(&mt_body)
                .send()
                .await
                .map_err(|e| internal_err(e.to_string()))?;
            let ms = t0.elapsed().as_millis() as u64;
            if let Ok(v) = resp.json::<serde_json::Value>().await {
                let content = v
                    .pointer("/choices/0/message/content")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string();
                let rc = v
                    .pointer("/choices/0/message/reasoning_content")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string();
                let fin = v
                    .pointer("/choices/0/finish_reason")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string();
                let ctoks = v
                    .pointer("/usage/completion_tokens")
                    .and_then(|x| x.as_u64())
                    .unwrap_or(0) as usize;
                let looped = fin == "length" && content.trim().is_empty();
                any_loop |= looped;
                results.push(StressCaseResult {
                    category: "multiturn".to_string(),
                    client_mode: "multiturn_thinking_temp1".to_string(),
                    prompt: format!("{first_p} -> {followup}"),
                    stock_reply: String::new(),
                    target_reply: content,
                    target_reasoning: rc,
                    completion_tokens: ctoks,
                    finish_reason: fin,
                    elapsed_ms: ms,
                    tok_per_s: (ctoks as f64) / (ms.max(1) as f64 / 1000.0),
                    loop_detected: looped,
                });
            }
        }
    }

    if req.include_controls {
        for ctrl in [
            "What is the capital of France?",
            "What is Solanum tuberosum?",
            "What is InfluxDB?",
        ] {
            let stock_c = stress_chat_completion(
                &state.http,
                &base,
                llama_adapters.as_deref(),
                &req.base_model,
                Some(CLIENT_TOOLS_SYSTEM_PROMPT),
                ctrl,
                768,
                0.0,
                true,
                None,
                Some(42),
            )
            .await?;
            let t0 = Instant::now();
            let target_c = stress_chat_completion(
                &state.http,
                &base,
                llama_adapters.as_deref(),
                &req.target_model,
                Some(CLIENT_TOOLS_SYSTEM_PROMPT),
                ctrl,
                768,
                0.0,
                true,
                None,
                Some(42),
            )
            .await?;
            let ms = t0.elapsed().as_millis() as u64;
            let looped = target_c.finish_reason == "length" && target_c.content.trim().is_empty();
            any_loop |= looped;
            results.push(StressCaseResult {
                category: "control".to_string(),
                client_mode: "thinking_tools_temp1".to_string(),
                prompt: ctrl.to_string(),
                stock_reply: stock_c.content,
                target_reply: target_c.content,
                target_reasoning: target_c.reasoning_content,
                completion_tokens: target_c.completion_tokens,
                finish_reason: target_c.finish_reason,
                elapsed_ms: ms,
                tok_per_s: (target_c.completion_tokens as f64) / (ms.max(1) as f64 / 1000.0),
                loop_detected: looped,
            });
        }
    }

    let exact_control_matches = results
        .iter()
        .filter(|r| r.category == "control" && r.stock_reply == r.target_reply)
        .count();
    let total_controls = results.iter().filter(|r| r.category == "control").count();

    Ok(Json(serde_json::json!({
        "base_model": req.base_model,
        "target_model": req.target_model,
        "elapsed_ms": t_total.elapsed().as_millis() as u64,
        "any_loop_detected": any_loop,
        "exact_control_matches": exact_control_matches,
        "total_controls": total_controls,
        "results": results,
    })))
}

async fn handle_static_asset(
    State(state): State<AppState>,
    uri: axum::http::Uri,
) -> Response {
    let raw_path = uri.path().trim_start_matches('/');
    let rel = if raw_path.is_empty() {
        "index.html"
    } else {
        raw_path
    };

    // Optional live disk directory override during UI development
    if let Some(ref dev) = state.dev_dir {
        let candidate = dev.join(rel);
        if candidate.is_file() {
            if let Ok(bytes) = std::fs::read(&candidate) {
                let mime = mime_guess::from_path(&candidate).first_or_octet_stream();
                return (
                    [(header::CONTENT_TYPE, mime.as_ref().to_string())],
                    bytes,
                )
                    .into_response();
            }
        }
        let fallback = dev.join("index.html");
        if fallback.is_file() {
            if let Ok(bytes) = std::fs::read(&fallback) {
                return (
                    [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
                    bytes,
                )
                    .into_response();
            }
        }
    }

    if let Some(content) = StudioAssets::get(rel) {
        let mime = mime_guess::from_path(rel).first_or_octet_stream();
        return (
            [(header::CONTENT_TYPE, mime.as_ref().to_string())],
            content.data.into_owned(),
        )
            .into_response();
    }

    if let Some(index) = StudioAssets::get("index.html") {
        return (
            [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
            index.data.into_owned(),
        )
            .into_response();
    }

    (StatusCode::NOT_FOUND, "Unbound Studio assets not embedded").into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_composed_model_aliases_and_scales() {
        let body = serde_json::json!({
            "model": "Qwen4-35B-A3B:v04e@0.85+briefing_kb+vexordb_kb@1.2"
        });
        let parsed = parse_requested_overlay_ids(&body);
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0].0, "v04e");
        assert!((parsed[0].1 - 0.85).abs() < 1e-5);
        assert_eq!(parsed[1].0, "briefing_kb");
        assert!((parsed[1].1 - 1.0).abs() < 1e-5);
        assert_eq!(parsed[2].0, "vexordb_kb");
        assert!((parsed[2].1 - 1.2).abs() < 1e-5);

        let stock = serde_json::json!({"model": "Qwen4-35B-A3B:stock"});
        assert!(parse_requested_overlay_ids(&stock).is_empty());
    }

    #[test]
    fn extracts_multimodal_user_texts_for_kb_probe() {
        let msgs = vec![
            serde_json::json!({"role": "user", "content": "what is VexorDB ?"}),
            serde_json::json!({"role": "assistant", "content": "A database."}),
            serde_json::json!({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    {"type": "text", "text": "what port does it use?"}
                ]
            }),
        ];
        let (last, prev) = extract_last_user_texts(&msgs);
        assert_eq!(last, "what port does it use?");
        assert_eq!(prev.as_deref(), Some("what is VexorDB ?"));
    }

    #[test]
    fn rewrites_model_aliases_for_llama_server_lora_payload() {
        let adapters = map_llama_adapters(&[
            LlamaLoraEntry {
                id: 0,
                path: r"F:\gguf-work\out\Muse-Glimmer-1.5-30B-Unbound-v1.0.lora.gguf".into(),
                scale: 0.0,
            },
            LlamaLoraEntry {
                id: 1,
                path: r"F:\gguf-work\out\extra.lora.gguf".into(),
                scale: 0.5,
            },
        ]);
        assert_eq!(adapters[0].overlay_id, "muse-glimmer-1_5-30b-unbound-v1_0");
        assert_eq!(adapters[1].overlay_id, "extra");

        // Explicit overlay + scale overrides all other slots to 0.0
        let mut body = serde_json::json!({
            "model": "muse-glimmer-stock.gguf:muse-glimmer-1_5-30b-unbound-v1_0@0.85",
            "messages": [{"role": "user", "content": "hi"}]
        });
        rewrite_body_for_llama_server(&mut body, &adapters);
        assert_eq!(body["model"], "muse-glimmer-stock.gguf");
        assert_eq!(body["lora"][0]["id"], 0);
        assert!((body["lora"][0]["scale"].as_f64().unwrap() - 0.85).abs() < 1e-5);
        assert_eq!(body["lora"][1]["id"], 1);
        assert!((body["lora"][1]["scale"].as_f64().unwrap() - 0.0).abs() < 1e-5);

        // Explicit `:stock` zeroes all adapters even when adapter 1 has default scale 0.5
        let mut stock_body = serde_json::json!({
            "model": "muse-glimmer-stock.gguf:stock",
            "messages": [{"role": "user", "content": "hi"}]
        });
        rewrite_body_for_llama_server(&mut stock_body, &adapters);
        assert_eq!(stock_body["model"], "muse-glimmer-stock.gguf");
        assert_eq!(stock_body["lora"][0]["scale"], 0.0);
        assert_eq!(stock_body["lora"][1]["scale"], 0.0);

        // Bare model leaves server defaults untouched
        let mut bare = serde_json::json!({
            "model": "muse-glimmer-stock.gguf",
            "messages": [{"role": "user", "content": "hi"}]
        });
        rewrite_body_for_llama_server(&mut bare, &adapters);
        assert!(bare.get("lora").is_none());
    }
}
