//! Unified `.ninfer-overlay` v1 safetensors exporter & validator.
//!
//! Produces lightweight, self-describing, zero-copy-readable safetensors overlays for NInfer
//! Runtime Overlays on top of an immutable base `.ninfer` artifact:
//! - `subspace_v1` (~1.6 MB): Output subspace projection hooks `y <- d * (y - s * sum_k w_k <Q_k, y> Q_k)`
//! - `lora_v1` (~30 MB): Shared-B sparse-expert MoE LoRA + dense LoRA (`W x + s * B (A x)`)
//! - `ple_engram_v1` (~14 KB - 10 MB): Sparse `layers.1.ple.*` `nf4_g16_e4m3fn` knowledge cartridges

use crate::pipeline::{PackError, Result};
use half::bf16;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

pub const OVERLAY_FORMAT_V1: &str = "ninfer_overlay_v1";
pub const PLE_NF4_ROW_BYTES: usize = 72;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlayKind {
    SubspaceV1,
    LoraV1,
    PleEngramV1,
    KbCartridgeV1,
}

impl OverlayKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SubspaceV1 => "subspace_v1",
            Self::LoraV1 => "lora_v1",
            Self::PleEngramV1 => "ple_engram_v1",
            Self::KbCartridgeV1 => "kb_cartridge_v1",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraDtype {
    Bf16,
    F32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraActivation {
    #[default]
    None,
    Relu,
    Silu,
}

impl LoraActivation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Relu => "relu",
            Self::Silu => "silu",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LoraWriteOptions {
    pub dtype: LoraDtype,
    pub activation: LoraActivation,
    pub norm_input: bool,
}

impl Default for LoraWriteOptions {
    fn default() -> Self {
        Self {
            dtype: LoraDtype::Bf16,
            activation: LoraActivation::None,
            norm_input: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverlayHeaderMeta {
    pub name: String,
    pub architecture: String,
    pub base_model: String,
    pub base_artifact_id: Option<String>,
    pub default_scale: f32,
}

#[derive(Debug, Clone)]
pub struct SubspaceLayerOverlay {
    pub layer: usize,
    pub hidden_size: usize,
    pub rank: usize,
    /// Row-major `[hidden_size, rank]` orthonormal basis columns `Q[i * rank + k] = v_k[i]`.
    pub q: Vec<f32>,
    /// Effective weights `[rank]` = `scale * snr_k` for attention output (`0` if disabled).
    pub w_attn: Vec<f32>,
    /// Effective weights `[rank]` for shared/dense MLP down projection (`0` if disabled).
    pub w_shared_mlp: Vec<f32>,
    /// Effective weights `[rank]` for routed MoE down projection (`0` if disabled).
    pub w_routed_mlp: Vec<f32>,
    /// Optional `[num_experts]` byte mask (`1` = project, `0` = skip) for selective MoE.
    pub routed_expert_mask: Option<Vec<u8>>,
    /// Optional `[hidden_size]` exact MPOA row-norm scale for attention output.
    pub attn_row_norm_scale: Option<Vec<f32>>,
    /// Optional `[hidden_size]` exact MPOA row-norm scale for shared/dense MLP down.
    pub shared_mlp_row_norm_scale: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct DenseLoraTarget {
    pub out_dim: usize,
    pub in_dim: usize,
    pub rank: usize,
    pub b: Vec<f32>,
    pub a: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    pub row_norm_scale: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct RoutedMoeLoraTarget {
    pub num_experts: usize,
    pub out_dim: usize,
    pub in_dim: usize,
    pub rank: usize,
    pub b_shared: Vec<f32>,
    pub expert_indices: Vec<u32>,
    pub a_experts: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct LoraLayerOverlay {
    pub layer: usize,
    pub attn_out: Option<DenseLoraTarget>,
    pub shared_mlp_down: Option<DenseLoraTarget>,
    pub routed_mlp_down: Option<RoutedMoeLoraTarget>,
    /// Phase 3a residual-block hook: `attn_output += scale * B @ act(A @ norm?(attn_input) + bias?)`.
    pub attn_in_out: Option<DenseLoraTarget>,
    /// Phase 3a residual-block hook: `mlp_output += scale * B @ act(A @ norm?(mlp_input) + bias?)`.
    pub mlp_in_out: Option<DenseLoraTarget>,
}

/// JSON schema produced by `engram_lab.py` / `engram_cartridge_cli.py` (`unbound-engram-cartridge-v1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LegacyEngramCartridgeJson {
    pub format: String,
    pub model: String,
    pub ple_layer: usize,
    pub num_entities: usize,
    pub num_rows: usize,
    #[serde(default)]
    pub payload_bytes: usize,
    #[serde(default)]
    pub entities: Vec<serde_json::Value>,
    pub rows: Vec<LegacyEngramRowJson>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LegacyEngramRowJson {
    pub global_row: u64,
    pub shard: String,
    #[serde(default)]
    pub entity: String,
    #[serde(default)]
    pub orig_hex: String,
    pub new_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverlayExportReport {
    pub path: String,
    pub format: String,
    pub kind: String,
    pub name: String,
    pub bytes: u64,
    pub num_tensors: usize,
    pub num_layers: usize,
    pub max_rank: usize,
    pub sha256: String,
}

fn io_err(msg: impl Into<String>) -> PackError {
    PackError::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, msg.into()))
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_to_bf16_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn u32_to_le_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u64_to_le_bytes(vals: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn sha256_file(path: &Path) -> Result<(u64, String)> {
    let bytes = std::fs::read(path)?;
    let len = bytes.len() as u64;
    let mut h = Sha256::new();
    h.update(&bytes);
    Ok((len, hex::encode(h.finalize())))
}

fn build_base_metadata(
    meta: &OverlayHeaderMeta,
    kind: OverlayKind,
    spec_json: serde_json::Value,
) -> HashMap<String, String> {
    let mut map = HashMap::new();
    map.insert("format".to_string(), OVERLAY_FORMAT_V1.to_string());
    map.insert("kind".to_string(), kind.as_str().to_string());
    map.insert("name".to_string(), meta.name.clone());
    map.insert("architecture".to_string(), meta.architecture.clone());
    map.insert("base_model".to_string(), meta.base_model.clone());
    if let Some(ref art_id) = meta.base_artifact_id {
        map.insert("base_artifact_id".to_string(), art_id.clone());
    }
    map.insert("default_scale".to_string(), format!("{}", meta.default_scale));
    map.insert("spec_json".to_string(), spec_json.to_string());
    map
}

fn write_overlay_safetensors(
    out_path: &Path,
    tensors: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    metadata: HashMap<String, String>,
) -> Result<(u64, usize, String)> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let num_tensors = tensors.len();
    let mut views: Vec<(&str, TensorView<'_>)> = Vec::with_capacity(num_tensors);
    for (name, (dtype, shape, data)) in &tensors {
        let tv = TensorView::new(*dtype, shape.clone(), data.as_slice())
            .map_err(|e| io_err(format!("invalid tensor view for {name}: {e}")))?;
        views.push((name.as_str(), tv));
    }
    safetensors::serialize_to_file(views, Some(metadata), out_path)
        .map_err(|e| io_err(format!("failed writing overlay {}: {e}", out_path.display())))?;
    let (bytes, sha256) = sha256_file(out_path)?;
    Ok((bytes, num_tensors, sha256))
}

/// Export a `subspace_v1` `.ninfer-overlay` safetensors file (~1.6 MB for Qwen4-35B-A3B).
pub fn write_subspace_overlay(
    out_path: &Path,
    meta: &OverlayHeaderMeta,
    layers: &[SubspaceLayerOverlay],
    extra_spec: serde_json::Value,
) -> Result<OverlayExportReport> {
    let mut tensors: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let mut layer_ids = Vec::with_capacity(layers.len());
    let mut max_rank = 0usize;
    let mut hidden_size = 0usize;
    let mut has_expert_mask = false;
    let mut has_row_norms = false;

    for l in layers {
        if l.rank == 0 || l.hidden_size == 0 {
            continue;
        }
        if l.q.len() != l.hidden_size * l.rank {
            return Err(io_err(format!(
                "layer {} Q len {} != {}*{}",
                l.layer,
                l.q.len(),
                l.hidden_size,
                l.rank
            )));
        }
        if l.w_attn.len() != l.rank
            || l.w_shared_mlp.len() != l.rank
            || l.w_routed_mlp.len() != l.rank
        {
            return Err(io_err(format!(
                "layer {} weight vector len != rank {}",
                l.layer, l.rank
            )));
        }
        layer_ids.push(l.layer);
        max_rank = max_rank.max(l.rank);
        hidden_size = l.hidden_size;

        let pfx = format!("layers.{}", l.layer);
        tensors.insert(
            format!("{pfx}.Q"),
            (Dtype::F32, vec![l.hidden_size, l.rank], f32_to_le_bytes(&l.q)),
        );
        tensors.insert(
            format!("{pfx}.w_attn"),
            (Dtype::F32, vec![l.rank], f32_to_le_bytes(&l.w_attn)),
        );
        tensors.insert(
            format!("{pfx}.w_shared_mlp"),
            (Dtype::F32, vec![l.rank], f32_to_le_bytes(&l.w_shared_mlp)),
        );
        tensors.insert(
            format!("{pfx}.w_routed_mlp"),
            (Dtype::F32, vec![l.rank], f32_to_le_bytes(&l.w_routed_mlp)),
        );
        if let Some(ref mask) = l.routed_expert_mask {
            has_expert_mask = true;
            tensors.insert(
                format!("{pfx}.routed_expert_mask"),
                (Dtype::U8, vec![mask.len()], mask.clone()),
            );
        }
        if let Some(ref d) = l.attn_row_norm_scale {
            has_row_norms = true;
            tensors.insert(
                format!("{pfx}.attn_row_norm_scale"),
                (Dtype::F32, vec![d.len()], f32_to_le_bytes(d)),
            );
        }
        if let Some(ref d) = l.shared_mlp_row_norm_scale {
            has_row_norms = true;
            tensors.insert(
                format!("{pfx}.shared_mlp_row_norm_scale"),
                (Dtype::F32, vec![d.len()], f32_to_le_bytes(d)),
            );
        }
    }

    let spec = serde_json::json!({
        "hidden_size": hidden_size,
        "layers": layer_ids,
        "max_rank": max_rank,
        "has_routed_expert_mask": has_expert_mask,
        "has_row_norm_scales": has_row_norms,
        "extra": extra_spec,
    });
    let metadata = build_base_metadata(meta, OverlayKind::SubspaceV1, spec);
    let (bytes, num_tensors, sha256) = write_overlay_safetensors(out_path, tensors, metadata)?;

    Ok(OverlayExportReport {
        path: out_path.display().to_string(),
        format: OVERLAY_FORMAT_V1.to_string(),
        kind: OverlayKind::SubspaceV1.as_str().to_string(),
        name: meta.name.clone(),
        bytes,
        num_tensors,
        num_layers: layer_ids.len(),
        max_rank,
        sha256,
    })
}

/// Export a `lora_v1` `.ninfer-overlay` safetensors file (~30 MB for selective top-192 Qwen4-35B-A3B).
pub fn write_lora_overlay(
    out_path: &Path,
    meta: &OverlayHeaderMeta,
    layers: &[LoraLayerOverlay],
    dtype: LoraDtype,
    extra_spec: serde_json::Value,
) -> Result<OverlayExportReport> {
    write_lora_overlay_with_options(
        out_path,
        meta,
        layers,
        LoraWriteOptions {
            dtype,
            activation: LoraActivation::None,
            norm_input: false,
        },
        extra_spec,
    )
}

/// Export a `lora_v1` `.ninfer-overlay` safetensors file with full activation / input-norm options
/// (supports Phase 3a dense residual hooks `attn_in_out` / `mlp_in_out` and AlphaEdit knowledge overlays).
pub fn write_lora_overlay_with_options(
    out_path: &Path,
    meta: &OverlayHeaderMeta,
    layers: &[LoraLayerOverlay],
    opts: LoraWriteOptions,
    extra_spec: serde_json::Value,
) -> Result<OverlayExportReport> {
    let mut tensors: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let mut layer_ids = Vec::with_capacity(layers.len());
    let mut max_rank = 0usize;
    let st_dtype = match opts.dtype {
        LoraDtype::Bf16 => Dtype::BF16,
        LoraDtype::F32 => Dtype::F32,
    };
    let encode = |vals: &[f32]| -> Vec<u8> {
        match opts.dtype {
            LoraDtype::Bf16 => f32_to_bf16_le_bytes(vals),
            LoraDtype::F32 => f32_to_le_bytes(vals),
        }
    };

    let insert_dense = |tensors: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
                        prefix: String,
                        target: &DenseLoraTarget|
     -> Result<()> {
        if target.b.len() != target.out_dim * target.rank {
            return Err(io_err(format!(
                "{prefix}.lora_B len {} != {}*{}",
                target.b.len(),
                target.out_dim,
                target.rank
            )));
        }
        if target.a.len() != target.rank * target.in_dim {
            return Err(io_err(format!(
                "{prefix}.lora_A len {} != {}*{}",
                target.a.len(),
                target.rank,
                target.in_dim
            )));
        }
        tensors.insert(
            format!("{prefix}.lora_B"),
            (st_dtype, vec![target.out_dim, target.rank], encode(&target.b)),
        );
        tensors.insert(
            format!("{prefix}.lora_A"),
            (st_dtype, vec![target.rank, target.in_dim], encode(&target.a)),
        );
        if let Some(ref bias) = target.bias {
            if bias.len() != target.rank {
                return Err(io_err(format!(
                    "{prefix}.lora_bias len {} != rank {}",
                    bias.len(),
                    target.rank
                )));
            }
            tensors.insert(
                format!("{prefix}.lora_bias"),
                (Dtype::F32, vec![bias.len()], f32_to_le_bytes(bias)),
            );
        }
        if let Some(ref d) = target.row_norm_scale {
            tensors.insert(
                format!("{prefix}.row_norm_scale"),
                (Dtype::F32, vec![d.len()], f32_to_le_bytes(d)),
            );
        }
        Ok(())
    };

    for l in layers {
        let mut touched = false;
        let pfx = format!("layers.{}", l.layer);

        if let Some(ref attn) = l.attn_out {
            touched = true;
            max_rank = max_rank.max(attn.rank);
            insert_dense(&mut tensors, format!("{pfx}.attn_out"), attn)?;
        }

        if let Some(ref shared) = l.shared_mlp_down {
            touched = true;
            max_rank = max_rank.max(shared.rank);
            insert_dense(&mut tensors, format!("{pfx}.shared_mlp_down"), shared)?;
        }

        if let Some(ref attn_io) = l.attn_in_out {
            touched = true;
            max_rank = max_rank.max(attn_io.rank);
            insert_dense(&mut tensors, format!("{pfx}.attn_in_out"), attn_io)?;
        }

        if let Some(ref mlp_io) = l.mlp_in_out {
            touched = true;
            max_rank = max_rank.max(mlp_io.rank);
            insert_dense(&mut tensors, format!("{pfx}.mlp_in_out"), mlp_io)?;
        }

        if let Some(ref moe) = l.routed_mlp_down {
            touched = true;
            max_rank = max_rank.max(moe.rank);
            let k_exp = moe.expert_indices.len();
            tensors.insert(
                format!("{pfx}.routed_mlp_down.lora_B_shared"),
                (st_dtype, vec![moe.out_dim, moe.rank], encode(&moe.b_shared)),
            );
            tensors.insert(
                format!("{pfx}.routed_mlp_down.expert_indices"),
                (Dtype::U32, vec![k_exp], u32_to_le_bytes(&moe.expert_indices)),
            );
            tensors.insert(
                format!("{pfx}.routed_mlp_down.lora_A"),
                (
                    st_dtype,
                    vec![k_exp, moe.rank, moe.in_dim],
                    encode(&moe.a_experts),
                ),
            );
        }

        if touched {
            layer_ids.push(l.layer);
        }
    }

    let spec = serde_json::json!({
        "dtype": match opts.dtype { LoraDtype::Bf16 => "bf16", LoraDtype::F32 => "f32" },
        "activation": opts.activation.as_str(),
        "norm_input": opts.norm_input,
        "layers": layer_ids,
        "max_rank": max_rank,
        "moe_layout": "shared_b_sparse_experts",
        "extra": extra_spec,
    });
    let metadata = build_base_metadata(meta, OverlayKind::LoraV1, spec);
    let (bytes, num_tensors, sha256) = write_overlay_safetensors(out_path, tensors, metadata)?;

    Ok(OverlayExportReport {
        path: out_path.display().to_string(),
        format: OVERLAY_FORMAT_V1.to_string(),
        kind: OverlayKind::LoraV1.as_str().to_string(),
        name: meta.name.clone(),
        bytes,
        num_tensors,
        num_layers: layer_ids.len(),
        max_rank,
        sha256,
    })
}

fn parse_shard_id(shard: &str) -> Result<u32> {
    let tail = shard.rsplit('/').next().unwrap_or(shard);
    tail.parse::<u32>()
        .map_err(|e| io_err(format!("invalid PLE shard id '{shard}': {e}")))
}

/// A single sparse Layer-1 PLE row ready for `.ninfer-overlay` (`ple_engram_v1`) export.
#[derive(Debug, Clone)]
pub struct PleEngramRow {
    pub global_row: u64,
    pub shard_id: u32,
    pub nf4_row: [u8; PLE_NF4_ROW_BYTES],
    pub orig_nf4_row: Option<[u8; PLE_NF4_ROW_BYTES]>,
}

/// Write a `ple_engram_v1` `.ninfer-overlay` safetensors file directly from structured rows.
pub fn write_ple_engram_overlay(
    out_path: &Path,
    meta: &OverlayHeaderMeta,
    ple_layer: usize,
    rows_in: &[PleEngramRow],
    entities: &[serde_json::Value],
) -> Result<OverlayExportReport> {
    if rows_in.is_empty() {
        return Err(io_err("engram cartridge has 0 rows"));
    }

    let mut rows = rows_in.to_vec();
    rows.sort_by_key(|r| r.global_row);

    let n = rows.len();
    let mut global_rows = Vec::with_capacity(n);
    let mut shard_ids = Vec::with_capacity(n);
    let mut nf4_rows = Vec::with_capacity(n * PLE_NF4_ROW_BYTES);
    let mut orig_nf4_rows = Vec::with_capacity(n * PLE_NF4_ROW_BYTES);
    let mut has_all_orig = true;

    for row in &rows {
        global_rows.push(row.global_row);
        shard_ids.push(row.shard_id);
        nf4_rows.extend_from_slice(&row.nf4_row);
        if let Some(orig) = row.orig_nf4_row {
            orig_nf4_rows.extend_from_slice(&orig);
        } else {
            has_all_orig = false;
        }
    }

    let mut tensors: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    tensors.insert(
        "ple.global_rows".to_string(),
        (Dtype::U64, vec![n], u64_to_le_bytes(&global_rows)),
    );
    tensors.insert(
        "ple.shard_ids".to_string(),
        (Dtype::U32, vec![n], u32_to_le_bytes(&shard_ids)),
    );
    tensors.insert(
        "ple.nf4_rows".to_string(),
        (Dtype::U8, vec![n, PLE_NF4_ROW_BYTES], nf4_rows),
    );
    if has_all_orig && orig_nf4_rows.len() == n * PLE_NF4_ROW_BYTES {
        tensors.insert(
            "ple.orig_nf4_rows".to_string(),
            (Dtype::U8, vec![n, PLE_NF4_ROW_BYTES], orig_nf4_rows),
        );
    }

    let spec = serde_json::json!({
        "ple_layer": ple_layer,
        "quant_format": "nf4_g16_e4m3fn",
        "row_bytes": PLE_NF4_ROW_BYTES,
        "num_rows": n,
        "num_entities": entities.len(),
        "entities": entities,
    });
    let metadata = build_base_metadata(meta, OverlayKind::PleEngramV1, spec);
    let (bytes, num_tensors, sha256) = write_overlay_safetensors(out_path, tensors, metadata)?;

    Ok(OverlayExportReport {
        path: out_path.display().to_string(),
        format: OVERLAY_FORMAT_V1.to_string(),
        kind: OverlayKind::PleEngramV1.as_str().to_string(),
        name: meta.name.clone(),
        bytes,
        num_tensors,
        num_layers: 1,
        max_rank: 0,
        sha256,
    })
}

/// Convert an `unbound-engram-cartridge-v1` JSON file into a unified `ple_engram_v1`
/// `.ninfer-overlay` safetensors file (~14 KB - 10 MB).
pub fn write_ple_engram_overlay_from_json(
    engram_json_path: &Path,
    out_path: &Path,
    meta: &OverlayHeaderMeta,
) -> Result<OverlayExportReport> {
    let raw = std::fs::read_to_string(engram_json_path)?;
    let cart: LegacyEngramCartridgeJson = serde_json::from_str(&raw).map_err(|e| {
        io_err(format!(
            "failed parsing engram JSON {}: {e}",
            engram_json_path.display()
        ))
    })?;

    if cart.rows.is_empty() {
        return Err(io_err("engram cartridge has 0 rows"));
    }

    let mut rows = Vec::with_capacity(cart.rows.len());
    for row in &cart.rows {
        let new_bytes = hex::decode(&row.new_hex)
            .map_err(|e| io_err(format!("invalid new_hex at row {}: {e}", row.global_row)))?;
        if new_bytes.len() != PLE_NF4_ROW_BYTES {
            return Err(io_err(format!(
                "expected {PLE_NF4_ROW_BYTES}-byte nf4 row at global_row {}, got {}",
                row.global_row,
                new_bytes.len()
            )));
        }
        let mut nf4_row = [0u8; PLE_NF4_ROW_BYTES];
        nf4_row.copy_from_slice(&new_bytes);
        let orig_nf4_row = if !row.orig_hex.is_empty() {
            let orig_bytes = hex::decode(&row.orig_hex).map_err(|e| {
                io_err(format!("invalid orig_hex at row {}: {e}", row.global_row))
            })?;
            if orig_bytes.len() == PLE_NF4_ROW_BYTES {
                let mut arr = [0u8; PLE_NF4_ROW_BYTES];
                arr.copy_from_slice(&orig_bytes);
                Some(arr)
            } else {
                None
            }
        } else {
            None
        };
        rows.push(PleEngramRow {
            global_row: row.global_row,
            shard_id: parse_shard_id(&row.shard)?,
            nf4_row,
            orig_nf4_row,
        });
    }

    write_ple_engram_overlay(out_path, meta, cart.ple_layer, &rows, &cart.entities)
}

/// Single indexed knowledge chunk stored inside a `kb_cartridge_v1` `.ninfer-overlay`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbCartridgeChunk {
    pub id: usize,
    pub title: String,
    pub source: String,
    pub text: String,
    pub entities: Vec<String>,
    pub terms: BTreeMap<String, u32>,
    pub doc_len: usize,
}

/// Serialized JSON payload stored in tensor `"kb.manifest_json"` (`U8`) of a `kb_cartridge_v1` overlay.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbCartridgeManifest {
    pub avg_doc_len: f32,
    pub idf: BTreeMap<String, f32>,
    pub chunks: Vec<KbCartridgeChunk>,
}

/// Retrieval & injection options embedded in `spec_json` of a `kb_cartridge_v1` overlay.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbCartridgeOptions {
    pub top_k: usize,
    pub max_inject_chars: usize,
    pub min_score: f32,
    pub min_term_hits: usize,
    pub always_inject_if_chars_le: usize,
}

impl Default for KbCartridgeOptions {
    fn default() -> Self {
        Self {
            top_k: 3,
            max_inject_chars: 4000,
            min_score: 2.0,
            min_term_hits: 2,
            always_inject_if_chars_le: 0,
        }
    }
}

/// Write a `kb_cartridge_v1` `.ninfer-overlay` safetensors file (0 GPU VRAM, architecture-agnostic).
pub fn write_kb_cartridge_overlay(
    out_path: &Path,
    meta: &OverlayHeaderMeta,
    manifest: &KbCartridgeManifest,
    opts: &KbCartridgeOptions,
    source_files: &[String],
) -> Result<OverlayExportReport> {
    if manifest.chunks.is_empty() {
        return Err(io_err("kb cartridge has 0 chunks"));
    }
    let manifest_bytes = serde_json::to_vec(manifest)
        .map_err(|e| io_err(format!("failed serializing kb manifest: {e}")))?;

    let mut tensors: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    tensors.insert(
        "kb.manifest_json".to_string(),
        (Dtype::U8, vec![manifest_bytes.len()], manifest_bytes),
    );

    let total_chars: usize = manifest.chunks.iter().map(|c| c.text.len()).sum();
    let spec = serde_json::json!({
        "version": 1,
        "top_k": opts.top_k,
        "max_inject_chars": opts.max_inject_chars,
        "min_score": opts.min_score,
        "min_term_hits": opts.min_term_hits,
        "always_inject_if_chars_le": opts.always_inject_if_chars_le,
        "num_chunks": manifest.chunks.len(),
        "total_chars": total_chars,
        "source_files": source_files,
    });
    let metadata = build_base_metadata(meta, OverlayKind::KbCartridgeV1, spec);
    let (bytes, num_tensors, sha256) = write_overlay_safetensors(out_path, tensors, metadata)?;

    Ok(OverlayExportReport {
        path: out_path.display().to_string(),
        format: OVERLAY_FORMAT_V1.to_string(),
        kind: OverlayKind::KbCartridgeV1.as_str().to_string(),
        name: meta.name.clone(),
        bytes,
        num_tensors,
        num_layers: 0,
        max_rank: 0,
        sha256,
    })
}

/// Validate and inspect any `.ninfer-overlay` v1 safetensors or `.gguf` LoRA file on disk.
pub fn inspect_overlay_file(path: &Path) -> Result<serde_json::Value> {
    if crate::gguf_lora::is_gguf_file(path) {
        return crate::gguf_lora::inspect_gguf_lora_file(path);
    }
    let bytes = std::fs::read(path)?;
    let (_, header_meta) = SafeTensors::read_metadata(&bytes)
        .map_err(|e| io_err(format!("invalid overlay safetensors {}: {e}", path.display())))?;
    let meta_map = header_meta
        .metadata()
        .as_ref()
        .ok_or_else(|| io_err("overlay missing __metadata__ header"))?;
    let format = meta_map.get("format").map(String::as_str).unwrap_or("");
    if format != OVERLAY_FORMAT_V1 {
        return Err(io_err(format!(
            "unexpected overlay format '{format}', expected '{OVERLAY_FORMAT_V1}'"
        )));
    }
    let st = SafeTensors::deserialize(&bytes)
        .map_err(|e| io_err(format!("failed deserializing overlay tensors: {e}")))?;
    let mut tensor_summary = BTreeMap::new();
    for (name, view) in st.tensors() {
        tensor_summary.insert(
            name,
            serde_json::json!({
                "dtype": format!("{:?}", view.dtype()),
                "shape": view.shape(),
                "bytes": view.data().len(),
            }),
        );
    }
    Ok(serde_json::json!({
        "path": path.display().to_string(),
        "file_bytes": bytes.len(),
        "metadata": meta_map,
        "num_tensors": tensor_summary.len(),
        "tensors": tensor_summary,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("unbound_overlay_test_{}_{}", std::process::id(), name));
        p
    }

    #[test]
    fn roundtrip_subspace_v1_overlay() {
        let path = temp_path("subspace.ninfer-overlay");
        let meta = OverlayHeaderMeta {
            name: "test-subspace".into(),
            architecture: "qwen4_moe".into(),
            base_model: "Qwen4-35B-A3B".into(),
            base_artifact_id: Some("deadbeef".into()),
            default_scale: 1.0,
        };
        let layer = SubspaceLayerOverlay {
            layer: 12,
            hidden_size: 4,
            rank: 2,
            q: vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            w_attn: vec![0.9, 0.5],
            w_shared_mlp: vec![1.0, 0.6],
            w_routed_mlp: vec![0.8, 0.4],
            routed_expert_mask: Some(vec![1, 0, 1, 0]),
            attn_row_norm_scale: Some(vec![1.001, 1.002, 1.0, 1.0]),
            shared_mlp_row_norm_scale: None,
        };
        let rep = write_subspace_overlay(&path, &meta, &[layer], serde_json::json!({})).unwrap();
        assert_eq!(rep.kind, "subspace_v1");
        assert_eq!(rep.num_layers, 1);
        assert_eq!(rep.max_rank, 2);
        assert_eq!(rep.num_tensors, 6);

        let info = inspect_overlay_file(&path).unwrap();
        assert_eq!(info["metadata"]["format"], OVERLAY_FORMAT_V1);
        assert_eq!(info["metadata"]["kind"], "subspace_v1");
        assert_eq!(info["tensors"]["layers.12.Q"]["shape"], serde_json::json!([4, 2]));
        assert_eq!(
            info["tensors"]["layers.12.routed_expert_mask"]["shape"],
            serde_json::json!([4])
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn roundtrip_lora_v1_overlay() {
        let path = temp_path("lora.ninfer-overlay");
        let meta = OverlayHeaderMeta {
            name: "test-lora".into(),
            architecture: "qwen4_moe".into(),
            base_model: "Qwen4-35B-A3B".into(),
            base_artifact_id: None,
            default_scale: 1.0,
        };
        let layer = LoraLayerOverlay {
            layer: 20,
            attn_out: Some(DenseLoraTarget {
                out_dim: 4,
                in_dim: 6,
                rank: 2,
                b: vec![0.1; 8],
                a: vec![0.2; 12],
                bias: None,
                row_norm_scale: Some(vec![1.0; 4]),
            }),
            shared_mlp_down: None,
            routed_mlp_down: Some(RoutedMoeLoraTarget {
                num_experts: 8,
                out_dim: 4,
                in_dim: 3,
                rank: 2,
                b_shared: vec![0.3; 8],
                expert_indices: vec![1, 4, 7],
                a_experts: vec![0.4; 3 * 2 * 3],
            }),
            attn_in_out: None,
            mlp_in_out: Some(DenseLoraTarget {
                out_dim: 4,
                in_dim: 4,
                rank: 2,
                b: vec![0.5; 8],
                a: vec![0.6; 8],
                bias: Some(vec![-0.7, -0.7]),
                row_norm_scale: None,
            }),
        };
        let rep = write_lora_overlay_with_options(
            &path,
            &meta,
            &[layer],
            LoraWriteOptions {
                dtype: LoraDtype::Bf16,
                activation: LoraActivation::Relu,
                norm_input: true,
            },
            serde_json::json!({}),
        )
        .unwrap();
        assert_eq!(rep.kind, "lora_v1");
        assert_eq!(rep.num_layers, 1);
        assert_eq!(rep.max_rank, 2);
        assert_eq!(rep.num_tensors, 9);

        let info = inspect_overlay_file(&path).unwrap();
        assert_eq!(info["metadata"]["kind"], "lora_v1");
        assert_eq!(
            info["tensors"]["layers.20.mlp_in_out.lora_bias"]["shape"],
            serde_json::json!([2])
        );
        assert_eq!(
            info["tensors"]["layers.20.routed_mlp_down.lora_A"]["shape"],
            serde_json::json!([3, 2, 3])
        );
        assert_eq!(
            info["tensors"]["layers.20.routed_mlp_down.lora_A"]["dtype"],
            "BF16"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn roundtrip_ple_engram_v1_overlay() {
        let json_path = temp_path("engram.json");
        let out_path = temp_path("engram.ninfer-overlay");
        let hex72 = "ab".repeat(PLE_NF4_ROW_BYTES);
        let orig72 = "cd".repeat(PLE_NF4_ROW_BYTES);
        let sample = serde_json::json!({
            "format": "unbound-engram-cartridge-v1",
            "model": "Qwen4-35B-A3B",
            "ple_layer": 1,
            "num_entities": 1,
            "num_rows": 2,
            "entities": [{"entity": "Kestrel-9 Engine"}],
            "rows": [
                {"global_row": 500, "shard": "weight/000012", "entity": "Kestrel-9 Engine", "orig_hex": orig72, "new_hex": hex72},
                {"global_row": 100, "shard": "weight/000003", "entity": "Kestrel-9 Engine", "orig_hex": orig72, "new_hex": hex72}
            ]
        });
        std::fs::write(&json_path, sample.to_string()).unwrap();

        let meta = OverlayHeaderMeta {
            name: "kb-test".into(),
            architecture: "qwen4_moe".into(),
            base_model: "Qwen4-35B-A3B".into(),
            base_artifact_id: None,
            default_scale: 1.0,
        };
        let rep = write_ple_engram_overlay_from_json(&json_path, &out_path, &meta).unwrap();
        assert_eq!(rep.kind, "ple_engram_v1");
        assert_eq!(rep.num_tensors, 4);

        let info = inspect_overlay_file(&out_path).unwrap();
        assert_eq!(info["metadata"]["kind"], "ple_engram_v1");
        assert_eq!(info["tensors"]["ple.nf4_rows"]["shape"], serde_json::json!([2, 72]));
        let _ = std::fs::remove_file(&json_path);
        let _ = std::fs::remove_file(&out_path);
    }

    #[test]
    fn roundtrip_kb_cartridge_v1_overlay() {
        let out_path = temp_path("kb_cartridge.ninfer-overlay");
        let meta = OverlayHeaderMeta {
            name: "test-kb".into(),
            architecture: "any".into(),
            base_model: "*".into(),
            base_artifact_id: None,
            default_scale: 1.0,
        };
        let mut terms = BTreeMap::new();
        terms.insert("vexordb".into(), 2);
        terms.insert("9184".into(), 1);
        let mut idf = BTreeMap::new();
        idf.insert("vexordb".into(), 2.4);
        let manifest = KbCartridgeManifest {
            avg_doc_len: 12.0,
            idf,
            chunks: vec![KbCartridgeChunk {
                id: 0,
                title: "VexorDB v4.2".into(),
                source: "vexor.md".into(),
                text: "VexorDB v4.2 uses gRPC port 9184.".into(),
                entities: vec!["vexordb".into(), "vexordb v4.2".into()],
                terms,
                doc_len: 12,
            }],
        };
        let rep = write_kb_cartridge_overlay(
            &out_path,
            &meta,
            &manifest,
            &KbCartridgeOptions::default(),
            &["vexor.md".into()],
        )
        .unwrap();
        assert_eq!(rep.kind, "kb_cartridge_v1");
        assert_eq!(rep.num_tensors, 1);

        let info = inspect_overlay_file(&out_path).unwrap();
        assert_eq!(info["metadata"]["kind"], "kb_cartridge_v1");
        assert_eq!(info["tensors"]["kb.manifest_json"]["dtype"], "U8");
        let _ = std::fs::remove_file(&out_path);
    }
}
