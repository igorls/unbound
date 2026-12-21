//! Pure-Rust GGUF v3 LoRA adapter exporter & header inspector for upstream `llama.cpp`
//! (`llama-server`, `llama-cli` on Apple Metal, CUDA, Vulkan, and CPU — zero fork required).
//!
//! Layout matches upstream `llama.cpp` (`src/llama-adapter.cpp` & `src/llama-graph.cpp`):
//! - Header: magic `"GGUF"`, version `3u32`, `n_tensors: u64`, `n_kv: u64`
//! - Required KVs:
//!   - `general.type = "adapter"`
//!   - `general.architecture = <llama.cpp arch>` (e.g. `"muse-glimmer"`, `"qwen4exp"`, `"llama"`)
//!   - `adapter.type = "lora"`
//!   - `adapter.lora.alpha = 0.0f32` (so `llama.cpp` applies `adapter_scale` directly without
//!     dividing by `rank`, preserving exact Unbound multi-layer variable-rank scaling)
//! - Tensor layout (GGML inner-most dimension first = reversed from row-major PyTorch):
//!   - 2D `{base_name}.lora_a`: dims `[in_dim, rank]`, row-major `[rank, in_dim]`
//!   - 2D `{base_name}.lora_b`: dims `[rank, out_dim]`, row-major `[out_dim, rank]`
//!   - 3D `blk.{l}.ffn_down_exps.weight.lora_a`: dims `[in_dim, rank, num_experts]`
//!   - 3D `blk.{l}.ffn_down_exps.weight.lora_b`: dims `[rank, out_dim, num_experts]`

use crate::overlay::{DenseLoraTarget, OverlayExportReport, OverlayHeaderMeta, RoutedMoeLoraTarget};
use crate::pipeline::{PackError, Result};
use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_VERSION: u32 = 3;
pub const GGUF_DEFAULT_ALIGNMENT: usize = 32;
pub const GGUF_LORA_FORMAT_V1: &str = "unbound_gguf_lora_v1";
pub const GGUF_LORA_KIND_V1: &str = "gguf_lora_v1";

// GGUF metadata value types (`gguf_type` enum in gguf.h)
const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

// GGML tensor dtypes (`ggml_type` enum in ggml.h)
const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_BF16: u32 = 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GgufLoraDtype {
    F16,
    Bf16,
    F32,
}

impl GgufLoraDtype {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
        }
    }

    fn ggml_type_id(self) -> u32 {
        match self {
            Self::F32 => GGML_TYPE_F32,
            Self::F16 => GGML_TYPE_F16,
            Self::Bf16 => GGML_TYPE_BF16,
        }
    }

    fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufAttnKind {
    /// Standard or sliding-window self-attention (`blk.{l}.attn_output.weight`).
    SelfAttn,
    /// Linear / Gated DeltaNet / SSM attention (`blk.{l}.ssm_out.weight`).
    LinearAttn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufMlpKind {
    /// Standard dense FFN down projection (`blk.{l}.ffn_down.weight`).
    Dense,
    /// MoE always-on shared expert down projection (`blk.{l}.ffn_down_shexp.weight`).
    SharedExpert,
}

#[derive(Debug, Clone)]
pub struct GgufLoraLayer {
    pub layer: usize,
    pub attn_kind: GgufAttnKind,
    pub attn_out: Option<DenseLoraTarget>,
    pub mlp_kind: GgufMlpKind,
    pub mlp_down: Option<DenseLoraTarget>,
    pub routed_mlp_down: Option<RoutedMoeLoraTarget>,
}

/// Map a HuggingFace `model_type` (and fallback recipe architecture string) to the exact
/// `general.architecture` string expected by upstream `llama.cpp` (`llm_arch_from_string`).
pub fn infer_gguf_architecture(model_type: &str, recipe_arch: &str) -> String {
    let raw = if !model_type.trim().is_empty() && model_type != "unknown" {
        model_type.trim()
    } else {
        recipe_arch.trim()
    };
    let lower = raw.to_ascii_lowercase();
    match lower.as_str() {
        "muse_glimmer" | "muse-glimmer" | "muse_glimmer_text" => "muse-glimmer".to_string(),
        "qwen4_moe" | "qwen4_exp" | "qwen4exp" | "qwen4" => "qwen4exp".to_string(),
        "qwen3_5_moe" | "qwen35moe" => "qwen35moe".to_string(),
        "qwen3_5" | "qwen35" => "qwen35".to_string(),
        "qwen3_moe" | "qwen3moe" => "qwen3moe".to_string(),
        "qwen3" => "qwen3".to_string(),
        "qwen2_moe" | "qwen2moe" => "qwen2moe".to_string(),
        "qwen2" | "qwen2_vl" | "qwen2_5_vl" => "qwen2".to_string(),
        "gemma4" | "gemma4_text" => "gemma4".to_string(),
        "gemma3" | "gemma3_text" => "gemma3".to_string(),
        "gemma2" => "gemma2".to_string(),
        "gemma" => "gemma".to_string(),
        "llama" | "mistral" | "mixtral" => "llama".to_string(),
        "deepseek_v2" | "deepseek_v3" | "deepseek2" => "deepseek2".to_string(),
        "glm4_moe" | "glm4moe" => "glm4moe".to_string(),
        "glm4" => "glm4".to_string(),
        "phi3" => "phi3".to_string(),
        "" => "llama".to_string(),
        other => other.replace('_', "-"),
    }
}

fn io_err(msg: impl Into<String>) -> PackError {
    PackError::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        msg.into(),
    ))
}

#[derive(Debug, Clone)]
enum GgufKvValue {
    U32(u32),
    F32(f32),
    Str(String),
}

struct GgufTensorEntry {
    name: String,
    /// GGML dimensions `[ne0, ne1, ...]` (inner-most contiguous dimension first).
    dims: Vec<u64>,
    dtype: GgufLoraDtype,
    data: Vec<u8>,
}

fn encode_f32_slice(vals: &[f32], dtype: GgufLoraDtype) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * dtype.elem_bytes());
    match dtype {
        GgufLoraDtype::F16 => {
            for &v in vals {
                out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
        }
        GgufLoraDtype::Bf16 => {
            for &v in vals {
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
        }
        GgufLoraDtype::F32 => {
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    out
}

fn align_up(offset: u64, alignment: u64) -> u64 {
    let rem = offset % alignment;
    if rem == 0 {
        offset
    } else {
        offset + (alignment - rem)
    }
}

struct HashingWriter<W: Write> {
    inner: W,
    hasher: Sha256,
    written: u64,
}

impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            written: 0,
        }
    }

    fn write_all_checked(&mut self, buf: &[u8]) -> Result<()> {
        self.inner.write_all(buf)?;
        self.hasher.update(buf);
        self.written += buf.len() as u64;
        Ok(())
    }

    fn write_u32(&mut self, v: u32) -> Result<()> {
        self.write_all_checked(&v.to_le_bytes())
    }

    fn write_u64(&mut self, v: u64) -> Result<()> {
        self.write_all_checked(&v.to_le_bytes())
    }

    fn write_f32(&mut self, v: f32) -> Result<()> {
        self.write_all_checked(&v.to_le_bytes())
    }

    fn write_gguf_str(&mut self, s: &str) -> Result<()> {
        self.write_u64(s.len() as u64)?;
        self.write_all_checked(s.as_bytes())
    }

    fn write_zeros(&mut self, mut count: u64) -> Result<()> {
        const ZEROS: [u8; 64] = [0u8; 64];
        while count > 0 {
            let chunk = (count as usize).min(ZEROS.len());
            self.write_all_checked(&ZEROS[..chunk])?;
            count -= chunk as u64;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<(u64, String)> {
        self.inner.flush()?;
        Ok((self.written, hex::encode(self.hasher.finalize())))
    }
}

/// Export Unbound low-rank factors directly into a standard upstream `llama.cpp` GGUF v3 LoRA
/// adapter (`*.lora.gguf`) without any Python dependency.
pub fn write_gguf_lora_overlay(
    out_path: &Path,
    meta: &OverlayHeaderMeta,
    gguf_arch: &str,
    layers: &[GgufLoraLayer],
    dtype: GgufLoraDtype,
    extra_spec: serde_json::Value,
) -> Result<OverlayExportReport> {
    if gguf_arch.trim().is_empty() {
        return Err(io_err("gguf_arch must not be empty"));
    }

    let mut entries: BTreeMap<String, GgufTensorEntry> = BTreeMap::new();
    let mut layer_ids = Vec::with_capacity(layers.len());
    let mut max_rank = 0usize;
    let mut has_routed_experts = false;

    let push_dense = |entries: &mut BTreeMap<String, GgufTensorEntry>,
                      max_rank: &mut usize,
                      base_name: String,
                      target: &DenseLoraTarget|
     -> Result<()> {
        if target.rank == 0 || target.in_dim == 0 || target.out_dim == 0 {
            return Ok(());
        }
        if target.a.len() != target.rank * target.in_dim {
            return Err(io_err(format!(
                "{base_name}.lora_a len {} != {}*{}",
                target.a.len(),
                target.rank,
                target.in_dim
            )));
        }
        if target.b.len() != target.out_dim * target.rank {
            return Err(io_err(format!(
                "{base_name}.lora_b len {} != {}*{}",
                target.b.len(),
                target.out_dim,
                target.rank
            )));
        }
        *max_rank = (*max_rank).max(target.rank);

        let name_a = format!("{base_name}.lora_a");
        entries.insert(
            name_a.clone(),
            GgufTensorEntry {
                name: name_a,
                dims: vec![target.in_dim as u64, target.rank as u64],
                dtype,
                data: encode_f32_slice(&target.a, dtype),
            },
        );
        let name_b = format!("{base_name}.lora_b");
        entries.insert(
            name_b.clone(),
            GgufTensorEntry {
                name: name_b,
                dims: vec![target.rank as u64, target.out_dim as u64],
                dtype,
                data: encode_f32_slice(&target.b, dtype),
            },
        );
        Ok(())
    };

    for l in layers {
        let mut touched = false;

        if let Some(ref attn) = l.attn_out {
            if attn.rank > 0 {
                touched = true;
                let base = match l.attn_kind {
                    GgufAttnKind::SelfAttn => format!("blk.{}.attn_output.weight", l.layer),
                    GgufAttnKind::LinearAttn => format!("blk.{}.ssm_out.weight", l.layer),
                };
                push_dense(&mut entries, &mut max_rank, base, attn)?;
            }
        }

        if let Some(ref mlp) = l.mlp_down {
            if mlp.rank > 0 {
                touched = true;
                let base = match l.mlp_kind {
                    GgufMlpKind::Dense => format!("blk.{}.ffn_down.weight", l.layer),
                    GgufMlpKind::SharedExpert => format!("blk.{}.ffn_down_shexp.weight", l.layer),
                };
                push_dense(&mut entries, &mut max_rank, base, mlp)?;
            }
        }

        if let Some(ref moe) = l.routed_mlp_down {
            if moe.rank > 0 && moe.num_experts > 0 && !moe.expert_indices.is_empty() {
                let k_exp = moe.expert_indices.len();
                let a_slice_len = moe.rank * moe.in_dim;
                let b_slice_len = moe.out_dim * moe.rank;
                if moe.b_shared.len() != b_slice_len {
                    return Err(io_err(format!(
                        "blk.{}.ffn_down_exps b_shared len {} != {}*{}",
                        l.layer,
                        moe.b_shared.len(),
                        moe.out_dim,
                        moe.rank
                    )));
                }
                if moe.a_experts.len() != k_exp * a_slice_len {
                    return Err(io_err(format!(
                        "blk.{}.ffn_down_exps a_experts len {} != {}*{}*{}",
                        l.layer,
                        moe.a_experts.len(),
                        k_exp,
                        moe.rank,
                        moe.in_dim
                    )));
                }
                touched = true;
                has_routed_experts = true;
                max_rank = max_rank.max(moe.rank);

                let elem_bytes = dtype.elem_bytes();
                let a_slice_bytes = a_slice_len * elem_bytes;
                let b_slice_bytes = b_slice_len * elem_bytes;
                let mut a_dense = vec![0u8; moe.num_experts * a_slice_bytes];
                let mut b_dense = vec![0u8; moe.num_experts * b_slice_bytes];
                let b_encoded = encode_f32_slice(&moe.b_shared, dtype);

                for (slot, &exp_id_u32) in moe.expert_indices.iter().enumerate() {
                    let exp_id = exp_id_u32 as usize;
                    if exp_id >= moe.num_experts {
                        return Err(io_err(format!(
                            "blk.{}.ffn_down_exps expert_index {} >= num_experts {}",
                            l.layer, exp_id, moe.num_experts
                        )));
                    }
                    let src_a = &moe.a_experts[slot * a_slice_len..(slot + 1) * a_slice_len];
                    let enc_a = encode_f32_slice(src_a, dtype);
                    a_dense[exp_id * a_slice_bytes..(exp_id + 1) * a_slice_bytes]
                        .copy_from_slice(&enc_a);
                    b_dense[exp_id * b_slice_bytes..(exp_id + 1) * b_slice_bytes]
                        .copy_from_slice(&b_encoded);
                }

                let base = format!("blk.{}.ffn_down_exps.weight", l.layer);
                let name_a = format!("{base}.lora_a");
                entries.insert(
                    name_a.clone(),
                    GgufTensorEntry {
                        name: name_a,
                        dims: vec![
                            moe.in_dim as u64,
                            moe.rank as u64,
                            moe.num_experts as u64,
                        ],
                        dtype,
                        data: a_dense,
                    },
                );
                let name_b = format!("{base}.lora_b");
                entries.insert(
                    name_b.clone(),
                    GgufTensorEntry {
                        name: name_b,
                        dims: vec![
                            moe.rank as u64,
                            moe.out_dim as u64,
                            moe.num_experts as u64,
                        ],
                        dtype,
                        data: b_dense,
                    },
                );
            }
        }

        if touched {
            layer_ids.push(l.layer);
        }
    }

    if entries.is_empty() {
        return Err(io_err("GGUF LoRA overlay has 0 tensors to export"));
    }

    let spec = serde_json::json!({
        "dtype": dtype.as_str(),
        "gguf_architecture": gguf_arch,
        "adapter_alpha": 0.0,
        "layers": layer_ids,
        "max_rank": max_rank,
        "has_routed_experts": has_routed_experts,
        "extra": extra_spec,
    });

    let kvs: Vec<(&str, GgufKvValue)> = vec![
        ("general.type", GgufKvValue::Str("adapter".to_string())),
        (
            "general.architecture",
            GgufKvValue::Str(gguf_arch.to_string()),
        ),
        ("general.name", GgufKvValue::Str(meta.name.clone())),
        (
            "general.description",
            GgufKvValue::Str(
                "Unbound low-rank subspace overlay exported as a standard GGUF v3 LoRA adapter"
                    .to_string(),
            ),
        ),
        (
            "general.alignment",
            GgufKvValue::U32(GGUF_DEFAULT_ALIGNMENT as u32),
        ),
        ("adapter.type", GgufKvValue::Str("lora".to_string())),
        // alpha = 0.0f tells llama.cpp to apply `adapter_scale` directly without dividing by rank
        ("adapter.lora.alpha", GgufKvValue::F32(0.0f32)),
        (
            "unbound.format",
            GgufKvValue::Str(GGUF_LORA_FORMAT_V1.to_string()),
        ),
        (
            "unbound.kind",
            GgufKvValue::Str(GGUF_LORA_KIND_V1.to_string()),
        ),
        (
            "unbound.base_model",
            GgufKvValue::Str(meta.base_model.clone()),
        ),
        (
            "unbound.default_scale",
            GgufKvValue::F32(meta.default_scale),
        ),
        ("unbound.spec_json", GgufKvValue::Str(spec.to_string())),
    ];

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let file = File::create(out_path)?;
    let mut w = HashingWriter::new(BufWriter::with_capacity(256 * 1024, file));

    // 1. Header
    w.write_all_checked(GGUF_MAGIC)?;
    w.write_u32(GGUF_VERSION)?;
    w.write_u64(entries.len() as u64)?;
    w.write_u64(kvs.len() as u64)?;

    // 2. Metadata KVs
    for (key, val) in &kvs {
        w.write_gguf_str(key)?;
        match val {
            GgufKvValue::U32(v) => {
                w.write_u32(GGUF_TYPE_UINT32)?;
                w.write_u32(*v)?;
            }
            GgufKvValue::F32(v) => {
                w.write_u32(GGUF_TYPE_FLOAT32)?;
                w.write_f32(*v)?;
            }
            GgufKvValue::Str(s) => {
                w.write_u32(GGUF_TYPE_STRING)?;
                w.write_gguf_str(s)?;
            }
        }
    }

    // 3. Tensor Info headers with 32-byte aligned relative offsets
    let align = GGUF_DEFAULT_ALIGNMENT as u64;
    let mut rel_offset: u64 = 0;
    let mut offsets: Vec<u64> = Vec::with_capacity(entries.len());
    for entry in entries.values() {
        rel_offset = align_up(rel_offset, align);
        offsets.push(rel_offset);
        w.write_gguf_str(&entry.name)?;
        w.write_u32(entry.dims.len() as u32)?;
        for &d in &entry.dims {
            w.write_u64(d)?;
        }
        w.write_u32(entry.dtype.ggml_type_id())?;
        w.write_u64(rel_offset)?;
        rel_offset += entry.data.len() as u64;
    }

    // 4. Pad header to alignment before tensor data block
    let data_start = align_up(w.written, align);
    w.write_zeros(data_start - w.written)?;

    // 5. Tensor data payloads
    for (entry, &expected_rel) in entries.values().zip(offsets.iter()) {
        let target_pos = data_start + expected_rel;
        if target_pos > w.written {
            w.write_zeros(target_pos - w.written)?;
        }
        w.write_all_checked(&entry.data)?;
    }

    let (bytes, sha256) = w.finish()?;
    Ok(OverlayExportReport {
        path: out_path.display().to_string(),
        format: GGUF_LORA_FORMAT_V1.to_string(),
        kind: GGUF_LORA_KIND_V1.to_string(),
        name: meta.name.clone(),
        bytes,
        num_tensors: entries.len(),
        num_layers: layer_ids.len(),
        max_rank,
        sha256,
    })
}

/// Returns `true` if `path` starts with the 4-byte `"GGUF"` magic header.
pub fn is_gguf_file(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && &magic == GGUF_MAGIC
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn read_i8<R: Read>(r: &mut R) -> Result<i8> {
    Ok(read_u8(r)? as i8)
}
fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}
fn read_i16<R: Read>(r: &mut R) -> Result<i16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(i16::from_le_bytes(b))
}
fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_i32<R: Read>(r: &mut R) -> Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_i64<R: Read>(r: &mut R) -> Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}
fn read_f32<R: Read>(r: &mut R) -> Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}
fn read_f64<R: Read>(r: &mut R) -> Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}
fn read_gguf_str<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64(r)? as usize;
    if len > 64 * 1024 * 1024 {
        return Err(io_err(format!("GGUF string length {len} exceeds 64 MiB")));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| io_err(format!("invalid UTF-8 in GGUF string: {e}")))
}

fn read_gguf_val<R: Read>(r: &mut R, vtype: u32) -> Result<serde_json::Value> {
    match vtype {
        GGUF_TYPE_UINT8 => Ok(serde_json::json!(read_u8(r)?)),
        GGUF_TYPE_INT8 => Ok(serde_json::json!(read_i8(r)?)),
        GGUF_TYPE_UINT16 => Ok(serde_json::json!(read_u16(r)?)),
        GGUF_TYPE_INT16 => Ok(serde_json::json!(read_i16(r)?)),
        GGUF_TYPE_UINT32 => Ok(serde_json::json!(read_u32(r)?)),
        GGUF_TYPE_INT32 => Ok(serde_json::json!(read_i32(r)?)),
        GGUF_TYPE_FLOAT32 => Ok(serde_json::json!(read_f32(r)?)),
        GGUF_TYPE_BOOL => Ok(serde_json::json!(read_u8(r)? != 0)),
        GGUF_TYPE_STRING => Ok(serde_json::json!(read_gguf_str(r)?)),
        GGUF_TYPE_UINT64 => Ok(serde_json::json!(read_u64(r)?)),
        GGUF_TYPE_INT64 => Ok(serde_json::json!(read_i64(r)?)),
        GGUF_TYPE_FLOAT64 => Ok(serde_json::json!(read_f64(r)?)),
        GGUF_TYPE_ARRAY => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)? as usize;
            // For huge tokenizer arrays in full model GGUFs, skip storing every token in JSON
            let store = count <= 64;
            let mut arr = if store {
                Vec::with_capacity(count)
            } else {
                Vec::new()
            };
            for _ in 0..count {
                let v = read_gguf_val(r, elem_type)?;
                if store {
                    arr.push(v);
                }
            }
            if store {
                Ok(serde_json::Value::Array(arr))
            } else {
                Ok(serde_json::json!(format!("<array len={count}>")))
            }
        }
        other => Err(io_err(format!("unsupported GGUF value type {other}"))),
    }
}

fn ggml_type_name(id: u32) -> &'static str {
    match id {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        30 => "BF16",
        _ => "OTHER",
    }
}

fn ggml_elem_bytes(id: u32) -> Option<u64> {
    match id {
        0 => Some(4),
        1 | 30 => Some(2),
        _ => None,
    }
}

/// Zero-payload header inspection of any GGUF v2/v3 file (returns Unbound-compatible metadata
/// JSON so both `unbound inspect-overlay` and Unbound Studio handle `.gguf` LoRAs natively).
pub fn inspect_gguf_lora_file(path: &Path) -> Result<serde_json::Value> {
    let file_bytes = std::fs::metadata(path)?.len();
    let f = File::open(path)?;
    let mut r = BufReader::with_capacity(64 * 1024, f);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(io_err(format!(
            "{} is not a GGUF file (bad magic)",
            path.display()
        )));
    }
    let version = read_u32(&mut r)?;
    if version < 2 || version > 3 {
        return Err(io_err(format!(
            "unsupported GGUF version {version} in {}",
            path.display()
        )));
    }
    let n_tensors = read_u64(&mut r)? as usize;
    let n_kv = read_u64(&mut r)? as usize;

    let mut gguf_meta: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    for _ in 0..n_kv {
        let key = read_gguf_str(&mut r)?;
        let vtype = read_u32(&mut r)?;
        let val = read_gguf_val(&mut r, vtype)?;
        gguf_meta.insert(key, val);
    }

    let mut tensors: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    let mut layers_seen: BTreeSet<usize> = BTreeSet::new();
    let mut max_rank: usize = 0;

    for _ in 0..n_tensors {
        let name = read_gguf_str(&mut r)?;
        let n_dims = read_u32(&mut r)? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        let mut nelems: u64 = 1;
        for _ in 0..n_dims {
            let d = read_u64(&mut r)?;
            nelems = nelems.saturating_mul(d);
            dims.push(d);
        }
        let gtype = read_u32(&mut r)?;
        let offset = read_u64(&mut r)?;

        if let Some(rest) = name.strip_prefix("blk.") {
            if let Some((blk_s, _)) = rest.split_once('.') {
                if let Ok(blk) = blk_s.parse::<usize>() {
                    layers_seen.insert(blk);
                }
            }
        }
        if name.ends_with(".lora_b") && !dims.is_empty() {
            max_rank = max_rank.max(dims[0] as usize);
        }

        let nbytes = ggml_elem_bytes(gtype).map(|eb| nelems.saturating_mul(eb));
        tensors.insert(
            name,
            serde_json::json!({
                "dtype": ggml_type_name(gtype),
                "shape": dims,
                "offset": offset,
                "bytes": nbytes,
            }),
        );
    }

    let gen_type = gguf_meta
        .get("general.type")
        .and_then(|v| v.as_str())
        .unwrap_or("model");
    let adapter_type = gguf_meta
        .get("adapter.type")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let is_lora = gen_type == "adapter" && adapter_type == "lora";

    let kind = if is_lora {
        GGUF_LORA_KIND_V1
    } else if gen_type == "model" {
        "gguf_model"
    } else {
        "gguf_unknown"
    };

    let arch = gguf_meta
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let default_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("adapter")
        .to_string();
    let name = gguf_meta
        .get("general.name")
        .and_then(|v| v.as_str())
        .unwrap_or(&default_name)
        .to_string();
    let base_model = gguf_meta
        .get("unbound.base_model")
        .and_then(|v| v.as_str())
        .unwrap_or(&arch)
        .to_string();
    let default_scale = gguf_meta
        .get("unbound.default_scale")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0);
    let alpha = gguf_meta
        .get("adapter.lora.alpha")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);

    let spec_json = gguf_meta
        .get("unbound.spec_json")
        .and_then(|v| v.as_str())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| {
            serde_json::json!({
                "gguf_version": version,
                "gguf_architecture": arch,
                "adapter_alpha": alpha,
                "layers": layers_seen.iter().copied().collect::<Vec<_>>(),
                "max_rank": max_rank,
                "num_tensors": n_tensors,
            })
            .to_string()
        });

    let mut metadata = BTreeMap::new();
    metadata.insert(
        "format".to_string(),
        gguf_meta
            .get("unbound.format")
            .and_then(|v| v.as_str())
            .unwrap_or("gguf_v3")
            .to_string(),
    );
    metadata.insert("kind".to_string(), kind.to_string());
    metadata.insert("name".to_string(), name);
    metadata.insert("architecture".to_string(), arch);
    metadata.insert("base_model".to_string(), base_model);
    metadata.insert("default_scale".to_string(), format!("{default_scale}"));
    metadata.insert("spec_json".to_string(), spec_json);

    Ok(serde_json::json!({
        "path": path.display().to_string(),
        "file_bytes": file_bytes,
        "gguf_version": version,
        "metadata": metadata,
        "gguf_metadata": gguf_meta,
        "num_tensors": tensors.len(),
        "layer_count": layers_seen.len(),
        "max_rank": max_rank,
        "tensors": tensors,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("unbound_gguf_lora_test_{}_{}", std::process::id(), name));
        p
    }

    #[test]
    fn maps_known_architectures_to_llama_cpp_names() {
        assert_eq!(infer_gguf_architecture("muse_glimmer", "generic_dense"), "muse-glimmer");
        assert_eq!(infer_gguf_architecture("qwen4_moe", "qwen4_moe"), "qwen4exp");
        assert_eq!(infer_gguf_architecture("qwen3_moe", "generic_moe"), "qwen3moe");
        assert_eq!(infer_gguf_architecture("gemma3_text", "generic_dense"), "gemma3");
        assert_eq!(infer_gguf_architecture("mistral", "generic_dense"), "llama");
    }

    #[test]
    fn roundtrip_dense_and_moe_gguf_lora_f16() {
        let path = temp_path("dense_moe.lora.gguf");
        let meta = OverlayHeaderMeta {
            name: "muse-unbound-test".into(),
            architecture: "muse_glimmer".into(),
            base_model: "Muse-Glimmer-1.5-30B".into(),
            base_artifact_id: None,
            default_scale: 1.0,
        };
        let layer_dense = GgufLoraLayer {
            layer: 14,
            attn_kind: GgufAttnKind::SelfAttn,
            attn_out: Some(DenseLoraTarget {
                out_dim: 4,
                in_dim: 6,
                rank: 2,
                b: vec![0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8],
                a: vec![0.25; 2 * 6],
                bias: None,
                row_norm_scale: None,
            }),
            mlp_kind: GgufMlpKind::Dense,
            mlp_down: Some(DenseLoraTarget {
                out_dim: 4,
                in_dim: 8,
                rank: 3,
                b: vec![-0.1; 4 * 3],
                a: vec![0.5; 3 * 8],
                bias: None,
                row_norm_scale: None,
            }),
            routed_mlp_down: None,
        };
        let layer_moe = GgufLoraLayer {
            layer: 20,
            attn_kind: GgufAttnKind::LinearAttn,
            attn_out: Some(DenseLoraTarget {
                out_dim: 4,
                in_dim: 5,
                rank: 2,
                b: vec![0.2; 4 * 2],
                a: vec![0.3; 2 * 5],
                bias: None,
                row_norm_scale: None,
            }),
            mlp_kind: GgufMlpKind::SharedExpert,
            mlp_down: Some(DenseLoraTarget {
                out_dim: 4,
                in_dim: 3,
                rank: 2,
                b: vec![0.4; 4 * 2],
                a: vec![0.5; 2 * 3],
                bias: None,
                row_norm_scale: None,
            }),
            routed_mlp_down: Some(RoutedMoeLoraTarget {
                num_experts: 4,
                out_dim: 4,
                in_dim: 3,
                rank: 2,
                b_shared: vec![1.0; 4 * 2],
                expert_indices: vec![1, 3],
                a_experts: vec![2.0; 2 * 2 * 3],
            }),
        };

        let rep = write_gguf_lora_overlay(
            &path,
            &meta,
            "muse-glimmer",
            &[layer_dense, layer_moe],
            GgufLoraDtype::F16,
            serde_json::json!({"recipe_name": "test"}),
        )
        .unwrap();

        assert_eq!(rep.kind, GGUF_LORA_KIND_V1);
        assert_eq!(rep.num_layers, 2);
        assert_eq!(rep.max_rank, 3);
        assert_eq!(rep.num_tensors, 10);
        assert!(is_gguf_file(&path));

        let info = inspect_gguf_lora_file(&path).unwrap();
        assert_eq!(info["gguf_version"], 3);
        assert_eq!(info["metadata"]["kind"], GGUF_LORA_KIND_V1);
        assert_eq!(info["metadata"]["architecture"], "muse-glimmer");
        assert_eq!(info["gguf_metadata"]["general.type"], "adapter");
        assert_eq!(info["gguf_metadata"]["adapter.type"], "lora");
        assert_eq!(info["gguf_metadata"]["adapter.lora.alpha"], 0.0);

        // Verify GGML dimension ordering (ne0 = inner-most)
        assert_eq!(
            info["tensors"]["blk.14.attn_output.weight.lora_a"]["shape"],
            serde_json::json!([6, 2])
        );
        assert_eq!(
            info["tensors"]["blk.14.attn_output.weight.lora_b"]["shape"],
            serde_json::json!([2, 4])
        );
        assert_eq!(
            info["tensors"]["blk.14.ffn_down.weight.lora_a"]["shape"],
            serde_json::json!([8, 3])
        );
        assert_eq!(
            info["tensors"]["blk.14.ffn_down.weight.lora_b"]["shape"],
            serde_json::json!([3, 4])
        );
        assert_eq!(
            info["tensors"]["blk.20.ssm_out.weight.lora_a"]["shape"],
            serde_json::json!([5, 2])
        );
        assert_eq!(
            info["tensors"]["blk.20.ffn_down_shexp.weight.lora_a"]["shape"],
            serde_json::json!([3, 2])
        );
        assert_eq!(
            info["tensors"]["blk.20.ffn_down_exps.weight.lora_a"]["shape"],
            serde_json::json!([3, 2, 4])
        );
        assert_eq!(
            info["tensors"]["blk.20.ffn_down_exps.weight.lora_b"]["shape"],
            serde_json::json!([2, 4, 4])
        );
        // Verify 32-byte alignment of every tensor offset
        for (_k, v) in info["tensors"].as_object().unwrap() {
            assert_eq!(v["offset"].as_u64().unwrap() % 32, 0);
            assert_eq!(v["dtype"], "F16");
        }

        let _ = std::fs::remove_file(&path);
    }
}
