//! Bit-exact, zero-copy-friendly NInfer v3 incremental tensor patcher.
//!
//! Instead of re-converting an entire 32+ GB `.ninfer` artifact from scratch after every weight
//! surgery pass, this module encodes ONLY the modified projection weights (`linear_attn.out_proj`,
//! `self_attn.o_proj`, `shared_expert.down_proj`, `experts.down_proj`) using NInfer's exact
//! `fp8_row_maxabs` and `nvfp4_batched_maxabs` codecs, verifies exact encoded byte counts, and
//! creates/applies/reverts compact (~5.4 GB) reversible binary delta patches directly against an
//! existing `.ninfer` v3 container (single-file or multi-part `.part-NNNN`).

use crate::pipeline::{PackError, Result};
use half::bf16;
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use unbound_core::{CheckpointIndex, SurgeryManifest};

const ENTRY_MAGIC: [u8; 8] = *b"NINFER\0\x03";
const PART_MAGIC: [u8; 8] = *b"NINPRT\0\x03";
const DELTA_MAGIC: [u8; 8] = *b"UNBDLT\0\x01";
const PLANE_ALIGNMENT: usize = 256;
const FILE_ALIGNMENT: u64 = 4096;

fn align_up_usize(val: usize, align: usize) -> usize {
    (val + align - 1) / align * align
}

fn align_up_u64(val: u64, align: u64) -> u64 {
    (val + align - 1) / align * align
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

// ---------------------------------------------------------------------------
// Exact E4M3FN + E2M1 + NInfer v3 encoders
// ---------------------------------------------------------------------------

fn positive_e4m3fn_table() -> &'static [f32; 127] {
    static TABLE: OnceLock<[f32; 127]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0.0f32; 127];
        for word in 0u8..127u8 {
            let exp = ((word >> 3) & 0xF) as i32;
            let frac = (word & 0x7) as f64;
            let val = if exp == 0 {
                frac * 2.0f64.powi(-9)
            } else {
                (1.0 + frac / 8.0) * 2.0f64.powi(exp - 7)
            };
            t[word as usize] = val as f32;
        }
        t
    })
}

#[inline]
fn decode_e4m3fn_pos(word: u8) -> f32 {
    positive_e4m3fn_table()[(word & 0x7F).min(126) as usize]
}

/// Round a finite f32 (already clamped to `[-448.0, 448.0]`) to exact E4M3FN byte (RNE ties-to-even).
#[inline]
fn f32_to_e4m3fn_rne(value: f32) -> u8 {
    let tbl = positive_e4m3fn_table();
    let mag = value.abs();
    let upper = match tbl.binary_search_by(|probe| probe.total_cmp(&mag)) {
        Ok(i) => i,
        Err(i) => i.min(0x7E),
    };
    let lower = upper.saturating_sub(1);
    let lower_dist = mag - tbl[lower];
    let upper_dist = tbl[upper] - mag;
    let choose_upper = (upper_dist < lower_dist)
        || (upper_dist == lower_dist && (upper & 1) == 0);
    let mut word = if choose_upper { upper as u8 } else { lower as u8 };
    if value.is_sign_negative() {
        word |= 0x80;
    }
    word
}

#[inline]
fn bf16_rne_word_nonneg(value: f32) -> u16 {
    let bits = value.to_bits();
    let upper = bits >> 16;
    let rounded = ((bits as u64) + 0x7FFFu64 + ((upper & 1) as u64)) >> 16;
    rounded as u16
}

/// Exact NInfer `fp8_row_maxabs` encoder for `fp8_e4m3fn_row_bf16` (`row_scale_v1`) and
/// `fp8_e4m3fn_row_fp32` (`row_scale_fp32_v1`).
pub fn encode_fp8_row_maxabs(
    values: &[f32],
    n: usize,
    k: usize,
    bf16_scales: bool,
) -> Result<Vec<u8>> {
    if values.len() != n * k {
        return Err(PackError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("fp8_row_maxabs expected {} values for [{n},{k}], got {}", n * k, values.len()),
        )));
    }
    let scale_bytes = if bf16_scales { 2 } else { 4 };
    let code_plane_bytes = n * k;
    let scale_plane_offset = align_up_usize(code_plane_bytes, PLANE_ALIGNMENT);
    let scale_plane_bytes = n * scale_bytes;
    let payload_bytes = scale_plane_offset + scale_plane_bytes;

    let row_results: Vec<(Vec<u8>, u32)> = (0..n)
        .into_par_iter()
        .map(|row| {
            let slice = &values[row * k..(row + 1) * k];
            let mut max_abs = 0.0f32;
            for &v in slice {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs == 0.0 {
                return (vec![0u8; k], 0u32);
            }
            let raw_scale = ((max_abs as f64) / 448.0f64) as f32;
            let (scale32, scale_word) = if bf16_scales {
                let mut w = bf16_rne_word_nonneg(raw_scale);
                if w == 0 {
                    w = 0x0001;
                }
                let s32 = f32::from_bits((w as u32) << 16);
                (s32, w as u32)
            } else {
                (raw_scale, raw_scale.to_bits())
            };
            let reciprocal = (1.0f64 / (scale32 as f64)) as f32;
            let mut codes = Vec::with_capacity(k);
            for &v in slice {
                let norm = ((v as f64) * (reciprocal as f64)) as f32;
                let bounded = norm.clamp(-448.0, 448.0);
                codes.push(f32_to_e4m3fn_rne(bounded));
            }
            (codes, scale_word)
        })
        .collect();

    let mut payload = vec![0u8; payload_bytes];
    for (row, (codes, scale_word)) in row_results.into_iter().enumerate() {
        payload[row * k..(row + 1) * k].copy_from_slice(&codes);
        let soff = scale_plane_offset + row * scale_bytes;
        if bf16_scales {
            let b = (scale_word as u16).to_le_bytes();
            payload[soff..soff + 2].copy_from_slice(&b);
        } else {
            let b = scale_word.to_le_bytes();
            payload[soff..soff + 4].copy_from_slice(&b);
        }
    }
    Ok(payload)
}

#[inline]
fn e2m1_rne_nibble(v: f32) -> u8 {
    const BOUNDARIES: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
    const TIES_UP: [bool; 7] = [false, true, false, true, false, true, false];
    let mag = v.abs();
    let mut code = 0u8;
    for i in 0..7 {
        if mag > BOUNDARIES[i] || (mag == BOUNDARIES[i] && TIES_UP[i]) {
            code += 1;
        }
    }
    if v.is_sign_negative() {
        code |= 0x8;
    }
    code
}

/// Exact NInfer `nvfp4_batched_maxabs` encoder (`nvfp4`, `batched_block_scale_k16_m128x4_v1`)
/// for `[E, N, K]` routed-expert tensors (or `[1, N, K]` for 2D matrices).
pub fn encode_nvfp4_batched_maxabs(
    values: &[f32],
    matrices: usize,
    n: usize,
    k: usize,
) -> Result<Vec<u8>> {
    if values.len() != matrices * n * k || n % 128 != 0 || k % 64 != 0 {
        return Err(PackError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "nvfp4_batched_maxabs invalid shape [{matrices},{n},{k}] for {} values",
                values.len()
            ),
        )));
    }
    let groups_per_row = k / 16;
    let k_tiles = k / 64;
    let code_plane_bytes = matrices * n * k / 2;
    let scale_plane_offset = align_up_usize(code_plane_bytes, PLANE_ALIGNMENT);
    let scale_plane_bytes = matrices * n * groups_per_row;
    let matrix_scale_offset = scale_plane_offset + scale_plane_bytes;
    let payload_bytes = matrix_scale_offset + 4 * matrices;

    // Encode each expert matrix in parallel.
    let expert_results: Vec<(Vec<u8>, Vec<u8>, f32)> = (0..matrices)
        .into_par_iter()
        .map(|m| {
            let mat = &values[m * n * k..(m + 1) * n * k];
            let mut amax = 0.0f32;
            for &v in mat {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let d = if amax > 0.0 {
                (2688.0f64 / (amax as f64)) as f32
            } else {
                1.0f32
            };

            let mut codes = vec![0u8; n * (k / 2)];
            let mut natural_scales = vec![0u8; n * groups_per_row];

            for row in 0..n {
                let row_in = &mat[row * k..(row + 1) * k];
                let row_codes = &mut codes[row * (k / 2)..(row + 1) * (k / 2)];
                let row_scales = &mut natural_scales[row * groups_per_row..(row + 1) * groups_per_row];
                for g in 0..groups_per_row {
                    let base = g * 16;
                    let mut y = [0.0f32; 16];
                    let mut gmax = 0.0f32;
                    for i in 0..16 {
                        let yi = row_in[base + i] * d;
                        y[i] = yi;
                        let a = yi.abs();
                        if a > gmax {
                            gmax = a;
                        }
                    }
                    let s_raw = (gmax / 6.0f32).min(448.0f32);
                    let s_u8 = f32_to_e4m3fn_rne(s_raw) & 0x7F;
                    row_scales[g] = s_u8;
                    let s_dec = decode_e4m3fn_pos(s_u8);
                    for pair in 0..8 {
                        let r0 = if s_dec > 0.0 { y[pair * 2] / s_dec } else { 0.0 };
                        let r1 = if s_dec > 0.0 { y[pair * 2 + 1] / s_dec } else { 0.0 };
                        let c0 = e2m1_rne_nibble(r0);
                        let c1 = e2m1_rne_nibble(r1);
                        row_codes[g * 8 + pair] = c0 | (c1 << 4);
                    }
                }
            }
            (codes, natural_scales, d)
        })
        .collect();

    let mut payload = vec![0u8; payload_bytes];
    let n_tiles_per_mat = n / 128;
    for (m, (codes, natural_scales, d)) in expert_results.into_iter().enumerate() {
        let code_off = m * n * (k / 2);
        payload[code_off..code_off + codes.len()].copy_from_slice(&codes);

        // Swizzle [M*N/128, 4, 32, k_tiles, 4] -> permute(0, 3, 2, 1, 4)
        for row in 0..n {
            let global_tile = m * n_tiles_per_mat + (row / 128);
            let in_tile = row % 128;
            let d1 = in_tile / 32;
            let d2 = in_tile % 32;
            let row_scales = &natural_scales[row * groups_per_row..(row + 1) * groups_per_row];
            for g in 0..groups_per_row {
                let kt = g / 4;
                let g4 = g % 4;
                let swiz_idx = (((global_tile * k_tiles + kt) * 32 + d2) * 4 + d1) * 4 + g4;
                payload[scale_plane_offset + swiz_idx] = row_scales[g];
            }
        }

        let moff = matrix_scale_offset + m * 4;
        payload[moff..moff + 4].copy_from_slice(&d.to_le_bytes());
    }

    Ok(payload)
}

// ---------------------------------------------------------------------------
// NInfer v3 container directory + logical multi-part I/O
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct NinferV3FileEntry {
    pub path: Option<String>,
    pub payload_bytes: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NinferV3Object {
    pub id: String,
    pub kind: String,
    #[serde(default)]
    pub shape: Vec<usize>,
    #[serde(default)]
    pub format: String,
    #[serde(default)]
    pub layout: String,
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone)]
struct FileSpan {
    path: PathBuf,
    file_payload_start: u64,
    logical_start: u64,
    payload_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct NinferV3Container {
    pub entry_path: PathBuf,
    pub artifact_id: [u8; 16],
    spans: Vec<FileSpan>,
    pub objects: HashMap<String, NinferV3Object>,
    pub bindings: HashMap<String, String>,
}

impl NinferV3Container {
    pub fn open(entry_path: &Path) -> Result<Self> {
        let mut f = File::open(entry_path)?;
        let mut hdr = [0u8; 32];
        f.read_exact(&mut hdr)?;
        if hdr[0..8] != ENTRY_MAGIC {
            return Err(PackError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("{} is not a NInfer v3 artifact (bad magic)", entry_path.display()),
            )));
        }
        let json_bytes = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        let mut artifact_id = [0u8; 16];
        artifact_id.copy_from_slice(&hdr[16..32]);

        let mut json_buf = vec![0u8; json_bytes as usize];
        f.read_exact(&mut json_buf)?;
        let root: serde_json::Value = serde_json::from_slice(&json_buf)?;

        let entry_payload_start = align_up_u64(32 + json_bytes, FILE_ALIGNMENT);
        let dir = entry_path.parent().unwrap_or_else(|| Path::new("."));

        let files: Vec<NinferV3FileEntry> =
            serde_json::from_value(root["files"].clone())?;
        let mut spans = Vec::with_capacity(files.len());
        let mut logical_cursor = 0u64;
        for (idx, fe) in files.iter().enumerate() {
            let (path, start) = if idx == 0 {
                (entry_path.to_path_buf(), entry_payload_start)
            } else {
                let rel = fe.path.as_deref().ok_or_else(|| {
                    PackError::Io(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("part {idx} missing path"),
                    ))
                })?;
                let p = dir.join(rel);
                // Verify part header magic + artifact_id
                let mut pf = File::open(&p)?;
                let mut ph = [0u8; 32];
                pf.read_exact(&mut ph)?;
                if ph[0..8] != PART_MAGIC || ph[16..32] != artifact_id {
                    return Err(PackError::Io(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("part file {} header mismatch", p.display()),
                    )));
                }
                (p, FILE_ALIGNMENT)
            };
            spans.push(FileSpan {
                path,
                file_payload_start: start,
                logical_start: logical_cursor,
                payload_bytes: fe.payload_bytes,
            });
            logical_cursor += fe.payload_bytes;
        }

        let objs: Vec<NinferV3Object> =
            serde_json::from_value(root["objects"].clone())?;
        let mut objects = HashMap::with_capacity(objs.len());
        for o in objs {
            objects.insert(o.id.clone(), o);
        }

        let mut bindings = HashMap::new();
        if let Some(bmap) = root.get("bindings").and_then(|v| v.as_object()) {
            for (name, val) in bmap {
                if let Some(oid) = val.get("object").and_then(|s| s.as_str()) {
                    bindings.insert(name.clone(), oid.to_string());
                } else if let Some(parts) = val.get("parts").and_then(|a| a.as_array()) {
                    if let Some(first_oid) = parts
                        .first()
                        .and_then(|p| p.get("object"))
                        .and_then(|s| s.as_str())
                    {
                        if parts
                            .iter()
                            .all(|p| p.get("object").and_then(|s| s.as_str()) == Some(first_oid))
                        {
                            bindings.insert(name.clone(), first_oid.to_string());
                        }
                    }
                }
            }
        }

        Ok(Self {
            entry_path: entry_path.to_path_buf(),
            artifact_id,
            spans,
            objects,
            bindings,
        })
    }

    pub fn artifact_id_hex(&self) -> String {
        hex::encode(self.artifact_id)
    }

    pub fn resolve_binding(&self, binding_name: &str) -> Option<&NinferV3Object> {
        let oid = self.bindings.get(binding_name)?;
        self.objects.get(oid)
    }

    pub fn read_logical_slice(&self, offset: u64, len: u64) -> Result<Vec<u8>> {
        let mut out = vec![0u8; len as usize];
        let mut remaining = len;
        let mut cur_logical = offset;
        let mut dst_pos = 0usize;

        for span in &self.spans {
            if remaining == 0 {
                break;
            }
            let span_end = span.logical_start + span.payload_bytes;
            if cur_logical >= span_end || cur_logical + remaining <= span.logical_start {
                continue;
            }
            let overlap_start = cur_logical.max(span.logical_start);
            let overlap_end = (cur_logical + remaining).min(span_end);
            let chunk_len = (overlap_end - overlap_start) as usize;
            let file_off = span.file_payload_start + (overlap_start - span.logical_start);

            let mut f = File::open(&span.path)?;
            f.seek(SeekFrom::Start(file_off))?;
            f.read_exact(&mut out[dst_pos..dst_pos + chunk_len])?;

            dst_pos += chunk_len;
            cur_logical += chunk_len as u64;
            remaining -= chunk_len as u64;
        }
        if remaining != 0 {
            return Err(PackError::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!("logical read [{offset}..{}) exceeded container payload", offset + len),
            )));
        }
        Ok(out)
    }

    pub fn write_logical_slice(&self, offset: u64, data: &[u8]) -> Result<()> {
        let len = data.len() as u64;
        let mut remaining = len;
        let mut cur_logical = offset;
        let mut src_pos = 0usize;

        for span in &self.spans {
            if remaining == 0 {
                break;
            }
            let span_end = span.logical_start + span.payload_bytes;
            if cur_logical >= span_end || cur_logical + remaining <= span.logical_start {
                continue;
            }
            let overlap_start = cur_logical.max(span.logical_start);
            let overlap_end = (cur_logical + remaining).min(span_end);
            let chunk_len = (overlap_end - overlap_start) as usize;
            let file_off = span.file_payload_start + (overlap_start - span.logical_start);

            let mut f = OpenOptions::new().read(true).write(true).open(&span.path)?;
            f.seek(SeekFrom::Start(file_off))?;
            f.write_all(&data[src_pos..src_pos + chunk_len])?;

            src_pos += chunk_len;
            cur_logical += chunk_len as u64;
            remaining -= chunk_len as u64;
        }
        if remaining != 0 {
            return Err(PackError::Io(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                format!("logical write [{offset}..{}) exceeded container payload", offset + len),
            )));
        }
        Ok(())
    }
}

/// Map a Qwen4 HF safetensors tensor name to its NInfer v3 logical binding name.
pub fn hf_tensor_to_ninfer_binding(hf_name: &str) -> Option<String> {
    let rest = hf_name.strip_prefix("model.language_model.layers.")?;
    let (layer_str, suffix) = rest.split_once('.')?;
    let _layer: usize = layer_str.parse().ok()?;
    let mapped = match suffix {
        "linear_attn.out_proj.weight" => format!("text/layers/{layer_str}/gdn/output"),
        "self_attn.o_proj.weight" => format!("text/layers/{layer_str}/attention/output"),
        "mlp.shared_expert.down_proj.weight" => format!("text/layers/{layer_str}/moe/shared/down"),
        "mlp.experts.down_proj" => format!("text/layers/{layer_str}/moe/experts/down"),
        _ => return None,
    };
    Some(mapped)
}

fn read_hf_tensor_f32(idx: &CheckpointIndex, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let shard = idx.tensor_to_shard.get(name).ok_or_else(|| {
        PackError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("tensor {name} not found in checkpoint"),
        ))
    })?;
    let file = File::open(idx.root.join(shard))?;
    let mmap = unsafe { Mmap::map(&file)? };
    let st = SafeTensors::deserialize(&mmap).map_err(|e| {
        PackError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("safetensors parse {shard}: {e}"),
        ))
    })?;
    let tv = st.tensor(name).map_err(|e| {
        PackError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("missing tensor {name}: {e}"),
        ))
    })?;
    let shape = tv.shape().to_vec();
    let raw = tv.data();
    let vals = match tv.dtype() {
        Dtype::BF16 => raw
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect(),
        Dtype::F32 => raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        other => {
            return Err(PackError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unsupported dtype {other:?} for {name}"),
            )));
        }
    };
    Ok((shape, vals))
}

fn encode_for_ninfer_object(obj: &NinferV3Object, values: &[f32]) -> Result<Vec<u8>> {
    let encoded = match (obj.format.as_str(), obj.layout.as_str()) {
        ("fp8_e4m3fn_row_bf16", "row_scale_v1") => {
            if obj.shape.len() != 2 {
                return Err(PackError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("expected 2D shape for {}, got {:?}", obj.id, obj.shape),
                )));
            }
            encode_fp8_row_maxabs(values, obj.shape[0], obj.shape[1], true)?
        }
        ("fp8_e4m3fn_row_fp32", "row_scale_fp32_v1") => {
            if obj.shape.len() != 2 {
                return Err(PackError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("expected 2D shape for {}, got {:?}", obj.id, obj.shape),
                )));
            }
            encode_fp8_row_maxabs(values, obj.shape[0], obj.shape[1], false)?
        }
        ("nvfp4", "batched_block_scale_k16_m128x4_v1") => {
            if obj.shape.len() != 3 {
                return Err(PackError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("expected 3D shape for {}, got {:?}", obj.id, obj.shape),
                )));
            }
            encode_nvfp4_batched_maxabs(values, obj.shape[0], obj.shape[1], obj.shape[2])?
        }
        ("bf16", "contiguous_le_v1") => {
            let mut buf = Vec::with_capacity(values.len() * 2);
            for &v in values {
                buf.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            buf
        }
        (f, l) => {
            return Err(PackError::Io(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                format!("unsupported NInfer object format/layout ({f}, {l}) on {}", obj.id),
            )));
        }
    };
    if encoded.len() as u64 != obj.bytes {
        return Err(PackError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "encoded size mismatch for {}: got {} bytes, container expects {} bytes",
                obj.id,
                encoded.len(),
                obj.bytes
            ),
        )));
    }
    Ok(encoded)
}

// ---------------------------------------------------------------------------
// Reversible binary delta file (.unbound-delta / .unbound-backup)
// Format:
//   [8 bytes DELTA_MAGIC][8 bytes LE json_len][JSON DeltaHeader][concatenated payloads]
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaEntry {
    pub hf_name: String,
    pub binding: String,
    pub object_id: String,
    pub format: String,
    pub layout: String,
    pub offset: u64,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaHeader {
    pub artifact_id: String,
    pub source_checkpoint: String,
    pub entries: Vec<DeltaEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NinferCodecVerifyReport {
    pub checked_objects: usize,
    pub exact_matches: usize,
    pub mismatches: Vec<String>,
    pub total_bytes_checked: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaBuildReport {
    pub delta_path: String,
    pub artifact_id: String,
    pub objects_encoded: usize,
    pub total_payload_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaApplyReport {
    pub target_ninfer: String,
    pub objects_patched: usize,
    pub total_bytes_patched: u64,
    pub backup_written: Option<String>,
}

/// Verify our pure-Rust encoders produce 100.000% byte-identical payloads against a stock `.ninfer`
/// v3 container by re-encoding stock HF tensors and comparing SHA-256 digests.
pub fn verify_ninfer_codecs_against_checkpoint(
    stock_hf_dir: &Path,
    ninfer_path: &Path,
    sample_layers: &[usize],
) -> Result<NinferCodecVerifyReport> {
    let idx = CheckpointIndex::load(stock_hf_dir).map_err(|e| {
        PackError::Io(std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))
    })?;
    let container = NinferV3Container::open(ninfer_path)?;

    let mut checked = 0usize;
    let mut exact = 0usize;
    let mut mismatches = Vec::new();
    let mut total_bytes = 0u64;

    for &layer in sample_layers {
        let candidates = [
            format!("model.language_model.layers.{layer}.linear_attn.out_proj.weight"),
            format!("model.language_model.layers.{layer}.self_attn.o_proj.weight"),
            format!("model.language_model.layers.{layer}.mlp.shared_expert.down_proj.weight"),
            format!("model.language_model.layers.{layer}.mlp.experts.down_proj"),
        ];
        for hf_name in candidates {
            if !idx.tensor_to_shard.contains_key(&hf_name) {
                continue;
            }
            let Some(binding) = hf_tensor_to_ninfer_binding(&hf_name) else {
                continue;
            };
            let Some(obj) = container.resolve_binding(&binding) else {
                continue;
            };
            let (_shape, vals) = read_hf_tensor_f32(&idx, &hf_name)?;
            let encoded = encode_for_ninfer_object(obj, &vals)?;
            let existing = container.read_logical_slice(obj.offset, obj.bytes)?;
            checked += 1;
            total_bytes += obj.bytes;
            if encoded == existing {
                exact += 1;
            } else {
                let first_diff = encoded
                    .iter()
                    .zip(existing.iter())
                    .position(|(a, b)| a != b)
                    .unwrap_or(0);
                mismatches.push(format!(
                    "{hf_name} -> {} ({}/{}) mismatch at byte {first_diff} (enc={:02x} vs ninfer={:02x})",
                    obj.id, obj.format, obj.layout, encoded[first_diff], existing[first_diff]
                ));
            }
        }
    }

    Ok(NinferCodecVerifyReport {
        checked_objects: checked,
        exact_matches: exact,
        mismatches,
        total_bytes_checked: total_bytes,
    })
}

/// Encode one edited HF tensor in-memory into its exact NInfer v3 container object representation.
/// Returns `Ok(None)` if this HF tensor has no matching 1-to-1 binding in the target `.ninfer`.
pub fn encode_edited_tensor_for_ninfer(
    container: &NinferV3Container,
    hf_name: &str,
    values: &[f32],
) -> Result<Option<(DeltaEntry, Vec<u8>)>> {
    let Some(binding) = hf_tensor_to_ninfer_binding(hf_name) else {
        return Ok(None);
    };
    let Some(obj) = container.resolve_binding(&binding) else {
        return Ok(None);
    };
    let encoded = encode_for_ninfer_object(obj, values)?;
    let digest = sha256_hex(&encoded);
    let entry = DeltaEntry {
        hf_name: hf_name.to_string(),
        binding,
        object_id: obj.id.clone(),
        format: obj.format.clone(),
        layout: obj.layout.clone(),
        offset: obj.offset,
        bytes: obj.bytes,
        sha256: digest,
    };
    Ok(Some((entry, encoded)))
}

/// Write an assembled list of `(DeltaEntry, encoded_payload)` pairs to a `.unbound-delta` file.
pub fn write_ninfer_delta_file(
    delta_out: &Path,
    artifact_id: String,
    source_checkpoint: String,
    entries: Vec<DeltaEntry>,
    payloads: Vec<Vec<u8>>,
) -> Result<DeltaBuildReport> {
    if let Some(parent) = delta_out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let total_bytes: u64 = payloads.iter().map(|p| p.len() as u64).sum();
    let header = DeltaHeader {
        artifact_id: artifact_id.clone(),
        source_checkpoint,
        entries,
    };
    let header_bytes = serde_json::to_vec(&header)?;
    let mut out = File::create(delta_out)?;
    out.write_all(&DELTA_MAGIC)?;
    out.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    out.write_all(&header_bytes)?;
    for p in &payloads {
        out.write_all(p)?;
    }
    out.flush()?;

    Ok(DeltaBuildReport {
        delta_path: delta_out.display().to_string(),
        artifact_id,
        objects_encoded: header.entries.len(),
        total_payload_bytes: total_bytes,
    })
}

/// Build a compact (~5.4 GB) binary delta patch from an edited BF16 checkpoint directory (using
/// `unbound_manifest.json` to know the exact edited tensors) targeting an existing `.ninfer` v3 file.
pub fn build_ninfer_delta(
    edited_hf_dir: &Path,
    target_ninfer: &Path,
    delta_out: &Path,
) -> Result<DeltaBuildReport> {
    let manifest_path = edited_hf_dir.join("unbound_manifest.json");
    let manifest = SurgeryManifest::read_json(&manifest_path).map_err(|e| {
        PackError::Io(std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))
    })?;
    let idx = CheckpointIndex::load(edited_hf_dir).map_err(|e| {
        PackError::Io(std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))
    })?;
    let container = NinferV3Container::open(target_ninfer)?;

    // Group edited tensors by shard so each safetensors shard is mmap'd once.
    let mut by_shard: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for et in &manifest.edited_tensors {
        if let Some(shard) = idx.tensor_to_shard.get(&et.tensor) {
            by_shard
                .entry(shard.clone())
                .or_default()
                .push(et.tensor.clone());
        }
    }

    let mut entries: Vec<DeltaEntry> = Vec::new();
    let mut payloads: Vec<Vec<u8>> = Vec::new();
    let mut total_bytes = 0u64;

    for (shard, names) in &by_shard {
        let file = File::open(idx.root.join(shard))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let st = SafeTensors::deserialize(&mmap).map_err(|e| {
            PackError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("safetensors parse {shard}: {e}"),
            ))
        })?;
        for hf_name in names {
            let Some(binding) = hf_tensor_to_ninfer_binding(hf_name) else {
                continue;
            };
            let Some(obj) = container.resolve_binding(&binding) else {
                continue;
            };
            let tv = st.tensor(hf_name).map_err(|e| {
                PackError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("missing {hf_name}: {e}"),
                ))
            })?;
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
                other => {
                    return Err(PackError::Io(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("unsupported dtype {other:?} for {hf_name}"),
                    )));
                }
            };
            let encoded = encode_for_ninfer_object(obj, &vals)?;
            let digest = sha256_hex(&encoded);
            total_bytes += encoded.len() as u64;
            entries.push(DeltaEntry {
                hf_name: hf_name.clone(),
                binding,
                object_id: obj.id.clone(),
                format: obj.format.clone(),
                layout: obj.layout.clone(),
                offset: obj.offset,
                bytes: obj.bytes,
                sha256: digest,
            });
            payloads.push(encoded);
        }
    }

    if let Some(parent) = delta_out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let header = DeltaHeader {
        artifact_id: container.artifact_id_hex(),
        source_checkpoint: edited_hf_dir.display().to_string(),
        entries,
    };
    let header_bytes = serde_json::to_vec(&header)?;
    let mut out = File::create(delta_out)?;
    out.write_all(&DELTA_MAGIC)?;
    out.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    out.write_all(&header_bytes)?;
    for p in &payloads {
        out.write_all(p)?;
    }
    out.flush()?;

    Ok(DeltaBuildReport {
        delta_path: delta_out.display().to_string(),
        artifact_id: header.artifact_id,
        objects_encoded: header.entries.len(),
        total_payload_bytes: total_bytes,
    })
}

fn read_delta_file(path: &Path) -> Result<(DeltaHeader, File)> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if magic != DELTA_MAGIC {
        return Err(PackError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{} is not an unbound delta file", path.display()),
        )));
    }
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let hlen = u64::from_le_bytes(len_buf) as usize;
    let mut hbuf = vec![0u8; hlen];
    f.read_exact(&mut hbuf)?;
    let header: DeltaHeader = serde_json::from_slice(&hbuf)?;
    Ok((header, f))
}

/// Apply a `.unbound-delta` patch directly to a `.ninfer` v3 container in-place.
/// If `backup_out` is provided and does not yet exist, saves the original untouched object bytes
/// into a reversible `.unbound-delta` backup first.
pub fn apply_ninfer_delta(
    target_ninfer: &Path,
    delta_path: &Path,
    backup_out: Option<&Path>,
) -> Result<DeltaApplyReport> {
    let container = NinferV3Container::open(target_ninfer)?;
    let (header, mut df) = read_delta_file(delta_path)?;

    if header.artifact_id != container.artifact_id_hex() {
        return Err(PackError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "artifact_id mismatch: delta is for {}, target {} is {}",
                header.artifact_id,
                target_ninfer.display(),
                container.artifact_id_hex()
            ),
        )));
    }

    // Write reversible backup of original slices first if requested and not already present.
    let mut backup_written = None;
    if let Some(bpath) = backup_out {
        if !bpath.exists() {
            if let Some(parent) = bpath.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            let mut orig_entries = Vec::with_capacity(header.entries.len());
            let mut orig_payloads = Vec::with_capacity(header.entries.len());
            for e in &header.entries {
                let raw = container.read_logical_slice(e.offset, e.bytes)?;
                let digest = sha256_hex(&raw);
                orig_entries.push(DeltaEntry {
                    sha256: digest,
                    ..e.clone()
                });
                orig_payloads.push(raw);
            }
            let bhdr = DeltaHeader {
                artifact_id: container.artifact_id_hex(),
                source_checkpoint: format!("backup:{}", target_ninfer.display()),
                entries: orig_entries,
            };
            let bhdr_bytes = serde_json::to_vec(&bhdr)?;
            let mut bf = File::create(bpath)?;
            bf.write_all(&DELTA_MAGIC)?;
            bf.write_all(&(bhdr_bytes.len() as u64).to_le_bytes())?;
            bf.write_all(&bhdr_bytes)?;
            for p in &orig_payloads {
                bf.write_all(p)?;
            }
            bf.flush()?;
            backup_written = Some(bpath.display().to_string());
        }
    }

    let mut total_bytes = 0u64;
    for e in &header.entries {
        let mut buf = vec![0u8; e.bytes as usize];
        df.read_exact(&mut buf)?;
        let actual = sha256_hex(&buf);
        if actual != e.sha256 {
            return Err(PackError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("corrupt delta entry {}: sha256 mismatch", e.object_id),
            )));
        }
        container.write_logical_slice(e.offset, &buf)?;
        total_bytes += e.bytes;
    }

    Ok(DeltaApplyReport {
        target_ninfer: target_ninfer.display().to_string(),
        objects_patched: header.entries.len(),
        total_bytes_patched: total_bytes,
        backup_written,
    })
}

/// Revert a `.ninfer` v3 container back to its exact original stock weights using a backup delta.
pub fn revert_ninfer_delta(target_ninfer: &Path, backup_path: &Path) -> Result<DeltaApplyReport> {
    apply_ninfer_delta(target_ninfer, backup_path, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_row_and_nvfp4_encoders_produce_exact_layout_sizes() {
        let vals_fp8 = vec![0.125f32; 256 * 128];
        let p_bf16 = encode_fp8_row_maxabs(&vals_fp8, 256, 128, true).unwrap();
        assert_eq!(p_bf16.len(), align_up_usize(256 * 128, 256) + 256 * 2);

        let p_fp32 = encode_fp8_row_maxabs(&vals_fp8, 256, 128, false).unwrap();
        assert_eq!(p_fp32.len(), align_up_usize(256 * 128, 256) + 256 * 4);

        let vals_nv = vec![0.25f32; 2 * 128 * 64];
        let p_nv = encode_nvfp4_batched_maxabs(&vals_nv, 2, 128, 64).unwrap();
        let expected_codes = 2 * 128 * 64 / 2;
        let expected_scales = 2 * 128 * (64 / 16);
        assert_eq!(
            p_nv.len(),
            align_up_usize(expected_codes, 256) + expected_scales + 2 * 4
        );
    }
}
