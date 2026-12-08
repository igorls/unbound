//! Bit-exact multi-part `.ninfer` v3 Layer-1 PLE table reader & n-gram hasher.
//!
//! Matches `NInfer/src/ops/ple/lookup.cu` (lines 157-210) and `.ninfer` v3 multi-part
//! 4096-byte page layout (`56` rows/page × `72` bytes/row + 4-byte `f32` divisor trailer).

use crate::error::{EngramError, Result};
use crate::nf4::{Nf4ShardLut, PLE_HEAD_DIM, PLE_ROW_BYTES, encode_nf4_row};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const NINFER_V3_MAGIC: &[u8; 8] = b"NINFER\0\x03";
pub const PLE_NUM_HEADS: usize = 16;
pub const PLE_EMBED_DIM: usize = PLE_NUM_HEADS * PLE_HEAD_DIM; // 2048

#[derive(Debug, Clone)]
struct PartFileSpan {
    path: PathBuf,
    logical_begin: u64,
    logical_end: u64,
    file_offset_base: u64,
}

#[derive(Debug, Clone)]
pub struct PleShardInfo {
    pub id: String,
    pub shard_num: u32,
    pub offset: u64,
    pub rows: u64,
    pub row_begin: u64,
    pub row_end: u64,
    pub divisor: f32,
    lut: Nf4ShardLut,
}

/// Read-only (plus optional sparse write) handle into a `.ninfer` v3 Layer-1 PLE table.
#[derive(Debug, Clone)]
pub struct PleTableStore {
    pub ninfer_path: PathBuf,
    pub artifact_id_hex: String,
    pub model_name: String,
    pub architecture: String,
    pub eos_token_id: i64,
    files: Vec<PartFileSpan>,
    pub multipliers: [u64; 3],
    pub vocab_sizes: [i64; PLE_NUM_HEADS],
    pub offsets: [i64; PLE_NUM_HEADS],
    pub shards: Vec<PleShardInfo>,
    pub total_rows: u64,
}

impl PleTableStore {
    pub fn open(ninfer_path: &Path) -> Result<Self> {
        let mut f = File::open(ninfer_path)?;
        let mut hdr = [0u8; 32];
        f.read_exact(&mut hdr)?;
        if &hdr[0..8] != NINFER_V3_MAGIC {
            return Err(EngramError::InvalidArtifact(format!(
                "{} is not a .ninfer v3 file",
                ninfer_path.display()
            )));
        }
        let mlen = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
        let artifact_id_hex = hex::encode(&hdr[16..32]);
        let mut mbytes = vec![0u8; mlen];
        f.read_exact(&mut mbytes)?;
        let manifest: serde_json::Value = serde_json::from_slice(&mbytes)
            .map_err(|e| EngramError::InvalidArtifact(format!("manifest JSON parse: {e}")))?;

        let model_name = manifest
            .pointer("/metadata/name")
            .and_then(|v| v.as_str())
            .unwrap_or("Qwen4-35B-A3B")
            .to_string();
        let architecture = manifest
            .pointer("/components/text/config/architectures/0")
            .and_then(|v| v.as_str())
            .unwrap_or("Qwen4MoeForConditionalGeneration")
            .to_string();
        let eos_token_id = manifest
            .pointer("/components/text/config/eos_token_id")
            .and_then(|v| v.as_i64())
            .unwrap_or(248044);

        let entry_payload_start = (((32 + mlen) as u64) + 4095) & !4095;
        let base_dir = ninfer_path.parent().unwrap_or_else(|| Path::new("."));

        let files_arr = manifest
            .get("files")
            .and_then(|v| v.as_array())
            .ok_or_else(|| EngramError::InvalidArtifact("missing files[] in manifest".into()))?;
        let mut files = Vec::with_capacity(files_arr.len());
        let mut cum = 0u64;
        for (idx, finfo) in files_arr.iter().enumerate() {
            let pbytes = finfo
                .get("payload_bytes")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| EngramError::InvalidArtifact("missing payload_bytes".into()))?;
            let path = match finfo.get("path").and_then(|v| v.as_str()) {
                Some(rel) => base_dir.join(rel),
                None => ninfer_path.to_path_buf(),
            };
            files.push(PartFileSpan {
                path,
                logical_begin: cum,
                logical_end: cum + pbytes,
                file_offset_base: if idx == 0 { entry_payload_start } else { 4096 },
            });
            cum += pbytes;
        }

        let mut objs: HashMap<String, &serde_json::Value> = HashMap::new();
        if let Some(arr) = manifest.get("objects").and_then(|v| v.as_array()) {
            for o in arr {
                if let Some(id) = o.get("id").and_then(|v| v.as_str()) {
                    objs.insert(id.to_string(), o);
                }
            }
        }

        let ctrl_obj = objs.get("resource/text/ple_hash_controls").ok_or_else(|| {
            EngramError::InvalidArtifact("missing resource/text/ple_hash_controls".into())
        })?;
        let ctrl_off = ctrl_obj
            .get("offset")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| EngramError::InvalidArtifact("missing ple_hash_controls offset".into()))?;
        let ctrl_raw = read_logical_spans(&files, ctrl_off, 280)?;
        let mut words = [0i64; 35];
        for i in 0..35 {
            words[i] = i64::from_le_bytes(ctrl_raw[i * 8..(i + 1) * 8].try_into().unwrap());
        }

        let multipliers = [words[0] as u64, words[1] as u64, words[2] as u64];
        let mut vocab_sizes = [0i64; PLE_NUM_HEADS];
        let mut offsets = [0i64; PLE_NUM_HEADS];
        for h in 0..PLE_NUM_HEADS {
            vocab_sizes[h] = words[3 + h];
            offsets[h] = words[19 + h];
            if vocab_sizes[h] <= 0 {
                return Err(EngramError::InvalidArtifact(format!(
                    "invalid ple vocab_size[{h}] = {}",
                    vocab_sizes[h]
                )));
            }
        }

        let parts = manifest
            .get("bindings")
            .and_then(|b| b.get("text/layers/1/ple/table"))
            .and_then(|t| t.get("parts"))
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                EngramError::InvalidArtifact("missing bindings['text/layers/1/ple/table'].parts".into())
            })?;

        let mut shards = Vec::with_capacity(parts.len());
        let mut row_cursor = 0u64;
        for part in parts {
            let obj_id = part
                .get("object")
                .and_then(|v| v.as_str())
                .ok_or_else(|| EngramError::InvalidArtifact("missing shard object id".into()))?;
            let o = objs.get(obj_id).ok_or_else(|| {
                EngramError::InvalidArtifact(format!("shard object {obj_id} not in objects[]"))
            })?;
            let shape = o
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| EngramError::InvalidArtifact(format!("missing shape for {obj_id}")))?;
            let rows = shape.first().and_then(|v| v.as_u64()).unwrap_or(0);
            let width = shape.get(1).and_then(|v| v.as_u64()).unwrap_or(0);
            let fmt = o.get("format").and_then(|v| v.as_str()).unwrap_or("");
            if width != PLE_HEAD_DIM as u64 || fmt != "nf4_g16_e4m3fn" {
                return Err(EngramError::InvalidArtifact(format!(
                    "unexpected PLE shard {obj_id}: width={width}, format={fmt}"
                )));
            }
            let offset = o
                .get("offset")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| EngramError::InvalidArtifact(format!("missing offset for {obj_id}")))?;
            let num_pages = (rows + 55) / 56;
            let div_off = offset + num_pages * 4096;
            let div_raw = read_logical_spans(&files, div_off, 4)?;
            let divisor = f32::from_le_bytes(div_raw[0..4].try_into().unwrap());
            if !(divisor > 0.0 && divisor.is_finite()) {
                return Err(EngramError::InvalidArtifact(format!(
                    "bad NF4 divisor {divisor} for {obj_id}"
                )));
            }
            let shard_num = obj_id
                .rsplit('/')
                .next()
                .unwrap_or("0")
                .parse::<u32>()
                .unwrap_or(0);
            shards.push(PleShardInfo {
                id: obj_id.to_string(),
                shard_num,
                offset,
                rows,
                row_begin: row_cursor,
                row_end: row_cursor + rows,
                divisor,
                lut: Nf4ShardLut::new(divisor),
            });
            row_cursor += rows;
        }

        Ok(Self {
            ninfer_path: ninfer_path.to_path_buf(),
            artifact_id_hex,
            model_name,
            architecture,
            eos_token_id,
            files,
            multipliers,
            vocab_sizes,
            offsets,
            shards,
            total_rows: row_cursor,
        })
    }

    /// Exact match to `hash_row()` in `NInfer/src/ops/ple/lookup.cu` (lines 157-210).
    #[inline]
    pub fn hash_row(&self, cur: i64, prev: i64, older: i64, head_idx: usize) -> u64 {
        let [m0, m1, m2] = self.multipliers;
        let mut word = (cur as u64).wrapping_mul(m0) ^ (prev as u64).wrapping_mul(m1);
        if head_idx >= 8 {
            word ^= (older as u64).wrapping_mul(m2);
        }
        let vocab = self.vocab_sizes[head_idx] as u64;
        let negative = (word >> 63) != 0;
        let mag = if negative { word.wrapping_neg() } else { word };
        let mut rem = mag % vocab;
        if negative && rem != 0 {
            rem = vocab - rem;
        }
        (self.offsets[head_idx] as u64) + rem
    }

    /// Return the 16 global PLE row indices for every token position in `token_ids`.
    pub fn token_rows(&self, token_ids: &[i64]) -> Vec<[u64; PLE_NUM_HEADS]> {
        let eos = self.eos_token_id;
        let mut out = Vec::with_capacity(token_ids.len());
        for (t, &cur) in token_ids.iter().enumerate() {
            let prev = if t >= 1 { token_ids[t - 1] } else { eos };
            let older = if prev == eos {
                eos
            } else if t >= 2 {
                token_ids[t - 2]
            } else {
                eos
            };
            let mut rows = [0u64; PLE_NUM_HEADS];
            for h in 0..PLE_NUM_HEADS {
                rows[h] = self.hash_row(cur, prev, older, h);
            }
            out.push(rows);
        }
        out
    }

    /// Locate `(shard_ref, local_row, logical_byte_offset)` for a `global_row`.
    pub fn row_location(&self, global_row: u64) -> Result<(&PleShardInfo, u64, u64)> {
        let idx = self
            .shards
            .binary_search_by(|sh| {
                if global_row < sh.row_begin {
                    std::cmp::Ordering::Greater
                } else if global_row >= sh.row_end {
                    std::cmp::Ordering::Less
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .map_err(|_| {
                EngramError::InvalidArtifact(format!(
                    "global_row {global_row} out of range (total_rows={})",
                    self.total_rows
                ))
            })?;
        let sh = &self.shards[idx];
        let local = global_row - sh.row_begin;
        let page = local / 56;
        let slot = local % 56;
        let logical_off = sh.offset + page * 4096 + slot * (PLE_ROW_BYTES as u64);
        Ok((sh, local, logical_off))
    }

    pub fn read_row_raw(&self, global_row: u64) -> Result<[u8; PLE_ROW_BYTES]> {
        let (_, _, loff) = self.row_location(global_row)?;
        let raw = read_logical_spans(&self.files, loff, PLE_ROW_BYTES)?;
        let mut out = [0u8; PLE_ROW_BYTES];
        out.copy_from_slice(&raw);
        Ok(out)
    }

    pub fn read_row_f32(&self, global_row: u64) -> Result<[f32; PLE_HEAD_DIM]> {
        let (sh, _, loff) = self.row_location(global_row)?;
        let raw = read_logical_spans(&self.files, loff, PLE_ROW_BYTES)?;
        let mut arr = [0u8; PLE_ROW_BYTES];
        arr.copy_from_slice(&raw);
        Ok(sh.lut.decode_row(&arr))
    }

    /// Encode a 128-dim f32 vector using the exact NF4 divisor for `global_row`'s shard.
    pub fn encode_row_f32(&self, global_row: u64, vec128: &[f32]) -> Result<(u32, [u8; PLE_ROW_BYTES])> {
        let (sh, _, _) = self.row_location(global_row)?;
        Ok((sh.shard_num, encode_nf4_row(vec128, sh.divisor)))
    }

    /// Decode a 2048-dim concatenated PLE embedding for a 16-head token row list.
    pub fn read_token_embed_2048(&self, rows16: &[u64; PLE_NUM_HEADS]) -> Result<[f32; PLE_EMBED_DIM]> {
        let mut out = [0.0f32; PLE_EMBED_DIM];
        for (h, &gr) in rows16.iter().enumerate() {
            let v = self.read_row_f32(gr)?;
            out[h * PLE_HEAD_DIM..(h + 1) * PLE_HEAD_DIM].copy_from_slice(&v);
        }
        Ok(out)
    }

    /// Optional direct sparse disk write (for offline `.ninfer` testing/reversion).
    pub fn write_row_raw(&self, global_row: u64, raw72: &[u8; PLE_ROW_BYTES]) -> Result<()> {
        let (_, _, loff) = self.row_location(global_row)?;
        write_logical_spans(&self.files, loff, raw72)
    }
}

fn locate_spans(files: &[PartFileSpan], logical_offset: u64, length: usize) -> Result<Vec<(&Path, u64, usize)>> {
    let mut segs = Vec::new();
    let mut rem = length as u64;
    let mut pos = logical_offset;
    for fi in files {
        if pos < fi.logical_end && rem > 0 {
            let take = rem.min(fi.logical_end - pos);
            let foff = fi.file_offset_base + (pos - fi.logical_begin);
            segs.push((fi.path.as_path(), foff, take as usize));
            pos += take;
            rem -= take;
        }
    }
    if rem != 0 {
        return Err(EngramError::InvalidArtifact(format!(
            "logical offset {logical_offset}+{length} out of .ninfer span bounds"
        )));
    }
    Ok(segs)
}

fn read_logical_spans(files: &[PartFileSpan], logical_offset: u64, length: usize) -> Result<Vec<u8>> {
    let segs = locate_spans(files, logical_offset, length)?;
    let mut out = vec![0u8; length];
    let mut cursor = 0usize;
    for (path, foff, take) in segs {
        let mut f = File::open(path)?;
        f.seek(SeekFrom::Start(foff))?;
        f.read_exact(&mut out[cursor..cursor + take])?;
        cursor += take;
    }
    Ok(out)
}

fn write_logical_spans(files: &[PartFileSpan], logical_offset: u64, data: &[u8]) -> Result<()> {
    let segs = locate_spans(files, logical_offset, data.len())?;
    let mut cursor = 0usize;
    for (path, foff, take) in segs {
        let mut f = OpenOptions::new().read(true).write(true).open(path)?;
        f.seek(SeekFrom::Start(foff))?;
        f.write_all(&data[cursor..cursor + take])?;
        cursor += take;
    }
    Ok(())
}
