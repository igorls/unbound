use crate::arch::{ProtectedFamily, TensorClassification, classify_tensor};
use crate::checkpoint::CheckpointIndex;
use crate::error::{CoreError, Result};
use crate::recipe::Recipe;
use memmap2::Mmap;
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardDigest {
    pub file: String,
    pub bytes: u64,
    pub sha256: String,
    pub modified: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorDeltaStats {
    pub tensor: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub base_sha256: String,
    pub edited_sha256: String,
    pub frobenius_base: f64,
    pub frobenius_delta: f64,
    pub relative_delta: f64,
    pub max_abs_delta: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProtectedTensorProof {
    pub family: ProtectedFamily,
    pub tensor_count: usize,
    pub aggregate_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurgeryManifest {
    pub schema_version: u32,
    pub unbound_version: String,
    pub recipe_name: String,
    pub base_model: String,
    pub architecture: String,
    pub recipe_sha256: String,
    pub base_shards: Vec<ShardDigest>,
    pub output_shards: Vec<ShardDigest>,
    pub edited_tensors: Vec<TensorDeltaStats>,
    pub protected_proofs: Vec<ProtectedTensorProof>,
    pub extra_metadata: BTreeMap<String, serde_json::Value>,
}

impl SurgeryManifest {
    pub fn write_json(&self, path: &Path) -> Result<()> {
        let json = serde_json::to_string_pretty(self).map_err(|source| CoreError::Json {
            path: path.to_path_buf(),
            source,
        })?;
        std::fs::write(path, json).map_err(|source| CoreError::Io {
            path: path.to_path_buf(),
            source,
        })
    }

    pub fn read_json(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).map_err(|source| CoreError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        serde_json::from_str(&raw).map_err(|source| CoreError::Json {
            path: path.to_path_buf(),
            source,
        })
    }
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

pub fn sha256_file(path: &Path) -> Result<(u64, String)> {
    let mut file = File::open(path).map_err(|source| CoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf).map_err(|source| CoreError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((total, hex::encode(hasher.finalize())))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntegrityReport {
    pub passed: bool,
    pub checked_protected_tensors: usize,
    pub checked_untouched_tensors: usize,
    pub checked_edited_tensors: usize,
    pub mismatches: Vec<String>,
}

/// Independently verify an output checkpoint against the official base checkpoint and recipe:
/// - Every protected tensor (Vision, MTP, PLE, DeltaNet controls) is byte-for-byte identical.
/// - Every untouched tensor is byte-for-byte identical.
/// - No unexpected tensors were added or removed.
pub fn verify_checkpoint_integrity(
    base_dir: &Path,
    out_dir: &Path,
    recipe: Option<&Recipe>,
) -> Result<IntegrityReport> {
    let base_idx = CheckpointIndex::load(base_dir)?;
    let out_idx = CheckpointIndex::load(out_dir)?;

    let mut mismatches = Vec::new();
    if base_idx.tensor_to_shard.len() != out_idx.tensor_to_shard.len() {
        mismatches.push(format!(
            "tensor count mismatch: base={} vs out={}",
            base_idx.tensor_to_shard.len(),
            out_idx.tensor_to_shard.len()
        ));
    }

    let mut checked_protected = 0usize;
    let mut checked_untouched = 0usize;
    let mut checked_edited = 0usize;

    for shard_name in &base_idx.shards {
        let base_path = base_dir.join(shard_name);
        let out_path = out_dir.join(shard_name);
        if !out_path.exists() {
            mismatches.push(format!("missing output shard: {shard_name}"));
            continue;
        }

        let base_file = File::open(&base_path).map_err(|source| CoreError::Io {
            path: base_path.clone(),
            source,
        })?;
        let out_file = File::open(&out_path).map_err(|source| CoreError::Io {
            path: out_path.clone(),
            source,
        })?;
        // SAFETY: Read-only verification over static shard files.
        let base_mmap = unsafe {
            Mmap::map(&base_file).map_err(|source| CoreError::Io {
                path: base_path.clone(),
                source,
            })?
        };
        let out_mmap = unsafe {
            Mmap::map(&out_file).map_err(|source| CoreError::Io {
                path: out_path.clone(),
                source,
            })?
        };

        let base_st = SafeTensors::deserialize(&base_mmap).map_err(|e| CoreError::Safetensors {
            path: base_path.clone(),
            message: e.to_string(),
        })?;
        let out_st = SafeTensors::deserialize(&out_mmap).map_err(|e| CoreError::Safetensors {
            path: out_path.clone(),
            message: e.to_string(),
        })?;

        for name in base_st.names() {
            let class = classify_tensor(name, &base_idx.config);
            let Ok(bt) = base_st.tensor(name) else {
                continue;
            };
            let Ok(ot) = out_st.tensor(name) else {
                mismatches.push(format!("missing tensor in output: {name}"));
                continue;
            };

            if bt.dtype() != ot.dtype() || bt.shape() != ot.shape() {
                mismatches.push(format!(
                    "shape/dtype mismatch for {name}: base={:?}/{:?} out={:?}/{:?}",
                    bt.dtype(),
                    bt.shape(),
                    ot.dtype(),
                    ot.shape()
                ));
                continue;
            }

            let equal = bt.data() == ot.data();
            match class {
                TensorClassification::Protected { family, .. } => {
                    checked_protected += 1;
                    if !equal {
                        mismatches.push(format!(
                            "PROTECTED tensor modified ({family}): {name}"
                        ));
                    }
                }
                TensorClassification::HyperConnection { .. }
                | TensorClassification::Untouched { .. } => {
                    checked_untouched += 1;
                    if !equal {
                        mismatches.push(format!("untouched tensor modified: {name}"));
                    }
                }
                TensorClassification::Editable { .. } => {
                    let allowed = match recipe {
                        Some(r) => r.should_edit(class)?,
                        None => true,
                    };
                    if allowed {
                        checked_edited += 1;
                    } else {
                        checked_untouched += 1;
                        if !equal {
                            mismatches.push(format!(
                                "out-of-scope editable tensor modified: {name}"
                            ));
                        }
                    }
                }
            }
        }
    }

    Ok(IntegrityReport {
        passed: mismatches.is_empty(),
        checked_protected_tensors: checked_protected,
        checked_untouched_tensors: checked_untouched,
        checked_edited_tensors: checked_edited,
        mismatches,
    })
}
