use crate::arch::{
    EditableComponent, ModelConfig, ProtectedFamily, TensorClassification, classify_tensor,
};
use crate::error::{CoreError, Result};
use crate::manifest::{
    ProtectedTensorProof, ShardDigest, SurgeryManifest, TensorDeltaStats, sha256_bytes, sha256_file,
};
use crate::recipe::Recipe;
use half::bf16;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorMeta {
    pub name: String,
    pub shard: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub bytes: usize,
    pub classification: TensorClassification,
}

#[derive(Debug, Clone)]
pub struct CheckpointIndex {
    pub root: PathBuf,
    pub config: ModelConfig,
    pub shards: Vec<String>,
    pub tensor_to_shard: BTreeMap<String, String>,
    pub is_sharded: bool,
}

impl CheckpointIndex {
    pub fn load(dir: &Path) -> Result<Self> {
        let config = ModelConfig::from_checkpoint_dir(dir)?;
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.exists() {
            let raw = std::fs::read_to_string(&index_path).map_err(|source| CoreError::Io {
                path: index_path.clone(),
                source,
            })?;
            let val: serde_json::Value =
                serde_json::from_str(&raw).map_err(|source| CoreError::Json {
                    path: index_path.clone(),
                    source,
                })?;
            let wm = val
                .get("weight_map")
                .and_then(|v| v.as_object())
                .ok_or_else(|| CoreError::InvalidCheckpoint {
                    path: index_path.clone(),
                    message: "missing weight_map in model.safetensors.index.json".into(),
                })?;

            let mut tensor_to_shard = BTreeMap::new();
            let mut shard_set = BTreeMap::new();
            for (k, v) in wm {
                let s = v.as_str().ok_or_else(|| CoreError::InvalidCheckpoint {
                    path: index_path.clone(),
                    message: format!("non-string shard name for tensor {k}"),
                })?;
                tensor_to_shard.insert(k.clone(), s.to_string());
                shard_set.insert(s.to_string(), ());
            }

            return Ok(Self {
                root: dir.to_path_buf(),
                config,
                shards: shard_set.into_keys().collect(),
                tensor_to_shard,
                is_sharded: true,
            });
        }

        let single_path = dir.join("model.safetensors");
        if single_path.exists() {
            let file = File::open(&single_path).map_err(|source| CoreError::Io {
                path: single_path.clone(),
                source,
            })?;
            // SAFETY: Read-only header inspection.
            let mmap = unsafe {
                Mmap::map(&file).map_err(|source| CoreError::Io {
                    path: single_path.clone(),
                    source,
                })?
            };
            let st = SafeTensors::deserialize(&mmap).map_err(|e| CoreError::Safetensors {
                path: single_path.clone(),
                message: e.to_string(),
            })?;
            let mut tensor_to_shard = BTreeMap::new();
            for name in st.names() {
                tensor_to_shard.insert(name.to_string(), "model.safetensors".to_string());
            }
            return Ok(Self {
                root: dir.to_path_buf(),
                config,
                shards: vec!["model.safetensors".to_string()],
                tensor_to_shard,
                is_sharded: false,
            });
        }

        Err(CoreError::InvalidCheckpoint {
            path: dir.to_path_buf(),
            message: "neither model.safetensors.index.json nor model.safetensors found".into(),
        })
    }

    /// Load a single tensor as f32 vector + shape directly from its mmap'd shard.
    pub fn load_tensor_f32(&self, tensor_name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let shard = self
            .tensor_to_shard
            .get(tensor_name)
            .ok_or_else(|| CoreError::TensorNotFound(tensor_name.to_string()))?;
        let path = self.root.join(shard);
        let file = File::open(&path).map_err(|source| CoreError::Io {
            path: path.clone(),
            source,
        })?;
        // SAFETY: Read-only tensor read.
        let mmap = unsafe {
            Mmap::map(&file).map_err(|source| CoreError::Io {
                path: path.clone(),
                source,
            })?
        };
        let st = SafeTensors::deserialize(&mmap).map_err(|e| CoreError::Safetensors {
            path: path.clone(),
            message: e.to_string(),
        })?;
        let view = st.tensor(tensor_name).map_err(|e| CoreError::Safetensors {
            path: path.clone(),
            message: e.to_string(),
        })?;
        let vals = decode_tensor_to_f32(tensor_name, view.dtype(), view.data())?;
        Ok((vals, view.shape().to_vec()))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointInspection {
    pub root: String,
    pub config: ModelConfig,
    pub shard_count: usize,
    pub total_tensors: usize,
    pub total_bytes: u64,
    pub editable_counts: BTreeMap<String, usize>,
    pub editable_bytes: BTreeMap<String, u64>,
    pub protected_counts: BTreeMap<String, usize>,
    pub protected_bytes: BTreeMap<String, u64>,
    pub hyper_connection_tensors: usize,
    pub untouched_other_tensors: usize,
    pub max_single_editable_tensor_bytes: u64,
}

/// Inspect a BF16 checkpoint without loading tensor payloads into RAM (reads shard headers only).
pub fn inspect_checkpoint(dir: &Path) -> Result<CheckpointInspection> {
    let idx = CheckpointIndex::load(dir)?;
    let mut total_bytes = 0u64;
    let mut total_tensors = 0usize;
    let mut editable_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut editable_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let mut protected_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut protected_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let mut hyper_connection_tensors = 0usize;
    let mut untouched_other_tensors = 0usize;
    let mut max_single_editable = 0u64;

    for shard in &idx.shards {
        let path = dir.join(shard);
        let file = File::open(&path).map_err(|source| CoreError::Io {
            path: path.clone(),
            source,
        })?;
        // SAFETY: Read-only safetensors header scan.
        let mmap = unsafe {
            Mmap::map(&file).map_err(|source| CoreError::Io {
                path: path.clone(),
                source,
            })?
        };
        let (_hdr_size, meta) =
            SafeTensors::read_metadata(&mmap).map_err(|e| CoreError::Safetensors {
                path: path.clone(),
                message: e.to_string(),
            })?;

        for (name, info) in meta.tensors() {
            let nbytes = (info.data_offsets.1 - info.data_offsets.0) as u64;
            total_bytes += nbytes;
            total_tensors += 1;

            match classify_tensor(&name, &idx.config) {
                TensorClassification::Editable { component, .. } => {
                    let key = format!("{component:?}");
                    *editable_counts.entry(key.clone()).or_default() += 1;
                    *editable_bytes.entry(key).or_default() += nbytes;
                    max_single_editable = max_single_editable.max(nbytes);
                }
                TensorClassification::Protected { family, .. } => {
                    let key = family.to_string();
                    *protected_counts.entry(key.clone()).or_default() += 1;
                    *protected_bytes.entry(key).or_default() += nbytes;
                }
                TensorClassification::HyperConnection { .. } => {
                    hyper_connection_tensors += 1;
                }
                TensorClassification::Untouched { .. } => {
                    untouched_other_tensors += 1;
                }
            }
        }
    }

    Ok(CheckpointInspection {
        root: dir.display().to_string(),
        config: idx.config,
        shard_count: idx.shards.len(),
        total_tensors,
        total_bytes,
        editable_counts,
        editable_bytes,
        protected_counts,
        protected_bytes,
        hyper_connection_tensors,
        untouched_other_tensors,
        max_single_editable_tensor_bytes: max_single_editable,
    })
}

pub struct TensorData<'a> {
    pub name: &'a str,
    pub dtype: Dtype,
    pub shape: &'a [usize],
    pub component: EditableComponent,
    pub layer: Option<usize>,
    pub values_f32: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct RewriteOptions {
    /// Hard-link untouched shards instead of copying them (huge disk/time savings for 38 GB PLE shards).
    pub hardlink_untouched_shards: bool,
    /// Compute full-file SHA-256 of every base & output shard (disable only for rapid intermediate passes).
    pub hash_full_shards: bool,
}

impl Default for RewriteOptions {
    fn default() -> Self {
        Self {
            hardlink_untouched_shards: true,
            hash_full_shards: true,
        }
    }
}

pub struct RewriteOutcome {
    pub manifest: SurgeryManifest,
}

/// Stream a multi-shard BF16/F32 checkpoint shard-by-shard, applying `edit_fn` strictly to
/// recipe-approved editable tensors, while guaranteeing 0-byte changes on every protected tensor
/// and copying all non-weight repo assets (`config.json`, `tokenizer-compat/`, `qwen4_detector.py`, etc.).
pub fn stream_rewrite_checkpoint<F>(
    base_dir: &Path,
    out_dir: &Path,
    recipe: &Recipe,
    recipe_raw_bytes: &[u8],
    options: &RewriteOptions,
    mut edit_fn: F,
) -> Result<RewriteOutcome>
where
    F: FnMut(&mut TensorData<'_>) -> Result<()>,
{
    let idx = CheckpointIndex::load(base_dir)?;
    recipe.validate(&idx.config)?;
    std::fs::create_dir_all(out_dir).map_err(|source| CoreError::Io {
        path: out_dir.to_path_buf(),
        source,
    })?;

    // Copy all non-safetensors companion files verbatim (tokenizer, tiktoken.model, qwen4_detector.py, etc.)
    copy_non_weight_assets(base_dir, out_dir)?;

    let mut base_shards = Vec::with_capacity(idx.shards.len());
    let mut output_shards = Vec::with_capacity(idx.shards.len());
    let mut edited_tensors = Vec::new();
    let mut protected_hashers: HashMap<ProtectedFamily, (usize, Sha256)> = HashMap::new();

    for shard_name in &idx.shards {
        let src_path = base_dir.join(shard_name);
        let dst_path = out_dir.join(shard_name);

        let src_file = File::open(&src_path).map_err(|source| CoreError::Io {
            path: src_path.clone(),
            source,
        })?;
        // SAFETY: Read-only streaming over immutable base checkpoint shard.
        let mmap = unsafe {
            Mmap::map(&src_file).map_err(|source| CoreError::Io {
                path: src_path.clone(),
                source,
            })?
        };
        let st = SafeTensors::deserialize(&mmap).map_err(|e| CoreError::Safetensors {
            path: src_path.clone(),
            message: e.to_string(),
        })?;

        let mut shard_has_edits = false;
        let mut names_sorted: Vec<&str> = st.names();
        names_sorted.sort_unstable();

        for &name in &names_sorted {
            let class = classify_tensor(name, &idx.config);
            if let TensorClassification::Protected { family, .. } = class {
                let tv = st.tensor(name).map_err(|e| CoreError::Safetensors {
                    path: src_path.clone(),
                    message: e.to_string(),
                })?;
                let entry = protected_hashers
                    .entry(family)
                    .or_insert_with(|| (0, Sha256::new()));
                entry.0 += 1;
                entry.1.update(name.as_bytes());
                entry.1.update(tv.data());
            } else if recipe.should_edit(class)? {
                shard_has_edits = true;
            }
        }

        let (base_bytes, base_sha) = if options.hash_full_shards {
            sha256_file(&src_path)?
        } else {
            let len = std::fs::metadata(&src_path)
                .map_err(|source| CoreError::Io {
                    path: src_path.clone(),
                    source,
                })?
                .len();
            (len, "skipped".to_string())
        };
        base_shards.push(ShardDigest {
            file: shard_name.clone(),
            bytes: base_bytes,
            sha256: base_sha.clone(),
            modified: shard_has_edits,
        });

        if !shard_has_edits {
            if dst_path.exists() {
                std::fs::remove_file(&dst_path).map_err(|source| CoreError::Io {
                    path: dst_path.clone(),
                    source,
                })?;
            }
            if options.hardlink_untouched_shards {
                if std::fs::hard_link(&src_path, &dst_path).is_err() {
                    std::fs::copy(&src_path, &dst_path).map_err(|source| CoreError::Io {
                        path: dst_path.clone(),
                        source,
                    })?;
                }
            } else {
                std::fs::copy(&src_path, &dst_path).map_err(|source| CoreError::Io {
                    path: dst_path.clone(),
                    source,
                })?;
            }

            output_shards.push(ShardDigest {
                file: shard_name.clone(),
                bytes: base_bytes,
                sha256: base_sha,
                modified: false,
            });
            continue;
        }

        // Preserve original safetensors file metadata (e.g. {"format": "pt"})
        let (_, meta) = SafeTensors::read_metadata(&mmap).map_err(|e| CoreError::Safetensors {
            path: src_path.clone(),
            message: e.to_string(),
        })?;
        let file_metadata: Option<HashMap<String, String>> = meta.metadata().clone();

        // Build output tensors for this shard: edited tensors get owned encoded bytes; untouched
        // tensors borrow directly from the mmap slice (zero copy!).
        let mut owned_buffers: Vec<(String, Dtype, Vec<usize>, Cow<'_, [u8]>)> =
            Vec::with_capacity(names_sorted.len());

        for &name in &names_sorted {
            let tv = st.tensor(name).map_err(|e| CoreError::Safetensors {
                path: src_path.clone(),
                message: e.to_string(),
            })?;
            let class = classify_tensor(name, &idx.config);

            if !recipe.should_edit(class)? {
                owned_buffers.push((
                    name.to_string(),
                    tv.dtype(),
                    tv.shape().to_vec(),
                    Cow::Borrowed(tv.data()),
                ));
                continue;
            }

            let TensorClassification::Editable { component, layer } = class else {
                return Err(CoreError::ProtectedMutationBlocked {
                    tensor: name.to_string(),
                    family: format!("{class:?}"),
                });
            };

            let base_f32 = decode_tensor_to_f32(name, tv.dtype(), tv.data())?;
            let base_sha_t = sha256_bytes(tv.data());
            let mut data = TensorData {
                name,
                dtype: tv.dtype(),
                shape: tv.shape(),
                component,
                layer,
                values_f32: base_f32.clone(),
            };

            edit_fn(&mut data)?;

            let encoded = encode_f32_to_dtype(name, tv.dtype(), &data.values_f32)?;
            let edited_sha_t = sha256_bytes(&encoded);

            // Compute exact post-rounding Frobenius delta stats
            let rounded_f32 = decode_tensor_to_f32(name, tv.dtype(), &encoded)?;
            let (frob_base, frob_delta, max_abs) = frobenius_stats(&base_f32, &rounded_f32);
            let rel_delta = if frob_base > 0.0 {
                frob_delta / frob_base
            } else {
                0.0
            };

            edited_tensors.push(TensorDeltaStats {
                tensor: name.to_string(),
                shape: tv.shape().to_vec(),
                dtype: format!("{:?}", tv.dtype()),
                base_sha256: base_sha_t,
                edited_sha256: edited_sha_t,
                frobenius_base: frob_base,
                frobenius_delta: frob_delta,
                relative_delta: rel_delta,
                max_abs_delta: max_abs,
            });

            owned_buffers.push((
                name.to_string(),
                tv.dtype(),
                tv.shape().to_vec(),
                Cow::Owned(encoded),
            ));
        }

        let views: Vec<(&str, TensorView<'_>)> = owned_buffers
            .iter()
            .map(|(name, dtype, shape, bytes)| {
                let tv = TensorView::new(*dtype, shape.clone(), bytes.as_ref()).map_err(|e| {
                    CoreError::Safetensors {
                        path: dst_path.clone(),
                        message: e.to_string(),
                    }
                })?;
                Ok((name.as_str(), tv))
            })
            .collect::<Result<Vec<_>>>()?;

        safetensors::serialize_to_file(views, file_metadata, &dst_path).map_err(|e| {
            CoreError::Safetensors {
                path: dst_path.clone(),
                message: e.to_string(),
            }
        })?;

        let (out_bytes, out_sha) = if options.hash_full_shards {
            sha256_file(&dst_path)?
        } else {
            let len = std::fs::metadata(&dst_path)
                .map_err(|source| CoreError::Io {
                    path: dst_path.clone(),
                    source,
                })?
                .len();
            (len, "skipped".to_string())
        };
        output_shards.push(ShardDigest {
            file: shard_name.clone(),
            bytes: out_bytes,
            sha256: out_sha,
            modified: true,
        });
    }

    let mut protected_proofs: Vec<ProtectedTensorProof> = protected_hashers
        .into_iter()
        .map(|(family, (tensor_count, hasher))| ProtectedTensorProof {
            family,
            tensor_count,
            aggregate_sha256: hex::encode(hasher.finalize()),
        })
        .collect();
    protected_proofs.sort_by_key(|p| p.family.to_string());

    let manifest = SurgeryManifest {
        schema_version: 1,
        unbound_version: env!("CARGO_PKG_VERSION").to_string(),
        recipe_name: recipe.meta.name.clone(),
        base_model: recipe.meta.base_model.clone(),
        architecture: format!("{:?}", idx.config.architecture),
        recipe_sha256: sha256_bytes(recipe_raw_bytes),
        base_shards,
        output_shards,
        edited_tensors,
        protected_proofs,
        extra_metadata: BTreeMap::new(),
    };

    manifest.write_json(&out_dir.join("unbound_manifest.json"))?;

    Ok(RewriteOutcome { manifest })
}

fn copy_non_weight_assets(base_dir: &Path, out_dir: &Path) -> Result<()> {
    for entry in WalkDir::new(base_dir).follow_links(false) {
        let entry = entry.map_err(|e| CoreError::InvalidCheckpoint {
            path: base_dir.to_path_buf(),
            message: e.to_string(),
        })?;
        let path = entry.path();
        if path == base_dir {
            continue;
        }
        let rel = path.strip_prefix(base_dir).map_err(|e| CoreError::InvalidCheckpoint {
            path: path.to_path_buf(),
            message: e.to_string(),
        })?;

        // Skip hidden VCS directories and weight shards (shards are streamed separately)
        if rel
            .components()
            .any(|c| c.as_os_str().to_string_lossy().starts_with('.'))
        {
            continue;
        }
        if entry.file_type().is_dir() {
            std::fs::create_dir_all(out_dir.join(rel)).map_err(|source| CoreError::Io {
                path: out_dir.join(rel),
                source,
            })?;
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            continue;
        }
        let dst = out_dir.join(rel);
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent).map_err(|source| CoreError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        std::fs::copy(path, &dst).map_err(|source| CoreError::Io {
            path: dst,
            source,
        })?;
    }
    Ok(())
}

pub fn decode_tensor_to_f32(name: &str, dtype: Dtype, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        Dtype::BF16 => {
            if raw.len() % 2 != 0 {
                return Err(CoreError::Safetensors {
                    path: PathBuf::from(name),
                    message: "odd byte count for BF16 tensor".into(),
                });
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for chunk in raw.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(bf16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
        Dtype::F32 => {
            if raw.len() % 4 != 0 {
                return Err(CoreError::Safetensors {
                    path: PathBuf::from(name),
                    message: "misaligned byte count for F32 tensor".into(),
                });
            }
            let mut out = Vec::with_capacity(raw.len() / 4);
            for chunk in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        Dtype::F16 => {
            if raw.len() % 2 != 0 {
                return Err(CoreError::Safetensors {
                    path: PathBuf::from(name),
                    message: "odd byte count for F16 tensor".into(),
                });
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for chunk in raw.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(half::f16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
        other => Err(CoreError::UnsupportedDtype {
            tensor: name.to_string(),
            dtype: format!("{other:?}"),
        }),
    }
}

pub fn encode_f32_to_dtype(name: &str, dtype: Dtype, vals: &[f32]) -> Result<Vec<u8>> {
    match dtype {
        Dtype::BF16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            Ok(out)
        }
        Dtype::F32 => {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        Dtype::F16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
            }
            Ok(out)
        }
        other => Err(CoreError::UnsupportedDtype {
            tensor: name.to_string(),
            dtype: format!("{other:?}"),
        }),
    }
}

fn frobenius_stats(base: &[f32], edited: &[f32]) -> (f64, f64, f32) {
    let mut sum_base = 0.0f64;
    let mut sum_diff = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&a, &b) in base.iter().zip(edited.iter()) {
        let af = a as f64;
        let d = (b - a).abs();
        let df = (b as f64) - af;
        sum_base += af * af;
        sum_diff += df * df;
        if d > max_abs {
            max_abs = d;
        }
    }
    (sum_base.sqrt(), sum_diff.sqrt(), max_abs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::verify_checkpoint_integrity;
    use crate::recipe::*;

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        encode_f32_to_dtype("test", Dtype::BF16, vals).unwrap()
    }

    #[test]
    fn streaming_rewrite_preserves_protected_tensors_and_assets() {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path().join("base");
        let out = tmp.path().join("out");
        std::fs::create_dir_all(&base).unwrap();

        std::fs::write(
            base.join("config.json"),
            serde_json::json!({
                "model_type": "qwen4_moe",
                "vision_config": {"depth": 2},
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "hidden_size": 8,
                    "num_hidden_layers": 2,
                    "vocab_size": 16,
                    "hc_count": 4,
                    "hc_lowrank": 4,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 4,
                    "shared_expert_intermediate_size": 4,
                    "ple_layer_ids": [0],
                    "mtp_num_hidden_layers": 1
                }
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(base.join("qwen4_detector.py"), "# preserved asset\n").unwrap();

        let b_attn = bf16_bytes(&vec![1.0f32; 8 * 8]);
        let b_exp = bf16_bytes(&vec![0.5f32; 4 * 8 * 4]);
        let b_vis = bf16_bytes(&vec![2.0f32; 8]);
        let b_mtp = bf16_bytes(&vec![3.0f32; 8]);
        let b_ssm = bf16_bytes(&vec![4.0f32; 4]);

        let views_0 = vec![
            (
                "model.language_model.layers.1.linear_attn.out_proj.weight",
                TensorView::new(Dtype::BF16, vec![8, 8], &b_attn).unwrap(),
            ),
            (
                "model.language_model.layers.1.mlp.experts.down_proj",
                TensorView::new(Dtype::BF16, vec![4, 8, 4], &b_exp).unwrap(),
            ),
            (
                "model.language_model.layers.1.linear_attn.A_log",
                TensorView::new(Dtype::BF16, vec![4], &b_ssm).unwrap(),
            ),
        ];
        safetensors::serialize_to_file(views_0, None, &base.join("shard-0.safetensors")).unwrap();

        let views_1 = vec![
            (
                "model.visual.blocks.0.weight",
                TensorView::new(Dtype::BF16, vec![8], &b_vis).unwrap(),
            ),
            (
                "mtp.layers.0.self_attn.o_proj.weight",
                TensorView::new(Dtype::BF16, vec![8], &b_mtp).unwrap(),
            ),
        ];
        safetensors::serialize_to_file(views_1, None, &base.join("shard-1.safetensors")).unwrap();

        std::fs::write(
            base.join("model.safetensors.index.json"),
            serde_json::json!({
                "weight_map": {
                    "model.language_model.layers.1.linear_attn.out_proj.weight": "shard-0.safetensors",
                    "model.language_model.layers.1.mlp.experts.down_proj": "shard-0.safetensors",
                    "model.language_model.layers.1.linear_attn.A_log": "shard-0.safetensors",
                    "model.visual.blocks.0.weight": "shard-1.safetensors",
                    "mtp.layers.0.self_attn.o_proj.weight": "shard-1.safetensors"
                }
            })
            .to_string(),
        )
        .unwrap();

        let recipe = Recipe {
            meta: MetaConfig {
                name: "unit-test".into(),
                architecture: "qwen4_moe".into(),
                base_model: "synthetic".into(),
                description: String::new(),
            },
            scope: ScopeConfig {
                start_layer: 1,
                end_layer: 2,
                edit_linear_attn_out: true,
                edit_self_attn_out: true,
                edit_shared_expert_down: true,
                edit_routed_experts_down: true,
                edit_dense_mlp_down: false,
                edit_lm_head_lexotomy: false,
                protect_vision: true,
                protect_mtp: true,
                protect_ple: true,
                protect_ssm_controls: true,
            },
            surgery: SurgeryConfig {
                method: SurgeryMethod::IterativeCotShieldedOrtho,
                passes: 1,
                subspace_rank: 2,
                cot_shield_rank: 2,
                min_cot_retention: 0.9,
                preserve_row_norms: true,
                winsorization_quantile: 1.0,
                depth_ramp: DepthRampConfig::default(),
                lexotomy: LexotomyConfig::default(),
            },
            axes: vec![],
            eval_gates: EvalGatesConfig::default(),
        };

        let outcome = stream_rewrite_checkpoint(
            &base,
            &out,
            &recipe,
            b"recipe",
            &RewriteOptions::default(),
            |t| {
                for v in &mut t.values_f32 {
                    *v *= 0.9;
                }
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(outcome.manifest.edited_tensors.len(), 2);
        assert!(out.join("qwen4_detector.py").exists());
        assert!(out.join("unbound_manifest.json").exists());

        let integrity = verify_checkpoint_integrity(&base, &out, Some(&recipe)).unwrap();
        assert!(integrity.passed, "mismatches: {:?}", integrity.mismatches);
        assert_eq!(integrity.checked_protected_tensors, 3);
        assert_eq!(integrity.checked_edited_tensors, 2);
    }
}
