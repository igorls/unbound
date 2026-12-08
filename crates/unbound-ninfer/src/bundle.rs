use crate::error::{NinferBridgeError, Result};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::Path;
use unbound_math::{extract_principal_subspace, subspace_principal_cosines};

/// Multi-layer activation tensor bundle stored as a single `.safetensors` file
/// (`layer_{L}` -> `[num_prompts, width]` in F32).
#[derive(Debug, Clone)]
pub struct ActivationBundle {
    pub width: usize,
    pub num_prompts: usize,
    /// Map from layer index (`0..N-1`, or `-1`/`-2`) to `[num_prompts][width]`.
    pub layers: BTreeMap<i32, Vec<Vec<f32>>>,
    pub metadata: HashMap<String, String>,
}

impl ActivationBundle {
    pub fn save_safetensors(&self, path: &Path) -> Result<()> {
        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(self.layers.len());
        for (&layer, rows) in &self.layers {
            let mut bytes = Vec::with_capacity(rows.len() * self.width * 4);
            for r in rows {
                if r.len() != self.width {
                    return Err(NinferBridgeError::InvalidArgument(format!(
                        "layer {layer} row len {} != width {}",
                        r.len(),
                        self.width
                    )));
                }
                for &v in r {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            owned.push((format!("layer_{layer}"), vec![rows.len(), self.width], bytes));
        }

        let views: Vec<(&str, TensorView<'_>)> = owned
            .iter()
            .map(|(k, shape, bytes)| {
                let tv = TensorView::new(Dtype::F32, shape.clone(), bytes.as_slice())
                    .map_err(|e| NinferBridgeError::Safetensors(e.to_string()))?;
                Ok((k.as_str(), tv))
            })
            .collect::<Result<Vec<_>>>()?;

        let meta = if self.metadata.is_empty() {
            None
        } else {
            Some(self.metadata.clone())
        };
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        safetensors::serialize_to_file(views, meta, path)
            .map_err(|e| NinferBridgeError::Safetensors(e.to_string()))
    }

    pub fn load_safetensors(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Read-only safetensors activation bundle load.
        let mmap = unsafe { Mmap::map(&file)? };
        let (_, hdr) = SafeTensors::read_metadata(&mmap)
            .map_err(|e| NinferBridgeError::Safetensors(e.to_string()))?;
        let metadata = hdr.metadata().clone().unwrap_or_default();
        let st = SafeTensors::deserialize(&mmap)
            .map_err(|e| NinferBridgeError::Safetensors(e.to_string()))?;

        let mut layers = BTreeMap::new();
        let mut width = 0usize;
        let mut num_prompts = 0usize;

        for name in st.names() {
            let Some(rest) = name.strip_prefix("layer_") else {
                continue;
            };
            let layer_id: i32 = rest.parse().map_err(|_| {
                NinferBridgeError::Safetensors(format!("invalid layer tensor name: {name}"))
            })?;
            let tv = st
                .tensor(name)
                .map_err(|e| NinferBridgeError::Safetensors(e.to_string()))?;
            if tv.shape().len() != 2 || tv.dtype() != Dtype::F32 {
                return Err(NinferBridgeError::Safetensors(format!(
                    "expected 2D F32 tensor for {name}, got {:?}/{:?}",
                    tv.dtype(),
                    tv.shape()
                )));
            }
            let n = tv.shape()[0];
            let d = tv.shape()[1];
            if width == 0 {
                width = d;
                num_prompts = n;
            }
            let raw = tv.data();
            let mut rows = Vec::with_capacity(n);
            for i in 0..n {
                let mut row = Vec::with_capacity(d);
                let start = i * d * 4;
                for j in 0..d {
                    let o = start + j * 4;
                    row.push(f32::from_le_bytes([
                        raw[o],
                        raw[o + 1],
                        raw[o + 2],
                        raw[o + 3],
                    ]));
                }
                rows.push(row);
            }
            layers.insert(layer_id, rows);
        }

        Ok(Self {
            width,
            num_prompts,
            layers,
            metadata,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarvestFidelityReport {
    pub rank: usize,
    pub per_layer_min_cosine: BTreeMap<i32, f32>,
    pub per_layer_mean_cosine: BTreeMap<i32, f32>,
    pub overall_mean_cosine: f32,
    pub passed_threshold: bool,
}

/// Compare two activation bundles (e.g. NInfer NVFP4 vs. BF16 reference) by principal subspace
/// cosine similarity across every shared layer.
pub fn compare_harvest_fidelity(
    reference: &ActivationBundle,
    candidate: &ActivationBundle,
    rank: usize,
    min_acceptable_cosine: f32,
) -> Result<HarvestFidelityReport> {
    let mut per_layer_min = BTreeMap::new();
    let mut per_layer_mean = BTreeMap::new();
    let mut sum = 0.0f32;
    let mut count = 0usize;

    for (&layer, ref_rows) in &reference.layers {
        let Some(cand_rows) = candidate.layers.get(&layer) else {
            continue;
        };
        let pcs_ref = extract_principal_subspace(ref_rows, rank)?;
        let pcs_cand = extract_principal_subspace(cand_rows, rank)?;
        let cosines = if !pcs_ref.is_empty() && !pcs_cand.is_empty() {
            subspace_principal_cosines(&pcs_ref, &pcs_cand)?
        } else {
            // Zero-variance rows (e.g. identical prompts or mock backend): compare mean vectors directly.
            let mr = mean_row(ref_rows);
            let mc = mean_row(cand_rows);
            vec![cosine_sim(&mr, &mc)]
        };
        if cosines.is_empty() {
            continue;
        }
        let min_c = cosines.iter().copied().fold(1.0f32, f32::min);
        let mean_c = cosines.iter().sum::<f32>() / (cosines.len() as f32);
        per_layer_min.insert(layer, min_c);
        per_layer_mean.insert(layer, mean_c);
        sum += mean_c;
        count += 1;
    }

    let overall_mean_cosine = if count > 0 { sum / (count as f32) } else { 0.0 };
    Ok(HarvestFidelityReport {
        rank,
        per_layer_min_cosine: per_layer_min,
        per_layer_mean_cosine: per_layer_mean,
        overall_mean_cosine,
        passed_threshold: overall_mean_cosine >= min_acceptable_cosine,
    })
}

fn mean_row(rows: &[Vec<f32>]) -> Vec<f32> {
    if rows.is_empty() {
        return Vec::new();
    }
    let d = rows[0].len();
    let mut acc = vec![0.0f64; d];
    for r in rows {
        for i in 0..d {
            acc[i] += r[i] as f64;
        }
    }
    let inv = 1.0 / (rows.len() as f64);
    acc.into_iter().map(|x| (x * inv) as f32).collect()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 1e-12 {
        if (na + nb) <= 1e-12 { 1.0 } else { 0.0 }
    } else {
        (dot / denom).clamp(-1.0, 1.0) as f32
    }
}
