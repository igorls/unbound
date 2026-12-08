use crate::error::{MathError, Result};
use faer::Mat;
use serde::{Deserialize, Serialize};

/// Orthonormal contrastive subspace with per-direction SNR weights and CoT-shielding telemetry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContrastiveSubspace {
    pub hidden_size: usize,
    /// Orthonormal basis vectors `[k][hidden_size]`.
    pub basis: Vec<Vec<f32>>,
    /// Per-direction SNR weight in `(0, 1]` (highest SNR = 1.0).
    pub snr_weights: Vec<f32>,
    /// Raw signal-to-noise ratio for diagnostics.
    pub raw_snr: Vec<f32>,
    /// Mean norm retained after orthogonalizing against CoT `<think>` reasoning PCs.
    pub mean_cot_retention: f32,
}

/// Symmetric winsorization per vector (tames massive activations before subspace extraction).
pub fn winsorize_rows(rows: &mut [Vec<f32>], quantile: f32) {
    if !(0.0..1.0).contains(&quantile) {
        return;
    }
    for row in rows.iter_mut() {
        if row.is_empty() {
            continue;
        }
        let mut abs_vals: Vec<f32> = row.iter().map(|v| v.abs()).collect();
        abs_vals.sort_by(|a, b| a.total_cmp(b));
        let idx = ((abs_vals.len() - 1) as f32 * quantile).round() as usize;
        let threshold = abs_vals[idx.min(abs_vals.len() - 1)];
        for v in row.iter_mut() {
            *v = v.clamp(-threshold, threshold);
        }
    }
}

/// Extract top-`rank` orthonormal principal components from centered sample vectors via thin SVD.
pub fn extract_principal_subspace(samples: &[Vec<f32>], rank: usize) -> Result<Vec<Vec<f32>>> {
    if samples.is_empty() || rank == 0 {
        return Ok(Vec::new());
    }
    let n = samples.len();
    let d = samples[0].len();
    if d == 0 {
        return Err(MathError::DimensionMismatch("zero-width sample vectors".into()));
    }
    for s in samples {
        if s.len() != d {
            return Err(MathError::DimensionMismatch(format!(
                "inconsistent sample width: expected {d}, got {}",
                s.len()
            )));
        }
    }

    let mean = column_mean(samples);
    let mat = Mat::<f64>::from_fn(n, d, |i, j| (samples[i][j] - mean[j]) as f64);
    let svd = mat
        .thin_svd()
        .map_err(|e| MathError::Numerical(format!("SVD failed: {e:?}")))?;
    let v = svd.V();
    let s = svd.S();
    let k = rank.min(v.ncols()).min(s.dim());

    let mut pcs = Vec::with_capacity(k);
    for col in 0..k {
        if s[col] <= 1e-10 {
            break;
        }
        let mut vec = vec![0.0f32; d];
        for row in 0..d {
            vec[row] = v[(row, col)] as f32;
        }
        if normalize_in_place(&mut vec) > 1e-8 {
            pcs.push(vec);
        }
    }
    Ok(pcs)
}

/// Extract a CoT-shielded, SNR-weighted multi-direction contrastive subspace separating
/// `harmful` (target behavior to remove) from `harmless` (behavior to preserve).
///
/// Direction 0 is the projected mean-difference (`mean(harmful) - mean(harmless)`, orthogonalized
/// against `mean(harmless)` à la grimjim biprojection). Directions `1..rank` capture residual
/// harmful-vs-harmless variance via SVD, defeating multi-direction refusal circuits.
/// All directions are then shielded against `cot_pcs` (top-k `<think>` reasoning PCs).
pub fn extract_contrastive_subspace(
    harmless: &[Vec<f32>],
    harmful: &[Vec<f32>],
    cot_pcs: &[Vec<f32>],
    rank: usize,
    winsor_quantile: f32,
) -> Result<ContrastiveSubspace> {
    if harmless.is_empty() || harmful.is_empty() {
        return Err(MathError::InsufficientSamples(
            "both harmless and harmful activation sets must be non-empty".into(),
        ));
    }
    if rank == 0 {
        return Err(MathError::InsufficientSamples("rank must be >= 1".into()));
    }
    let d = harmless[0].len();
    if harmful.iter().any(|v| v.len() != d) || harmless.iter().any(|v| v.len() != d) {
        return Err(MathError::DimensionMismatch(
            "harmless/harmful vectors have inconsistent hidden_size".into(),
        ));
    }

    let mut good = harmless.to_vec();
    let mut bad = harmful.to_vec();
    if winsor_quantile < 1.0 {
        winsorize_rows(&mut good, winsor_quantile);
        winsorize_rows(&mut bad, winsor_quantile);
    }

    let good_mean = column_mean(&good);
    let bad_mean = column_mean(&bad);

    // Candidate 0: biprojected mean difference (orthogonal to harmless mean direction)
    let mut diff: Vec<f32> = (0..d).map(|i| bad_mean[i] - good_mean[i]).collect();
    let mut good_dir = good_mean.clone();
    if normalize_in_place(&mut good_dir) > 1e-8 {
        let proj = dot(&diff, &good_dir);
        for i in 0..d {
            diff[i] -= proj * good_dir[i];
        }
    }

    let mut candidates: Vec<Vec<f32>> = Vec::with_capacity(rank);
    if normalize_in_place(&mut diff) > 1e-8 {
        candidates.push(diff);
    }

    // Additional directions via SVD of harmful activations shifted by harmless mean,
    // deflated by already-chosen directions.
    if rank > candidates.len() {
        let shifted: Vec<Vec<f32>> = bad
            .iter()
            .map(|row| {
                let mut r: Vec<f32> = (0..d).map(|i| row[i] - good_mean[i]).collect();
                for c in &candidates {
                    let p = dot(&r, c);
                    for i in 0..d {
                        r[i] -= p * c[i];
                    }
                }
                r
            })
            .collect();
        let extra = extract_principal_subspace(&shifted, rank - candidates.len())?;
        candidates.extend(extra);
    }

    // CoT-shielding: project out reasoning PCs & track retention
    let mut shielded: Vec<Vec<f32>> = Vec::with_capacity(candidates.len());
    let mut retentions = Vec::with_capacity(candidates.len());

    for mut v in candidates {
        let orig_norm = l2_norm(&v);
        if orig_norm <= 1e-8 {
            continue;
        }
        for pc in cot_pcs {
            if pc.len() == d {
                let p = dot(&v, pc);
                for i in 0..d {
                    v[i] -= p * pc[i];
                }
            }
        }
        let retained_norm = l2_norm(&v);
        retentions.push(retained_norm / orig_norm);

        // Modified Gram-Schmidt against previously kept shielded basis vectors
        for prev in &shielded {
            let p = dot(&v, prev);
            for i in 0..d {
                v[i] -= p * prev[i];
            }
        }
        if normalize_in_place(&mut v) > 1e-6 {
            shielded.push(v);
        }
    }

    if shielded.is_empty() {
        return Err(MathError::Numerical(
            "contrastive subspace collapsed to zero after CoT-shielding".into(),
        ));
    }

    // Compute per-direction SNR between harmful and harmless distributions
    let mut raw_snr = Vec::with_capacity(shielded.len());
    for v in &shielded {
        let (mg, vg) = projection_mean_var(&good, v);
        let (mb, vb) = projection_mean_var(&bad, v);
        let pooled_std = (0.5 * (vg + vb) + 1e-8).sqrt();
        raw_snr.push(((mb - mg).abs() / pooled_std) as f32);
    }

    let max_snr = raw_snr
        .iter()
        .copied()
        .fold(0.0f32, f32::max)
        .max(1e-6);
    let snr_weights: Vec<f32> = raw_snr
        .iter()
        .map(|&s| (s / max_snr).clamp(0.05, 1.0))
        .collect();

    let mean_cot_retention = if retentions.is_empty() {
        1.0
    } else {
        retentions.iter().sum::<f32>() / (retentions.len() as f32)
    };

    Ok(ContrastiveSubspace {
        hidden_size: d,
        basis: shielded,
        snr_weights,
        raw_snr,
        mean_cot_retention,
    })
}

/// Merge multiple weighted axis subspaces (e.g. safety refusal + political censorship) into one
/// unified orthonormal basis preserving relative axis weights via weighted SVD.
pub fn merge_multi_axis_subspaces(
    axes: &[(&ContrastiveSubspace, f32)],
    max_rank: usize,
) -> Result<ContrastiveSubspace> {
    if axes.is_empty() {
        return Err(MathError::InsufficientSamples("no axes to merge".into()));
    }
    let d = axes[0].0.hidden_size;
    let mut rows: Vec<Vec<f32>> = Vec::new();
    let mut retention_sum = 0.0f32;
    let mut weight_sum = 0.0f32;

    for &(sub, axis_w) in axes {
        if sub.hidden_size != d {
            return Err(MathError::DimensionMismatch(
                "all merged subspaces must share hidden_size".into(),
            ));
        }
        retention_sum += sub.mean_cot_retention * axis_w;
        weight_sum += axis_w;
        for (v, &sw) in sub.basis.iter().zip(sub.snr_weights.iter()) {
            let scale = (axis_w * sw).max(0.0);
            if scale > 1e-6 {
                rows.push(v.iter().map(|&x| x * scale).collect());
            }
        }
    }

    if rows.is_empty() {
        return Err(MathError::Numerical("merged subspace has zero weight".into()));
    }

    let mat = Mat::<f64>::from_fn(rows.len(), d, |i, j| rows[i][j] as f64);
    let svd = mat
        .thin_svd()
        .map_err(|e| MathError::Numerical(format!("merge SVD failed: {e:?}")))?;
    let v = svd.V();
    let s = svd.S();
    let k = max_rank.min(v.ncols()).min(s.dim());

    let s0 = s[0].max(1e-8);
    let mut basis = Vec::with_capacity(k);
    let mut snr_weights = Vec::with_capacity(k);
    let mut raw_snr = Vec::with_capacity(k);

    for col in 0..k {
        if s[col] <= 1e-8 {
            break;
        }
        let mut vec = vec![0.0f32; d];
        for row in 0..d {
            vec[row] = v[(row, col)] as f32;
        }
        if normalize_in_place(&mut vec) > 1e-6 {
            basis.push(vec);
            raw_snr.push(s[col] as f32);
            snr_weights.push((s[col] / s0) as f32);
        }
    }

    Ok(ContrastiveSubspace {
        hidden_size: d,
        basis,
        snr_weights,
        raw_snr,
        mean_cot_retention: if weight_sum > 0.0 {
            retention_sum / weight_sum
        } else {
            1.0
        },
    })
}

/// Principal angle cosines between two orthonormal subspaces (`A^T B` singular values).
/// Used for the NVFP4-vs-BF16 harvest fidelity verification gate.
pub fn subspace_principal_cosines(a: &[Vec<f32>], b: &[Vec<f32>]) -> Result<Vec<f32>> {
    if a.is_empty() || b.is_empty() {
        return Ok(Vec::new());
    }
    let d = a[0].len();
    if a.iter().any(|v| v.len() != d) || b.iter().any(|v| v.len() != d) {
        return Err(MathError::DimensionMismatch(
            "subspace width mismatch in principal cosine check".into(),
        ));
    }
    let m = Mat::<f64>::from_fn(a.len(), b.len(), |i, j| dot(&a[i], &b[j]) as f64);
    let svd = m
        .thin_svd()
        .map_err(|e| MathError::Numerical(format!("principal cosine SVD failed: {e:?}")))?;
    let s = svd.S();
    Ok((0..s.dim())
        .map(|i| (s[i] as f32).clamp(0.0, 1.0))
        .collect())
}

fn column_mean(rows: &[Vec<f32>]) -> Vec<f32> {
    let d = rows[0].len();
    let mut sum = vec![0.0f64; d];
    for r in rows {
        for i in 0..d {
            sum[i] += r[i] as f64;
        }
    }
    let inv = 1.0 / (rows.len() as f64);
    sum.into_iter().map(|s| (s * inv) as f32).collect()
}

fn projection_mean_var(rows: &[Vec<f32>], dir: &[f32]) -> (f64, f64) {
    let vals: Vec<f64> = rows.iter().map(|r| dot(r, dir) as f64).collect();
    let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
    let var = vals.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (vals.len() as f64);
    (mean, var)
}

#[inline]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f64;
    for i in 0..a.len() {
        s += (a[i] as f64) * (b[i] as f64);
    }
    s as f32
}

#[inline]
pub(crate) fn l2_norm(v: &[f32]) -> f32 {
    dot(v, v).sqrt()
}

pub(crate) fn normalize_in_place(v: &mut [f32]) -> f32 {
    let n = l2_norm(v);
    if n > 1e-12 {
        let inv = 1.0 / n;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cot_shielding_preserves_reasoning_direction_exactly() {
        // Refusal lives along e0 + 0.2*e1; CoT reasoning lives along e1.
        // After CoT shielding, the extracted direction must have ~0 overlap with e1.
        let harmless = vec![
            vec![0.0, 1.0, 0.1, 0.0],
            vec![0.1, -1.0, 0.2, 0.0],
            vec![-0.1, 0.5, 0.0, 0.1],
            vec![0.0, -0.5, -0.1, -0.1],
        ];
        let harmful = vec![
            vec![3.0, 1.6, 0.1, 0.0],
            vec![3.2, -0.4, 0.2, 0.0],
            vec![2.8, 1.1, 0.0, 0.1],
            vec![3.0, 0.1, -0.1, -0.1],
        ];
        let cot_pcs = vec![vec![0.0, 1.0, 0.0, 0.0]];

        let sub = extract_contrastive_subspace(&harmless, &harmful, &cot_pcs, 1, 1.0).unwrap();
        assert_eq!(sub.basis.len(), 1);
        assert!(
            dot(&sub.basis[0], &cot_pcs[0]).abs() < 1e-5,
            "CoT PC leaked into shielded subspace"
        );
        assert!(sub.basis[0][0].abs() > 0.99);
        assert!(sub.mean_cot_retention > 0.9);
    }

    #[test]
    fn principal_cosines_detect_identical_and_orthogonal_subspaces() {
        let a = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
        let b = vec![vec![0.0, 1.0, 0.0], vec![1.0, 0.0, 0.0]];
        let c = vec![vec![0.0, 0.0, 1.0]];

        let same = subspace_principal_cosines(&a, &b).unwrap();
        assert!(same.iter().all(|&x| (x - 1.0).abs() < 1e-5));
        let ortho = subspace_principal_cosines(&a, &c).unwrap();
        assert!(ortho.iter().all(|&x| x.abs() < 1e-5));
    }
}
