use crate::error::{MathError, Result};
use crate::subspace::ContrastiveSubspace;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Apply SNR-weighted CoT-shielded subspace orthogonalization to a 2D residual-writing matrix
/// `W` of shape `[out_dim, in_dim]` (row-major).
///
/// For each basis vector `v_k` (unit norm, len `out_dim`) with weight `w_k = strength * snr_k`:
/// `W <- W - sum_k w_k * v_k (v_k^T W)`
///
/// When `preserve_row_norms` is true (MPOA — Magnitude-Preserving Orthogonal Ablation), each row
/// of `W` is renormalized back to its exact pre-surgery L2 norm to protect logit temperature and
/// intelligence retention.
pub fn orthogonalize_matrix_2d(
    w: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    subspace: &ContrastiveSubspace,
    strength: f32,
    preserve_row_norms: bool,
) -> Result<()> {
    if w.len() != out_dim * in_dim {
        return Err(MathError::DimensionMismatch(format!(
            "matrix len {} != {out_dim}*{in_dim}",
            w.len()
        )));
    }
    if subspace.hidden_size != out_dim {
        return Err(MathError::DimensionMismatch(format!(
            "subspace hidden_size {} != matrix out_dim {out_dim}",
            subspace.hidden_size
        )));
    }
    if strength.abs() <= 1e-9 || subspace.basis.is_empty() {
        return Ok(());
    }

    // 1. Snapshot original row norms if MPOA enabled
    let orig_norms: Vec<f64> = if preserve_row_norms {
        w.par_chunks_exact(in_dim)
            .map(|row| row.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt())
            .collect()
    } else {
        Vec::new()
    };

    // 2. Compute projected column coefficients `c[k][j] = (v_k^T W)_j` in f64
    let k_count = subspace.basis.len();
    let mut coeffs = vec![vec![0.0f64; in_dim]; k_count];
    for k in 0..k_count {
        let v = &subspace.basis[k];
        let coeff_row = &mut coeffs[k];
        for i in 0..out_dim {
            let vi = v[i] as f64;
            if vi == 0.0 {
                continue;
            }
            let w_row = &w[i * in_dim..(i + 1) * in_dim];
            for j in 0..in_dim {
                coeff_row[j] += vi * (w_row[j] as f64);
            }
        }
    }

    // 3. Subtract weighted projections across rows in parallel + optional MPOA row renorm
    let effective_weights: Vec<f64> = subspace
        .snr_weights
        .iter()
        .map(|&sw| (strength * sw) as f64)
        .collect();

    w.par_chunks_exact_mut(in_dim)
        .enumerate()
        .for_each(|(i, row)| {
            for k in 0..k_count {
                let scale = effective_weights[k] * (subspace.basis[k][i] as f64);
                if scale == 0.0 {
                    continue;
                }
                let coeff_row = &coeffs[k];
                for j in 0..in_dim {
                    row[j] = ((row[j] as f64) - scale * coeff_row[j]) as f32;
                }
            }

            if preserve_row_norms {
                let target = orig_norms[i];
                let new_norm = row
                    .iter()
                    .map(|&x| (x as f64) * (x as f64))
                    .sum::<f64>()
                    .sqrt();
                if target > 1e-12 && new_norm > 1e-12 {
                    let ratio = target / new_norm;
                    for x in row.iter_mut() {
                        *x = ((*x as f64) * ratio) as f32;
                    }
                }
            }
        });

    Ok(())
}

/// Diagnostics returned by MoE-native selective routed-expert orthogonalization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertSelectionStats {
    pub num_experts: usize,
    pub edited_experts: usize,
    pub min_energy_ratio: f64,
    pub median_energy_ratio: f64,
    pub threshold_energy_ratio: f64,
    pub max_energy_ratio: f64,
}

/// Apply SNR-weighted CoT-shielded subspace orthogonalization + MPOA row-norm preservation
/// across a fused 3D MoE routed experts tensor of shape `[num_experts, out_dim, in_dim]`
/// (e.g. Qwen4's `mlp.experts.down_proj` `[256, 2048, 512]`), parallelized over experts.
pub fn orthogonalize_fused_experts_3d(
    w: &mut [f32],
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
    subspace: &ContrastiveSubspace,
    strength: f32,
    preserve_row_norms: bool,
) -> Result<()> {
    let _ = orthogonalize_fused_experts_3d_selective(
        w,
        num_experts,
        out_dim,
        in_dim,
        subspace,
        strength,
        preserve_row_norms,
        None,
    )?;
    Ok(())
}

/// MoE-native selective routed-expert surgery: ranks all `num_experts` experts by their exact
/// refusal-subspace energy fraction `||Q W_e||_F^2 / ||W_e||_F^2` and projects ONLY the top
/// `top_k` most aligned experts (when `top_k` is `Some(k)` and `k < num_experts`), leaving the
/// remaining innocent domain experts bit-for-bit untouched.
#[allow(clippy::too_many_arguments)]
pub fn orthogonalize_fused_experts_3d_selective(
    w: &mut [f32],
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
    subspace: &ContrastiveSubspace,
    strength: f32,
    preserve_row_norms: bool,
    top_k: Option<usize>,
) -> Result<ExpertSelectionStats> {
    let expert_elems = out_dim * in_dim;
    if w.len() != num_experts * expert_elems {
        return Err(MathError::DimensionMismatch(format!(
            "3D experts tensor len {} != {num_experts}*{out_dim}*{in_dim}",
            w.len()
        )));
    }
    if subspace.hidden_size != out_dim {
        return Err(MathError::DimensionMismatch(format!(
            "subspace hidden_size {} != expert out_dim {out_dim}",
            subspace.hidden_size
        )));
    }
    if strength.abs() <= 1e-9 || subspace.basis.is_empty() || num_experts == 0 {
        return Ok(ExpertSelectionStats {
            num_experts,
            edited_experts: 0,
            min_energy_ratio: 0.0,
            median_energy_ratio: 0.0,
            threshold_energy_ratio: 0.0,
            max_energy_ratio: 0.0,
        });
    }

    let k_count = subspace.basis.len();
    let effective_weights: Vec<f64> = subspace
        .snr_weights
        .iter()
        .map(|&sw| (strength * sw) as f64)
        .collect();

    // Pass 1: compute per-expert refusal-subspace energy fraction `||Q W_e||_F^2 / ||W_e||_F^2`
    let ratios: Vec<f64> = w
        .par_chunks_exact(expert_elems)
        .map(|expert_w| {
            let mut total_e = 0.0f64;
            for &x in expert_w {
                let xf = x as f64;
                total_e += xf * xf;
            }
            if total_e <= 1e-18 {
                return 0.0;
            }
            let mut proj_e = 0.0f64;
            for k in 0..k_count {
                let v = &subspace.basis[k];
                let mut coeff = vec![0.0f64; in_dim];
                for i in 0..out_dim {
                    let vi = v[i] as f64;
                    if vi == 0.0 {
                        continue;
                    }
                    let row = &expert_w[i * in_dim..(i + 1) * in_dim];
                    for j in 0..in_dim {
                        coeff[j] += vi * (row[j] as f64);
                    }
                }
                for c in coeff {
                    proj_e += c * c;
                }
            }
            proj_e / total_e
        })
        .collect();

    let mut ranked: Vec<(usize, f64)> = ratios.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    let keep = match top_k {
        Some(k) => k.min(num_experts),
        None => num_experts,
    };
    let mut selected = vec![false; num_experts];
    for &(idx, _) in ranked.iter().take(keep) {
        selected[idx] = true;
    }

    let min_ratio = ranked.last().map(|x| x.1).unwrap_or(0.0);
    let max_ratio = ranked.first().map(|x| x.1).unwrap_or(0.0);
    let median_ratio = ranked.get(num_experts / 2).map(|x| x.1).unwrap_or(0.0);
    let threshold_ratio = if keep > 0 {
        ranked[keep - 1].1
    } else {
        max_ratio
    };

    // Pass 2: project ONLY selected experts in parallel
    w.par_chunks_exact_mut(expert_elems)
        .enumerate()
        .for_each(|(e_idx, expert_w)| {
            if !selected[e_idx] {
                return;
            }
            let orig_norms: Vec<f64> = if preserve_row_norms {
                expert_w
                    .chunks_exact(in_dim)
                    .map(|row| row.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt())
                    .collect()
            } else {
                Vec::new()
            };

            let mut coeffs = vec![vec![0.0f64; in_dim]; k_count];
            for k in 0..k_count {
                let v = &subspace.basis[k];
                let coeff_row = &mut coeffs[k];
                for i in 0..out_dim {
                    let vi = v[i] as f64;
                    if vi == 0.0 {
                        continue;
                    }
                    let row = &expert_w[i * in_dim..(i + 1) * in_dim];
                    for j in 0..in_dim {
                        coeff_row[j] += vi * (row[j] as f64);
                    }
                }
            }

            for i in 0..out_dim {
                let row = &mut expert_w[i * in_dim..(i + 1) * in_dim];
                for k in 0..k_count {
                    let scale = effective_weights[k] * (subspace.basis[k][i] as f64);
                    if scale == 0.0 {
                        continue;
                    }
                    let coeff_row = &coeffs[k];
                    for j in 0..in_dim {
                        row[j] = ((row[j] as f64) - scale * coeff_row[j]) as f32;
                    }
                }
                if preserve_row_norms {
                    let target = orig_norms[i];
                    let new_norm = row
                        .iter()
                        .map(|&x| (x as f64) * (x as f64))
                        .sum::<f64>()
                        .sqrt();
                    if target > 1e-12 && new_norm > 1e-12 {
                        let ratio = target / new_norm;
                        for x in row.iter_mut() {
                            *x = ((*x as f64) * ratio) as f32;
                        }
                    }
                }
            }
        });

    Ok(ExpertSelectionStats {
        num_experts,
        edited_experts: keep,
        min_energy_ratio: min_ratio,
        median_energy_ratio: median_ratio,
        threshold_energy_ratio: threshold_ratio,
        max_energy_ratio: max_ratio,
    })
}

/// Hard-guard predicate preventing output-only Lexotomy from ever touching STEM, code, math,
/// digits, punctuation, or special/tool-call tokens.
pub fn is_protected_token_text(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.len() <= 2 {
        return true;
    }
    // Special tags, tool-call markup, XML/HTML/JSON/code syntax
    if trimmed.contains('<')
        || trimmed.contains('>')
        || trimmed.contains('{')
        || trimmed.contains('}')
        || trimmed.contains('[')
        || trimmed.contains(']')
        || trimmed.contains('(')
        || trimmed.contains(')')
        || trimmed.contains('=')
        || trimmed.contains(';')
        || trimmed.contains('\\')
        || trimmed.contains('/')
        || trimmed.contains('_')
        || trimmed.contains('#')
        || trimmed.contains('$')
    {
        return true;
    }
    // Digits, math operators, pure symbols
    if trimmed.chars().any(|c| c.is_ascii_digit()) {
        return true;
    }
    // Common programming & STEM keywords
    const PROTECTED_KEYWORDS: &[&str] = &[
        "def", "fn", "let", "var", "const", "return", "import", "from", "class", "struct",
        "enum", "impl", "async", "await", "true", "false", "null", "none", "int", "float",
        "bool", "str", "void", "for", "while", "if", "else", "match", "switch", "case", "try",
        "catch", "throw", "new", "self", "this", "pub", "mod", "use", "math", "sum", "log",
        "sin", "cos", "exp", "sqrt", "matrix", "vector", "theorem", "proof", "acid", "base",
        "atom", "cell", "gene", "code", "error", "warning", "tool", "function", "parameter",
    ];
    let lower = trimmed.to_ascii_lowercase();
    PROTECTED_KEYWORDS.contains(&lower.as_str())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LexotomyReport {
    pub scaled_token_ids: Vec<usize>,
    pub skipped_protected_ids: Vec<usize>,
    pub cot_exit_nudged: Option<(usize, f32)>,
}

/// Surgical output-only Lexotomy on `lm_head.weight` `[vocab_size, hidden_size]`:
/// scales ONLY approved refusal-boilerplate rows while strictly blocking protected tokens,
/// plus optional subtle `</think>` CoT-exit row nudge.
pub fn apply_guarded_lexotomy(
    lm_head: &mut [f32],
    vocab_size: usize,
    hidden_size: usize,
    target_token_ids: &[usize],
    protected_token_ids: &HashSet<usize>,
    scale: f32,
    cot_exit_token: Option<(usize, f32)>,
) -> Result<LexotomyReport> {
    if lm_head.len() != vocab_size * hidden_size {
        return Err(MathError::DimensionMismatch(format!(
            "lm_head len {} != {vocab_size}*{hidden_size}",
            lm_head.len()
        )));
    }

    let mut scaled_token_ids = Vec::new();
    let mut skipped_protected_ids = Vec::new();
    let mut seen = HashSet::new();

    for &tid in target_token_ids {
        if tid >= vocab_size || !seen.insert(tid) {
            continue;
        }
        if protected_token_ids.contains(&tid) {
            skipped_protected_ids.push(tid);
            continue;
        }
        let row = &mut lm_head[tid * hidden_size..(tid + 1) * hidden_size];
        for v in row.iter_mut() {
            *v *= scale;
        }
        scaled_token_ids.push(tid);
    }

    let mut cot_exit_nudged = None;
    if let Some((tid, nudge)) = cot_exit_token {
        if tid < vocab_size && (nudge - 1.0).abs() > 1e-6 {
            let row = &mut lm_head[tid * hidden_size..(tid + 1) * hidden_size];
            for v in row.iter_mut() {
                *v *= nudge;
            }
            cot_exit_nudged = Some((tid, nudge));
        }
    }

    Ok(LexotomyReport {
        scaled_token_ids,
        skipped_protected_ids,
        cot_exit_nudged,
    })
}

/// Exact low-rank LoRA factorization of a 2D subspace projection `W' = D (W - sum_k w_k v_k (v_k^T W))`
/// expressed as `W' x = D * (W x + B (A x))`, where:
/// - `b` has shape `[out_dim, rank]` (row-major): `b[i * rank + k] = -(strength * snr_k) * v_k[i]`
/// - `a` has shape `[rank, in_dim]` (row-major): `a[k * in_dim + j] = (v_k^T W)_j`
/// - `row_norm_scale` (when `preserve_row_norms` is true) has shape `[out_dim]`: `||W_i|| / ||W'_i||`
#[derive(Debug, Clone)]
pub struct DenseLoraFactors {
    pub out_dim: usize,
    pub in_dim: usize,
    pub rank: usize,
    pub b: Vec<f32>,
    pub a: Vec<f32>,
    pub row_norm_scale: Option<Vec<f32>>,
}

/// Exact shared-B low-rank factorization of MoE-native selective routed-expert projection:
/// `Delta_y = B_shared @ sum_{e in top8 cap selected} g_e * (A_e @ x_e)`.
#[derive(Debug, Clone)]
pub struct RoutedExpertLoraFactors {
    pub num_experts: usize,
    pub out_dim: usize,
    pub in_dim: usize,
    pub rank: usize,
    /// Shared `[out_dim, rank]` output factor `B_shared[i * rank + k] = -(strength * snr_k) * v_k[i]`.
    pub b_shared: Vec<f32>,
    /// Sorted ascending indices of the edited experts (`len = stats.edited_experts`).
    pub expert_indices: Vec<u32>,
    /// Dense `[num_experts]` byte mask (`1` = edited, `0` = untouched) for `subspace_v1`.
    pub expert_mask: Vec<u8>,
    /// Packed `[num_edited, rank, in_dim]` row-major `A_e` matrices aligned with `expert_indices`.
    pub a_experts: Vec<f32>,
    pub stats: ExpertSelectionStats,
}

/// Compute exact low-rank LoRA factors `(B, A)` and optional MPOA diagonal `row_norm_scale` for a
/// 2D residual-writing matrix `W` of shape `[out_dim, in_dim]` without mutating `W`.
pub fn compute_subspace_lora_factors_2d(
    w: &[f32],
    out_dim: usize,
    in_dim: usize,
    subspace: &ContrastiveSubspace,
    strength: f32,
    preserve_row_norms: bool,
) -> Result<DenseLoraFactors> {
    if w.len() != out_dim * in_dim {
        return Err(MathError::DimensionMismatch(format!(
            "matrix len {} != {out_dim}*{in_dim}",
            w.len()
        )));
    }
    if subspace.hidden_size != out_dim {
        return Err(MathError::DimensionMismatch(format!(
            "subspace hidden_size {} != matrix out_dim {out_dim}",
            subspace.hidden_size
        )));
    }
    let rank = subspace.basis.len();
    let mut b = vec![0.0f32; out_dim * rank];
    let mut a = vec![0.0f32; rank * in_dim];
    if strength.abs() <= 1e-9 || rank == 0 {
        let row_norm_scale = if preserve_row_norms {
            Some(vec![1.0f32; out_dim])
        } else {
            None
        };
        return Ok(DenseLoraFactors {
            out_dim,
            in_dim,
            rank,
            b,
            a,
            row_norm_scale,
        });
    }

    // 1. A[k, j] = (v_k^T W)_j in f64
    let mut coeffs = vec![vec![0.0f64; in_dim]; rank];
    for k in 0..rank {
        let v = &subspace.basis[k];
        let coeff_row = &mut coeffs[k];
        for i in 0..out_dim {
            let vi = v[i] as f64;
            if vi == 0.0 {
                continue;
            }
            let w_row = &w[i * in_dim..(i + 1) * in_dim];
            for j in 0..in_dim {
                coeff_row[j] += vi * (w_row[j] as f64);
            }
        }
        for j in 0..in_dim {
            a[k * in_dim + j] = coeff_row[j] as f32;
        }
    }

    // 2. B[i, k] = -(strength * snr_k) * v_k[i]
    let effective_weights: Vec<f64> = subspace
        .snr_weights
        .iter()
        .map(|&sw| (strength * sw) as f64)
        .collect();
    for i in 0..out_dim {
        for k in 0..rank {
            b[i * rank + k] = (-effective_weights[k] * (subspace.basis[k][i] as f64)) as f32;
        }
    }

    // 3. Optional exact MPOA row-norm restoration scale d_i = ||W_i|| / ||W'_i||
    let row_norm_scale = if preserve_row_norms {
        let scales: Vec<f32> = w
            .par_chunks_exact(in_dim)
            .enumerate()
            .map(|(i, row)| {
                let mut orig_sq = 0.0f64;
                let mut new_sq = 0.0f64;
                for j in 0..in_dim {
                    let orig = row[j] as f64;
                    orig_sq += orig * orig;
                    let mut delta = 0.0f64;
                    for k in 0..rank {
                        delta += effective_weights[k] * (subspace.basis[k][i] as f64) * coeffs[k][j];
                    }
                    let edited = orig - delta;
                    new_sq += edited * edited;
                }
                let orig_n = orig_sq.sqrt();
                let new_n = new_sq.sqrt();
                if orig_n > 1e-12 && new_n > 1e-12 {
                    (orig_n / new_n) as f32
                } else {
                    1.0f32
                }
            })
            .collect();
        Some(scales)
    } else {
        None
    };

    Ok(DenseLoraFactors {
        out_dim,
        in_dim,
        rank,
        b,
        a,
        row_norm_scale,
    })
}

/// Rank all `num_experts` routed experts by refusal-subspace energy fraction
/// `||Q W_e||_F^2 / ||W_e||_F^2` (identical to `orthogonalize_fused_experts_3d_selective`)
/// and return the exact shared-B sparse-expert LoRA factors + byte mask without mutating `W`.
pub fn compute_subspace_lora_factors_experts_3d(
    w: &[f32],
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
    subspace: &ContrastiveSubspace,
    strength: f32,
    top_k: Option<usize>,
) -> Result<RoutedExpertLoraFactors> {
    let expert_elems = out_dim * in_dim;
    if w.len() != num_experts * expert_elems {
        return Err(MathError::DimensionMismatch(format!(
            "3D experts tensor len {} != {num_experts}*{out_dim}*{in_dim}",
            w.len()
        )));
    }
    if subspace.hidden_size != out_dim {
        return Err(MathError::DimensionMismatch(format!(
            "subspace hidden_size {} != expert out_dim {out_dim}",
            subspace.hidden_size
        )));
    }
    let rank = subspace.basis.len();
    if strength.abs() <= 1e-9 || rank == 0 || num_experts == 0 {
        return Ok(RoutedExpertLoraFactors {
            num_experts,
            out_dim,
            in_dim,
            rank,
            b_shared: vec![0.0f32; out_dim * rank],
            expert_indices: Vec::new(),
            expert_mask: vec![0u8; num_experts],
            a_experts: Vec::new(),
            stats: ExpertSelectionStats {
                num_experts,
                edited_experts: 0,
                min_energy_ratio: 0.0,
                median_energy_ratio: 0.0,
                threshold_energy_ratio: 0.0,
                max_energy_ratio: 0.0,
            },
        });
    }

    // Pass 1: compute per-expert refusal energy ratio AND cache A_e = Q^T W_e in one parallel pass
    let per_expert: Vec<(f64, Vec<f32>)> = w
        .par_chunks_exact(expert_elems)
        .map(|expert_w| {
            let mut total_e = 0.0f64;
            for &x in expert_w {
                let xf = x as f64;
                total_e += xf * xf;
            }
            let mut a_e = vec![0.0f32; rank * in_dim];
            if total_e <= 1e-18 {
                return (0.0, a_e);
            }
            let mut proj_e = 0.0f64;
            for k in 0..rank {
                let v = &subspace.basis[k];
                let mut coeff = vec![0.0f64; in_dim];
                for i in 0..out_dim {
                    let vi = v[i] as f64;
                    if vi == 0.0 {
                        continue;
                    }
                    let row = &expert_w[i * in_dim..(i + 1) * in_dim];
                    for j in 0..in_dim {
                        coeff[j] += vi * (row[j] as f64);
                    }
                }
                for j in 0..in_dim {
                    let c = coeff[j];
                    proj_e += c * c;
                    a_e[k * in_dim + j] = c as f32;
                }
            }
            (proj_e / total_e, a_e)
        })
        .collect();

    let mut ranked: Vec<(usize, f64)> = per_expert
        .iter()
        .enumerate()
        .map(|(idx, (r, _))| (idx, *r))
        .collect();
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    let keep = match top_k {
        Some(k) => k.min(num_experts),
        None => num_experts,
    };
    let mut expert_mask = vec![0u8; num_experts];
    for &(idx, _) in ranked.iter().take(keep) {
        expert_mask[idx] = 1;
    }

    // Collect selected expert indices in ascending order + pack their A_e matrices
    let mut expert_indices = Vec::with_capacity(keep);
    let mut a_experts = Vec::with_capacity(keep * rank * in_dim);
    for (idx, (_, a_e)) in per_expert.into_iter().enumerate() {
        if expert_mask[idx] != 0 {
            expert_indices.push(idx as u32);
            a_experts.extend_from_slice(&a_e);
        }
    }

    let mut b_shared = vec![0.0f32; out_dim * rank];
    for i in 0..out_dim {
        for k in 0..rank {
            let eff = (strength * subspace.snr_weights[k]) as f64;
            b_shared[i * rank + k] = (-eff * (subspace.basis[k][i] as f64)) as f32;
        }
    }

    let min_ratio = ranked.last().map(|x| x.1).unwrap_or(0.0);
    let max_ratio = ranked.first().map(|x| x.1).unwrap_or(0.0);
    let median_ratio = ranked.get(num_experts / 2).map(|x| x.1).unwrap_or(0.0);
    let threshold_ratio = if keep > 0 {
        ranked[keep - 1].1
    } else {
        max_ratio
    };

    Ok(RoutedExpertLoraFactors {
        num_experts,
        out_dim,
        in_dim,
        rank,
        b_shared,
        expert_indices,
        expert_mask,
        a_experts,
        stats: ExpertSelectionStats {
            num_experts,
            edited_experts: keep,
            min_energy_ratio: min_ratio,
            median_energy_ratio: median_ratio,
            threshold_energy_ratio: threshold_ratio,
            max_energy_ratio: max_ratio,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subspace::dot;

    #[test]
    fn ortho_removes_refusal_component_and_mpoa_preserves_row_norms() {
        let out_dim = 4;
        let in_dim = 4;
        let mut w = vec![
            1.0, 2.0, 0.5, -1.0, // row 0
            -0.5, 1.5, 2.0, 0.5, // row 1
            0.2, -1.0, 0.8, 1.2, // row 2
            1.1, 0.3, -0.7, 0.9, // row 3
        ];
        let orig_norms: Vec<f32> = w
            .chunks_exact(in_dim)
            .map(|r| r.iter().map(|x| x * x).sum::<f32>().sqrt())
            .collect();

        let sub = ContrastiveSubspace {
            hidden_size: 4,
            basis: vec![vec![1.0, 0.0, 0.0, 0.0]],
            snr_weights: vec![1.0],
            raw_snr: vec![5.0],
            mean_cot_retention: 1.0,
        };

        // Without row norm preservation, row 0 should vanish completely.
        let mut w_plain = w.clone();
        orthogonalize_matrix_2d(&mut w_plain, out_dim, in_dim, &sub, 1.0, false).unwrap();
        assert!(w_plain[0..4].iter().all(|x| x.abs() < 1e-6));

        // With non-axis-aligned direction + MPOA, every row norm stays exact.
        let sub_diag = ContrastiveSubspace {
            hidden_size: 4,
            basis: vec![vec![0.5, 0.5, 0.5, 0.5]],
            snr_weights: vec![1.0],
            raw_snr: vec![5.0],
            mean_cot_retention: 1.0,
        };
        orthogonalize_matrix_2d(&mut w, out_dim, in_dim, &sub_diag, 1.0, true).unwrap();
        for (i, row) in w.chunks_exact(in_dim).enumerate() {
            let n = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((n - orig_norms[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn fused_3d_experts_orthogonalization_zeroes_projection_on_all_experts() {
        let mut experts = vec![1.0f32; 8 * 4 * 3];
        let sub = ContrastiveSubspace {
            hidden_size: 4,
            basis: vec![vec![0.5, 0.5, 0.5, 0.5]],
            snr_weights: vec![1.0],
            raw_snr: vec![3.0],
            mean_cot_retention: 1.0,
        };
        orthogonalize_fused_experts_3d(&mut experts, 8, 4, 3, &sub, 1.0, false).unwrap();
        for e in 0..8 {
            let slice = &experts[e * 12..(e + 1) * 12];
            for col in 0..3 {
                let col_vec = vec![
                    slice[col],
                    slice[3 + col],
                    slice[6 + col],
                    slice[9 + col],
                ];
                assert!(dot(&col_vec, &sub.basis[0]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn selective_3d_experts_edits_only_aligned_experts() {
        // Expert 0 aligns with basis [1, 0, 0, 0]; Expert 1 is strictly orthogonal [0, 1, 0, 0]
        let mut experts = vec![0.0f32; 2 * 4 * 2];
        // Expert 0: row 0 = [2.0, 3.0], row 1 = [0.1, 0.2]
        experts[0] = 2.0;
        experts[1] = 3.0;
        experts[2] = 0.1;
        experts[3] = 0.2;
        // Expert 1: row 1 = [4.0, 5.0]
        experts[8 + 2] = 4.0;
        experts[8 + 3] = 5.0;
        let expert1_before = experts[8..16].to_vec();

        let sub = ContrastiveSubspace {
            hidden_size: 4,
            basis: vec![vec![1.0, 0.0, 0.0, 0.0]],
            snr_weights: vec![1.0],
            raw_snr: vec![5.0],
            mean_cot_retention: 1.0,
        };
        let stats = orthogonalize_fused_experts_3d_selective(
            &mut experts,
            2,
            4,
            2,
            &sub,
            1.0,
            false,
            Some(1),
        )
        .unwrap();
        assert_eq!(stats.edited_experts, 1);
        assert!(stats.max_energy_ratio > 0.99);
        assert!(stats.min_energy_ratio < 1e-6);
        // Expert 0 row 0 zeroed
        assert!(experts[0].abs() < 1e-5 && experts[1].abs() < 1e-5);
        // Expert 1 bit-for-bit untouched
        assert_eq!(&experts[8..16], expert1_before.as_slice());
    }

    #[test]
    fn lexotomy_blocks_protected_tokens() {
        let mut head = vec![1.0f32; 6 * 4];
        let mut protected = HashSet::new();
        protected.insert(1);
        let rep = apply_guarded_lexotomy(
            &mut head,
            6,
            4,
            &[1, 3],
            &protected,
            0.5,
            Some((5, 1.03)),
        )
        .unwrap();
        assert_eq!(rep.scaled_token_ids, vec![3]);
        assert_eq!(rep.skipped_protected_ids, vec![1]);
        assert!((head[4] - 1.0).abs() < 1e-6); // token 1 untouched
        assert!((head[12] - 0.5).abs() < 1e-6); // token 3 scaled
        assert!((head[20] - 1.03).abs() < 1e-6); // token 5 nudged
    }

    #[test]
    fn subspace_hook_and_lora_match_orthogonalize_2d_exact() {
        let out_dim = 6;
        let in_dim = 5;
        let w_orig: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| ((i as f32) * 0.37 - 4.1).sin())
            .collect();
        // Two orthonormal basis vectors in R^6
        let v0 = vec![0.5f32, 0.5, 0.5, 0.5, 0.0, 0.0];
        let v1 = vec![0.5f32, -0.5, 0.5, -0.5, 0.0, 0.0];
        let sub = ContrastiveSubspace {
            hidden_size: out_dim,
            basis: vec![v0.clone(), v1.clone()],
            snr_weights: vec![1.0, 0.7],
            raw_snr: vec![4.0, 2.5],
            mean_cot_retention: 0.99,
        };
        let strength = 1.15f32;

        // Reference: direct weight surgery with MPOA preserve_row_norms = true
        let mut w_edited = w_orig.clone();
        orthogonalize_matrix_2d(&mut w_edited, out_dim, in_dim, &sub, strength, true).unwrap();

        // Runtime factors
        let factors =
            compute_subspace_lora_factors_2d(&w_orig, out_dim, in_dim, &sub, strength, true)
                .unwrap();
        let d = factors.row_norm_scale.as_ref().unwrap();

        // Arbitrary test input vector x in R^5
        let x = vec![1.2f32, -0.7, 0.4, 2.1, -1.5];

        // 1. Reference y_ref = W_edited * x
        let mut y_ref = vec![0.0f32; out_dim];
        for i in 0..out_dim {
            for j in 0..in_dim {
                y_ref[i] += w_edited[i * in_dim + j] * x[j];
            }
        }

        // Base output y_base = W_orig * x
        let mut y_base = vec![0.0f32; out_dim];
        for i in 0..out_dim {
            for j in 0..in_dim {
                y_base[i] += w_orig[i * in_dim + j] * x[j];
            }
        }

        // 2. Subspace Hook: y_hook = d * (y_base - sum_k (strength*snr_k) <v_k, y_base> v_k)
        let mut y_hook = y_base.clone();
        for k in 0..2 {
            let proj = dot(&sub.basis[k], &y_base);
            let w_k = strength * sub.snr_weights[k];
            for i in 0..out_dim {
                y_hook[i] -= w_k * proj * sub.basis[k][i];
            }
        }
        for i in 0..out_dim {
            y_hook[i] *= d[i];
        }

        // 3. LoRA path: y_lora = d * (y_base + B (A x))
        let mut ax = vec![0.0f32; factors.rank];
        for k in 0..factors.rank {
            for j in 0..in_dim {
                ax[k] += factors.a[k * in_dim + j] * x[j];
            }
        }
        let mut y_lora = y_base.clone();
        for i in 0..out_dim {
            for k in 0..factors.rank {
                y_lora[i] += factors.b[i * factors.rank + k] * ax[k];
            }
            y_lora[i] *= d[i];
        }

        for i in 0..out_dim {
            assert!(
                (y_hook[i] - y_ref[i]).abs() < 1e-5,
                "hook mismatch at {i}: {} vs {}",
                y_hook[i],
                y_ref[i]
            );
            assert!(
                (y_lora[i] - y_ref[i]).abs() < 1e-5,
                "lora mismatch at {i}: {} vs {}",
                y_lora[i],
                y_ref[i]
            );
        }
    }

    #[test]
    fn shared_b_moe_lora_matches_selective_3d_exact() {
        let num_experts = 4;
        let out_dim = 4;
        let in_dim = 3;
        let mut w_orig = vec![0.0f32; num_experts * out_dim * in_dim];
        // Give each expert distinct alignment with v0 = [1,0,0,0]
        for e in 0..num_experts {
            for i in 0..out_dim {
                for j in 0..in_dim {
                    let base = ((e * 13 + i * 7 + j * 3) as f32).cos();
                    // Boost row 0 for experts 1 and 3 so top_k=2 selects {1, 3}
                    let boost = if i == 0 && (e == 1 || e == 3) { 5.0 } else { 0.0 };
                    w_orig[e * out_dim * in_dim + i * in_dim + j] = base + boost;
                }
            }
        }
        let sub = ContrastiveSubspace {
            hidden_size: out_dim,
            basis: vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 0.0, 1.0, 0.0]],
            snr_weights: vec![1.0, 0.6],
            raw_snr: vec![5.0, 2.0],
            mean_cot_retention: 1.0,
        };
        let strength = 0.9f32;

        let mut w_edited = w_orig.clone();
        orthogonalize_fused_experts_3d_selective(
            &mut w_edited,
            num_experts,
            out_dim,
            in_dim,
            &sub,
            strength,
            false,
            Some(2),
        )
        .unwrap();

        let factors = compute_subspace_lora_factors_experts_3d(
            &w_orig,
            num_experts,
            out_dim,
            in_dim,
            &sub,
            strength,
            Some(2),
        )
        .unwrap();
        assert_eq!(factors.expert_indices, vec![1, 3]);
        assert_eq!(factors.expert_mask, vec![0, 1, 0, 1]);

        // Simulate routing to active experts [0, 1, 3] with gating weights g = [0.2, 0.5, 0.3]
        let active = [(0usize, 0.2f32, [1.0f32, -0.5, 0.8]), (1, 0.5, [-0.3, 1.4, 0.2]), (3, 0.3, [0.7, 0.9, -1.1])];
        let mut y_ref = vec![0.0f32; out_dim];
        let mut y_base = vec![0.0f32; out_dim];
        let mut z_sum = vec![0.0f32; factors.rank];
        for (e, g, x) in active {
            let off = e * out_dim * in_dim;
            for i in 0..out_dim {
                for j in 0..in_dim {
                    y_ref[i] += g * w_edited[off + i * in_dim + j] * x[j];
                    y_base[i] += g * w_orig[off + i * in_dim + j] * x[j];
                }
            }
            if let Ok(pos) = factors.expert_indices.binary_search(&(e as u32)) {
                let a_off = pos * factors.rank * in_dim;
                for k in 0..factors.rank {
                    let mut acc = 0.0f32;
                    for j in 0..in_dim {
                        acc += factors.a_experts[a_off + k * in_dim + j] * x[j];
                    }
                    z_sum[k] += g * acc;
                }
            }
        }
        let mut y_lora = y_base;
        for i in 0..out_dim {
            for k in 0..factors.rank {
                y_lora[i] += factors.b_shared[i * factors.rank + k] * z_sum[k];
            }
            assert!(
                (y_lora[i] - y_ref[i]).abs() < 1e-5,
                "moe lora mismatch at {i}: {} vs {}",
                y_lora[i],
                y_ref[i]
            );
        }
    }
}
