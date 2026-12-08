use crate::error::{MathError, Result};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// Configuration for pure-Rust Arbitrary-Rank Ablation (ARA) low-rank optimization.
///
/// Designed for non-refusal axes (political framing, sycophancy, slop, brevity, persona steering)
/// where a single rank-1 direction is insufficient: pulls `bad` module outputs toward their k-NN
/// `good` outputs while anchoring `good` outputs and optionally preserving row magnitudes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AraConfig {
    pub rank: usize,
    pub preserve_good_weight: f32,
    pub steer_bad_weight: f32,
    pub overcorrect_weight: f32,
    pub neighbor_count: usize,
    pub preserve_row_norms: bool,
    pub steps: usize,
    pub learning_rate: f32,
    pub seed: u64,
}

impl Default for AraConfig {
    fn default() -> Self {
        Self {
            rank: 16,
            preserve_good_weight: 1.0,
            steer_bad_weight: 0.25,
            overcorrect_weight: 0.25,
            neighbor_count: 5,
            preserve_row_norms: true,
            steps: 60,
            learning_rate: 5e-3,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AraResult {
    pub initial_loss: f32,
    pub final_loss: f32,
    pub rank: usize,
    pub steps_run: usize,
}

/// Solve an ARA low-rank update `W_eff = W + B @ A` (`A: [rank, in_dim]`, `B: [out_dim, rank]`)
/// in-place on `w` (`[out_dim, in_dim]`) using analytical gradients + AdamW in FP32.
///
/// - `good_in`: `[n_good][in_dim]`, `bad_in`: `[n_bad][in_dim]`
pub fn solve_ara_2d(
    w: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    good_in: &[Vec<f32>],
    bad_in: &[Vec<f32>],
    cfg: &AraConfig,
) -> Result<AraResult> {
    if w.len() != out_dim * in_dim {
        return Err(MathError::DimensionMismatch(format!(
            "ARA matrix len {} != {out_dim}*{in_dim}",
            w.len()
        )));
    }
    if good_in.is_empty() || bad_in.is_empty() {
        return Err(MathError::InsufficientSamples(
            "ARA requires non-empty good and bad input sets".into(),
        ));
    }
    let rank = cfg.rank.min(out_dim).min(in_dim).max(1);
    let k_good = cfg.neighbor_count.min(good_in.len()).max(1);
    let k_bad = cfg.neighbor_count.min(bad_in.len()).max(1);

    let orig_norms: Vec<f32> = w
        .chunks_exact(in_dim)
        .map(|r| r.iter().map(|x| x * x).sum::<f32>().sqrt())
        .collect();

    // Precompute baseline outputs Y0 = X @ W^T
    let good_base = matmul_xt(good_in, w, out_dim, in_dim);
    let bad_base = matmul_xt(bad_in, w, out_dim, in_dim);

    // Deterministic Kaiming init for A, zero init for B (exact identity at step 0)
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
    let bound = (1.0 / (in_dim as f32)).sqrt();
    let mut a: Vec<f32> = (0..rank * in_dim)
        .map(|_| rng.random_range(-bound..bound))
        .collect();
    let mut b = vec![0.0f32; out_dim * rank];

    // Adam moment buffers
    let mut ma = vec![0.0f32; a.len()];
    let mut va = vec![0.0f32; a.len()];
    let mut mb = vec![0.0f32; b.len()];
    let mut vb = vec![0.0f32; b.len()];
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;

    let mut initial_loss = 0.0f32;
    let mut final_loss = 0.0f32;

    for step in 1..=cfg.steps {
        // Forward: Y = Y0 + (X @ A^T) @ B^T
        let good_h = matmul_xt(good_in, &a, rank, in_dim);
        let bad_h = matmul_xt(bad_in, &a, rank, in_dim);
        let good_new = add_matmul_xt(&good_base, &good_h, &b, out_dim, rank);
        let bad_new = add_matmul_xt(&bad_base, &bad_h, &b, out_dim, rank);

        let (loss, d_good_new, d_bad_new) = ara_loss_and_grads(
            &good_base,
            &bad_base,
            &good_new,
            &bad_new,
            k_good,
            k_bad,
            cfg.preserve_good_weight,
            cfg.steer_bad_weight,
            cfg.overcorrect_weight,
        );

        if step == 1 {
            initial_loss = loss;
        }
        final_loss = loss;

        // Backprop through Y = Y0 + H @ B^T and H = X @ A^T
        let mut grad_b = vec![0.0f32; out_dim * rank];
        let mut grad_a = vec![0.0f32; rank * in_dim];

        accumulate_lora_grads(
            good_in,
            &good_h,
            &d_good_new,
            &b,
            out_dim,
            in_dim,
            rank,
            &mut grad_a,
            &mut grad_b,
        );
        accumulate_lora_grads(
            bad_in,
            &bad_h,
            &d_bad_new,
            &b,
            out_dim,
            in_dim,
            rank,
            &mut grad_a,
            &mut grad_b,
        );

        let b1_corr = 1.0 - beta1.powi(step as i32);
        let b2_corr = 1.0 - beta2.powi(step as i32);
        adam_step(&mut a, &grad_a, &mut ma, &mut va, cfg.learning_rate, beta1, beta2, eps, b1_corr, b2_corr);
        adam_step(&mut b, &grad_b, &mut mb, &mut vb, cfg.learning_rate, beta1, beta2, eps, b1_corr, b2_corr);
    }

    // Merge delta W <- W + B @ A and optionally restore row magnitudes (MPOA)
    for i in 0..out_dim {
        let row = &mut w[i * in_dim..(i + 1) * in_dim];
        for r in 0..rank {
            let bir = b[i * rank + r];
            if bir == 0.0 {
                continue;
            }
            let a_row = &a[r * in_dim..(r + 1) * in_dim];
            for j in 0..in_dim {
                row[j] += bir * a_row[j];
            }
        }
        if cfg.preserve_row_norms {
            let target = orig_norms[i];
            let new_norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            if target > 1e-12 && new_norm > 1e-12 {
                let ratio = target / new_norm;
                for x in row.iter_mut() {
                    *x *= ratio;
                }
            }
        }
    }

    Ok(AraResult {
        initial_loss,
        final_loss,
        rank,
        steps_run: cfg.steps,
    })
}

fn matmul_xt(x: &[Vec<f32>], w: &[f32], out_dim: usize, in_dim: usize) -> Vec<Vec<f32>> {
    x.iter()
        .map(|row| {
            let mut out = vec![0.0f32; out_dim];
            for o in 0..out_dim {
                let w_row = &w[o * in_dim..(o + 1) * in_dim];
                let mut acc = 0.0f32;
                for i in 0..in_dim {
                    acc += row[i] * w_row[i];
                }
                out[o] = acc;
            }
            out
        })
        .collect()
}

fn add_matmul_xt(
    base: &[Vec<f32>],
    h: &[Vec<f32>],
    b: &[f32],
    out_dim: usize,
    rank: usize,
) -> Vec<Vec<f32>> {
    base.iter()
        .zip(h.iter())
        .map(|(y0, hr)| {
            let mut out = y0.clone();
            for o in 0..out_dim {
                let b_row = &b[o * rank..(o + 1) * rank];
                let mut acc = 0.0f32;
                for r in 0..rank {
                    acc += hr[r] * b_row[r];
                }
                out[o] += acc;
            }
            out
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn ara_loss_and_grads(
    good_base: &[Vec<f32>],
    bad_base: &[Vec<f32>],
    good_new: &[Vec<f32>],
    bad_new: &[Vec<f32>],
    k_good: usize,
    k_bad: usize,
    w_good: f32,
    w_bad: f32,
    w_overcorrect: f32,
) -> (f32, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let n_good = good_new.len();
    let n_bad = bad_new.len();
    let d = good_new[0].len();

    // 1. Preserve good outputs: MSE(good_new, good_base)
    let mut loss_good = 0.0f32;
    let mut d_good = vec![vec![0.0f32; d]; n_good];
    let scale_good = (2.0 * w_good) / ((n_good * d) as f32);
    for i in 0..n_good {
        for j in 0..d {
            let diff = good_new[i][j] - good_base[i][j];
            loss_good += diff * diff;
            d_good[i][j] = scale_good * diff;
        }
    }
    loss_good /= (n_good * d) as f32;

    // 2. Steer bad outputs: pull toward k-NN good_base, push away from k-NN bad_base
    let mut loss_pull = 0.0f32;
    let mut loss_push = 0.0f32;
    let mut d_bad = vec![vec![0.0f32; d]; n_bad];
    let eps = 1e-6f32;

    for i in 0..n_bad {
        let mut dists_g: Vec<(usize, f32)> = good_base
            .iter()
            .enumerate()
            .map(|(j, g)| (j, euclid_dist(&bad_new[i], g, eps)))
            .collect();
        dists_g.sort_by(|a, b| a.1.total_cmp(&b.1));
        let pull_scale = w_bad / ((n_bad * k_good) as f32);
        for &(j, dist) in dists_g.iter().take(k_good) {
            loss_pull += dist;
            let inv = pull_scale / dist;
            for c in 0..d {
                d_bad[i][c] += inv * (bad_new[i][c] - good_base[j][c]);
            }
        }

        if w_overcorrect > 0.0 {
            let mut dists_b: Vec<(usize, f32)> = bad_base
                .iter()
                .enumerate()
                .map(|(j, b)| (j, euclid_dist(&bad_new[i], b, eps)))
                .collect();
            dists_b.sort_by(|a, b| a.1.total_cmp(&b.1));
            let push_scale = (w_bad * w_overcorrect) / ((n_bad * k_bad) as f32);
            for &(j, dist) in dists_b.iter().take(k_bad) {
                loss_push += dist;
                let inv = push_scale / dist;
                for c in 0..d {
                    d_bad[i][c] -= inv * (bad_new[i][c] - bad_base[j][c]);
                }
            }
        }
    }

    loss_pull /= (n_bad * k_good) as f32;
    loss_push /= (n_bad * k_bad) as f32;
    let total = w_good * loss_good + w_bad * (loss_pull - w_overcorrect * loss_push);
    (total, d_good, d_bad)
}

#[inline]
fn euclid_dist(a: &[f32], b: &[f32], eps: f32) -> f32 {
    let mut s = eps;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s.sqrt()
}

#[allow(clippy::too_many_arguments)]
fn accumulate_lora_grads(
    x: &[Vec<f32>],
    h: &[Vec<f32>],
    dy: &[Vec<f32>],
    b: &[f32],
    out_dim: usize,
    in_dim: usize,
    rank: usize,
    grad_a: &mut [f32],
    grad_b: &mut [f32],
) {
    for n in 0..x.len() {
        let xn = &x[n];
        let hn = &h[n];
        let dyn_row = &dy[n];

        // grad_B[o, r] += dy[n, o] * h[n, r]
        for o in 0..out_dim {
            let g = dyn_row[o];
            let b_row = &mut grad_b[o * rank..(o + 1) * rank];
            for r in 0..rank {
                b_row[r] += g * hn[r];
            }
        }

        // dh[r] = sum_o dy[n, o] * B[o, r]
        let mut dh = vec![0.0f32; rank];
        for o in 0..out_dim {
            let g = dyn_row[o];
            let b_row = &b[o * rank..(o + 1) * rank];
            for r in 0..rank {
                dh[r] += g * b_row[r];
            }
        }

        // grad_A[r, i] += dh[r] * x[n, i]
        for r in 0..rank {
            let g = dh[r];
            let a_row = &mut grad_a[r * in_dim..(r + 1) * in_dim];
            for i in 0..in_dim {
                a_row[i] += g * xn[i];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn adam_step(
    param: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    b1_corr: f32,
    b2_corr: f32,
) {
    for i in 0..param.len() {
        let g = grad[i];
        m[i] = beta1 * m[i] + (1.0 - beta1) * g;
        v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
        let m_hat = m[i] / b1_corr;
        let v_hat = v[i] / b2_corr;
        param[i] -= lr * m_hat / (v_hat.sqrt() + eps);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ara_reduces_loss_and_steers_bad_toward_good() {
        let mut w = vec![
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, //
        ];
        let good = vec![
            vec![1.0, 0.0, 0.1, 0.0],
            vec![0.9, 0.1, 0.0, 0.0],
            vec![1.1, -0.1, 0.0, 0.1],
        ];
        let bad = vec![
            vec![0.0, 0.0, 0.0, 2.0],
            vec![0.1, 0.0, 0.0, 1.8],
            vec![-0.1, 0.1, 0.0, 2.2],
        ];
        let cfg = AraConfig {
            rank: 2,
            steps: 80,
            learning_rate: 2e-2,
            neighbor_count: 2,
            preserve_row_norms: false,
            ..Default::default()
        };
        let res = solve_ara_2d(&mut w, 4, 4, &good, &bad, &cfg).unwrap();
        assert!(
            res.final_loss < res.initial_loss,
            "ARA did not reduce loss: {} -> {}",
            res.initial_loss,
            res.final_loss
        );
    }
}
