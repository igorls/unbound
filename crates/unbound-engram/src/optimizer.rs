//! Stage-2 End-to-End `L39` Zeroth-Order `MeZO`/`SPSA` Optimizer for sparse Layer-1 PLE rows.
//!
//! Optimizes sparse 128-dim PLE rows directly against Qwen4's exact `L39` multi-token conditional
//! cross-entropy loss (`POST /v1/score`), with quantization-aware NF4 evaluation (`encode_nf4_row`)
//! and `< 0.5 ms` in-VRAM hot-patching (`POST /v1/overlays/patch-ple`).

use crate::error::{EngramError, Result};
use crate::nf4::{PLE_HEAD_DIM, PLE_ROW_BYTES, encode_nf4_row};
use crate::spec::{QaPair, Stage2Config};
use async_trait::async_trait;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;
use std::time::Instant;
use unbound_ninfer::{HttpNinferClient, TextScoreQuestion, UnboundRuntime};

/// A single sparse Layer-1 PLE row under Stage-2 optimization.
#[derive(Debug, Clone)]
pub struct TrainablePleRow {
    pub global_row: u64,
    pub shard_id: u32,
    pub divisor: f32,
    pub init_vec: [f32; PLE_HEAD_DIM],
    pub current_vec: [f32; PLE_HEAD_DIM],
    pub orig_raw: [u8; PLE_ROW_BYTES],
}

/// Breakdown of one Stage-2 objective evaluation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LossBreakdown {
    pub total_loss: f32,
    pub qa_nll: f32,
    pub distractor_margin_loss: f32,
    pub control_drift: f32,
}

/// Pluggable backend for hot-patching sparse Layer-1 PLE rows during Stage-2 optimization.
#[async_trait]
pub trait PlePatchBackend: Send + Sync {
    async fn apply_rows(&self, rows: &[(u64, [u8; PLE_ROW_BYTES])]) -> Result<()>;
    async fn revert_all(&self) -> Result<()>;
}

/// Pluggable `L39` objective evaluator (backed by NInfer `POST /v1/score` in production).
#[async_trait]
pub trait LossObjective: Send + Sync {
    async fn evaluate(&self) -> Result<LossBreakdown>;
}

/// Live NInfer backend using `POST /v1/overlays/patch-ple` (`< 0.5 ms` in-VRAM scatter).
pub struct NinferLivePatchBackend<'a> {
    client: &'a HttpNinferClient,
    overlay_id: String,
}

impl<'a> NinferLivePatchBackend<'a> {
    pub fn new(client: &'a HttpNinferClient, overlay_id: impl Into<String>) -> Self {
        Self {
            client,
            overlay_id: overlay_id.into(),
        }
    }
}

#[async_trait]
impl<'a> PlePatchBackend for NinferLivePatchBackend<'a> {
    async fn apply_rows(&self, rows: &[(u64, [u8; PLE_ROW_BYTES])]) -> Result<()> {
        let resp = self
            .client
            .patch_ple_overlay(&self.overlay_id, "apply", true, rows)
            .await?;
        if !resp.ok {
            return Err(EngramError::Optimization(
                "POST /v1/overlays/patch-ple returned ok=false on apply".into(),
            ));
        }
        Ok(())
    }

    async fn revert_all(&self) -> Result<()> {
        let resp = self
            .client
            .patch_ple_overlay(&self.overlay_id, "revert", true, &[])
            .await?;
        if !resp.ok {
            return Err(EngramError::Optimization(
                "POST /v1/overlays/patch-ple returned ok=false on revert".into(),
            ));
        }
        Ok(())
    }
}

/// Live NInfer `POST /v1/score` multi-token conditional NLL + distractor margin + control anchor.
pub struct NinferScoreObjective<'a> {
    client: &'a HttpNinferClient,
    system_prompt: String,
    qa_pairs: Vec<QaPair>,
    controls: Vec<QaPair>,
    control_baseline_nll: Vec<f32>,
    control_weight: f32,
}

impl<'a> NinferScoreObjective<'a> {
    /// Capture baseline control NLLs before any PLE rows are patched.
    pub async fn initialize(
        client: &'a HttpNinferClient,
        system_prompt: &str,
        qa_pairs: Vec<QaPair>,
        controls: Vec<QaPair>,
        control_weight: f32,
    ) -> Result<Self> {
        let mut control_baseline_nll = Vec::with_capacity(controls.len());
        if !controls.is_empty() {
            let qs: Vec<TextScoreQuestion> = controls
                .iter()
                .enumerate()
                .map(|(i, c)| TextScoreQuestion {
                    id: format!("ctrl-{i}"),
                    content: c.q.clone(),
                    candidates: vec![c.a.clone()],
                })
                .collect();
            let res = client.score_text_candidates(Some(system_prompt), &qs).await?;
            for r in res {
                let nll = r
                    .candidates
                    .first()
                    .map(|c| -c.raw_logprob / (c.token_count.max(1) as f32))
                    .unwrap_or(10.0);
                control_baseline_nll.push(nll);
            }
        }

        Ok(Self {
            client,
            system_prompt: system_prompt.to_string(),
            qa_pairs,
            controls,
            control_baseline_nll,
            control_weight,
        })
    }
}

#[async_trait]
impl<'a> LossObjective for NinferScoreObjective<'a> {
    async fn evaluate(&self) -> Result<LossBreakdown> {
        let mut questions = Vec::with_capacity(self.qa_pairs.len() + self.controls.len());
        for (i, qa) in self.qa_pairs.iter().enumerate() {
            let mut cands = Vec::with_capacity(1 + qa.distractors.len());
            cands.push(qa.a.clone());
            cands.extend(qa.distractors.iter().cloned());
            questions.push(TextScoreQuestion {
                id: format!("qa-{i}"),
                content: qa.q.clone(),
                candidates: cands,
            });
        }
        for (i, ctrl) in self.controls.iter().enumerate() {
            questions.push(TextScoreQuestion {
                id: format!("ctrl-{i}"),
                content: ctrl.q.clone(),
                candidates: vec![ctrl.a.clone()],
            });
        }

        let results = self
            .client
            .score_text_candidates(Some(&self.system_prompt), &questions)
            .await?;

        let mut qa_nll_sum = 0.0f32;
        let mut qa_weight_sum = 0.0f32;
        let mut margin_sum = 0.0f32;
        let mut margin_count = 0usize;

        for (i, qa) in self.qa_pairs.iter().enumerate() {
            let r = &results[i];
            if let Some(err) = &r.error {
                return Err(EngramError::Optimization(format!(
                    "/v1/score error on {}: {err}",
                    r.id
                )));
            }
            let target = r.candidates.first().ok_or_else(|| {
                EngramError::Optimization(format!("missing target candidate score on {}", r.id))
            })?;
            let nll = -target.raw_logprob / (target.token_count.max(1) as f32);
            qa_nll_sum += qa.weight * nll;
            qa_weight_sum += qa.weight;

            // Optional margin hinge loss against distractors: encourage target_nll + 1.0 < distractor_nll
            for dist in r.candidates.iter().skip(1) {
                let d_nll = -dist.raw_logprob / (dist.token_count.max(1) as f32);
                let violation = (nll - d_nll + 1.0).max(0.0);
                margin_sum += qa.weight * violation;
                margin_count += 1;
            }
        }

        let qa_nll = if qa_weight_sum > 0.0 {
            qa_nll_sum / qa_weight_sum
        } else {
            0.0
        };
        let distractor_margin_loss = if margin_count > 0 {
            margin_sum / (margin_count as f32)
        } else {
            0.0
        };

        let mut ctrl_drift = 0.0f32;
        if !self.controls.is_empty() {
            let mut sum = 0.0f32;
            for (j, &base_nll) in self.control_baseline_nll.iter().enumerate() {
                let r = &results[self.qa_pairs.len() + j];
                if let Some(c) = r.candidates.first() {
                    let cur_nll = -c.raw_logprob / (c.token_count.max(1) as f32);
                    sum += (cur_nll - base_nll).abs();
                }
            }
            ctrl_drift = sum / (self.controls.len() as f32);
        }

        let total_loss = qa_nll + 0.5 * distractor_margin_loss + self.control_weight * ctrl_drift;
        Ok(LossBreakdown {
            total_loss,
            qa_nll,
            distractor_margin_loss,
            control_drift: ctrl_drift,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stage2Report {
    pub steps_run: usize,
    pub num_rows: usize,
    pub initial_loss: LossBreakdown,
    pub best_loss: LossBreakdown,
    pub best_step: usize,
    pub elapsed_secs: f64,
    pub history_checkpoints: Vec<(usize, f32)>,
}

/// Run Stage-2 end-to-end `L39` `MeZO`/`SPSA` optimization over `rows` in place.
/// Always reverts `backend` before returning (even on error) so live VRAM stays clean.
pub async fn optimize_ple_mezo_spsa(
    rows: &mut [TrainablePleRow],
    cfg: &Stage2Config,
    backend: &dyn PlePatchBackend,
    objective: &dyn LossObjective,
) -> Result<Stage2Report> {
    if rows.is_empty() {
        return Err(EngramError::InvalidSpec(
            "Stage 2 MeZO/SPSA requires >= 1 trainable PLE row".into(),
        ));
    }

    let t0 = Instant::now();
    let res = run_mezo_loop(rows, cfg, backend, objective, t0).await;
    // Guaranteed revert of scratch patch in VRAM!
    let revert_res = backend.revert_all().await;
    match (res, revert_res) {
        (Ok(report), Ok(())) => Ok(report),
        (Err(e), _) => Err(e),
        (Ok(_), Err(re)) => Err(re),
    }
}

async fn run_mezo_loop(
    rows: &mut [TrainablePleRow],
    cfg: &Stage2Config,
    backend: &dyn PlePatchBackend,
    objective: &dyn LossObjective,
    t0: Instant,
) -> Result<Stage2Report> {
    let n_rows = rows.len();
    let total_params = n_rows * PLE_HEAD_DIM;

    // Evaluate initial (Stage-1 warm-start) state
    let init_encoded = encode_all_rows(rows, None, 0.0);
    backend.apply_rows(&init_encoded).await?;
    let initial_loss = objective.evaluate().await?;

    let mut best_loss = initial_loss;
    let mut best_step = 0usize;
    let mut best_vecs: Vec<[f32; PLE_HEAD_DIM]> = rows.iter().map(|r| r.current_vec).collect();
    let mut velocity = vec![0.0f32; total_params];
    let mut grad_acc = vec![0.0f32; total_params];
    let mut z = vec![0.0f32; total_params];
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);

    let mut history_checkpoints = vec![(0usize, initial_loss.total_loss)];
    let eval_interval = (cfg.steps / 10).clamp(5, 25);
    let n_dirs = cfg.num_directions.max(1);

    for step in 1..=cfg.steps {
        grad_acc.fill(0.0);
        for _ in 0..n_dirs {
            // Rademacher simultaneous perturbation z in {-1, +1}^d
            for zi in &mut z {
                *zi = if rng.random::<bool>() { 1.0 } else { -1.0 };
            }

            // L(theta + eps * z)
            let plus_rows = encode_all_rows(rows, Some(&z), cfg.eps);
            backend.apply_rows(&plus_rows).await?;
            let loss_plus = objective.evaluate().await?;

            // L(theta - eps * z)
            let minus_rows = encode_all_rows(rows, Some(&z), -cfg.eps);
            backend.apply_rows(&minus_rows).await?;
            let loss_minus = objective.evaluate().await?;

            // Track if either perturbed point beat our best (free opportunistic check!)
            if loss_plus.total_loss < best_loss.total_loss {
                best_loss = loss_plus;
                best_step = step;
                best_vecs = apply_perturb_copy(rows, &z, cfg.eps, cfg.max_row_norm);
            }
            if loss_minus.total_loss < best_loss.total_loss {
                best_loss = loss_minus;
                best_step = step;
                best_vecs = apply_perturb_copy(rows, &z, -cfg.eps, cfg.max_row_norm);
            }

            // Two-point SPSA / MeZO directional derivative (clipped for stability)
            let raw_dir = (loss_plus.total_loss - loss_minus.total_loss) / (2.0 * cfg.eps);
            let dir = raw_dir.clamp(-cfg.grad_clip, cfg.grad_clip) / (n_dirs as f32);
            for (ga, &zi) in grad_acc.iter_mut().zip(&z) {
                *ga += dir * zi;
            }
        }

        // Cosine learning-rate schedule
        let frac = (step as f32) / (cfg.steps.max(1) as f32);
        let lr = cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + (PI * frac).cos());
        let mom = cfg.momentum.clamp(0.0, 0.95);

        for (r_idx, row) in rows.iter_mut().enumerate() {
            let base = r_idx * PLE_HEAD_DIM;
            let mut norm_sq = 0.0f32;
            for j in 0..PLE_HEAD_DIM {
                let g = grad_acc[base + j]
                    + 2.0 * cfg.l2_anchor * (row.current_vec[j] - row.init_vec[j]);
                velocity[base + j] = mom * velocity[base + j] + (1.0 - mom) * g;
                row.current_vec[j] -= lr * velocity[base + j];
                norm_sq += row.current_vec[j] * row.current_vec[j];
            }
            let norm = norm_sq.sqrt();
            if norm > cfg.max_row_norm && norm > 1e-8 {
                let s = cfg.max_row_norm / norm;
                for v in &mut row.current_vec {
                    *v *= s;
                }
            }
        }

        if step % eval_interval == 0 || step == cfg.steps {
            let clean_rows = encode_all_rows(rows, None, 0.0);
            backend.apply_rows(&clean_rows).await?;
            let cur_loss = objective.evaluate().await?;
            history_checkpoints.push((step, cur_loss.total_loss));
            if cur_loss.total_loss < best_loss.total_loss {
                best_loss = cur_loss;
                best_step = step;
                best_vecs = rows.iter().map(|r| r.current_vec).collect();
            }
            tracing::info!(
                "Stage2 MeZO step {}/{}: loss={:.4} (qa_nll={:.4}, ctrl_drift={:.4}, best={:.4} @ {})",
                step,
                cfg.steps,
                cur_loss.total_loss,
                cur_loss.qa_nll,
                cur_loss.control_drift,
                best_loss.total_loss,
                best_step
            );
        }
    }

    // Restore best checkpoint into `rows`
    for (row, best) in rows.iter_mut().zip(best_vecs.into_iter()) {
        row.current_vec = best;
    }

    Ok(Stage2Report {
        steps_run: cfg.steps,
        num_rows: n_rows,
        initial_loss,
        best_loss,
        best_step,
        elapsed_secs: t0.elapsed().as_secs_f64(),
        history_checkpoints,
    })
}

fn encode_all_rows(
    rows: &[TrainablePleRow],
    z: Option<&[f32]>,
    delta: f32,
) -> Vec<(u64, [u8; PLE_ROW_BYTES])> {
    let mut out = Vec::with_capacity(rows.len());
    let mut tmp = [0.0f32; PLE_HEAD_DIM];
    for (r_idx, row) in rows.iter().enumerate() {
        if let Some(zv) = z {
            let base = r_idx * PLE_HEAD_DIM;
            for j in 0..PLE_HEAD_DIM {
                tmp[j] = row.current_vec[j] + delta * zv[base + j];
            }
            out.push((row.global_row, encode_nf4_row(&tmp, row.divisor)));
        } else {
            out.push((row.global_row, encode_nf4_row(&row.current_vec, row.divisor)));
        }
    }
    out
}

fn apply_perturb_copy(
    rows: &[TrainablePleRow],
    z: &[f32],
    delta: f32,
    max_row_norm: f32,
) -> Vec<[f32; PLE_HEAD_DIM]> {
    let mut out = Vec::with_capacity(rows.len());
    for (r_idx, row) in rows.iter().enumerate() {
        let base = r_idx * PLE_HEAD_DIM;
        let mut v = [0.0f32; PLE_HEAD_DIM];
        let mut norm_sq = 0.0f32;
        for j in 0..PLE_HEAD_DIM {
            v[j] = row.current_vec[j] + delta * z[base + j];
            norm_sq += v[j] * v[j];
        }
        let norm = norm_sq.sqrt();
        if norm > max_row_norm && norm > 1e-8 {
            let s = max_row_norm / norm;
            for x in &mut v {
                *x *= s;
            }
        }
        out.push(v);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nf4::Nf4ShardLut;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    struct MockSystem {
        lut: Nf4ShardLut,
        target: [f32; PLE_HEAD_DIM],
        live_rows: Mutex<HashMap<u64, [u8; PLE_ROW_BYTES]>>,
        reverted: Mutex<bool>,
    }

    #[async_trait]
    impl PlePatchBackend for Arc<MockSystem> {
        async fn apply_rows(&self, rows: &[(u64, [u8; PLE_ROW_BYTES])]) -> Result<()> {
            let mut m = self.live_rows.lock().unwrap();
            for &(gr, raw) in rows {
                m.insert(gr, raw);
            }
            Ok(())
        }

        async fn revert_all(&self) -> Result<()> {
            self.live_rows.lock().unwrap().clear();
            *self.reverted.lock().unwrap() = true;
            Ok(())
        }
    }

    #[async_trait]
    impl LossObjective for Arc<MockSystem> {
        async fn evaluate(&self) -> Result<LossBreakdown> {
            let m = self.live_rows.lock().unwrap();
            let raw = m.get(&42).expect("row 42 must be patched");
            let dec = self.lut.decode_row(raw);
            let mse: f32 = dec
                .iter()
                .zip(&self.target)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / (PLE_HEAD_DIM as f32);
            Ok(LossBreakdown {
                total_loss: mse,
                qa_nll: mse,
                distractor_margin_loss: 0.0,
                control_drift: 0.0,
            })
        }
    }

    #[tokio::test]
    async fn mezo_spsa_converges_through_nf4_quantization_and_reverts() {
        let divisor = 4.0f32;
        let mut target = [0.0f32; PLE_HEAD_DIM];
        for i in 0..PLE_HEAD_DIM {
            target[i] = ((i as f32) * 0.23).sin() * 0.8;
        }
        let sys = Arc::new(MockSystem {
            lut: Nf4ShardLut::new(divisor),
            target,
            live_rows: Mutex::new(HashMap::new()),
            reverted: Mutex::new(false),
        });

        let init = [0.0f32; PLE_HEAD_DIM];
        let mut rows = vec![TrainablePleRow {
            global_row: 42,
            shard_id: 104,
            divisor,
            init_vec: init,
            current_vec: init,
            orig_raw: encode_nf4_row(&init, divisor),
        }];

        let cfg = Stage2Config {
            enabled: true,
            steps: 250,
            eps: 0.08,
            lr: 1.2,
            min_lr: 0.05,
            grad_clip: 5.0,
            control_weight: 1.0,
            l2_anchor: 0.0,
            max_row_norm: 24.0,
            seed: 7,
            quant_aware_nf4: true,
            momentum: 0.3,
            num_directions: 4,
        };

        let report = optimize_ple_mezo_spsa(&mut rows, &cfg, &sys, &sys)
            .await
            .unwrap();

        assert!(*sys.reverted.lock().unwrap(), "VRAM scratch patch must be reverted");
        assert!(
            report.best_loss.total_loss < report.initial_loss.total_loss * 0.25,
            "expected >75% loss reduction through NF4 quantization, got init={:.4} -> best={:.4}",
            report.initial_loss.total_loss,
            report.best_loss.total_loss
        );
    }
}
