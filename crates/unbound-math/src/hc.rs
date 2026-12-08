use crate::error::{MathError, Result};
use unbound_core::{CheckpointIndex, HyperConnectionRole};

/// Exact Qwen4 multi-stream Hyper-Connection mixer weights matching NInfer's
/// `ops/gated_residual/{kernel/norm.cuh, mix/bf16/kernel/{output,up_gemv_mix}.cuh}`.
#[derive(Debug, Clone)]
pub struct HyperConnectionWeights {
    pub streams: usize,
    pub hidden: usize,
    pub rank: usize,
    pub eps: f32,
    /// Offset RMSNorm weights `[streams * hidden]` (effective gain is `1.0 + w`).
    pub hc_norm: Vec<f32>,
    /// Low-rank down projection `[rank, streams * hidden]`.
    pub down: Vec<f32>,
    /// Low-rank up projection `[streams * hidden, rank]`.
    pub up: Vec<f32>,
}

impl HyperConnectionWeights {
    /// Reconstruct the exact `hidden`-dim mixed residual stream (`mlp_hyper_connection[0]` or
    /// `attn_hyper_connection[0]`) from a flattened `streams * hidden` residual vector.
    ///
    /// Exact math verified against NInfer `norm.cuh` + `output.cuh` + `up_gemv_mix.cuh`:
    /// 1. Per-stream offset RMSNorm: `z_{s,d} = x_{s,d} * rsqrt(mean(x_s^2) + eps) * (1 + w_{s,d})`
    /// 2. Down projection with `/streams` scaling and SiLU: `a = (W_down @ z) / S`, `u = a * sigmoid(a)`
    /// 3. Up projection + sigmoid gate + stream mean: `y_d = (1/S) * sum_s sigmoid((W_up @ u)_{s,d}) * z_{s,d}`
    pub fn mix_streams(&self, x_streams: &[f32]) -> Result<Vec<f32>> {
        let total = self.streams * self.hidden;
        if x_streams.len() != total {
            return Err(MathError::DimensionMismatch(format!(
                "expected {total} elements ({}x{}), got {}",
                self.streams,
                self.hidden,
                x_streams.len()
            )));
        }
        if self.hc_norm.len() != total
            || self.down.len() != self.rank * total
            || self.up.len() != total * self.rank
        {
            return Err(MathError::DimensionMismatch(
                "hyper-connection weight shapes do not match streams/hidden/rank".into(),
            ));
        }

        // 1. Per-stream offset RMSNorm (`1 + w`)
        let mut z = vec![0.0f32; total];
        for s in 0..self.streams {
            let base = s * self.hidden;
            let mut sq_sum = 0.0f64;
            for d in 0..self.hidden {
                let v = x_streams[base + d] as f64;
                sq_sum += v * v;
            }
            let inv = (sq_sum / (self.hidden as f64) + (self.eps as f64)).sqrt().recip() as f32;
            for d in 0..self.hidden {
                z[base + d] = x_streams[base + d] * inv * (1.0 + self.hc_norm[base + d]);
            }
        }

        // 2. Low-rank down projection: a_r = (W_down[r] . z) / streams; u_r = silu(a_r)
        let inv_s = 1.0f32 / (self.streams as f32);
        let mut u = vec![0.0f32; self.rank];
        for r in 0..self.rank {
            let row = &self.down[r * total..(r + 1) * total];
            let mut dot = 0.0f64;
            for i in 0..total {
                dot += (row[i] as f64) * (z[i] as f64);
            }
            let a = (dot as f32) * inv_s;
            u[r] = a * sigmoid(a);
        }

        // 3. Up projection + sigmoid gate + stream mean
        let mut y = vec![0.0f32; self.hidden];
        for s in 0..self.streams {
            for d in 0..self.hidden {
                let idx = s * self.hidden + d;
                let row = &self.up[idx * self.rank..(idx + 1) * self.rank];
                let mut dot = 0.0f64;
                for r in 0..self.rank {
                    dot += (row[r] as f64) * (u[r] as f64);
                }
                let gate = sigmoid(dot as f32);
                y[d] += gate * z[idx];
            }
        }
        for v in &mut y {
            *v *= inv_s;
        }
        Ok(y)
    }

    /// Batch-mix a slice of flattened 4-stream vectors into `hidden`-dim mixed vectors.
    pub fn mix_batch(&self, batch: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        batch.iter().map(|x| self.mix_streams(x)).collect()
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Load a layer's exact `attn_hyper_connection`, `mlp_hyper_connection`, or `hyper_connection_mixer`
/// weights directly from a BF16 checkpoint directory.
pub fn load_layer_hc_weights(
    idx: &CheckpointIndex,
    role: HyperConnectionRole,
    layer: Option<usize>,
) -> Result<HyperConnectionWeights> {
    let prefix = match role {
        HyperConnectionRole::AttnHyperConnection => {
            let l = layer.ok_or_else(|| {
                MathError::DimensionMismatch("layer index required for attn_hyper_connection".into())
            })?;
            format!("model.language_model.layers.{l}.attn_hyper_connection")
        }
        HyperConnectionRole::MlpHyperConnection => {
            let l = layer.ok_or_else(|| {
                MathError::DimensionMismatch("layer index required for mlp_hyper_connection".into())
            })?;
            format!("model.language_model.layers.{l}.mlp_hyper_connection")
        }
        HyperConnectionRole::FinalMixer => {
            "model.language_model.hyper_connection_mixer".to_string()
        }
    };

    let (hc_norm, norm_shape) = idx.load_tensor_f32(&format!("{prefix}.hc_norm.weight"))?;
    let (down, down_shape) =
        idx.load_tensor_f32(&format!("{prefix}.input_mix_weight_down.weight"))?;
    let (up, up_shape) = idx.load_tensor_f32(&format!("{prefix}.input_mix_weight_up.weight"))?;

    let streams = idx.config.hc_count.max(1);
    let hidden = idx.config.hidden_size;
    let total = streams * hidden;
    if norm_shape != [total] {
        return Err(MathError::DimensionMismatch(format!(
            "hc_norm shape {norm_shape:?} != [{total}]"
        )));
    }
    if down_shape.len() != 2 || down_shape[1] != total {
        return Err(MathError::DimensionMismatch(format!(
            "input_mix_weight_down shape {down_shape:?} invalid for total={total}"
        )));
    }
    let rank = down_shape[0];
    if up_shape != [total, rank] {
        return Err(MathError::DimensionMismatch(format!(
            "input_mix_weight_up shape {up_shape:?} != [{total}, {rank}]"
        )));
    }

    Ok(HyperConnectionWeights {
        streams,
        hidden,
        rank,
        eps: idx.config.rms_norm_eps,
        hc_norm,
        down,
        up,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_weights_reduce_to_half_rms_mean() {
        // When hc_norm=0, down=0, up=0:
        // z_s = rmsnorm(x_s), a=0, u=0, sigmoid(0)=0.5, y = 0.5 * mean_s(rmsnorm(x_s))
        let hc = HyperConnectionWeights {
            streams: 4,
            hidden: 4,
            rank: 2,
            eps: 1e-6,
            hc_norm: vec![0.0; 16],
            down: vec![0.0; 2 * 16],
            up: vec![0.0; 16 * 2],
        };
        let x = vec![
            1.0, 1.0, 1.0, 1.0, // rms = 1 => z = [1,1,1,1]
            2.0, 2.0, 2.0, 2.0, // rms = 2 => z = [1,1,1,1]
            3.0, 3.0, 3.0, 3.0, // rms = 3 => z = [1,1,1,1]
            4.0, 4.0, 4.0, 4.0, // rms = 4 => z = [1,1,1,1]
        ];
        let y = hc.mix_streams(&x).unwrap();
        assert_eq!(y.len(), 4);
        for v in y {
            assert!((v - 0.5).abs() < 1e-4, "expected 0.5, got {v}");
        }
    }
}
