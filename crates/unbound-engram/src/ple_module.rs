//! Pure-Rust exact replica of Qwen4 Layer-1 PLE (`gate.cu` + `conv_kernel.cuh`) with
//! analytic backward pass and Stage-1 multi-prompt head-masked Adam solver.

use crate::error::{EngramError, Result};
use crate::spec::Stage1Config;
use crate::nf4::PLE_HEAD_DIM;
use half::bf16;
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use std::fs::File;
use std::path::Path;
use unbound_core::CheckpointIndex;

pub const HC_STREAMS: usize = 4;

/// Exact Layer-1 PLE gate + causal dilated-3 conv1d module loaded from a Qwen4 BF16 checkpoint.
#[derive(Debug, Clone)]
pub struct Qwen4PleModule {
    pub embed_dim: usize,  // 2048
    pub stream_dim: usize, // 2048
    pub hc_dim: usize,     // 8192 = 4 * stream_dim
    pub eps: f32,
    /// `[hc_dim, embed_dim]` row-major
    pub key_proj: Vec<f32>,
    /// `[stream_dim, embed_dim]` row-major
    pub value_proj: Vec<f32>,
    /// `1.0 + norm_key`, length `hc_dim`
    pub wk: Vec<f32>,
    /// `1.0 + norm_query`, length `hc_dim`
    pub wq: Vec<f32>,
    /// `1.0 + norm_conv`, length `hc_dim`
    pub wc: Vec<f32>,
    /// `[hc_dim, 4]` causal dilated-3 conv1d taps (shifts 9, 6, 3, 0)
    pub w_conv: Vec<f32>,
}

/// Saved forward intermediates for exact analytic backpropagation.
pub struct PleForwardCache {
    pub seq_len: usize,
    pub k: Vec<f32>,       // [T, hc_dim]
    pub v: Vec<f32>,       // [T, stream_dim]
    pub inv_k: Vec<f32>,   // [T, 4]
    pub c_s: Vec<f32>,     // [T, 4] = inv_q / sqrt(stream_dim)
    pub dot: Vec<f32>,     // [T, 4]
    pub score: Vec<f32>,   // [T, 4]
    pub gates: Vec<f32>,   // [T, 4]
    pub gated: Vec<f32>,   // [T, hc_dim]
    pub inv_u: Vec<f32>,   // [T, 4]
    pub rec: Vec<f32>,     // [T, hc_dim]
    pub conv: Vec<f32>,    // [T, hc_dim]
    pub delta_h: Vec<f32>, // [T, hc_dim]
}

impl Qwen4PleModule {
    /// Load the 6 tiny Layer-1 PLE tensors from a BF16 checkpoint directory.
    pub fn load_from_checkpoint(base_dir: &Path) -> Result<Self> {
        let idx = CheckpointIndex::load(base_dir)?;
        let load = |name: &str| -> Result<(Vec<usize>, Vec<f32>)> {
            let shard = idx.tensor_to_shard.get(name).ok_or_else(|| {
                EngramError::InvalidArtifact(format!(
                    "tensor '{name}' missing from checkpoint {}",
                    base_dir.display()
                ))
            })?;
            let shard_path = base_dir.join(shard);
            let file = File::open(&shard_path)?;
            let mmap = unsafe { Mmap::map(&file)? };
            let st = SafeTensors::deserialize(&mmap).map_err(|e| {
                EngramError::InvalidArtifact(format!("safetensors parse {}: {e}", shard_path.display()))
            })?;
            let tv = st.tensor(name).map_err(|e| {
                EngramError::InvalidArtifact(format!("tensor {name} missing in {shard}: {e}"))
            })?;
            let shape = tv.shape().to_vec();
            let raw = tv.data();
            let vals = match tv.dtype() {
                Dtype::BF16 => raw
                    .chunks_exact(2)
                    .map(|p| bf16::from_bits(u16::from_le_bytes([p[0], p[1]])).to_f32())
                    .collect(),
                Dtype::F32 => raw
                    .chunks_exact(4)
                    .map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]]))
                    .collect(),
                other => {
                    return Err(EngramError::InvalidArtifact(format!(
                        "unsupported dtype {other:?} for PLE tensor {name}"
                    )));
                }
            };
            Ok((shape, vals))
        };

        let (kp_shape, key_proj) = load("model.language_model.layers.1.ple.key_proj.weight")?;
        let (vp_shape, value_proj) = load("model.language_model.layers.1.ple.value_proj.weight")?;
        let (_, norm_key) = load("model.language_model.layers.1.ple.norm_key.weight")?;
        let (_, norm_query) = load("model.language_model.layers.1.ple.norm_query.weight")?;
        let (_, norm_conv) = load("model.language_model.layers.1.ple.norm_conv.weight")?;
        let (_, w_conv) = load("model.language_model.layers.1.ple.conv1d.weight")?;

        if kp_shape.len() != 2 || vp_shape.len() != 2 {
            return Err(EngramError::InvalidArtifact(
                "unexpected PLE key_proj/value_proj rank".into(),
            ));
        }
        let hc_dim = kp_shape[0];
        let embed_dim = kp_shape[1];
        let stream_dim = vp_shape[0];
        if hc_dim != HC_STREAMS * stream_dim || vp_shape[1] != embed_dim {
            return Err(EngramError::InvalidArtifact(format!(
                "inconsistent PLE dims: key_proj={kp_shape:?}, value_proj={vp_shape:?}"
            )));
        }

        let wk = norm_key.into_iter().map(|x| 1.0 + x).collect();
        let wq = norm_query.into_iter().map(|x| 1.0 + x).collect();
        let wc = norm_conv.into_iter().map(|x| 1.0 + x).collect();

        Ok(Self {
            embed_dim,
            stream_dim,
            hc_dim,
            eps: 1e-6,
            key_proj,
            value_proj,
            wk,
            wq,
            wc,
            w_conv,
        })
    }

    /// Forward pass over a sequence `e_seq: [T, embed_dim]` and `h_seq: [T, hc_dim]`.
    pub fn forward_sequence(&self, e_seq: &[f32], h_seq: &[f32], seq_len: usize) -> PleForwardCache {
        let e_dim = self.embed_dim;
        let d = self.stream_dim;
        let hc = self.hc_dim;
        debug_assert_eq!(e_seq.len(), seq_len * e_dim);
        debug_assert_eq!(h_seq.len(), seq_len * hc);

        let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
        let inv_d = 1.0f32 / (d as f32);

        let mut k = vec![0.0f32; seq_len * hc];
        let mut v = vec![0.0f32; seq_len * d];
        let mut inv_k = vec![0.0f32; seq_len * HC_STREAMS];
        let mut c_s = vec![0.0f32; seq_len * HC_STREAMS];
        let mut dot = vec![0.0f32; seq_len * HC_STREAMS];
        let mut score = vec![0.0f32; seq_len * HC_STREAMS];
        let mut gates = vec![0.0f32; seq_len * HC_STREAMS];
        let mut gated = vec![0.0f32; seq_len * hc];
        let mut inv_u = vec![0.0f32; seq_len * HC_STREAMS];
        let mut rec = vec![0.0f32; seq_len * hc];

        // Parallel per-token projection + gating + RMSNorm
        k.par_chunks_mut(hc)
            .zip(v.par_chunks_mut(d))
            .zip(gated.par_chunks_mut(hc))
            .zip(rec.par_chunks_mut(hc))
            .zip(inv_k.par_chunks_mut(HC_STREAMS))
            .zip(c_s.par_chunks_mut(HC_STREAMS))
            .zip(dot.par_chunks_mut(HC_STREAMS))
            .zip(score.par_chunks_mut(HC_STREAMS))
            .zip(gates.par_chunks_mut(HC_STREAMS))
            .zip(inv_u.par_chunks_mut(HC_STREAMS))
            .enumerate()
            .for_each(
                |(t, (((((((((kt, vt), gt), rt), ikt), cst), dott), sct), gatet), iut))| {
                    let et = &e_seq[t * e_dim..(t + 1) * e_dim];
                    let ht = &h_seq[t * hc..(t + 1) * hc];

                    // k = et @ key_proj^T
                    for i in 0..hc {
                        let row = &self.key_proj[i * e_dim..(i + 1) * e_dim];
                        let mut acc = 0.0f32;
                        for j in 0..e_dim {
                            acc += et[j] * row[j];
                        }
                        kt[i] = acc;
                    }
                    // v = et @ value_proj^T
                    for i in 0..d {
                        let row = &self.value_proj[i * e_dim..(i + 1) * e_dim];
                        let mut acc = 0.0f32;
                        for j in 0..e_dim {
                            acc += et[j] * row[j];
                        }
                        vt[i] = acc;
                    }

                    for s in 0..HC_STREAMS {
                        let off = s * d;
                        let ks = &kt[off..off + d];
                        let qs = &ht[off..off + d];
                        let wks = &self.wk[off..off + d];
                        let wqs = &self.wq[off..off + d];
                        let wcs = &self.wc[off..off + d];

                        let mut kk = 0.0f32;
                        let mut qq = 0.0f32;
                        let mut dt = 0.0f32;
                        for j in 0..d {
                            kk += ks[j] * ks[j];
                            qq += qs[j] * qs[j];
                            dt += (ks[j] * wks[j]) * (qs[j] * wqs[j]);
                        }
                        let ik = (kk * inv_d + self.eps).sqrt().recip();
                        let iq = (qq * inv_d + self.eps).sqrt().recip();
                        let cs = iq * inv_sqrt_d;
                        let sc = dt * ik * cs;
                        let z = if sc == 0.0 {
                            0.0
                        } else {
                            sc.signum() * sc.abs().max(1e-6).sqrt()
                        };
                        let g = 1.0 / (1.0 + (-z).exp());

                        ikt[s] = ik;
                        cst[s] = cs;
                        dott[s] = dt;
                        sct[s] = sc;
                        gatet[s] = g;

                        let mut uu = 0.0f32;
                        for j in 0..d {
                            let val = g * vt[j];
                            gt[off + j] = val;
                            uu += val * val;
                        }
                        let iu = (uu * inv_d + self.eps).sqrt().recip();
                        iut[s] = iu;
                        for j in 0..d {
                            rt[off + j] = gt[off + j] * iu * wcs[j];
                        }
                    }
                },
            );

        // Causal dilated-3 conv1d (taps 0..4 => shifts 9, 6, 3, 0) + SiLU
        let mut conv = vec![0.0f32; seq_len * hc];
        let mut delta_h = vec![0.0f32; seq_len * hc];
        for t in 0..seq_len {
            for tap in 0..4 {
                let shift = 9 - tap * 3;
                if t >= shift {
                    let src = &rec[(t - shift) * hc..(t - shift + 1) * hc];
                    let dst = &mut conv[t * hc..(t + 1) * hc];
                    for i in 0..hc {
                        dst[i] += src[i] * self.w_conv[i * 4 + tap];
                    }
                }
            }
            let gt = &gated[t * hc..(t + 1) * hc];
            let ct = &conv[t * hc..(t + 1) * hc];
            let dt = &mut delta_h[t * hc..(t + 1) * hc];
            for i in 0..hc {
                let x = ct[i];
                let sig = 1.0 / (1.0 + (-x).exp());
                dt[i] = gt[i] + x * sig;
            }
        }

        PleForwardCache {
            seq_len,
            k,
            v,
            inv_k,
            c_s,
            dot,
            score,
            gates,
            gated,
            inv_u,
            rec,
            conv,
            delta_h,
        }
    }

    /// Fast incremental forward pass: reuses precomputed `base` projections for all frozen tokens
    /// and ONLY recomputes `k/v/gate/rec` for `active_tokens` (parallelizing across all `hc_dim`
    /// output rows so every CPU core stays saturated even with 4-5 active entity slots!).
    pub fn forward_sequence_incremental(
        &self,
        base: &PleForwardCache,
        e_seq: &[f32],
        h_seq: &[f32],
        active_tokens: &[usize],
    ) -> PleForwardCache {
        let seq_len = base.seq_len;
        let e_dim = self.embed_dim;
        let d = self.stream_dim;
        let hc = self.hc_dim;
        let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
        let inv_d = 1.0f32 / (d as f32);

        let mut k = base.k.clone();
        let mut v = base.v.clone();
        let mut inv_k = base.inv_k.clone();
        let mut c_s = base.c_s.clone();
        let mut dot = base.dot.clone();
        let mut score = base.score.clone();
        let mut gates = base.gates.clone();
        let mut gated = base.gated.clone();
        let mut inv_u = base.inv_u.clone();
        let mut rec = base.rec.clone();

        for &t in active_tokens {
            let et = &e_seq[t * e_dim..(t + 1) * e_dim];
            let ht = &h_seq[t * hc..(t + 1) * hc];

            // Parallel GEMV across all hc=8192 rows of key_proj
            let kt = &mut k[t * hc..(t + 1) * hc];
            kt.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let row = &self.key_proj[i * e_dim..(i + 1) * e_dim];
                let mut acc = 0.0f32;
                for j in 0..e_dim {
                    acc += et[j] * row[j];
                }
                *dst = acc;
            });

            // Parallel GEMV across all d=2048 rows of value_proj
            let vt = &mut v[t * d..(t + 1) * d];
            vt.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let row = &self.value_proj[i * e_dim..(i + 1) * e_dim];
                let mut acc = 0.0f32;
                for j in 0..e_dim {
                    acc += et[j] * row[j];
                }
                *dst = acc;
            });

            let gt = &mut gated[t * hc..(t + 1) * hc];
            let rt = &mut rec[t * hc..(t + 1) * hc];
            for s in 0..HC_STREAMS {
                let off = s * d;
                let ks = &kt[off..off + d];
                let qs = &ht[off..off + d];
                let wks = &self.wk[off..off + d];
                let wqs = &self.wq[off..off + d];
                let wcs = &self.wc[off..off + d];

                let mut kk = 0.0f32;
                let mut qq = 0.0f32;
                let mut dt = 0.0f32;
                for j in 0..d {
                    kk += ks[j] * ks[j];
                    qq += qs[j] * qs[j];
                    dt += (ks[j] * wks[j]) * (qs[j] * wqs[j]);
                }
                let ik = (kk * inv_d + self.eps).sqrt().recip();
                let iq = (qq * inv_d + self.eps).sqrt().recip();
                let cs = iq * inv_sqrt_d;
                let sc = dt * ik * cs;
                let z = if sc == 0.0 {
                    0.0
                } else {
                    sc.signum() * sc.abs().max(1e-6).sqrt()
                };
                let g = 1.0 / (1.0 + (-z).exp());

                inv_k[t * HC_STREAMS + s] = ik;
                c_s[t * HC_STREAMS + s] = cs;
                dot[t * HC_STREAMS + s] = dt;
                score[t * HC_STREAMS + s] = sc;
                gates[t * HC_STREAMS + s] = g;

                let mut uu = 0.0f32;
                for j in 0..d {
                    let val = g * vt[j];
                    gt[off + j] = val;
                    uu += val * val;
                }
                let iu = (uu * inv_d + self.eps).sqrt().recip();
                inv_u[t * HC_STREAMS + s] = iu;
                for j in 0..d {
                    rt[off + j] = gt[off + j] * iu * wcs[j];
                }
            }
        }

        // Causal dilated-3 conv1d (taps 0..4 => shifts 9, 6, 3, 0) + SiLU
        let mut conv = vec![0.0f32; seq_len * hc];
        let mut delta_h = vec![0.0f32; seq_len * hc];
        for t in 0..seq_len {
            for tap in 0..4 {
                let shift = 9 - tap * 3;
                if t >= shift {
                    let src = &rec[(t - shift) * hc..(t - shift + 1) * hc];
                    let dst = &mut conv[t * hc..(t + 1) * hc];
                    for i in 0..hc {
                        dst[i] += src[i] * self.w_conv[i * 4 + tap];
                    }
                }
            }
            let gt = &gated[t * hc..(t + 1) * hc];
            let ct = &conv[t * hc..(t + 1) * hc];
            let dt = &mut delta_h[t * hc..(t + 1) * hc];
            for i in 0..hc {
                let x = ct[i];
                let sig = 1.0 / (1.0 + (-x).exp());
                dt[i] = gt[i] + x * sig;
            }
        }

        PleForwardCache {
            seq_len,
            k,
            v,
            inv_k,
            c_s,
            dot,
            score,
            gates,
            gated,
            inv_u,
            rec,
            conv,
            delta_h,
        }
    }

    /// Exact analytic backward pass: given `d_delta_h: [T, hc_dim]`, returns `d_e_seq: [T, embed_dim]`.
    /// Only computes `d_e_seq` for token indices where `active_token_mask[t]` is true (huge speedup when
    /// only 3-6 entity slots are trainable!).
    pub fn backward_sequence(
        &self,
        cache: &PleForwardCache,
        h_seq: &[f32],
        d_delta_h: &[f32],
        active_token_mask: &[bool],
    ) -> Vec<f32> {
        let t_len = cache.seq_len;
        let e_dim = self.embed_dim;
        let d = self.stream_dim;
        let hc = self.hc_dim;
        let inv_d = 1.0f32 / (d as f32);

        // 1. d_delta_h -> d_gated + d_conv
        let d_gated = d_delta_h;
        let mut d_conv = vec![0.0f32; t_len * hc];
        for i in 0..(t_len * hc) {
            let x = cache.conv[i];
            let sig = 1.0 / (1.0 + (-x).exp());
            let d_silu = sig * (1.0 + x * (1.0 - sig));
            d_conv[i] = d_delta_h[i] * d_silu;
        }

        // 2. d_conv -> d_rec (transpose of causal dilated-3 conv)
        let mut d_rec = vec![0.0f32; t_len * hc];
        for t in 0..t_len {
            let dc = &d_conv[t * hc..(t + 1) * hc];
            for tap in 0..4 {
                let shift = 9 - tap * 3;
                if t >= shift {
                    let dr = &mut d_rec[(t - shift) * hc..(t - shift + 1) * hc];
                    for i in 0..hc {
                        dr[i] += dc[i] * self.w_conv[i * 4 + tap];
                    }
                }
            }
        }

        // 3. Per-active-token RMSNorm + gate + key_proj/value_proj transpose
        let mut d_e_seq = vec![0.0f32; t_len * e_dim];
        d_e_seq
            .par_chunks_mut(e_dim)
            .enumerate()
            .for_each(|(t, de_t)| {
                if !active_token_mask[t] {
                    return;
                }
                let ht = &h_seq[t * hc..(t + 1) * hc];
                let kt = &cache.k[t * hc..(t + 1) * hc];
                let vt = &cache.v[t * d..(t + 1) * d];
                let gt = &cache.gated[t * hc..(t + 1) * hc];
                let drt = &d_rec[t * hc..(t + 1) * hc];
                let dgt_base = &d_gated[t * hc..(t + 1) * hc];

                let mut dv = vec![0.0f32; d];
                let mut dk = vec![0.0f32; hc];

                for s in 0..HC_STREAMS {
                    let off = s * d;
                    let iu = cache.inv_u[t * HC_STREAMS + s];
                    let iu3_over_d = iu * iu * iu * inv_d;

                    let mut dot_gy = 0.0f32;
                    for j in 0..d {
                        dot_gy += gt[off + j] * (drt[off + j] * self.wc[off + j]);
                    }

                    let g_val = cache.gates[t * HC_STREAMS + s];
                    let mut dg_s = 0.0f32;
                    for j in 0..d {
                        let y = drt[off + j] * self.wc[off + j];
                        let dg_tot = dgt_base[off + j] + iu * y - iu3_over_d * dot_gy * gt[off + j];
                        dv[j] += g_val * dg_tot;
                        dg_s += vt[j] * dg_tot;
                    }

                    let sc = cache.score[t * HC_STREAMS + s];
                    let dz = dg_s * g_val * (1.0 - g_val);
                    let dz_dscore = if sc.abs() > 1e-6 {
                        0.5 / sc.abs().sqrt()
                    } else {
                        0.0
                    };
                    let d_score = dz * dz_dscore;
                    let cs = cache.c_s[t * HC_STREAMS + s];
                    let ik = cache.inv_k[t * HC_STREAMS + s];
                    let ik3_over_d = ik * ik * ik * inv_d;
                    let dt = cache.dot[t * HC_STREAMS + s];
                    let scale = d_score * cs;

                    for j in 0..d {
                        let p = self.wk[off + j] * ht[off + j] * self.wq[off + j];
                        dk[off + j] = scale * (ik * p - ik3_over_d * dt * kt[off + j]);
                    }
                }

                // de_t = dk @ key_proj + dv @ value_proj
                for i in 0..hc {
                    let c = dk[i];
                    if c != 0.0 {
                        let row = &self.key_proj[i * e_dim..(i + 1) * e_dim];
                        for j in 0..e_dim {
                            de_t[j] += c * row[j];
                        }
                    }
                }
                for i in 0..d {
                    let c = dv[i];
                    if c != 0.0 {
                        let row = &self.value_proj[i * e_dim..(i + 1) * e_dim];
                        for j in 0..e_dim {
                            de_t[j] += c * row[j];
                        }
                    }
                }
            });

        d_e_seq
    }
}

/// Inputs for one entity's Stage-1 multi-prompt head-masked solve.
pub struct MultiPromptSolveInput<'a> {
    /// Per-context initial PLE embeddings `[T_c, embed_dim]`.
    pub e_seqs_init: &'a [Vec<f32>],
    /// Per-context Layer-1 hidden states `[T_c, hc_dim]`.
    pub h_seqs: &'a [Vec<f32>],
    /// Per-context sequence lengths `T_c`.
    pub seq_lens: &'a [usize],
    /// Per-context entity span token indices (same span length across contexts).
    pub entity_spans: &'a [Vec<usize>],
    /// Relative offsets within each entity span to optimize (must be `>= 1`; punctuation already filtered).
    pub slot_rel_offsets: &'a [usize],
    /// Target post-PLE residual vectors `[hc_dim]` for each slot.
    pub facet_post_vecs: &'a [Vec<f32>],
    /// Blend weights `beta` per slot.
    pub betas: &'a [f32],
}

#[derive(Debug, Clone)]
pub struct MultiPromptSolveResult {
    /// Best learned `[embed_dim]` PLE embedding per slot.
    pub slot_embeds: Vec<Vec<f32>>,
    /// Number of writable heads per slot (`8` for `rel_off == 1`, `16` for `rel_off >= 2`).
    pub writable_heads: Vec<usize>,
    pub cos_before: Vec<f32>,
    pub cos_after: Vec<f32>,
    pub slot_norms: Vec<f32>,
    pub best_mse: f32,
}

/// Pure-Rust port of Exp 4's multi-prompt, head-masked Layer-1 Adam solver.
pub fn solve_ple_multiprompt(
    ple: &Qwen4PleModule,
    input: &MultiPromptSolveInput<'_>,
    cfg: &Stage1Config,
) -> Result<MultiPromptSolveResult> {
    let num_ctx = input.e_seqs_init.len();
    let num_slots = input.slot_rel_offsets.len();
    if num_ctx == 0 || num_slots == 0 {
        return Err(EngramError::InvalidSpec(
            "solve_ple_multiprompt requires >= 1 context and >= 1 slot".into(),
        ));
    }

    let e_dim = ple.embed_dim;
    let hc = ple.hc_dim;

    // Precompute base forward caches & original post-PLE targets per context & slot
    let mut base_caches: Vec<PleForwardCache> = Vec::with_capacity(num_ctx);
    let mut targets_per_ctx: Vec<Vec<Vec<f32>>> = Vec::with_capacity(num_ctx);
    let mut cos_before_acc = vec![0.0f32; num_slots];

    for c in 0..num_ctx {
        let fwd = ple.forward_sequence(&input.e_seqs_init[c], &input.h_seqs[c], input.seq_lens[c]);
        let mut ctx_targets = Vec::with_capacity(num_slots);
        for (s_idx, &rel_off) in input.slot_rel_offsets.iter().enumerate() {
            let p = input.entity_spans[c][rel_off];
            let beta = input.betas[s_idx];
            let fv = &input.facet_post_vecs[s_idx];
            let mut orig_post = vec![0.0f32; hc];
            let mut target = vec![0.0f32; hc];
            for i in 0..hc {
                let op = input.h_seqs[c][p * hc + i] + fwd.delta_h[p * hc + i];
                orig_post[i] = op;
                target[i] = (1.0 - beta) * op + beta * fv[i];
            }
            cos_before_acc[s_idx] += cosine_sim(&orig_post, fv) / (num_ctx as f32);
            ctx_targets.push(target);
        }
        targets_per_ctx.push(ctx_targets);
        base_caches.push(fwd);
    }

    // Head-masked trainable variables (rel_off == 1 => bigram heads 0..8 only; >= 2 => all 16 heads)
    let mut writable_heads = Vec::with_capacity(num_slots);
    let mut writable_dims = Vec::with_capacity(num_slots);
    let mut vars: Vec<Vec<f32>> = Vec::with_capacity(num_slots);
    for &rel_off in input.slot_rel_offsets {
        let wh = if rel_off == 1 { 8 } else { 16 };
        let wd = (wh * PLE_HEAD_DIM).min(e_dim);
        writable_heads.push(wh);
        writable_dims.push(wd);
        let p0 = input.entity_spans[0][rel_off];
        vars.push(input.e_seqs_init[0][p0 * e_dim..(p0 + 1) * e_dim].to_vec());
    }

    // Active token masks & index lists per context
    let mut active_masks: Vec<Vec<bool>> = Vec::with_capacity(num_ctx);
    let mut active_indices: Vec<Vec<usize>> = Vec::with_capacity(num_ctx);
    for c in 0..num_ctx {
        let mut mask = vec![false; input.seq_lens[c]];
        let mut idxs = Vec::with_capacity(num_slots);
        for &rel_off in input.slot_rel_offsets {
            let p = input.entity_spans[c][rel_off];
            if !mask[p] {
                mask[p] = true;
                idxs.push(p);
            }
        }
        active_masks.push(mask);
        active_indices.push(idxs);
    }

    // Adam state
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let adam_eps = 1e-8f32;
    let mut m_state: Vec<Vec<f32>> = vec![vec![0.0f32; e_dim]; num_slots];
    let mut v_state: Vec<Vec<f32>> = vec![vec![0.0f32; e_dim]; num_slots];

    let mut best_mse = f32::INFINITY;
    let mut best_vars = vars.clone();
    let denom = (num_ctx * num_slots * hc) as f32;

    for step in 1..=cfg.steps {
        let mut grads: Vec<Vec<f32>> = vec![vec![0.0f32; e_dim]; num_slots];
        let mut total_sq_err = 0.0f32;

        for c in 0..num_ctx {
            let mut e_full = input.e_seqs_init[c].clone();
            for (s_idx, &rel_off) in input.slot_rel_offsets.iter().enumerate() {
                let p = input.entity_spans[c][rel_off];
                let wd = writable_dims[s_idx];
                e_full[p * e_dim..p * e_dim + wd].copy_from_slice(&vars[s_idx][..wd]);
            }

            let fwd = ple.forward_sequence_incremental(
                &base_caches[c],
                &e_full,
                &input.h_seqs[c],
                &active_indices[c],
            );
            let mut d_delta_h = vec![0.0f32; input.seq_lens[c] * hc];

            for (s_idx, &rel_off) in input.slot_rel_offsets.iter().enumerate() {
                let p = input.entity_spans[c][rel_off];
                let tgt = &targets_per_ctx[c][s_idx];
                let h_off = p * hc;
                for i in 0..hc {
                    let diff = (input.h_seqs[c][h_off + i] + fwd.delta_h[h_off + i]) - tgt[i];
                    total_sq_err += diff * diff;
                    d_delta_h[h_off + i] += 2.0 * diff / denom;
                }
            }

            let d_e = ple.backward_sequence(&fwd, &input.h_seqs[c], &d_delta_h, &active_masks[c]);
            for (s_idx, &rel_off) in input.slot_rel_offsets.iter().enumerate() {
                let p = input.entity_spans[c][rel_off];
                let wd = writable_dims[s_idx];
                for j in 0..wd {
                    grads[s_idx][j] += d_e[p * e_dim + j];
                }
            }
        }

        let mse = total_sq_err / denom;
        if mse < best_mse {
            best_mse = mse;
            best_vars = vars.clone();
        }

        // L2 + soft norm ceiling penalty + Adam step
        let b1_corr = 1.0 - beta1.powi(step as i32);
        let b2_corr = 1.0 - beta2.powi(step as i32);
        let inv_slots = 1.0 / (num_slots as f32);

        for s_idx in 0..num_slots {
            let wd = writable_dims[s_idx];
            let norm_sq: f32 = vars[s_idx][..wd].iter().map(|x| x * x).sum();
            let norm = norm_sq.sqrt();
            let norm_grad_scale = if norm > cfg.max_norm && norm > 1e-8 {
                2.0 * 0.05 * inv_slots * (norm - cfg.max_norm) / norm
            } else {
                0.0
            };
            let l2_scale = 2.0 * cfg.l2_reg * inv_slots;

            for j in 0..wd {
                let g = grads[s_idx][j] + (l2_scale + norm_grad_scale) * vars[s_idx][j];
                m_state[s_idx][j] = beta1 * m_state[s_idx][j] + (1.0 - beta1) * g;
                v_state[s_idx][j] = beta2 * v_state[s_idx][j] + (1.0 - beta2) * g * g;
                let m_hat = m_state[s_idx][j] / b1_corr;
                let v_hat = v_state[s_idx][j] / b2_corr;
                vars[s_idx][j] -= cfg.lr * m_hat / (v_hat.sqrt() + adam_eps);
            }
        }
    }

    // Measure achieved post-PLE cosine across contexts
    let mut cos_after = vec![0.0f32; num_slots];
    for c in 0..num_ctx {
        let mut e_full = input.e_seqs_init[c].clone();
        for (s_idx, &rel_off) in input.slot_rel_offsets.iter().enumerate() {
            let p = input.entity_spans[c][rel_off];
            let wd = writable_dims[s_idx];
            e_full[p * e_dim..p * e_dim + wd].copy_from_slice(&best_vars[s_idx][..wd]);
        }
        let fwd = ple.forward_sequence(&e_full, &input.h_seqs[c], input.seq_lens[c]);
        for (s_idx, &rel_off) in input.slot_rel_offsets.iter().enumerate() {
            let p = input.entity_spans[c][rel_off];
            let mut post = vec![0.0f32; hc];
            for i in 0..hc {
                post[i] = input.h_seqs[c][p * hc + i] + fwd.delta_h[p * hc + i];
            }
            cos_after[s_idx] += cosine_sim(&post, &input.facet_post_vecs[s_idx]) / (num_ctx as f32);
        }
    }

    let slot_norms: Vec<f32> = best_vars
        .iter()
        .zip(&writable_dims)
        .map(|(v, &wd)| v[..wd].iter().map(|x| x * x).sum::<f32>().sqrt())
        .collect();

    Ok(MultiPromptSolveResult {
        slot_embeds: best_vars,
        writable_heads,
        cos_before: cos_before_acc,
        cos_after,
        slot_norms,
        best_mse,
    })
}

pub fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn tiny_ple_module(seed: u64) -> Qwen4PleModule {
        let mut rng = StdRng::seed_from_u64(seed);
        let embed_dim = 16;
        let stream_dim = 8;
        let hc_dim = HC_STREAMS * stream_dim;
        let key_proj: Vec<f32> = (0..hc_dim * embed_dim)
            .map(|_| rng.random_range(-0.3..0.3))
            .collect();
        let value_proj: Vec<f32> = (0..stream_dim * embed_dim)
            .map(|_| rng.random_range(-0.3..0.3))
            .collect();
        let wk: Vec<f32> = (0..hc_dim).map(|_| 1.0 + rng.random_range(-0.2..0.2)).collect();
        let wq: Vec<f32> = (0..hc_dim).map(|_| 1.0 + rng.random_range(-0.2..0.2)).collect();
        let wc: Vec<f32> = (0..hc_dim).map(|_| 1.0 + rng.random_range(-0.2..0.2)).collect();
        let w_conv: Vec<f32> = (0..hc_dim * 4)
            .map(|_| rng.random_range(-0.25..0.25))
            .collect();
        Qwen4PleModule {
            embed_dim,
            stream_dim,
            hc_dim,
            eps: 1e-6,
            key_proj,
            value_proj,
            wk,
            wq,
            wc,
            w_conv,
        }
    }

    #[test]
    fn analytic_backward_matches_finite_differences() {
        let ple = tiny_ple_module(42);
        let mut rng = StdRng::seed_from_u64(99);
        let seq_len = 12; // > 9 so all 4 dilated-3 conv taps (0,3,6,9) fire!
        let e_seq: Vec<f32> = (0..seq_len * ple.embed_dim)
            .map(|_| rng.random_range(-0.8..0.8))
            .collect();
        let h_seq: Vec<f32> = (0..seq_len * ple.hc_dim)
            .map(|_| rng.random_range(-0.8..0.8))
            .collect();
        let weights: Vec<f32> = (0..seq_len * ple.hc_dim)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();

        let fwd = ple.forward_sequence(&e_seq, &h_seq, seq_len);
        let active = vec![true; seq_len];
        let analytic = ple.backward_sequence(&fwd, &h_seq, &weights, &active);

        let eps = 5e-4f32;
        let mut max_abs_err = 0.0f32;
        let mut num_vec = Vec::new();
        let mut ana_vec = Vec::new();
        for t in [0usize, 2, 5, 11] {
            // Skip tokens where any stream's |score| is near the non-smooth sqrt(|score|) kink at 0
            let near_kink = (0..HC_STREAMS).any(|s| fwd.score[t * HC_STREAMS + s].abs() < 0.02);
            if near_kink {
                continue;
            }
            for j in 0..ple.embed_dim {
                let idx = t * ple.embed_dim + j;
                let mut e_plus = e_seq.clone();
                let mut e_minus = e_seq.clone();
                e_plus[idx] += eps;
                e_minus[idx] -= eps;
                let fp = ple.forward_sequence(&e_plus, &h_seq, seq_len);
                let fm = ple.forward_sequence(&e_minus, &h_seq, seq_len);
                let lp: f64 = fp
                    .delta_h
                    .iter()
                    .zip(&weights)
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                let lm: f64 = fm
                    .delta_h
                    .iter()
                    .zip(&weights)
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                let num = ((lp - lm) / (2.0 * eps as f64)) as f32;
                let ana = analytic[idx];
                max_abs_err = max_abs_err.max((num - ana).abs());
                num_vec.push(num);
                ana_vec.push(ana);
            }
        }
        let cos = cosine_sim(&num_vec, &ana_vec);
        assert!(num_vec.len() >= 32, "expected >= 32 checked coords, got {}", num_vec.len());
        assert!(
            cos > 0.9999 && max_abs_err < 2e-3,
            "PLE analytic backward failed gradcheck: cos={cos:.6}, max_abs_err={max_abs_err:.6}"
        );
    }
}
