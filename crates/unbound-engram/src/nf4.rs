//! Bit-exact NInfer `nf4_g16_e4m3fn` codec matching `NInfer/src/core/nf4.{h,cpp}`.
//!
//! Each Qwen4 Layer-1 PLE row is 128 floats stored in 72 bytes:
//! - Bytes `0..64`: 8 groups × 8 bytes, each byte packing two 4-bit NF4 codes (low nibble = even index, high nibble = odd index).
//! - Bytes `64..72`: 8 unsigned E4M3FN positive scale bytes (`0..126`), divided by the shard's `f32` divisor.

use half::bf16;

pub const PLE_HEAD_DIM: usize = 128;
pub const PLE_ROW_BYTES: usize = 72;
pub const PLE_GROUPS: usize = 8;
pub const PLE_GROUP_SIZE: usize = 16;

/// Exact `kNf4CodebookWords` from `NInfer/src/core/nf4.h`.
const NF4_CODEBOOK_U32: [u32; 16] = [
    0xBF800000, 0xBF3239B1, 0xBF066B30, 0xBECA32A0,
    0xBE91A24D, 0xBE3D353F, 0xBDBA7871, 0x00000000,
    0x3DA2FAFF, 0x3E24CAE3, 0x3E7C04DD, 0x3EAD033A,
    0x3EE1A4B8, 0x3F1007AB, 0x3F3913B3, 0x3F800000,
];

#[inline]
pub fn nf4_codebook() -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for (i, &w) in NF4_CODEBOOK_U32.iter().enumerate() {
        out[i] = f32::from_bits(w);
    }
    out
}

/// Exact positive E4M3FN scale table for `s in 0..127` matching `NInfer/src/core/nf4.cpp`.
pub fn e4m3fn_positive_table() -> [f64; 127] {
    let mut vals = [0.0f64; 127];
    for s in 0..127usize {
        let exp = s >> 3;
        let sig = if exp != 0 { 8 + (s & 7) } else { s & 7 } as f64;
        let e = if exp != 0 { (exp as i32) - 10 } else { -9 };
        vals[s] = sig * 2.0f64.powi(e);
    }
    vals
}

/// Precomputed `[127][16]` BF16-rounded decode lookup table for a single shard divisor.
#[derive(Debug, Clone)]
pub struct Nf4ShardLut {
    pub divisor: f32,
    lut: [[f32; 16]; 127],
}

impl Nf4ShardLut {
    pub fn new(divisor: f32) -> Self {
        let cb = nf4_codebook();
        let scales = e4m3fn_positive_table();
        let div = divisor as f64;
        let mut lut = [[0.0f32; 16]; 127];
        for s in 0..127 {
            for c in 0..16 {
                let raw = (scales[s] * (cb[c] as f64) / div) as f32;
                // Round-to-nearest-even to BF16 then widen back to f32 (matches GPU decode LUT)
                lut[s][c] = bf16::from_f32(raw).to_f32();
            }
        }
        Self { divisor, lut }
    }

    /// Decode a 72-byte `nf4_g16_e4m3fn` row into 128 f32 values.
    pub fn decode_row(&self, raw72: &[u8; PLE_ROW_BYTES]) -> [f32; PLE_HEAD_DIM] {
        let mut out = [0.0f32; PLE_HEAD_DIM];
        for g in 0..PLE_GROUPS {
            let s = (raw72[64 + g] as usize).min(126);
            let row_lut = &self.lut[s];
            for p in 0..8 {
                let b = raw72[g * 8 + p];
                out[g * 16 + 2 * p] = row_lut[(b & 0x0F) as usize];
                out[g * 16 + 2 * p + 1] = row_lut[(b >> 4) as usize];
            }
        }
        out
    }
}

/// Encode a 128-dim float32 vector into NInfer's exact 72-byte `nf4_g16_e4m3fn` row
/// using local MSE-optimal E4M3FN scale search per 16-element group.
pub fn encode_nf4_row(vec128: &[f32], divisor: f32) -> [u8; PLE_ROW_BYTES] {
    assert_eq!(vec128.len(), PLE_HEAD_DIM, "expected 128-dim PLE row");
    let cb = nf4_codebook();
    let scales = e4m3fn_positive_table();
    let div = divisor as f64;
    let mut out = [0u8; PLE_ROW_BYTES];

    for g in 0..PLE_GROUPS {
        let grp = &vec128[g * PLE_GROUP_SIZE..(g + 1) * PLE_GROUP_SIZE];
        let mut maxabs = 0.0f32;
        for &v in grp {
            let a = v.abs();
            if a > maxabs {
                maxabs = a;
            }
        }

        let s_idx: usize = if maxabs == 0.0 {
            0
        } else {
            let target_s = (maxabs as f64) * div;
            // Smallest index in 1..=126 whose scale >= target_s
            let pos = scales[1..].partition_point(|&v| v < target_s) + 1;
            let idx = pos.min(126);

            let cands = [idx.saturating_sub(1).max(1), idx, (idx + 1).min(126)];
            let mut best_idx = idx;
            let mut best_err = f64::INFINITY;
            for &cand in &cands {
                let eff = (scales[cand] / div) as f32;
                let mut err = 0.0f64;
                for &v in grp {
                    let q = nearest_code(&cb, v, eff);
                    let d = (v - cb[q] * eff) as f64;
                    err += d * d;
                }
                if err < best_err {
                    best_err = err;
                    best_idx = cand;
                }
            }
            best_idx
        };

        out[64 + g] = s_idx as u8;
        let mut q = [7u8; PLE_GROUP_SIZE];
        if s_idx != 0 {
            let eff = (scales[s_idx] / div) as f32;
            for (i, &v) in grp.iter().enumerate() {
                q[i] = nearest_code(&cb, v, eff) as u8;
            }
        }
        for p in 0..8 {
            out[g * 8 + p] = q[2 * p] | (q[2 * p + 1] << 4);
        }
    }
    out
}

#[inline]
fn nearest_code(cb: &[f32; 16], v: f32, eff_scale: f32) -> usize {
    let mut best_c = 7usize;
    let mut best_d = f32::INFINITY;
    for (c, &code_val) in cb.iter().enumerate() {
        let d = (v - code_val * eff_scale).abs();
        if d < best_d {
            best_d = d;
            best_c = c;
        }
    }
    best_c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nf4_roundtrip_high_cosine_and_zero_exact() {
        let lut = Nf4ShardLut::new(4.0);

        // Exact zeros stay zero
        let zeros = [0.0f32; 128];
        let z_raw = encode_nf4_row(&zeros, 4.0);
        let z_dec = lut.decode_row(&z_raw);
        assert!(z_dec.iter().all(|&x| x == 0.0));

        // Synthetic smooth/gaussian-like vector
        let mut vec = [0.0f32; 128];
        for i in 0..128 {
            vec[i] = ((i as f32) * 0.37).sin() * 1.25 + ((i as f32) * 0.13).cos() * 0.4;
        }
        let raw = encode_nf4_row(&vec, 4.0);
        let dec = lut.decode_row(&raw);
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for i in 0..128 {
            dot += (vec[i] as f64) * (dec[i] as f64);
            na += (vec[i] as f64).powi(2);
            nb += (dec[i] as f64).powi(2);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.994, "expected NF4 roundtrip cosine > 0.994, got {cos}");
    }
}
