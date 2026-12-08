//! `oxide-ops`
//!
//! CPU reference implementations of the numerical primitives a model graph is
//! built from. Every fused or quantized Metal kernel is checked against these
//! functions, so they are written for clarity and determinism rather than
//! speed: row-major `f32`, fixed reduction order, no threading, no fast-math.
//!
//! Shapes are validated on every call. A reference that silently read past the
//! end of a slice would turn a shape bug into a plausible-looking number, which
//! is the one failure mode this crate exists to prevent.

#![deny(unsafe_code)]

pub mod half;
pub mod quant_kernels;

/// Why an operation refused its inputs.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OpError {
    /// Slices that must have equal length did not.
    #[error("{what}: expected {expected} element(s), got {actual}")]
    Length {
        /// Which argument was wrong.
        what: &'static str,
        /// Required length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },

    /// A shape relationship did not hold (a multiple, a divisibility, non-zero).
    #[error("{what}: {detail}")]
    Shape {
        /// Which argument was wrong.
        what: &'static str,
        /// What was required.
        detail: String,
    },

    /// A value was not finite where the contract demands it.
    #[error("{what} is not finite")]
    NonFinite {
        /// Which argument was wrong.
        what: &'static str,
    },
}

/// Result alias for op calls.
pub type Result<T> = std::result::Result<T, OpError>;

fn expect(what: &'static str, actual: usize, expected: usize) -> Result<()> {
    if actual == expected {
        Ok(())
    } else {
        Err(OpError::Length {
            what,
            expected,
            actual,
        })
    }
}

/// Dot product. Both slices must be the same length.
///
/// # Errors
/// Returns [`OpError::Length`] on a length mismatch or
/// [`OpError::NonFinite`] when an input is not finite.
pub fn dot(a: &[f32], b: &[f32]) -> Result<f32> {
    expect("dot lhs", a.len(), b.len())?;
    let mut sum = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        if !x.is_finite() || !y.is_finite() {
            return Err(OpError::NonFinite {
                what: "dot operand",
            });
        }
        sum += x * y;
    }
    Ok(sum)
}

/// `out[i] = dot(weight[i, :], x)` for `out.len()` rows of `x.len()` columns.
///
/// # Errors
/// Returns [`OpError::Length`] when `weight` is not `out.len() * x.len()`.
pub fn matvec(out: &mut [f32], weight: &[f32], x: &[f32]) -> Result<()> {
    let cols = x.len();
    expect("matvec weight", weight.len(), out.len() * cols)?;
    for (row, slot) in out.iter_mut().enumerate() {
        let start = row * cols;
        *slot = dot(&weight[start..start + cols], x)?;
    }
    Ok(())
}

/// Root-mean-square normalisation: `x / sqrt(mean(x²) + eps) * weight`.
///
/// # Errors
/// Returns [`OpError::Length`] on a length mismatch and
/// [`OpError::NonFinite`] when `eps` is not positive and finite.
pub fn rms_norm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) -> Result<()> {
    expect("rms_norm out", out.len(), x.len())?;
    expect("rms_norm weight", weight.len(), x.len())?;
    if !eps.is_finite() || eps <= 0.0 {
        return Err(OpError::NonFinite {
            what: "rms_norm eps",
        });
    }
    if x.is_empty() {
        return Ok(());
    }
    let mean = x.iter().map(|value| value * value).sum::<f32>() / x.len() as f32 + eps;
    let inv = 1.0 / mean.sqrt();
    for index in 0..x.len() {
        out[index] = x[index] * inv * weight[index];
    }
    Ok(())
}

/// `RoPE`: rotary position embedding over neighbouring-halves pairs (`NeoX` layout).
///
/// Applies the rotation in place; the vector length must be even.
///
/// # Errors
/// Returns [`OpError::Shape`] for an odd length and [`OpError::NonFinite`] for
/// a non-positive `theta`.
pub fn rope(x: &mut [f32], position: usize, theta: f32) -> Result<()> {
    if x.len() % 2 != 0 {
        return Err(OpError::Shape {
            what: "rope",
            detail: format!("length {} is odd", x.len()),
        });
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(OpError::NonFinite { what: "rope theta" });
    }
    let half = x.len() / 2;
    for index in 0..half {
        let exponent = 2.0 * index as f32 / x.len() as f32;
        let angle = position as f32 / theta.powf(exponent);
        let (sin, cos) = angle.sin_cos();
        let a = x[index];
        let b = x[index + half];
        x[index] = a * cos - b * sin;
        x[index + half] = b * cos + a * sin;
    }
    Ok(())
}

/// `out[i] = silu(gate[i]) * up[i]`, where `silu(v) = v / (1 + exp(-v))`.
///
/// # Errors
/// Returns [`OpError::Length`] when the three slices disagree.
pub fn silu_mul(out: &mut [f32], gate: &[f32], up: &[f32]) -> Result<()> {
    expect("silu_mul out", out.len(), gate.len())?;
    expect("silu_mul up", up.len(), gate.len())?;
    for index in 0..gate.len() {
        let value = gate[index];
        out[index] = value / (1.0 + (-value).exp()) * up[index];
    }
    Ok(())
}

/// Element-wise accumulation of `src` into `dst`.
///
/// # Errors
/// Returns [`OpError::Length`] on a length mismatch.
pub fn add_inplace(dst: &mut [f32], src: &[f32]) -> Result<()> {
    expect("add src", src.len(), dst.len())?;
    for (target, value) in dst.iter_mut().zip(src) {
        *target += *value;
    }
    Ok(())
}

/// In-place numerically stable softmax.
///
/// # Errors
/// Returns [`OpError::Length`] for an empty slice and
/// [`OpError::NonFinite`] when any score is not finite.
pub fn softmax(scores: &mut [f32]) -> Result<()> {
    if scores.is_empty() {
        return Err(OpError::Length {
            what: "softmax",
            expected: 1,
            actual: 0,
        });
    }
    let mut max = f32::NEG_INFINITY;
    for &score in scores.iter() {
        if !score.is_finite() {
            return Err(OpError::NonFinite {
                what: "softmax score",
            });
        }
        max = max.max(score);
    }
    let mut sum = 0.0f32;
    for score in scores.iter_mut() {
        let value = (*score - max).exp();
        *score = value;
        sum += value;
    }
    if sum.is_nan() || sum <= 0.0 {
        return Err(OpError::NonFinite {
            what: "softmax sum",
        });
    }
    for score in scores.iter_mut() {
        *score /= sum;
    }
    Ok(())
}

/// Grouped-query causal attention for one layer over a strided KV cache.
///
/// `q` holds `heads * head_dim` values for the current token. `k_cache` and
/// `v_cache` hold `positions * kv_heads * head_dim` values, newest last; the
/// current token must already have been appended. `out` receives
/// `heads * head_dim` values.
///
/// # Errors
/// Returns [`OpError::Shape`] when the head counts do not divide, and
/// [`OpError::Length`] when a slice has the wrong size.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    positions: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<()> {
    if kv_heads == 0 || heads % kv_heads != 0 {
        return Err(OpError::Shape {
            what: "attention",
            detail: format!("{heads} heads are not a multiple of {kv_heads} KV heads"),
        });
    }
    if positions == 0 {
        return Err(OpError::Shape {
            what: "attention",
            detail: "no cached positions".into(),
        });
    }
    let head_width = heads * head_dim;
    let kv_width = kv_heads * head_dim;
    expect("attention out", out.len(), head_width)?;
    expect("attention q", q.len(), head_width)?;
    expect("attention k", k_cache.len(), positions * kv_width)?;
    expect("attention v", v_cache.len(), positions * kv_width)?;

    let group = heads / kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut scores = vec![0.0f32; positions];
    let mut head_out = vec![0.0f32; head_dim];

    for head in 0..heads {
        let kv_head = head / group;
        let q_start = head * head_dim;
        let kv_start = kv_head * head_dim;
        for position in 0..positions {
            let k_row = &k_cache[position * kv_width + kv_start..][..head_dim];
            scores[position] = dot(&q[q_start..q_start + head_dim], k_row)? * scale;
        }
        softmax(&mut scores)?;
        head_out.fill(0.0);
        for position in 0..positions {
            let v_row = &v_cache[position * kv_width + kv_start..][..head_dim];
            let weight = scores[position];
            for index in 0..head_dim {
                head_out[index] += weight * v_row[index];
            }
        }
        out[q_start..q_start + head_dim].copy_from_slice(&head_out);
    }
    Ok(())
}

/// Row lookup from an embedding table: `out = table[row, :]`.
///
/// # Errors
/// Returns [`OpError::Shape`] when the row is out of range or the table width
/// does not match `out`.
pub fn embedding(out: &mut [f32], table: &[f32], row: usize, width: usize) -> Result<()> {
    expect("embedding out", out.len(), width)?;
    if width == 0 || table.len() % width != 0 {
        return Err(OpError::Shape {
            what: "embedding",
            detail: format!("table length {} is not a multiple of {width}", table.len()),
        });
    }
    let rows = table.len() / width;
    if row >= rows {
        return Err(OpError::Shape {
            what: "embedding",
            detail: format!("row {row} outside table of {rows} rows"),
        });
    }
    out.copy_from_slice(&table[row * width..(row + 1) * width]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_matvec(out: &mut [f32], weight: &[f32], x: &[f32]) {
        let cols = x.len();
        for (row, slot) in out.iter_mut().enumerate() {
            let mut sum = 0.0f64;
            for col in 0..cols {
                sum += f64::from(weight[row * cols + col]) * f64::from(x[col]);
            }
            *slot = sum as f32;
        }
    }

    #[test]
    fn matvec_matches_double_precision_loop() {
        let weight: Vec<f32> = (0..3 * 5).map(|i| (i as f32) * 0.25 - 1.0).collect();
        let x: Vec<f32> = (0..5).map(|i| 1.0 - i as f32 * 0.1).collect();
        let mut got = vec![0.0f32; 3];
        let mut want = vec![0.0f32; 3];
        matvec(&mut got, &weight, &x).unwrap();
        naive_matvec(&mut want, &weight, &x);
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
    }

    #[test]
    fn matvec_rejects_bad_shapes() {
        let mut out = [0.0f32; 2];
        assert!(matvec(&mut out, &[0.0; 5], &[0.0; 3]).is_err());
    }

    #[test]
    fn rms_norm_matches_formula() {
        let x = [1.0f32, -2.0, 3.0, -4.0];
        let weight = [1.0f32, 0.5, 2.0, -1.0];
        let mut out = [0.0f32; 4];
        rms_norm(&mut out, &x, &weight, 1e-6).unwrap();
        let mean = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / 4.0 + 1e-6;
        let inv = mean.sqrt().recip();
        for index in 0..4 {
            let want = f64::from(x[index]) * inv * f64::from(weight[index]);
            assert!((f64::from(out[index]) - want).abs() < 1e-6);
        }
    }

    #[test]
    fn rope_preserves_norm_and_is_position_dependent() {
        let mut vector: Vec<f32> = (0..8).map(|value| value as f32 + 1.0).collect();
        let before = dot(&vector, &vector).unwrap();
        rope(&mut vector, 5, 10_000.0).unwrap();
        let after = dot(&vector, &vector).unwrap();
        assert!((before - after).abs() < 1e-4);

        let mut other: Vec<f32> = (0..8).map(|value| value as f32 + 1.0).collect();
        rope(&mut other, 6, 10_000.0).unwrap();
        assert_ne!(vector, other);
    }

    #[test]
    fn rope_rejects_odd_length() {
        let mut vector = [1.0f32; 3];
        assert!(rope(&mut vector, 0, 10_000.0).is_err());
    }

    #[test]
    fn softmax_sums_to_one_and_is_order_independent() {
        let mut scores = [1.0f32, 2.0, 3.0, 4.0];
        softmax(&mut scores).unwrap();
        assert!((scores.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let mut shifted = [101.0f32, 102.0, 103.0, 104.0];
        softmax(&mut shifted).unwrap();
        for index in 0..4 {
            assert!((scores[index] - shifted[index]).abs() < 1e-5);
        }
    }

    #[test]
    fn attention_matches_a_naive_causal_loop() {
        let (heads, kv_heads, head_dim, positions) = (4usize, 2usize, 4usize, 3usize);
        let q: Vec<f32> = (0..heads * head_dim).map(|i| (i as f32) * 0.1).collect();
        let k: Vec<f32> = (0..positions * kv_heads * head_dim)
            .map(|i| (i as f32) * 0.05 - 0.2)
            .collect();
        let v: Vec<f32> = (0..positions * kv_heads * head_dim)
            .map(|i| (i as f32) * 0.07 + 0.1)
            .collect();
        let mut got = vec![0.0f32; heads * head_dim];
        attention(&mut got, &q, &k, &v, positions, heads, kv_heads, head_dim).unwrap();

        let kv_width = kv_heads * head_dim;
        let group = heads / kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        for head in 0..heads {
            let kv_head = head / group;
            let mut scores = Vec::new();
            for position in 0..positions {
                let start = position * kv_width + kv_head * head_dim;
                let mut sum = 0.0f64;
                for index in 0..head_dim {
                    sum += f64::from(q[head * head_dim + index]) * f64::from(k[start + index]);
                }
                scores.push((sum as f32) * scale);
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f32 = weights.iter().sum();
            for (index, slot) in got[head * head_dim..head * head_dim + head_dim]
                .iter()
                .enumerate()
            {
                let mut sum = 0.0f64;
                for (position, weight) in weights.iter().enumerate() {
                    let start = position * kv_width + kv_head * head_dim;
                    sum += f64::from(weight / total) * f64::from(v[start + index]);
                }
                let want = sum as f32;
                assert!(
                    (slot - want).abs() < 1e-5,
                    "head {head} dim {index}: {slot} != {want}"
                );
            }
        }
    }

    #[test]
    fn silu_mul_and_add_are_elementwise() {
        let gate = [0.0f32, 1.0, -1.0];
        let up = [2.0f32, 3.0, 4.0];
        let mut out = [0.0f32; 3];
        silu_mul(&mut out, &gate, &up).unwrap();
        assert!((out[0]).abs() < 1e-7);
        let silu_one = 1.0 / (1.0 + (-1.0f32).exp());
        assert!((out[1] - silu_one * 3.0).abs() < 1e-6);
        let mut dst = [1.0f32, 1.0, 1.0];
        add_inplace(&mut dst, &out).unwrap();
        assert!((dst[1] - (1.0 + out[1])).abs() < 1e-6);
    }

    #[test]
    fn embedding_copies_a_row_and_rejects_range() {
        let table: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let mut out = [0.0f32; 3];
        embedding(&mut out, &table, 2, 3).unwrap();
        assert_eq!(out, [6.0, 7.0, 8.0]);
        assert!(embedding(&mut out, &table, 4, 3).is_err());
        assert!(embedding(&mut out, &table, 0, 5).is_err());
    }
}
