//! `QSA` indexer arithmetic shared by the CPU reference and the Metal path.
//!
//! A block pools `ratio` tokens of the indexer key projection by a float32 mean,
//! normalizes the mean per head, and rotates it at the block's first position.
//! A query is normalized and rotated at its own position. A block's score is the
//! sum over the indexer heads of `relu(q . k)`, divided by `sqrt(head_dim)`.

/// Normalizes one head by its root mean square and applies the learned weight.
///
/// # Panics
/// Panics when `values` and `weight` differ in length.
pub fn rms_norm_head(values: &mut [f32], weight: &[f32], eps: f32) {
    assert_eq!(values.len(), weight.len(), "norm weight width");
    let mut sum = 0.0f64;
    for value in values.iter() {
        sum += f64::from(*value) * f64::from(*value);
    }
    let scale = 1.0 / (sum / values.len() as f64 + f64::from(eps)).sqrt();
    for (value, weight) in values.iter_mut().zip(weight) {
        *value = (*value * scale as f32) * *weight;
    }
}

/// Rotates the first `2 * pairs` values at `position` with the classic half-split.
///
/// # Panics
/// Panics when `values` is shorter than `2 * pairs`.
pub fn rope_head(values: &mut [f32], position: usize, theta: f64, pairs: usize) {
    assert!(values.len() >= 2 * pairs, "rotary width");
    for i in 0..pairs {
        let inv = theta.powf(2.0 * i as f64 / (2 * pairs) as f64);
        let angle = position as f64 / inv;
        let (sine, cosine) = angle.sin_cos();
        let first = values[i];
        let second = values[i + pairs];
        values[i] = (f64::from(first) * cosine - f64::from(second) * sine) as f32;
        values[i + pairs] = (f64::from(second) * cosine + f64::from(first) * sine) as f32;
    }
}

/// Pools `rows` token keys into `rows / ratio` block keys by a float32 mean.
///
/// # Panics
/// Panics when `keys` does not hold `rows * dim` values.
#[must_use]
pub fn pool_blocks(keys: &[f32], rows: usize, dim: usize, ratio: usize) -> Vec<f32> {
    assert_eq!(keys.len(), rows * dim, "key table shape");
    assert!(ratio > 0, "pool ratio");
    let blocks = rows / ratio;
    let mut pooled = vec![0.0f32; blocks * dim];
    for block in 0..blocks {
        for token in 0..ratio {
            let src = (block * ratio + token) * dim;
            for d in 0..dim {
                pooled[block * dim + d] += keys[src + d];
            }
        }
        for d in 0..dim {
            pooled[block * dim + d] /= ratio as f32;
        }
    }
    pooled
}

/// Scores `blocks` pooled keys for one query row, one row per indexer head.
///
/// # Panics
/// Panics when the query or pooled key table does not hold `heads * dim` values per row.
#[must_use]
pub fn block_scores(
    query: &[f32],
    heads: usize,
    dim: usize,
    pooled: &[f32],
    blocks: usize,
) -> Vec<f32> {
    assert_eq!(query.len(), heads * dim, "query row shape");
    assert_eq!(pooled.len(), blocks * dim, "pooled key shape");
    let divisor = (dim as f32).sqrt();
    let mut scores = vec![0.0f32; blocks];
    for head in 0..heads {
        for block in 0..blocks {
            let mut dot = 0.0f64;
            for d in 0..dim {
                dot += f64::from(query[head * dim + d]) * f64::from(pooled[block * dim + d]);
            }
            // The reference clamps each head's product before the sum.
            scores[block] += (dot.max(0.0) as f32) / divisor;
        }
    }
    scores
}

/// The `top` highest blocks, in ascending block order, ties to the lower id.
///
/// The returned set is the reference's selection; the sparse attention lists
/// blocks in ascending order whatever the caller's order.
#[must_use]
pub fn select_top(scores: &[f32], top: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    // Descending score, then ascending block id, so the cutoff is deterministic.
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]).then_with(|| a.cmp(b)));
    order.truncate(top.min(order.len()));
    order.sort_unstable();
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_scales_to_unit_rms() {
        let mut values = [3.0f32, 4.0];
        rms_norm_head(&mut values, &[1.0, 1.0], 0.0);
        let rms = f32::midpoint(values[0] * values[0], values[1] * values[1]).sqrt();
        assert!((rms - 1.0).abs() < 1e-6);
        assert!((values[0] / values[1] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn norm_applies_the_weight() {
        let mut values = [1.0f32, 1.0];
        rms_norm_head(&mut values, &[2.0, 0.5], 0.0);
        assert!((values[0] - 2.0).abs() < 1e-6);
        assert!((values[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn rope_at_zero_is_identity() {
        let mut values = [0.3f32, -0.7, 1.1, 2.0];
        let before = values;
        rope_head(&mut values, 0, 10_000.0, 2);
        for (a, b) in before.iter().zip(values.iter()) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn rope_rotates_a_pair() {
        let mut values = [1.0f32, 0.0];
        rope_head(&mut values, 1, 10_000.0, 1);
        assert!((values[0] - 1.0f32.cos()).abs() < 1e-6);
        assert!((values[1] - 1.0f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn pool_takes_the_float_mean_of_each_block() {
        let keys = [
            1.0f32, 2.0, 3.0, 4.0, // block 0
            5.0, 6.0, 7.0, 10.0, // block 1
        ];
        let pooled = pool_blocks(&keys, 4, 2, 2);
        assert_eq!(pooled, vec![2.0, 3.0, 6.0, 8.0]);
    }

    #[test]
    fn scores_relu_each_head_then_sum() {
        // Two heads of width 2; block 0 matches, block 1 is negative on both heads.
        let query = [1.0f32, 0.0, 0.0, 1.0];
        let pooled = [1.0f32, 0.0, -1.0, -1.0];
        let scores = block_scores(&query, 2, 2, &pooled, 2);
        let divisor = 2.0f32.sqrt();
        assert!((scores[0] - 1.0 / divisor).abs() < 1e-6);
        assert_eq!(scores[1], 0.0);
    }

    #[test]
    fn select_breaks_ties_by_lower_block() {
        let scores = [0.5f32, 0.9, 0.9, 0.1];
        assert_eq!(select_top(&scores, 2), vec![1, 2]);
        assert_eq!(select_top(&scores, 8), vec![0, 1, 2, 3]);
        assert_eq!(select_top(&scores, 0), Vec::<usize>::new());
    }
}

/// Attention of one query row over an explicit key list, in float32.
///
/// `keys` are absolute token positions; the selected block list plus the tail
/// expands to them. The gate is applied by the caller, matching the kernels.
///
/// # Panics
/// Panics when a key or the query does not fit the `dim`-wide rows of `k`/`v`.
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn gather_attention(
    query: &[f32],
    k: &[f32],
    v: &[f32],
    dim: usize,
    keys: &[usize],
) -> Vec<f32> {
    assert_eq!(query.len(), dim, "query row width");
    assert!(!keys.is_empty(), "a row needs at least one key");
    let scale = 1.0 / (dim as f32).sqrt();
    let mut scores = Vec::with_capacity(keys.len());
    let mut top = f32::NEG_INFINITY;
    for key in keys {
        let row = &k[key * dim..(key + 1) * dim];
        let mut dot = 0.0f64;
        for d in 0..dim {
            dot += f64::from(query[d]) * f64::from(row[d]);
        }
        let score = (dot as f32) * scale;
        scores.push(score);
        top = top.max(score);
    }
    let mut total = 0.0f32;
    for score in &mut scores {
        *score = (*score - top).exp();
        total += *score;
    }
    let mut out = vec![0.0f32; dim];
    for (key, weight) in keys.iter().zip(&scores) {
        let prob = weight / total;
        let row = &v[key * dim..(key + 1) * dim];
        for d in 0..dim {
            out[d] += prob * row[d];
        }
    }
    out
}

#[cfg(test)]
#[allow(clippy::many_single_char_names)]
mod gather_tests {
    use super::gather_attention;

    #[test]
    fn one_key_returns_its_value() {
        // dim 2, one key at position 0.
        let q = [1.0f32, 0.0];
        let k = [0.5f32, 0.25];
        let v = [3.0f32, -7.0];
        let out = gather_attention(&q, &k, &v, 2, &[0]);
        assert!((out[0] - 3.0).abs() < 1e-6);
        assert!((out[1] + 7.0).abs() < 1e-6);
    }

    #[test]
    fn two_keys_weight_by_score() {
        // q=[1,0]; key 0 dot 0, key 1 dot 1 -> weights e^0, e^1 (scale 1/sqrt(2)).
        let q = [1.0f32, 0.0];
        let k = [0.0f32, 0.0, 1.0, 0.0];
        let v = [1.0f32, 0.0, 0.0, 1.0];
        let out = gather_attention(&q, &k, &v, 2, &[0, 1]);
        let w = 1.0f32 / 2.0f32.sqrt();
        let e0 = 1.0f32;
        let e1 = w.exp();
        assert!((out[0] - e0 / (e0 + e1)).abs() < 1e-6);
        assert!((out[1] - e1 / (e0 + e1)).abs() < 1e-6);
    }

    #[test]
    fn order_of_keys_does_not_change_the_sum() {
        let q = [0.3f32, -0.2, 0.7];
        let k = [0.1f32, 0.2, 0.3, -0.4, 0.5, 0.6, 0.7, -0.8, 0.9];
        let v = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let a = gather_attention(&q, &k, &v, 3, &[0, 1, 2]);
        let b = gather_attention(&q, &k, &v, 3, &[2, 0, 1]);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-6, "{x} vs {y}");
        }
    }
}
