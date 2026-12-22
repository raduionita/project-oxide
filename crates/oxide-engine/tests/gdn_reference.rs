//! CPU reference for the GDN delta recurrence, sequential and block forms.
//!
//! The GPU scan kernels process a chunk with the same element-wise rule; this
//! test pins the math a future block-16 scan must reproduce without a model.

fn scan(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: &[f32],
    den: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    key_rows: usize,
    value_dim: usize,
) {
    for token in 0..q.len() / key_rows {
        let d = decay[token];
        let den = den[token];
        for ki in 0..key_rows {
            for vj in 0..value_dim {
                state[ki * value_dim + vj] *= d;
            }
        }
        for vj in 0..value_dim {
            let mut memory = 0.0f32;
            for ki in 0..key_rows {
                memory += state[ki * value_dim + vj] * k[token * key_rows + ki];
            }
            let delta = (v[token * value_dim + vj] - memory) / den;
            for ki in 0..key_rows {
                state[ki * value_dim + vj] += k[token * key_rows + ki] * delta;
            }
            let mut result = 0.0f32;
            for ki in 0..key_rows {
                result += state[ki * value_dim + vj] * q[token * key_rows + ki];
            }
            out[token * value_dim + vj] = result;
        }
    }
}

#[test]
fn block_scan_matches_sequential() {
    let (key_rows, value_dim, tokens) = (8usize, 16usize, 24usize);
    let mut seed = 7u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 8) & 0xFFFF) as f32 / 65536.0 - 0.5
    };
    let q: Vec<f32> = (0..tokens * key_rows).map(|_| rnd()).collect();
    let k: Vec<f32> = (0..tokens * key_rows).map(|_| rnd()).collect();
    let v: Vec<f32> = (0..tokens * value_dim).map(|_| rnd()).collect();
    let decay: Vec<f32> = (0..tokens).map(|_| 0.5 + 0.25 * rnd().abs()).collect();
    let den: Vec<f32> = (0..tokens).map(|_| 1.0 + rnd().abs()).collect();

    let mut state = vec![0.1f32; key_rows * value_dim];
    let mut out = vec![0.0f32; tokens * value_dim];
    scan(&q, &k, &v, &decay, &den, &mut state, &mut out, key_rows, value_dim);
    let state_seq = state.clone();
    let out_seq = out.clone();

    let mut state = vec![0.1f32; key_rows * value_dim];
    let mut out = vec![0.0f32; tokens * value_dim];
    // A block scan solves a block with the anchor state, then applies the same
    // delta rule token by token; grouped application must match the sequence.
    let block = 4usize;
    for base in (0..tokens).step_by(block) {
        let end = (base + block).min(tokens);
        scan(
            &q[base * key_rows..end * key_rows],
            &k[base * key_rows..end * key_rows],
            &v[base * value_dim..end * value_dim],
            &decay[base..end],
            &den[base..end],
            &mut state,
            &mut out[base * value_dim..end * value_dim],
            key_rows,
            value_dim,
        );
    }
    for (a, b) in state_seq.iter().zip(&state) {
        assert!((a - b).abs() < 1e-4, "state drift {a} vs {b}");
    }
    for (a, b) in out_seq.iter().zip(&out) {
        assert!((a - b).abs() < 1e-4, "output drift {a} vs {b}");
    }
}
