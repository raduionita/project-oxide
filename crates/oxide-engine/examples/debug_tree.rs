use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use std::sync::Arc;

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}

fn compare(name: &str, a: &[f32], b: &[f32]) {
    let mut max_d = 0.0f32;
    let mut at = 0usize;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        let d = (x - y).abs();
        if d > max_d {
            max_d = d;
            at = i;
        }
    }
    println!(
        "{name}: len {} vs {}, argmax {} vs {}, max_diff {:.6} at {} ({} vs {})",
        a.len(),
        b.len(),
        argmax(a),
        argmax(b),
        max_d,
        at,
        a.get(at).copied().unwrap_or(0.0),
        b.get(at).copied().unwrap_or(0.0)
    );
}

fn snap_diff(a: &[u8], b: &[u8]) -> (usize, f32, usize) {
    if a.len() != b.len() {
        return (usize::MAX, f32::INFINITY, 0);
    }
    let mut n = 0usize;
    let mut max_d = 0.0f32;
    let mut first = usize::MAX;
    for i in (0..a.len()).step_by(4) {
        let x = f32::from_le_bytes(a[i..i + 4].try_into().unwrap());
        let y = f32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        if x.to_bits() != y.to_bits() {
            n += 1;
            if first == usize::MAX {
                first = i;
            }
            let d = (x - y).abs();
            if d.is_finite() && d > max_d {
                max_d = d;
            }
        }
    }
    (n, max_d, first)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).unwrap();
    let len: usize = std::env::args()
        .nth(2)
        .map(|s| s.parse().unwrap())
        .unwrap_or(2100);
    let context: usize = 16384;
    let weights = Arc::new(Qwen4Weights::load(std::path::Path::new(&dir))?);
    let mut model = Qwen4Model::from_weights_with_context(weights, context);
    let mut s: u64 = 0x1234_5678_9abc_def0;
    let mut tokens = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        tokens.push(1000 + ((s >> 33) as u32) % 20000);
    }
    let t0 = std::time::Instant::now();
    let logits = model.prefill(&tokens)?;
    println!(
        "prefill {} took {:?}, logits len {}",
        len,
        t0.elapsed(),
        logits.len()
    );
    let base_snap = model.snapshot_state()?;
    println!(
        "base snapshot {} bytes, position {}",
        base_snap.len(),
        model.position()
    );
    let tree_tokens = [1001u32, 123u32, 456u32, 789u32];
    let ancestors = [1u32, 3, 5, 11];
    let depths = [0u16, 1, 1, 2];
    let mark = model.tree_mark()?;
    let (rows, _taps) = model.forward_verify_tree_tokens_taps(&tree_tokens, &ancestors, &depths)?;
    println!("tree rows {:?}", rows);
    let tree_logits = model.read_tree_logits_rows(&[0, 1, 2, 3])?;
    // row0
    model.restore_state(&base_snap)?;
    let p0 = model.forward(tree_tokens[0])?;
    compare("row0", &tree_logits[0], &p0);
    // row1 path 0->1
    model.restore_state(&base_snap)?;
    model.forward(tree_tokens[0])?;
    let p1 = model.forward(tree_tokens[1])?;
    compare("row1", &tree_logits[1], &p1);
    // row2 path 0->2
    model.restore_state(&base_snap)?;
    model.forward(tree_tokens[0])?;
    let p2 = model.forward(tree_tokens[2])?;
    compare("row2", &tree_logits[2], &p2);
    // row3 path 0->1->3
    model.restore_state(&base_snap)?;
    model.forward(tree_tokens[0])?;
    model.forward(tree_tokens[1])?;
    let p3 = model.forward(tree_tokens[3])?;
    compare("row3", &tree_logits[3], &p3);
    // commit compare
    model.restore_state(&base_snap)?;
    let (rows2, _) = model.forward_verify_tree_tokens_taps(&tree_tokens, &ancestors, &depths)?;
    println!("rows2 {:?}", rows2);
    let mark2 = model.tree_mark()?;
    model.commit_tree(
        mark2,
        &[0, 1, 3],
        &[tree_tokens[0], tree_tokens[1], tree_tokens[3]],
    )?;
    let commit_snap = model.snapshot_state()?;
    println!(
        "commit position {} bytes {}",
        model.position(),
        commit_snap.len()
    );
    let next = model.forward(1005)?;
    model.restore_state(&base_snap)?;
    model.forward(tree_tokens[0])?;
    model.forward(tree_tokens[1])?;
    model.forward(tree_tokens[3])?;
    let plain_snap = model.snapshot_state()?;
    let (n, md, first) = snap_diff(&commit_snap, &plain_snap);
    println!(
        "snap diff words {} max_diff {:.6} first_byte {} (total bytes {})",
        n,
        md,
        first,
        commit_snap.len()
    );
    let plain_next = model.forward(1005)?;
    compare("after_commit_next", &next, &plain_next);
    let _ = mark;
    Ok(())
}
