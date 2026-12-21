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
    let mut n = 0;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        let d = (x - y).abs();
        if d > 1e-4 {
            n += 1;
        }
        if d > max_d {
            max_d = d;
            at = i;
        }
    }
    println!(
        "{name}: argmax {} vs {}, max_diff {:.6} at {}, >1e-4 {}",
        argmax(a),
        argmax(b),
        max_d,
        at,
        n
    );
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).unwrap();
    let len: usize = std::env::args()
        .nth(2)
        .map(|s| s.parse().unwrap())
        .unwrap_or(2100);
    let plen: usize = std::env::args()
        .nth(3)
        .map(|s| s.parse().unwrap())
        .unwrap_or(8);
    let context = 16384;
    let weights = Arc::new(Qwen4Weights::load(std::path::Path::new(&dir))?);
    let mut model = Qwen4Model::from_weights_with_context(weights, context);
    let mut s: u64 = 0x1234_5678_9abc_def0;
    let mut prompt = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        prompt.push(1000 + ((s >> 33) as u32) % 20000);
    }
    let logits0 = model.prefill(&prompt)?;
    let base_snap = model.snapshot_state()?;
    // Plain greedy path tokens.
    let mut tokens = Vec::new();
    let mut lg = logits0.clone();
    for _ in 0..=plen + 1 {
        let t = argmax(&lg);
        tokens.push(t);
        lg = model.forward(t)?;
    }
    // lg now logits after processing tokens[0..=plen+1]? We processed plen+2 tokens.
    // Simpler: compute expected next logits after processing tokens[0..plen].
    model.restore_state(&base_snap)?;
    let mut expected = logits0.clone();
    for i in 0..plen {
        expected = model.forward(tokens[i])?;
    }
    let expected_next_tok = argmax(&expected);
    // Tree verify+commit path rows 0..plen-1 with tokens tokens[0..plen].
    model.restore_state(&base_snap)?;
    let mut tt: Vec<u32> = tokens[..plen].to_vec();
    if tt.is_empty() {
        tt.push(tokens[0]);
    }
    let rows = tt.len();
    let depths: Vec<u16> = (0..rows as u16).collect();
    let ancestors: Vec<u32> = (0..rows).map(|r| (1u32 << (r + 1)) - 1).collect();
    let mark = model.tree_mark()?;
    let (row_tokens, _taps) = model.forward_verify_tree_tokens_taps(&tt, &ancestors, &depths)?;
    println!(
        "row_tokens {}",
        row_tokens
            .iter()
            .map(|&t| t.to_string())
            .collect::<Vec<_>>()
            .join(",")
    );
    let path: Vec<u32> = (0..rows as u32).collect();
    model.commit_tree(mark, &path, &tt)?;
    println!(
        "position after commit {} expected {}",
        model.position(),
        len + plen
    );
    // Compare next logits: feed tokens[plen] (tail) in both.
    let tail = tokens[plen];
    let tree_next = model.forward(tail)?;
    let plain_next = if plen == 0 {
        logits0.clone()
    } else {
        model.restore_state(&base_snap)?;
        let mut x = logits0.clone();
        for i in 0..plen {
            x = model.forward(tokens[i])?;
        }
        x
    };
    let mut plain_after = plain_next.clone();
    // plain_after currently logits after processing tokens[0..plen] (position len+plen), same as tree position after commit.
    // Compare logits at position len+plen: tree will forward tail at position len+plen; plain should forward tail too.
    model.restore_state(&base_snap)?;
    let mut plain_after2 = logits0.clone();
    for i in 0..plen {
        plain_after2 = model.forward(tokens[i])?;
    }
    plain_after2 = model.forward(tail)?;
    compare("after_commit_next", &tree_next, &plain_after2);
    println!(
        "expected next token after path {} = {}, tree forward got {}",
        plen,
        expected_next_tok,
        argmax(&tree_next)
    );
    Ok(())
}
