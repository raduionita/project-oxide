use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use std::sync::Arc;

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}

fn md(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).unwrap();
    let len: usize = std::env::args()
        .nth(2)
        .map(|s| s.parse().unwrap())
        .unwrap_or(1900);
    let wrap: usize = std::env::args()
        .nth(3)
        .map(|s| s.parse().unwrap())
        .unwrap_or(198);
    let rows: usize = std::env::args()
        .nth(4)
        .map(|s| s.parse().unwrap())
        .unwrap_or(16);
    let context = 16384;
    let weights = Arc::new(Qwen4Weights::load(std::path::Path::new(&dir))?);
    let layers = weights.config.layers;
    let taps: Vec<usize> = (0..layers).collect();
    let mut model =
        Qwen4Model::from_weights_with_context_taps(Arc::clone(&weights), context, &taps);
    let mut tokens = Vec::with_capacity(len);
    let mut s: u64 = 0x1234_5678_9abc_def0;
    for i in 0..len {
        if wrap == 0 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            tokens.push(1000 + ((s >> 33) as u32) % 20000);
        } else {
            tokens.push(wrap as u32 ^ (i as u32 % 7));
        }
    }
    let logits0 = model.prefill(&tokens)?;
    let base = model.snapshot_state()?;
    let mut plain = Vec::new();
    let mut plain_taps: Vec<Vec<Vec<f32>>> = Vec::new();
    let mut lg = logits0.clone();
    for _ in 0..rows {
        let t = argmax(&lg);
        plain.push(t);
        let (next, per) = model.forward_attn_taps(t)?;
        plain_taps.push(per);
        lg = next;
    }
    model.restore_state(&base)?;
    let mut tt = vec![plain[0]];
    let mut anc = vec![1u32];
    let mut dep = vec![0u16];
    for d in 1..rows {
        tt.push(plain[d]);
        anc.push(anc[d - 1] | (1u32 << d));
        dep.push(d as u16);
    }
    let _ = model.tree_mark()?;
    let _ = model.forward_verify_tree_tokens_taps(&tt, &anc, &dep)?;
    let tree_taps = model.read_tree_taps_rows(&(0..rows).collect::<Vec<_>>())?;
    println!("layers {layers} rows {rows}");
    for l in 0..layers {
        let mut worst = 0.0f32;
        let mut wr = 0usize;
        let mut per_row = vec![0.0f32; rows];
        for d in 0..rows {
            let v = md(&tree_taps[d][l], &plain_taps[d][l]);
            per_row[d] = v;
            if v > worst {
                worst = v;
                wr = d;
            }
        }
        println!(
            "L{l:02} worst {:.5} r{wr} rows {:?}",
            worst,
            per_row
                .iter()
                .map(|v| format!("{v:.4}"))
                .collect::<Vec<_>>()
        );
    }
    Ok(())
}
