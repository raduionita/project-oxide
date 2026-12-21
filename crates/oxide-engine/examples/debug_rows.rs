use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use std::sync::Arc;
fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}
fn md(a: &[f32], b: &[f32]) -> (f32, usize) {
    let mut m = 0.0;
    let mut at = 0;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        let d = (x - y).abs();
        if d > m {
            m = d;
            at = i;
        }
    }
    (m, at)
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
        .unwrap_or(0);
    let context = 16384;
    let weights = Arc::new(Qwen4Weights::load(std::path::Path::new(&dir))?);
    let mut model = Qwen4Model::from_weights_with_context(weights, context);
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
    let max_rows = 16usize;
    let steps = 20usize;
    let mut plain = Vec::new();
    let mut seq = Vec::new();
    seq.push(logits0.clone());
    let mut lg = logits0.clone();
    for _ in 0..steps + 1 {
        let t = argmax(&lg);
        plain.push(t);
        lg = model.forward(t)?;
        seq.push(lg.clone());
    }
    println!("len {len} wrap {wrap} plain[..10] {:?}", &plain[..10]);
    for rows in [4usize, 5, 8, 9, 10, 12, 16] {
        model.restore_state(&base)?;
        let chain_len = rows; // root + chain_len-1 = rows rows
        let mut tt = vec![plain[0]];
        let mut anc = vec![1u32];
        let mut dep = vec![0u16];
        for d in 1..chain_len {
            tt.push(plain[d]);
            anc.push(anc[d - 1] | (1u32 << d));
            dep.push(d as u16);
        }
        let mark = model.tree_mark()?;
        let _ = model.forward_verify_tree_tokens_taps(&tt, &anc, &dep)?;
        let logs = model.read_tree_logits_rows(&(0..rows).collect::<Vec<_>>())?;
        let mut worst = 0.0f32;
        let mut wd = 0;
        let mut mis = 0;
        for d in 0..rows {
            let (m, _) = md(&logs[d], &seq[d + 1]);
            if m > worst {
                worst = m;
                wd = d;
            }
            if argmax(&logs[d]) != argmax(&seq[d + 1]) {
                mis += 1;
            }
        }
        println!(
            "rows {rows} worst {:.5} at d{} argmis {} d1 {:.6} d2 {:.6}",
            worst,
            wd,
            mis,
            md(&logs[1], &seq[2]).0,
            md(&logs[2], &seq[3]).0
        );
        let _ = mark;
    }
    // Above dense. Test tree rows with one branch? later.
    Ok(())
}
