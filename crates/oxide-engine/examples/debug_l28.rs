use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use std::sync::Arc;

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).unwrap();
    let len: usize = 1900;
    let wrap: usize = 198;
    let rows: usize = 16;
    let weights = Arc::new(Qwen4Weights::load(std::path::Path::new(&dir))?);
    let mut model = Qwen4Model::from_weights_with_context(Arc::clone(&weights), 16384);
    let mut tokens = Vec::with_capacity(len);
    for i in 0..len {
        tokens.push(wrap as u32 ^ (i as u32 % 7));
    }
    let mut lg = model.prefill(&tokens)?;
    let base = model.snapshot_state()?;
    let mut plain = Vec::new();
    for _ in 0..rows {
        let t = argmax(&lg);
        plain.push(t);
        lg = model.forward(t)?;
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
    let _ = model.forward_verify_tree_tokens_only(&tt, &anc, &dep)?;
    let names = model.debug_verify_steps();
    let chain_idx: Vec<usize> = names
        .iter()
        .enumerate()
        .filter(|(_, n)| **n == "moe_q4_chain")
        .map(|(i, _)| i)
        .collect();
    println!(
        "steps {} chains {} first {:?} last {:?}",
        names.len(),
        chain_idx.len(),
        &chain_idx[..3.min(chain_idx.len())],
        chain_idx.last()
    );
    let target = *chain_idx.get(28).ok_or("no chain 28")?;
    for (i, n) in names
        .iter()
        .enumerate()
        .skip(target.saturating_sub(4))
        .take(6)
    {
        println!("step {i} {n}");
    }
    model.set_debug_step_limit(Some(target + 1));
    let _ = model.forward_verify_tree_tokens_only(&tt, &anc, &dep)?;
    let (counts, padded) = model.tree_counts().ok_or("no counts")?;
    model.set_debug_step_limit(None);
    let maxc = *counts.iter().max().unwrap();
    let non: Vec<(usize, u32)> = counts
        .iter()
        .enumerate()
        .filter(|(_, c)| **c > 0)
        .map(|(i, &c)| (i, c))
        .collect();
    let over8: Vec<(usize, u32)> = non.iter().copied().filter(|(_, c)| *c > 8).collect();
    let total: u32 = counts.iter().sum();
    let tiles: u32 = counts.iter().map(|c| c.div_ceil(8)).sum();
    println!(
        "total {} max {} active {} tiles8 {} over8 {:?} padded_last {}",
        total,
        maxc,
        non.len(),
        tiles,
        over8,
        padded[padded.len() - 1]
    );
    println!("padded head {:?}", &padded[..20]);
    Ok(())
}
