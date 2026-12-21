use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use oxide_engine::spec::argmax;
use std::path::Path;
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let base_len: usize = std::env::args()
        .nth(2)
        .map_or(Ok(64), |v: String| v.parse())?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let prompt: Vec<u32> = ids.iter().copied().cycle().take(base_len).collect();
    let tokens: Vec<u32> = ids
        .iter()
        .copied()
        .cycle()
        .skip(base_len)
        .take(16)
        .collect();
    let taps = [19usize, 23, 27, 31, 35];
    let mut weights = Qwen4Weights::load(Path::new(&dir))?;
    if let Some(n) = std::env::var_os("NLAYERS") {
        let n: usize = n.to_string_lossy().parse().unwrap_or(weights.layers.len());
        weights.layers.truncate(n);
    }
    let weights = Arc::new(weights);
    let mut model = Qwen4Model::from_weights_with_context_taps(Arc::clone(&weights), 8192, &taps);
    let logits = model.prefill(&prompt)?;
    let base = model.snapshot_state()?;
    let mut seq = Vec::new();
    let mut next = logits;
    for i in 0..17 {
        seq.push(argmax(&next));
        if i < 16 {
            next = model.forward(tokens[i])?;
        }
    }
    model.restore_state(&base)?;
    let logits16 = model.forward_verify(&tokens)?;
    let mut counts = std::collections::BTreeMap::new();
    for n in model.debug_verify_steps() {
        *counts.entry(n).or_insert(0usize) += 1;
    }
    println!("verify names: {:?}", model.verify_names());
    println!("counts: {:?}", counts);

    let vocab = logits16.len() / 16;
    let mut ok = true;
    for r in 0..16 {
        let row = &logits16[r * vocab..(r + 1) * vocab];
        let got = argmax(row);
        if got != seq[r + 1] {
            println!("row {r} got {got} seq {}", seq[r + 1]);
            ok = false;
        }
    }
    println!("verify16 ok={ok}");
    Ok(())
}
