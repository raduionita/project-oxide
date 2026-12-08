//! Compares batched prefill logits with the sequential token path.

use std::path::Path;

use oxide_engine::qwen4::Qwen4Model;
use oxide_engine::spec::argmax;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .ok_or("usage: qwen4_paths <ckpt> [len] [corpus]")?;
    let len: usize = args.next().map_or(Ok(512usize), |v| v.parse())?;
    let corpus = args.next();
    let tokens: Vec<u32> = if let Some(path) = corpus {
        let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?
            .encode(&std::fs::read_to_string(path)?)?;
        ids.iter().copied().cycle().take(len).collect()
    } else {
        let pattern = [220u32, 15, 42, 7, 1234, 99, 8, 77];
        pattern.iter().copied().cycle().take(len).collect()
    };
    let mut model = Qwen4Model::load(Path::new(&dir))?;
    let batch = model.prefill(&tokens)?;
    model.reset();
    let mut token = Vec::new();
    for &id in &tokens {
        token = model.forward(id)?;
    }
    let top_batch = argmax(&batch) as usize;
    let top_token = argmax(&token) as usize;
    let max_diff = batch
        .iter()
        .zip(&token)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    // Softmax KL on the full vocabulary.
    let softmax = |values: &[f32]| -> Vec<f64> {
        let max = f64::from(values.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        let exp: Vec<f64> = values
            .iter()
            .map(|value| (f64::from(*value) - max).exp())
            .collect();
        let sum: f64 = exp.iter().sum();
        exp.into_iter().map(|value| value / sum).collect()
    };
    let p = softmax(&token);
    let q = softmax(&batch);
    let kl: f64 = p
        .iter()
        .zip(&q)
        .map(|(p, q)| if *p > 0.0 { p * (p / q).ln() } else { 0.0 })
        .sum();
    println!(
        "len={len} top_batch={top_batch} top_token={top_token} max_diff={max_diff:.6e} kl={kl:.6e}"
    );
    Ok(())
}
