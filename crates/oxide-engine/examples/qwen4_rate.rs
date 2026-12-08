//! Prints the encode, wait and device split of a short greedy decode.

use std::sync::Arc;

use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args()
        .nth(1)
        .ok_or("usage: qwen4_rate <dir> [tokens]")?;
    let count = std::env::args()
        .nth(2)
        .map_or(Ok(64usize), |value| value.parse::<usize>())?;
    let weights = Arc::new(Qwen4Weights::load(std::path::Path::new(&dir))?);
    let mut model = Qwen4Model::from_weights(weights);
    // Optional PLE ablation arm: same run with the PLE add zeroed out.
    let ablate = std::env::args()
        .nth(3)
        .is_some_and(|value| value == "ablate");
    if ablate {
        model.set_ple_bypass(true);
    }
    let mut token = 760u32;
    for _ in 0..8 {
        let logits = model.forward(token)?;
        token = argmax(&logits);
    }
    // Median of the runs, so one slow token does not move the number.
    let mut samples = Vec::with_capacity(count);
    for _ in 0..count {
        let logits = model.forward(token)?;
        token = argmax(&logits);
        let (e, w, g) = model.timing().unwrap_or((0.0, 0.0, 0.0));
        samples.push((e * 1e3, w * 1e3, g * 1e3));
    }
    // Cadence is encode plus wait, because the next token cannot start before both.
    samples.sort_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)));
    let mid = samples[samples.len() / 2];
    let count = samples.len() as f64;
    let encode = samples.iter().map(|s| s.0).sum::<f64>() / count;
    let wait = samples.iter().map(|s| s.1).sum::<f64>() / count;
    let device = samples.iter().map(|s| s.2).sum::<f64>() / count;
    println!(
        "median cadence {:.3} ms (encode {encode:.3} + wait {wait:.3}) device {device:.3} ms -> {:.1} tok/s",
        mid.0 + mid.1,
        1000.0 / (mid.0 + mid.1)
    );
    println!(
        "mean cadence {:.3} ms -> {:.1} tok/s end to end, device {:.1} tok/s",
        encode + wait,
        1000.0 / (encode + wait),
        1000.0 / device
    );
    let (hits, misses) = model.ple_cache_stats();
    println!("ple rows hits {hits} misses {misses}");
    // The PLE arm: host reads per token, with the encode share they sit inside.
    let tokens = (samples.len() + 8) as f64;
    let mut preads = 0u64;
    let mut bytes = 0u64;
    for (index, (hits, misses, table_preads, table_bytes)) in
        model.ple_table_stats().into_iter().enumerate()
    {
        preads += table_preads;
        bytes += table_bytes;
        println!(
            "ple table {index} hits {hits} misses {misses} preads {table_preads} bytes {table_bytes}"
        );
    }
    println!(
        "ple rows/token 16 preads/token {:.1} bytes/token {:.0} host encode {encode:.3} ms/token{}",
        preads as f64 / tokens,
        bytes as f64 / tokens,
        if ablate { " ABLATED" } else { "" }
    );
    Ok(())
}

fn argmax(values: &[f32]) -> u32 {
    let mut best = 0usize;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best as u32
}
