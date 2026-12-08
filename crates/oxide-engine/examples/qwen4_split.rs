//! Splits the Qwen4 decode time between GEMV and elementwise dispatches.

use std::path::Path;

use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};

/// Decode tokens used for the steady-state window.
const TOKENS: [u32; 16] = [
    760, 6511, 314, 9338, 369, 264, 1962, 1128, 477, 1288, 2162, 10313, 311, 2812, 1584, 1480,
];

/// Median of the sample set, so a single slow token cannot skew a comparison.
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Runs every layer of the plan through one decode sequence and reports the median.
fn decode(model: &mut Qwen4Model, label: &str) {
    let mut gpu = Vec::new();
    let mut wait = Vec::new();
    // Three warmup tokens give the scheduler and clocks a chance to settle first.
    for (index, token) in TOKENS.iter().enumerate() {
        model.forward(*token).expect("decode");
        if index >= 3 {
            let (_, wall, device) = model.timing().unwrap_or((0.0, 0.0, 0.0));
            gpu.push(device * 1e3);
            wait.push(wall * 1e3);
        }
    }
    let gpu = median(gpu);
    let wait = median(wait);
    let counts = model.step_counts().unwrap_or((0, 0));
    println!(
        "{label:<16} gpu {gpu:7.3} ms  wall {wait:7.3} ms  {counts:?} steps  {:6.1} tok/s",
        1000.0 / wait
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("usage: qwen4_split <dir>")?;
    let weights = std::sync::Arc::new(Qwen4Weights::load(Path::new(&dir))?);
    {
        let model = Qwen4Model::from_weights(weights.clone());
        for (name, count) in model.gpu_names() {
            let mut model = Qwen4Model::from_weights(weights.clone());
            model.set_filter(Some(name));
            decode(&mut model, &format!("{name} x{count}"));
        }
    }
    // Mask 0 is the whole plan, so its median is the number to beat.
    for mask in [0u32, 1, 2] {
        let mut model = Qwen4Model::from_weights(weights.clone());
        if let Some(error) = model.gpu_error() {
            return Err(error.to_string().into());
        }
        model.set_mask(mask);
        decode(&mut model, &format!("mask {mask}"));
    }
    Ok(())
}
