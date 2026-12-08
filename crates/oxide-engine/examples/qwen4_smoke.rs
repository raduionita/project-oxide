//! Loads one checkpoint and runs a token sequence through the Qwen4 runtime.

use std::time::Instant;

use oxide_engine::qwen4::Qwen4Model;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args()
        .nth(1)
        .ok_or("usage: qwen4_smoke <checkpoint-dir> [token ...]")?;
    let tokens: Vec<u32> = std::env::args()
        .skip(2)
        .map(|value| value.parse::<u32>())
        .collect::<Result<_, _>>()?;
    let tokens = if tokens.is_empty() { vec![220] } else { tokens };
    let start = Instant::now();
    let mut model = Qwen4Model::load(std::path::Path::new(&dir))?;
    println!("loaded in {:.1}s", start.elapsed().as_secs_f64());
    let start = Instant::now();
    let mut logits = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        let start = Instant::now();
        logits = model.forward(*token)?;
        let (calls, nanos) = oxide_engine::qwen4::take_gemv_profile();
        let parts = oxide_ops::quant_kernels::take_gemv_parts();
        let (encode, wait, gpu) = model.timing().unwrap_or((0.0, 0.0, 0.0));
        println!(
            "token {index}: {:.2}ms total (encode {:.2} wait {:.2} gpu {:.2}), {calls} gemv batches {:.1}ms (up {:.1} alloc {:.1} wait {:.1} read {:.1})",
            start.elapsed().as_secs_f64() * 1000.0,
            encode * 1e3,
            wait * 1e3,
            gpu * 1e3,
            nanos as f64 / 1e6,
            parts[0] as f64 / 1e6,
            parts[1] as f64 / 1e6,
            parts[2] as f64 / 1e6,
            parts[3] as f64 / 1e6
        );
    }
    println!(
        "forward {} token(s) in {:.1}ms",
        tokens.len(),
        start.elapsed().as_secs_f64() * 1000.0
    );
    let mut top: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    top.sort_by(|left, right| right.1.total_cmp(&left.1));
    for (id, value) in top.iter().take(10) {
        println!("{id} {value:.6}");
    }
    std::fs::write("/tmp/oxide_logits.f32", to_bytes(&logits))?;
    Ok(())
}

fn to_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}
