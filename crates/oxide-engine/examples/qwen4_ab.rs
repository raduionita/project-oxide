//! Compares the GPU plan against the host reference on a truncated stack.

use std::sync::Arc;

use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .ok_or("usage: qwen4_ab <dir> <layers> [token ...]")?;
    let depth: usize = args.next().ok_or("missing layer count")?.parse()?;
    let tokens: Vec<u32> = args
        .map(|value| value.parse::<u32>())
        .collect::<Result<_, _>>()?;
    let tokens = if tokens.is_empty() {
        vec![760, 6511, 314, 9338, 369]
    } else {
        tokens
    };
    let mut weights = Qwen4Weights::load(std::path::Path::new(&dir))?;
    weights.config.layers = depth.min(weights.layers.len());
    weights.layers.truncate(depth);
    let weights = Arc::new(weights);
    let mut cpu = Qwen4Model::from_weights(Arc::clone(&weights));
    cpu.force_cpu();
    let mut gpu = Qwen4Model::from_weights(Arc::clone(&weights));
    if let Some(error) = gpu.gpu_error() {
        return Err(format!("gpu plan: {error}").into());
    }
    let mut cpu_logits = Vec::new();
    let mut gpu_logits = Vec::new();
    let mut trace = Vec::new();
    for token in &tokens {
        trace = cpu.forward_traced(*token)?;
        gpu_logits = gpu.forward(*token)?;
        cpu_logits = trace
            .iter()
            .find(|(name, _)| name == "logits")
            .map_or_else(|| cpu.logits().to_vec(), |(_, values)| values.clone());
    }
    for (name, values) in &trace {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        std::fs::write(format!("/tmp/cpu_{name}.f32"), bytes)?;
    }
    let mut worst = 0.0f32;
    let mut sum = 0.0f64;
    for (left, right) in cpu_logits.iter().zip(&gpu_logits) {
        let diff = (left - right).abs();
        worst = worst.max(diff);
        sum += f64::from(diff);
    }
    let dot: f32 = cpu_logits
        .iter()
        .zip(&gpu_logits)
        .map(|(left, right)| left * right)
        .sum();
    let norm =
        |values: &[f32]| -> f32 { values.iter().map(|value| value * value).sum::<f32>().sqrt() };
    println!(
        "layers {depth}: max {worst:.6} mean {:.6} cos {:.6}",
        sum / cpu_logits.len() as f64,
        dot / (norm(&cpu_logits) * norm(&gpu_logits))
    );
    for name in [
        "hidden", "normed", "down", "up", "mixed", "sub", "inject", "routed", "act", "conv_out",
        "gated", "qkv", "delta", "q2", "k2", "z", "a", "b",
    ] {
        if let Some(values) = gpu.gpu_buffer(name) {
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            std::fs::write(format!("/tmp/gpu_{name}.f32"), bytes)?;
        }
    }
    if let Some((encode, wait, gpu_time)) = gpu.timing() {
        println!(
            "timing encode {:.3} wait {:.3} gpu {:.3} ms",
            encode * 1e3,
            wait * 1e3,
            gpu_time * 1e3
        );
    }
    for name in ["cpu", "gpu"] {
        let logits = if name == "cpu" {
            &cpu_logits
        } else {
            &gpu_logits
        };
        let mut top: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        top.sort_by(|left, right| right.1.total_cmp(&left.1));
        let head: Vec<String> = top
            .iter()
            .take(5)
            .map(|(id, value)| format!("{id}:{value:.3}"))
            .collect();
        println!("{name} {}", head.join(" "));
    }
    Ok(())
}
