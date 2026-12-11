//! Long greedy decode, used as the 1.0.0 stability evidence for Qwen4.
//!
//! Runs a prompt and then keeps feeding the argmax back, reporting per-window
//! timing plus the resident and available memory at the end.

use std::path::Path;
use std::time::Instant;

use oxide_engine::qwen4::Qwen4Model;

/// Prompt from the floor file, so the soak starts where the dump starts.
const PROMPT: [u32; 3] = [760, 6511, 314];
/// Window size for the throughput report.
const WINDOW: usize = 128;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args()
        .nth(1)
        .ok_or("usage: qwen4_soak <checkpoint-dir> [tokens]")?;
    let count: usize = match std::env::args().nth(2) {
        Some(value) => value.parse()?,
        None => 2048,
    };
    let start = Instant::now();
    let mut model = Qwen4Model::load(Path::new(&dir))?;
    println!("loaded in {:.1}s", start.elapsed().as_secs_f64());

    let mut logits = Vec::new();
    for token in PROMPT {
        logits = model.forward(token)?;
    }

    let mut next = argmax(&logits)?;
    let mut window = Instant::now();
    let mut timings = Vec::with_capacity(count / WINDOW + 1);
    for index in 1..=count {
        logits = model.forward(next)?;
        next = argmax(&logits)?;
        // A window closes on every WINDOW tokens, plus the last partial one.
        if index % WINDOW == 0 || index == count {
            let seconds = window.elapsed().as_secs_f64();
            let tokens = index % WINDOW;
            let tokens = if tokens == 0 { WINDOW } else { tokens };
            let rate = tokens as f64 / seconds;
            println!(
                "tokens {index:5}: {rate:6.2} tok/s over {tokens} tokens ({:.2} ms/token)",
                seconds * 1e3 / tokens as f64
            );
            timings.push(rate);
            window = Instant::now();
        }
    }

    timings.sort_by(f64::total_cmp);
    let median = timings.get(timings.len() / 2).copied().unwrap_or(0.0);
    println!(
        "windows {} best {:.2} median {:.2} worst {:.2} tok/s",
        timings.len(),
        timings.last().copied().unwrap_or(0.0),
        median,
        timings.first().copied().unwrap_or(0.0)
    );
    println!(
        "memory: resident {:.1} GB, available {:.1} GB",
        oxide_metal::resident_memory() as f64 / 1e9,
        oxide_metal::available_memory() as f64 / 1e9
    );
    Ok(())
}

fn argmax(logits: &[f32]) -> Result<u32, Box<dyn std::error::Error>> {
    let mut best = 0usize;
    let mut value = f32::NEG_INFINITY;
    // Lowest index wins ties, same as the sampler.
    for (index, &logit) in logits.iter().enumerate() {
        if !logit.is_finite() {
            return Err(format!("non-finite logit at {index}").into());
        }
        if logit > value {
            value = logit;
            best = index;
        }
    }
    Ok(best as u32)
}
