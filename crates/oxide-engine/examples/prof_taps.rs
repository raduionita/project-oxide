use oxide_engine::dflash2::Dflash2Config;
use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let draft = std::env::args().nth(2).ok_or("draft")?;
    let prompt = std::env::args().nth(3).ok_or("prompt")?;
    let text = std::fs::read_to_string(&prompt)?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&text)?;
    let tokens: Vec<u32> = ids.iter().copied().cycle().take(4121).collect();
    let taps = Dflash2Config::from_dir(Path::new(&draft))?.taps;
    let weights = Arc::new(Qwen4Weights::load(Path::new(&dir))?);
    let mut model = Qwen4Model::from_weights_with_context_taps(weights, 16384, &taps);
    if let Some(error) = model.gpu_error() {
        return Err(format!("plan: {error}").into());
    }
    for label in ["plain", "plain2", "taps", "taps2"] {
        model.reset();
        let t = Instant::now();
        let (logits, sets) = if label.starts_with("taps") {
            model.prefill_taps_window(&tokens, 2048)?
        } else {
            (model.prefill(&tokens)?, Vec::new())
        };
        let wall = t.elapsed().as_secs_f64() * 1e3;
        let gpu = model.last_timing().map_or(0.0, |t| t.device_s * 1e3);
        println!(
            "{label:6} wall={wall:8.2}ms last_gpu={gpu:8.2}ms taps={} finite={}",
            sets.len(),
            logits.iter().all(|v| v.is_finite())
        );
    }
    Ok(())
}
