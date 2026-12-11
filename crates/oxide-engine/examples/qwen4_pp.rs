//! Times resident prefill and decode at a fixed prompt length.

use std::path::Path;
use std::time::Instant;

use oxide_engine::qwen4::Qwen4Model;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .ok_or("usage: qwen4_pp <checkpoint> [prompt_len] [decode]")?;
    let prompt_len = args.next().map_or(Ok(1024usize), |v| v.parse())?;
    let decode_len = args.next().map_or(Ok(64usize), |v| v.parse())?;
    let pattern = [220u32, 15, 42, 7, 1234, 99, 8, 77];
    let tokens: Vec<u32> = pattern.iter().copied().cycle().take(prompt_len).collect();
    let mut model = Qwen4Model::load(Path::new(&dir))?;
    let started = Instant::now();
    let logits = model.prefill(&tokens)?;
    let prefill_s = started.elapsed().as_secs_f64();
    // Decode starts from the prefill logits and chains the argmax token.
    let mut token = argmax(&logits);
    let started = Instant::now();
    for _ in 0..decode_len {
        let logits = model.forward(token)?;
        token = argmax(&logits);
    }
    let decode_s = started.elapsed().as_secs_f64();
    println!(
        "pp len={prompt_len} seconds={prefill_s:.3} tps={:.1} ms_per_token={:.3}",
        prompt_len as f64 / prefill_s,
        prefill_s * 1e3 / prompt_len as f64
    );
    println!(
        "decode tokens={decode_len} seconds={decode_s:.3} tps={:.1} last_token={token}",
        decode_len as f64 / decode_s
    );
    Ok(())
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(index, _)| index as u32)
}
