use oxide_engine::qwen4::Qwen4Model;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let prompt = std::env::args().nth(2).ok_or("prompt")?;
    let text = std::fs::read_to_string(&prompt)?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&text)?;
    let tokens: Vec<u32> = ids.iter().copied().cycle().take(4118).collect();
    let mut model = Qwen4Model::load(Path::new(&dir))?;
    if let Some(error) = model.gpu_error() {
        return Err(format!("plan: {error}").into());
    }
    for len in [64usize, 22, 1, 4096, 22, 1] {
        model.reset();
        let chunk = &tokens[..len];
        let t = Instant::now();
        let logits = model.prefill(chunk)?;
        let wall = t.elapsed().as_secs_f64() * 1e3;
        let timing = model.last_timing();
        let (encode, wait, gpu) = timing.map_or((0.0, 0.0, 0.0), |t| {
            (t.encode_s * 1e3, t.wait_s * 1e3, t.device_s * 1e3)
        });
        println!(
            "len={len:4} wall={wall:8.3}ms encode={encode:7.3} wait={wait:8.3} gpu={gpu:8.3} finite={}",
            logits.iter().all(|v| v.is_finite())
        );
    }
    Ok(())
}
