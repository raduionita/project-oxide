//! Temporary: per-kernel skip deltas for one 4096-row prefill.
use oxide_engine::qwen4::Qwen4Model;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let prompt = std::env::args().nth(2).ok_or("prompt")?;
    let len: usize = std::env::args()
        .nth(3)
        .map_or(Ok(4096), |v: String| v.parse())?;
    let text = std::fs::read_to_string(&prompt)?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&text)?;
    let tokens: Vec<u32> = ids.iter().copied().cycle().take(len).collect();
    let mut model = Qwen4Model::load(Path::new(&dir))?;
    if let Some(error) = model.gpu_error() {
        return Err(format!("plan: {error}").into());
    }
    let names = model.batch_names();
    let pass = |model: &mut Qwen4Model| -> Result<f64, Box<dyn std::error::Error>> {
        model.reset();
        let t = Instant::now();
        let logits = model.prefill(&tokens)?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        if !logits.iter().all(|v| v.is_finite()) {
            println!("nonfinite");
        }
        Ok(ms)
    };
    let _ = pass(&mut model)?;
    let mut all = Vec::new();
    for _ in 0..3 {
        all.push(pass(&mut model)?);
    }
    let mean = all.iter().sum::<f64>() / all.len() as f64;
    println!("full {mean:.2}ms");
    let mut rows = Vec::new();
    for (name, count) in names {
        model.set_skip(Some(name));
        let ms = pass(&mut model)?;
        model.set_skip(None);
        let saved = mean - ms;
        rows.push((saved, name, count, ms));
    }
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (saved, name, count, ms) in rows {
        println!("skip {name:32} saved={saved:8.2}ms pass={ms:8.2}ms count={count}");
    }
    Ok(())
}
