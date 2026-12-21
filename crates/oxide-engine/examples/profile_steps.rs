use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use std::path::Path;
use std::sync::Arc;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let text = std::fs::read_to_string("prompts/review-find-issues-go.md")?;
    let tokenizer = oxide_io::Tokenizer::from_dir(Path::new(&dir))?;
    let ids: Vec<u32> = tokenizer.encode(&text)?;
    let mut model = match std::env::var_os("OXIDE_LORA_DIR") {
        Some(lora) => {
            let weights = Arc::new(Qwen4Weights::load_with_lora(
                Path::new(&dir),
                Path::new(&lora),
            )?);
            Qwen4Model::from_weights_with_context(weights, ids.len() + 64)
        }
        None => Qwen4Model::load(Path::new(&dir))?,
    };
    let _ = model.prefill(&ids)?;
    model.reset();
    let rows = model.profile_batch_steps(&ids)?;
    let mut total = 0.0;
    for (name, sec, count) in &rows {
        total += sec;
        println!("{name:36} {:8.2}ms x{count}", sec * 1e3);
    }
    println!("total {:.2}ms", total * 1e3);
    Ok(())
}
