use oxide_engine::qwen4::Qwen4Model;
use std::path::Path;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let file = std::env::args().nth(2).ok_or("prompt")?;
    let text = std::fs::read_to_string(file)?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&text)?;
    let tokens: Vec<u32> = ids.iter().copied().cycle().take(4096).collect();
    let mut model = Qwen4Model::load(Path::new(&dir))?;
    let _ = model.prefill(&tokens)?;
    model.reset();
    let rows = model.profile_batch_steps(&tokens)?;
    let mut total = 0.0;
    for (name, sec, count) in &rows {
        total += sec;
        println!("{name:36} {:8.2}ms x{count}", sec * 1e3);
    }
    println!("total {:.2}ms", total * 1e3);
    Ok(())
}
