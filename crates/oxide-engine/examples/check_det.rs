use oxide_engine::qwen4::Qwen4Model;
use std::path::Path;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let text = std::fs::read_to_string("prompts/review-find-issues-go.md")?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&text)?;
    let mut model = Qwen4Model::load(Path::new(&dir))?;
    let logits = model.prefill(&ids)?;
    let mut h = 0xcbf29ce484222325u64;
    let mut sum = 0.0f64;
    let mut top = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        h ^= u64::from(v.to_bits());
        h = h.wrapping_mul(0x100000001b3);
        sum += f64::from(v);
        if v > logits[top] {
            top = i;
        }
    }
    println!("top {top} sum {sum:.9e} hash {h:016x}");
    Ok(())
}
