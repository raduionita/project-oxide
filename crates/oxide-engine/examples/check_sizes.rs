use oxide_engine::qwen4::Qwen4Model;
use std::path::Path;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let text = std::fs::read_to_string(
        "/private/var/folders/_g/3f9f5b4d6r32q86ccnf0lk3r0000gn/T/opencode/long-prompt.txt",
    )?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&text)?;
    let mut model = Qwen4Model::load(Path::new(&dir))?;
    for len in [1usize, 8, 16, 17, 24, 25, 26, 32, 48, 64, 128, 512, 1024] {
        let tokens: Vec<u32> = ids.iter().copied().cycle().take(len).collect();
        model.reset();
        let r = model.prefill(&tokens);
        match r {
            Ok(logits) => {
                let finite = logits.iter().all(|v| v.is_finite());
                let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                println!("len {len} finite={finite} max={max}");
            }
            Err(e) => println!("len {len} err={e}"),
        }
    }
    Ok(())
}
