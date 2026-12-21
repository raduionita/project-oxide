use oxide_engine::dflash2::Dflash2Config;
use oxide_engine::qwen4::Qwen4Model;
use oxide_engine::spec::{LanguageModel, argmax};
use std::path::Path;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let draft = std::env::args().nth(2).ok_or("draft")?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let taps = Dflash2Config::from_dir(Path::new(&draft))?.taps;
    let mut model = Qwen4Model::load_with_taps(Path::new(&dir), &taps)?;
    let run = |model: &mut Qwen4Model| -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        model.reset();
        let (mut logits, _) = model.prefill_taps(&ids[..48])?;
        let mut out = Vec::new();
        for _ in 0..20 {
            let t = argmax(&logits);
            out.push(t);
            let (next, _) = model.forward_attn_taps(t)?;
            logits = next;
        }
        Ok(out)
    };
    let a = run(&mut model)?;
    let b = run(&mut model)?;
    println!("det {} a {:?} b {:?}", a == b, &a[..8], &b[..8]);
    // also compare with qwen4_spec-like full history state
    Ok(())
}
