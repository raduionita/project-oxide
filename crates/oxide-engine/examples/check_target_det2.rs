use oxide_engine::qwen4::Qwen4Model;
use oxide_engine::spec::argmax;
use std::path::Path;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    for (label, taps) in [("notaps", false), ("taps", true)] {
        let mut model = if taps {
            let draft = "/Users/Radu/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/c5a9152602aa9af9165e518f1df3aa09688217fe";
            let t = oxide_engine::dflash2::Dflash2Config::from_dir(Path::new(draft))?.taps;
            Qwen4Model::load_with_taps(Path::new(&dir), &t)?
        } else {
            Qwen4Model::load(Path::new(&dir))?
        };
        let mut outs = Vec::new();
        let _ = &ids;
        for _ in 0..2 {
            model.reset();
            let mut logits = model
                .prefill(&ids[..std::env::args().nth(2).unwrap().parse::<usize>().unwrap()])?;
            let mut out = Vec::new();
            for _ in 0..12 {
                let tok = argmax(&logits);
                out.push(tok);
                logits = if taps {
                    model.forward_attn_taps(tok)?.0
                } else {
                    model.forward(tok)?
                };
            }
            outs.push(out);
        }
        println!(
            "{label} det {} a {:?} b {:?}",
            outs[0] == outs[1],
            &outs[0][..8],
            &outs[1][..8]
        );
    }
    Ok(())
}
