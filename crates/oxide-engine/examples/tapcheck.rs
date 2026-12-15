//! Checks that batch and single-token paths capture the same draft taps.

use std::path::Path;
use std::sync::Arc;

use oxide_engine::dflash2::Dflash2Config;
use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use oxide_engine::spec::LanguageModel;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args.next().ok_or("ckpt")?;
    let draft = args.next().ok_or("draft")?;
    let taps = Dflash2Config::from_dir(Path::new(&draft))?.taps;
    let weights = Arc::new(Qwen4Weights::load(Path::new(&dir))?);
    let mut model = Qwen4Model::from_weights_with_context_taps(weights, 8192, &taps);
    let prompt = vec![220u32, 15, 42, 7, 1234, 99, 8, 77, 220, 15, 42, 7];
    let (batch_logits, batch_taps) = model.prefill_taps(&prompt)?;
    model.reset();
    let _ = model.prefill_taps(&prompt[..prompt.len() - 1])?;
    let (token_logits, token_taps) =
        LanguageModel::forward_taps(&mut model, *prompt.last().ok_or("empty")?)?;
    let n = prompt.len();
    println!(
        "top batch {} token {}",
        oxide_engine::spec::argmax(&batch_logits),
        oxide_engine::spec::argmax(&token_logits)
    );
    for slot in 0..taps.len() {
        let a = &batch_taps[n - 1][slot];
        let b = &token_taps[slot];
        let mut max = 0.0f32;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (x, y) in a.iter().zip(b) {
            max = max.max((x - y).abs());
            dot += f64::from(*x) * f64::from(*y);
            na += f64::from(*x) * f64::from(*x);
            nb += f64::from(*y) * f64::from(*y);
        }
        println!(
            "slot {slot} max {max:.6} cos {:.6} batch0 {:.6} token0 {:.6}",
            dot / (na * nb).sqrt(),
            a[0],
            b[0]
        );
    }
    Ok(())
}
