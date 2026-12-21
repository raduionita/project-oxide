use oxide_engine::qwen4::Qwen4Model;
use oxide_engine::spec::{LanguageModel, argmax};
use sha2::{Digest, Sha256};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let count: usize = std::env::args()
        .nth(2)
        .map_or(Ok(128), |v| v.parse::<usize>())?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let weights = std::sync::Arc::new(oxide_engine::qwen4::Qwen4Weights::load(Path::new(&dir))?);
    let mut model = Qwen4Model::from_weights_with_context_taps(weights, 8192, &[]);
    let logits = LanguageModel::prefill(&mut model, &ids)?;
    let mut token = argmax(&logits);
    let mut raw = Vec::with_capacity(count * 4);
    for i in 0..count {
        raw.extend_from_slice(&token.to_le_bytes());
        if i + 1 < count {
            let next = model.forward(token)?;
            token = argmax(&next);
        }
    }
    println!("seq{} sha={:x}", count, Sha256::digest(&raw));
    Ok(())
}
