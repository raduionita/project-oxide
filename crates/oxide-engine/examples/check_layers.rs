use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use std::path::Path;
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let base: usize = std::env::args()
        .nth(2)
        .map_or(Ok(502), |v| v.parse::<usize>())?;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let prompt: Vec<u32> = ids.iter().copied().cycle().take(base).collect();
    let taps: Vec<usize> = (0..40).collect();
    let weights = Arc::new(Qwen4Weights::load(Path::new(&dir))?);
    let mut model = Qwen4Model::from_weights_with_context_taps(Arc::clone(&weights), 8192, &taps);
    for k in 0..8 {
        let token = ids.iter().copied().cycle().nth(base + k).unwrap();
        let _ = model.reset();
        let _ = model.prefill(&prompt)?;
        let (_l, seq_taps) = model.forward_attn_taps(token)?;
        model.reset();
        let mut full = prompt.clone();
        full.push(token);
        let (_l2, pre_taps) =
            <Qwen4Model as oxide_engine::spec::LanguageModel>::prefill_taps(&mut model, &full)?;
        let pre_last = &pre_taps[pre_taps.len() - 1];
        let mut first = None;
        let mut maxd = 0.0f32;
        let mut max_at = 0usize;
        for slot in 0..taps.len() {
            let md = seq_taps[slot]
                .iter()
                .zip(&pre_last[slot])
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            if md > 5e-3 && first.is_none() {
                first = Some((slot, md));
            }
            if md > maxd {
                maxd = md;
                max_at = slot;
            }
        }
        println!("tok {token}: first={:?} max={maxd:.4e} at {max_at}", first);
    }
    Ok(())
}
