use oxide_engine::dflash2::Dflash2Proposer;
use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use oxide_engine::spec::{LanguageModel, ProposalState, Proposer, argmax};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let prompt: usize = std::env::args()
        .nth(2)
        .map_or(Ok(502), |v| v.parse::<usize>())?;
    let draft_dir = std::env::args().nth(3).ok_or("draft")?;
    let filters: Vec<String> = std::env::args().skip(4).collect();
    let reps: usize = 20;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let tokens: Vec<u32> = ids.iter().copied().cycle().take(prompt).collect();
    let taps = [19usize, 23, 27, 31, 35];
    let weights = Arc::new(Qwen4Weights::load(Path::new(&dir))?);
    let mut model = Qwen4Model::from_weights_with_context_taps(weights, 16_384, &taps);
    let (logits, taps_vec) = LanguageModel::prefill_taps(&mut model, &tokens)?;
    let mut proposer = Dflash2Proposer::load(Path::new(&draft_dir), model.weights())?;
    proposer.observe(&tokens);
    proposer.observe_taps(&taps_vec)?;
    let mut history = tokens.clone();
    history.push(argmax(&logits));
    let tree = proposer.propose_tree(&ProposalState {
        history: &history,
        hidden: None,
        depth: 7,
    })?;
    // Prime one full verify so the state and buffers are warm.
    let _ = model.forward_verify_tree_tokens_taps(&tree.tokens, &tree.ancestors, &tree.depths)?;
    let time =
        |model: &mut Qwen4Model, reps: usize| -> Result<(f64, f64), Box<dyn std::error::Error>> {
            let started = Instant::now();
            let mut gpu = 0.0f64;
            for _ in 0..reps {
                let _ = model.forward_verify_tree_tokens_taps(
                    &tree.tokens,
                    &tree.ancestors,
                    &tree.depths,
                )?;
                gpu += model.last_timing().map_or(0.0, |t| t.device_s);
            }
            Ok((
                started.elapsed().as_secs_f64() * 1e3 / reps as f64,
                gpu * 1e3 / reps as f64,
            ))
        };
    let (full, full_gpu) = time(&mut model, reps)?;
    println!("all {full:.2}ms gpu {full_gpu:.2}ms");
    for f in &filters {
        let leaked: &'static str = Box::leak(f.clone().into_boxed_str());
        model.set_filter(Some(leaked));
        let (ms, gpu) = time(&mut model, reps)?;
        model.set_filter(None);
        println!("{f} {ms:.2}ms gpu {gpu:.2}ms");
    }
    Ok(())
}
