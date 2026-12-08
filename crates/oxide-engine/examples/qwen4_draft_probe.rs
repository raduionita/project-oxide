//! Measures the `DFlash2` draft's top-1 agreement with the target, position by position.
//!
//! Acceptance in the verify loop is the product of many pieces; this isolates the
//! proposal itself from the block and selector plumbing.

use std::path::Path;

use oxide_engine::dflash2::{Dflash2Config, Dflash2Proposer};
use oxide_engine::qwen4::Qwen4Model;
use oxide_engine::spec::{LanguageModel, ProposalState, Proposer, argmax};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let target_dir = args
        .next()
        .ok_or("usage: qwen4_draft_probe <target> <draft> [steps] [shift]")?;
    let draft_dir = args
        .next()
        .ok_or("usage: qwen4_draft_probe <target> <draft> [steps] [shift]")?;
    let steps: usize = args
        .next()
        .map_or(Ok(24), |value| value.parse())
        .map_err(|_| "step count")?;
    let shift: usize = args
        .next()
        .map_or(Ok(0), |value| value.parse())
        .map_err(|_| "layer shift")?;
    let config = Dflash2Config::from_dir(Path::new(&draft_dir))?;
    let layers: Vec<usize> = config.taps.iter().map(|layer| layer + shift).collect();
    let mut model = Qwen4Model::load_with_taps(Path::new(&target_dir), &layers)?;
    println!("taps {layers:?}");
    let text = "The quick brown fox jumps over the lazy dog. A metal engine on Apple silicon reads its own shards and writes tokens. Speculative decoding drafts a few tokens, then the target verifies every one before it leaves the stream. The draft model reads the target's hidden states and proposes a block, which the target checks in one pass.";
    let tokenizer = oxide_io::Tokenizer::from_dir(Path::new(&target_dir))?;
    let prompt: Vec<u32> = tokenizer.encode(text)?.into_iter().take(64).collect();
    let (mut logits, mut taps) = model.prefill_taps(&prompt)?;
    println!(
        "tap row0 {:?} row9 {:?}",
        &taps[0][0][..4],
        &taps[9][0][..4]
    );
    let mut proposer = Dflash2Proposer::load(Path::new(&draft_dir), model.weights())?;
    let mut history = prompt.clone();
    proposer.observe(&history);
    proposer.observe_taps(&taps)?;
    let (mut first_hits, mut path_hits, mut total) = (0usize, 0usize, 0usize);
    let (mut propose_s, mut forward_s) = (0.0f64, 0.0f64);
    for step in 0..steps {
        let pending = argmax(&logits);
        history.push(pending);
        let at = std::time::Instant::now();
        let drafts = proposer.propose(&ProposalState {
            history: &history,
            hidden: None,
            depth: 7,
        });
        propose_s += at.elapsed().as_secs_f64();
        let at = std::time::Instant::now();
        let (next, sets) = model.prefill_taps(&[pending])?;
        forward_s += at.elapsed().as_secs_f64();
        let tap = sets.into_iter().next().unwrap_or_default();
        let want = argmax(&next);
        let guesses: Vec<u32> = drafts
            .iter()
            .flat_map(|draft| draft.tokens.iter().copied())
            .collect();
        let hit = guesses.first() == Some(&want);
        let path = guesses.contains(&want);
        first_hits += usize::from(hit);
        path_hits += usize::from(path);
        total += 1;
        if step < 8 {
            println!(
                "step {step} want={want} proposed={:?} hit={hit} path={path}",
                &guesses[..guesses.len().min(7)]
            );
        }
        taps.push(tap);
        proposer.observe_taps(&taps)?;
        logits = next;
    }
    println!(
        "draft {:.2} ms/step, target {:.2} ms/step",
        propose_s * 1e3 / total.max(1) as f64,
        forward_s * 1e3 / total.max(1) as f64
    );
    println!(
        "draft top1 {first_hits}/{total} = {:.3}, in path {path_hits}/{total} = {:.3}",
        first_hits as f64 / total.max(1) as f64,
        path_hits as f64 / total.max(1) as f64
    );
    Ok(())
}
