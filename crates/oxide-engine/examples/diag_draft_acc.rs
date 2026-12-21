use oxide_engine::dflash2::{Dflash2Config, Dflash2Proposer};
use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use oxide_engine::spec::{LanguageModel, ProposalState, Proposer, argmax};
use std::path::Path;
use std::sync::Arc;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let draft = std::env::args().nth(2).ok_or("draft")?;
    let steps: usize = std::env::args()
        .nth(3)
        .map_or(Ok(48), |v| v.parse::<usize>())?;
    let taps = Dflash2Config::from_dir(Path::new(&draft))?.taps;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let prompt: Vec<u32> = ids.iter().copied().take(502).collect();
    let weights = Arc::new(Qwen4Weights::load(Path::new(&dir))?);
    let mut model = Qwen4Model::from_weights_with_context_taps(Arc::clone(&weights), 16384, &taps);
    let (mut logits, mut taps_vec) = LanguageModel::prefill_taps(&mut model, &prompt)?;
    let mut proposer = Dflash2Proposer::load(Path::new(&draft), Arc::clone(&weights))?;
    proposer.observe(&prompt);
    proposer.observe_taps(&taps_vec)?;
    let mut history = prompt.clone();
    let mut proposals = Vec::new();
    let mut actual = Vec::new();
    for step in 0..steps {
        let pending = argmax(&logits);
        history.push(pending);
        let drafts = proposer.propose(&ProposalState {
            history: &history,
            hidden: None,
            depth: 7,
        });
        let guesses: Vec<u32> = drafts
            .iter()
            .flat_map(|d| d.tokens.iter().copied())
            .collect();
        proposals.push(guesses);
        let (next, set) = model.forward_attn_taps(pending)?;
        let taps = set;
        taps_vec.push(taps);
        proposer.observe_taps(&taps_vec)?;
        logits = next;
        actual.push(argmax(&logits));
        if step < 8 {
            println!(
                "step {step} pending={pending} want={} prop={:?}",
                argmax(&logits),
                proposals.last().unwrap()
            );
        }
    }
    let mut hits = [0usize; 7];
    let mut total = [0usize; 7];
    for (s, p) in proposals.iter().enumerate() {
        for d in 0..7 {
            if s + d < steps {
                total[d] += 1;
                if p.get(d) == actual.get(s + d) {
                    hits[d] += 1;
                }
            }
        }
    }
    for d in 0..7 {
        println!(
            "slot {d}: {}/{} = {:.3}",
            hits[d],
            total[d],
            hits[d] as f64 / total[d] as f64
        );
    }
    Ok(())
}
