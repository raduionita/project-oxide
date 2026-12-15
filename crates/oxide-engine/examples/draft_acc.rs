use oxide_engine::dflash2::{Dflash2Config, Dflash2Proposer};
use oxide_engine::qwen4::Qwen4Model;
use oxide_engine::spec::{LanguageModel, ProposalState, Proposer, argmax};
use std::path::Path;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let target = args.next().ok_or("target")?;
    let draft = args.next().ok_or("draft")?;
    let steps: usize = args.next().map_or(Ok(64), |v| v.parse())?;
    let config = Dflash2Config::from_dir(Path::new(&draft))?;
    let mut model = Qwen4Model::load_with_taps(Path::new(&target), &config.taps)?;
    let text = "The quick brown fox jumps over the lazy dog. A metal engine on Apple silicon reads its own shards and writes tokens. Speculative decoding drafts a few tokens, then the target verifies every one before it leaves the stream. The draft model reads the target's hidden states and proposes a block, which the target checks in one pass.";
    let tokenizer = oxide_io::Tokenizer::from_dir(Path::new(&target))?;
    let prompt: Vec<u32> = tokenizer.encode(text)?.into_iter().take(64).collect();
    let (mut logits, mut taps) = model.prefill_taps(&prompt)?;
    let mut proposer = Dflash2Proposer::load(Path::new(&draft), model.weights())?;
    let mut history = prompt.clone();
    proposer.observe(&history);
    proposer.observe_taps(&taps)?;
    let mut proposals = Vec::new();
    let mut actual = Vec::new();
    for _ in 0..steps {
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
        let (next, sets) = model.prefill_taps(&[pending])?;
        let tap = sets.into_iter().next().unwrap_or_default();
        taps.push(tap);
        proposer.observe_taps(&taps)?;
        logits = next;
        actual.push(argmax(&logits));
    }
    let mut hits = [0usize; 7];
    let mut total = [0usize; 7];
    for (s, proposal) in proposals.iter().enumerate() {
        for d in 0..7 {
            if s + d < steps {
                total[d] += 1;
                if proposal.get(d) == actual.get(s + d) {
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
    // print first few paths vs actual
    for s in 0..6 {
        println!(
            "step {s} actual {:?} prop {:?}",
            &actual[s..(s + 7).min(steps)],
            proposals[s]
        );
    }
    Ok(())
}
