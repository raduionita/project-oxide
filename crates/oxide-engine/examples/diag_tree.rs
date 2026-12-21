use oxide_engine::dflash2::{Dflash2Config, Dflash2Proposer};
use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use oxide_engine::spec::{LanguageModel, ProposalState, Proposer, argmax};
use std::path::Path;
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let draft = std::env::args().nth(2).ok_or("draft")?;
    let cycles: usize = std::env::args()
        .nth(3)
        .map_or(Ok(80), |v| v.parse::<usize>())?;
    let depth: usize = std::env::args()
        .nth(4)
        .map_or(Ok(7), |v| v.parse::<usize>())?;
    let taps = Dflash2Config::from_dir(Path::new(&draft))?.taps;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let prompt: Vec<u32> = ids.iter().copied().take(502).collect();
    let weights = Arc::new(Qwen4Weights::load(Path::new(&dir))?);
    let mut model = Qwen4Model::from_weights_with_context_taps(Arc::clone(&weights), 16384, &taps);
    let (logits, ptaps) = LanguageModel::prefill_taps(&mut model, &prompt)?;
    let mut proposer = Dflash2Proposer::load(Path::new(&draft), Arc::clone(&weights))?;
    proposer.observe(&prompt);
    proposer.observe_taps(&ptaps)?;
    let mut history = prompt.clone();
    let mut pending = argmax(&logits);
    let mut out = Vec::new();
    let mut taps_all = ptaps;
    let mut hist = vec![0usize; 20];
    let mut total_accepted = 0usize;
    let mut total_drafted = 0usize;
    for cycle in 0..cycles {
        out.push(pending);
        history.push(pending);
        let proposal = proposer.propose_tree(&ProposalState {
            history: &history,
            hidden: None,
            depth,
        })?;
        let mark = model.tree_mark()?;
        let (row_tokens, row_taps) = model.forward_verify_tree_tokens_taps(
            &proposal.tokens,
            &proposal.ancestors,
            &proposal.depths,
        )?;
        let last = proposal.tokens.len();
        let mut path = vec![0usize];
        let mut cur = 0usize;
        loop {
            let mut next = None;
            for row in 1..last {
                if proposal.parents[row] as usize == cur && proposal.tokens[row] == row_tokens[cur]
                {
                    next = Some(row);
                    break;
                }
            }
            match next {
                Some(row) => {
                    path.push(row);
                    cur = row;
                }
                None => break,
            }
        }
        let bonus = row_tokens[cur];
        let accepted = path.len() - 1;
        let kept_tokens: Vec<u32> = path.iter().map(|&r| proposal.tokens[r]).collect();
        let path_u32: Vec<u32> = path.iter().map(|&r| r as u32).collect();
        model.commit_tree(mark, &path_u32, &kept_tokens)?;
        if !row_taps.is_empty() {
            for &row in &path {
                taps_all.push(row_taps[row].clone());
            }
            proposer.observe_taps(&taps_all)?;
        }
        hist[cycle.min(19)] = accepted + 1;
        total_accepted += accepted;
        total_drafted += last - 1;
        if cycle < 16 {
            let mut actual_children = Vec::new();
            for r in 1..last {
                actual_children.push((proposal.depths[r], proposal.tokens[r]));
            }
            println!(
                "cycle {cycle} pos={} accepted={accepted} drafted={} bonus={bonus} rows={:?} path={:?}",
                model.position(),
                last - 1,
                proposal.tokens,
                path
            );
        }
        for &row in path.iter().skip(1) {
            let token = proposal.tokens[row];
            out.push(token);
            history.push(token);
        }
        pending = bonus;
    }
    println!(
        "cycles={cycles} accepted={total_accepted} drafted={total_drafted} tpc={:.2} accepted_per_cycle={:.2}",
        (total_accepted + cycles) as f64 / cycles as f64,
        total_accepted as f64 / cycles as f64
    );
    let _ = (out, hist);
    Ok(())
}
