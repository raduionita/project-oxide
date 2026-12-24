use oxide_engine::dflash2::{Dflash2Config, Dflash2Proposer};
use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use oxide_engine::spec::{LanguageModel, ProposalState, Proposer};
use std::path::Path;
use std::sync::Arc;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args.next().ok_or("ckpt")?;
    let draft = args.next().ok_or("draft")?;
    let prompt_len: usize = match args.next() {
        Some(v) => v.parse()?,
        None => 502,
    };
    let taps = Dflash2Config::from_dir(Path::new(&draft))?.taps;
    let tok = oxide_io::Tokenizer::from_dir(Path::new(&dir))?;
    let ids = tok.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let weights = Arc::new(match std::env::var_os("OXIDE_LORA_DIR") {
        Some(lora) => Qwen4Weights::load_with_lora(Path::new(&dir), Path::new(&lora))?,
        None => Qwen4Weights::load(Path::new(&dir))?,
    });
    let mut model = Qwen4Model::from_weights_with_context_taps(Arc::clone(&weights), 12288, &taps);
    let prompt: Vec<u32> = ids.iter().copied().cycle().take(prompt_len).collect();
    let (logits, ptaps) = LanguageModel::prefill_taps(&mut model, &prompt)?;
    let mut proposer = Dflash2Proposer::load(Path::new(&draft), Arc::clone(&weights))?;
    proposer.observe(&prompt);
    proposer.observe_taps(&ptaps)?;
    let mut history = prompt.clone();
    history.push(oxide_engine::spec::argmax(&logits));
    let reps = 20;
    for _ in 0..2 {
        let tree = proposer.propose_tree(&ProposalState {
            history: &history,
            hidden: None,
            depth: 7,
        })?;
        std::hint::black_box(tree);
    }
    {
        let tree = proposer.propose_tree(&ProposalState {
            history: &history,
            hidden: None,
            depth: 7,
        })?;
        let _ =
            model.forward_verify_tree_tokens_taps(&tree.tokens, &tree.ancestors, &tree.depths)?;
        if let Some((counts, padded)) = model.tree_counts() {
            let active = counts.iter().filter(|&&c| c > 0).count();
            let total: u32 = counts.iter().sum();
            println!(
                "real tree active={active} total={total} padded_end={} tokens={:?} depths={:?}",
                padded.last().copied().unwrap_or(0),
                tree.tokens,
                tree.depths
            );
        }
    }
    let b0 = proposer.block_ms();
    let s0 = proposer.select_ms();
    let (be0, bw0, bg0) = proposer.block_split_ms();
    let t0 = std::time::Instant::now();
    let mut last = 0;
    for _ in 0..reps {
        let tree = proposer.propose_tree(&ProposalState {
            history: &history,
            hidden: None,
            depth: 7,
        })?;
        last = tree.tokens.len();
    }
    let wall = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
    let (be, bw, bg) = proposer.block_split_ms();
    println!(
        "propose wall={wall:.2}ms block={:.2} select={:.2} rows={last} enc={:.2} wait={:.2} gpu={:.2}",
        (proposer.block_ms() - b0) / reps as f64,
        (proposer.select_ms() - s0) / reps as f64,
        (be - be0) / reps as f64,
        (bw - bw0) / reps as f64,
        (bg - bg0) / reps as f64
    );
    let mask = 248077u32;
    for limit in 0..=5 {
        let ids = vec![
            history[history.len() - 1],
            mask,
            mask,
            mask,
            mask,
            mask,
            mask,
            mask,
        ];
        let mut prev = proposer.block_split_ms();
        let mut acc = (0.0, 0.0, 0.0);
        for _ in 0..reps {
            proposer.debug_block_limit(&ids, history.len() - 1, limit)?;
            let now = proposer.block_split_ms();
            acc.0 += now.0 - prev.0;
            acc.1 += now.1 - prev.1;
            acc.2 += now.2 - prev.2;
            prev = now;
        }
        println!(
            "limit {limit}: wall={:.2} enc={:.2} wait={:.2} gpu={:.2}",
            (acc.0 + acc.1) / reps as f64,
            acc.0 / reps as f64,
            acc.1 / reps as f64,
            acc.2 / reps as f64
        );
    }
    Ok(())
}
