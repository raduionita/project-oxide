use oxide_engine::dflash2::{Dflash2Config, Dflash2Proposer};
use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use oxide_engine::spec::{LanguageModel, ProposalState, Proposer, argmax};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;

fn generate(
    dir: &str,
    draft: &str,
    count: usize,
    cache: &str,
) -> Result<Vec<(u32, Vec<Vec<f32>>)>, Box<dyn std::error::Error>> {
    let taps_cfg = Dflash2Config::from_dir(Path::new(draft))?.taps;
    let ids = oxide_io::Tokenizer::from_dir(Path::new(dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let prompt: Vec<u32> = ids.iter().copied().take(502).collect();
    let weights = Arc::new(Qwen4Weights::load(Path::new(dir))?);
    let mut model =
        Qwen4Model::from_weights_with_context_taps(Arc::clone(&weights), 16384, &taps_cfg);
    let (logits, ptaps) = LanguageModel::prefill_taps(&mut model, &prompt)?;
    let mut all_taps = ptaps;
    let mut tokens = Vec::new();
    let mut pending = argmax(&logits);
    let mut logits_cur = logits;
    for _ in 0..count {
        tokens.push(pending);
        let (next, tap) = model.forward_attn_taps(pending)?;
        all_taps.push(tap);
        logits_cur = next;
        pending = argmax(&logits_cur);
    }
    let mut f = std::fs::File::create(cache)?;
    f.write_all(&(tokens.len() as u32).to_le_bytes())?;
    f.write_all(&(all_taps.len() as u32).to_le_bytes())?;
    f.write_all(&(all_taps[0].len() as u32).to_le_bytes())?;
    let hidden = all_taps[0][0].len() as u32;
    f.write_all(&hidden.to_le_bytes())?;
    for t in &tokens {
        f.write_all(&t.to_le_bytes())?;
    }
    for set in &all_taps {
        for tap in set {
            for v in tap {
                f.write_all(&v.to_le_bytes())?;
            }
        }
    }
    let mut out = Vec::with_capacity(tokens.len());
    for (i, &t) in tokens.iter().enumerate() {
        out.push((t, all_taps[502 + i].clone()));
    }
    // Return prompt taps separately via negative? no; caller handles; we'll just return generated taps and own prompt taps? Instead return all in order: store generated only, prompt from cache? Simpler return tokens and taps all.
    let _ = out;
    Ok(tokens
        .into_iter()
        .zip(all_taps.into_iter().skip(502))
        .collect())
}

fn read_cache(cache: &str) -> Result<(Vec<u32>, Vec<Vec<Vec<f32>>>), Box<dyn std::error::Error>> {
    let mut f = std::fs::File::open(cache)?;
    let mut b4 = [0u8; 4];
    f.read_exact(&mut b4)?;
    let n = u32::from_le_bytes(b4) as usize;
    f.read_exact(&mut b4)?;
    let ntaps = u32::from_le_bytes(b4) as usize;
    f.read_exact(&mut b4)?;
    let heads = u32::from_le_bytes(b4) as usize;
    f.read_exact(&mut b4)?;
    let hidden = u32::from_le_bytes(b4) as usize;
    let mut tokens = vec![0u32; n];
    for t in &mut tokens {
        f.read_exact(&mut b4)?;
        *t = u32::from_le_bytes(b4);
    }
    let mut taps = Vec::with_capacity(ntaps);
    for _ in 0..ntaps {
        let mut set = Vec::with_capacity(heads);
        for _ in 0..heads {
            let mut row = vec![0f32; hidden];
            let mut bytes = vec![0u8; hidden * 4];
            f.read_exact(&mut bytes)?;
            for (i, chunk) in bytes.chunks_exact(4).enumerate() {
                row[i] = f32::from_le_bytes(chunk.try_into().unwrap());
            }
            set.push(row);
        }
        taps.push(set);
    }
    Ok((tokens, taps))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args.next().ok_or("ckpt")?;
    let draft = args.next().ok_or("draft")?;
    let count: usize = args.next().map_or(Ok(512usize), |v| v.parse::<usize>())?;
    let rows_cap: usize = args.next().map_or(Ok(16usize), |v| v.parse::<usize>())?;
    let mode = args.next().unwrap_or_else(|| "run".into());
    let cache = "/tmp/oxide_sim_stream.bin";
    let (tokens, taps) = if mode == "gen" || !Path::new(cache).exists() {
        let text = format!("generating {count} sequential tokens");
        eprintln!("{text}");
        let _ = generate(&dir, &draft, count, cache)?;
        read_cache(cache)?
    } else {
        read_cache(cache)?
    };
    let tokens = &tokens[..count.min(tokens.len())];
    let taps = &taps[..502 + tokens.len()];
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?.encode(&std::fs::read_to_string(
        "prompts/review-find-issues-go.md",
    )?)?;
    let prompt: Vec<u32> = ids.iter().copied().take(502).collect();
    let weights = Arc::new(Qwen4Weights::load(Path::new(&dir))?);
    let mut proposer = Dflash2Proposer::load(Path::new(&draft), Arc::clone(&weights))?;
    proposer.observe(&prompt);
    proposer.observe_taps(&taps[..502])?;
    let mut history = prompt.clone();
    history.push(tokens[0]);
    let mut k = 0usize;
    let mut cycles = 0usize;
    let mut accepted_total = 0usize;
    let mut drafted_total = 0usize;
    let mut path_lens = [0usize; 20];
    let mut tree_sizes = [0usize; 20];
    while k + 1 < tokens.len() {
        let proposal = proposer.propose_tree(&ProposalState {
            history: &history,
            hidden: None,
            depth: 15,
        })?;
        let nrows = proposal.tokens.len().min(rows_cap);
        drafted_total += nrows - 1;
        tree_sizes[nrows] += 1;
        let mut cur = 0usize;
        let mut accepted = 0usize;
        while k + 1 + accepted < tokens.len() {
            let want = tokens[k + 1 + accepted];
            let mut next = None;
            for row in 1..nrows {
                if proposal.parents[row] as usize == cur && proposal.tokens[row] == want {
                    next = Some(row);
                    break;
                }
            }
            match next {
                Some(row) => {
                    cur = row;
                    accepted += 1;
                }
                None => break,
            }
        }
        path_lens[accepted + 1] += 1;
        accepted_total += accepted;
        cycles += 1;
        history.extend_from_slice(&tokens[k + 1..=k + accepted]);
        proposer.observe_taps(&taps[..502 + k + accepted + 1])?;
        k += accepted + 1;
        if k + 1 >= tokens.len() {
            break;
        }
        history.push(tokens[k]);
    }
    let emitted = k + 1;
    println!(
        "rows_cap={rows_cap} count={count} cycles={cycles} emitted={emitted} tpc={:.3} accepted={accepted_total} acc/cycle={:.3} drafted={drafted_total}",
        emitted as f64 / cycles as f64,
        accepted_total as f64 / cycles as f64
    );
    println!("path_lens={:?}", &path_lens[..10]);
    println!("tree_sizes={:?}", &tree_sizes[1..17]);
    Ok(())
}
