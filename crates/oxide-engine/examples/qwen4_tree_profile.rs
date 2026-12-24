//! Times one tree verify whole, then once per kernel name.
use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("ckpt")?;
    let prompt: usize = std::env::args().nth(2).map_or(Ok(2100), |v| v.parse())?;
    let mut args = std::env::args().skip(3);
    let reps: usize = args.next().map_or(Ok(5), |v| v.parse())?;
    let top: usize = args.next().map_or(Ok(40), |v| v.parse())?;
    let draft_dir: Option<String> = args.next();
    let depth: usize = args.next().map_or(Ok(7), |v| v.parse())?;
    let prompt_file = std::env::var("OXIDE_PROMPT_FILE")
        .unwrap_or_else(|_| "prompts/review-find-issues-go.md".into());
    let ids = oxide_io::Tokenizer::from_dir(Path::new(&dir))?
        .encode(&std::fs::read_to_string(prompt_file)?)?;
    let tokens: Vec<u32> = ids.iter().copied().cycle().take(prompt).collect();
    let taps = draft_dir
        .as_deref()
        .map(|d| oxide_engine::dflash2::Dflash2Config::from_dir(Path::new(d)).map(|c| c.taps))
        .transpose()?
        .unwrap_or_else(|| vec![19usize, 23, 27, 31, 35]);
    let weights = Arc::new(match std::env::var_os("OXIDE_LORA_DIR") {
        Some(lora) => Qwen4Weights::load_with_lora(Path::new(&dir), Path::new(&lora))?,
        None => Qwen4Weights::load(Path::new(&dir))?,
    });
    let context = std::env::var("OXIDE_PROFILE_CONTEXT").ok().and_then(|v| v.parse().ok()).unwrap_or(16_384);
    let mut model = Qwen4Model::from_weights_with_context_taps(weights, context, &taps);
    let started = Instant::now();
    let (tree_tokens, ancestors, depths) = if let Some(ddir) = &draft_dir {
        use oxide_engine::dflash2::Dflash2Proposer;
        use oxide_engine::spec::{LanguageModel, ProposalState, Proposer, argmax};
        let (logits, taps_vec) = LanguageModel::prefill_taps(&mut model, &tokens)?;
        println!(
            "prefill {prompt} rows in {:.2}s",
            started.elapsed().as_secs_f64()
        );
        let mut proposer = Dflash2Proposer::load(Path::new(ddir), model.weights())?;
        proposer.observe(&tokens);
        proposer.observe_taps(&taps_vec)?;
        let mut history = tokens.clone();
        history.push(argmax(&logits));
        let tree = proposer.propose_tree(&ProposalState {
            history: &history,
            hidden: None,
            depth,
        })?;
        (tree.tokens, tree.ancestors, tree.depths)
    } else {
        let _ = model.prefill(&tokens)?;
        println!(
            "prefill {prompt} rows in {:.2}s",
            started.elapsed().as_secs_f64()
        );
        let spec = [
            (ids[0], 0usize, 0u16),
            (ids[1], 0, 1),
            (ids[2], 1, 2),
            (ids[3], 2, 3),
            (ids[4], 0, 1),
            (ids[5], 4, 2),
            (ids[6], 0, 1),
            (ids[7], 5, 3),
        ];
        let tree_tokens: Vec<u32> = spec.iter().map(|r| r.0).collect();
        let depths: Vec<u16> = spec.iter().map(|r| r.2).collect();
        let mut ancestors = Vec::new();
        for r in 0..8 {
            let mut mask = 1u32 << r;
            let mut at = spec[r].1;
            while r > 0 {
                mask |= 1u32 << at;
                if at == 0 {
                    break;
                }
                at = spec[at].1;
            }
            ancestors.push(mask);
        }
        (tree_tokens, ancestors, depths)
    };
    let mut tree_tokens = tree_tokens;
    let mut ancestors = ancestors;
    let mut depths = depths;
    if std::env::var_os("OXIDE_PROFILE_PREENC").is_some() {
        model.pre_encode_tree_verify()?;
        println!("preencoded pending");
    }
    if let Ok(spec) = std::env::var("OXIDE_PROFILE_SPEC") {
        let parse = |prefix: &str| -> Vec<u32> {
            spec.split(';').find_map(|part| part.strip_prefix(prefix)).unwrap()
                .split(',').map(|v| v.parse().unwrap()).collect()
        };
        tree_tokens = parse("t=");
        ancestors = parse("a=");
        depths = parse("d=").into_iter().map(|v| v as u16).collect();
        println!("spec tree tokens={tree_tokens:?} ancestors={ancestors:?} depths={depths:?}");
    }
    if std::env::var_os("OXIDE_PROFILE_SWITCH").is_some() {
        let full_t = [9764u32, 728, 22903, 579, 279, 15060, 708, 22903];
        let full_a = [1u32, 3, 7, 9, 23, 35, 67, 163];
        let full_d = [0u16, 1, 2, 1, 3, 2, 2, 3];
        let _ = model.forward_verify_tree_tokens_taps(&full_t, &full_a, &full_d)?;
        if std::env::var_os("OXIDE_PROFILE_PREFILL_MID").is_some() {
            model.reset_for_reuse();
            let _ = model.prefill(&tokens)?;
            println!("mid prefill done");
        }
        model.pre_encode_tree_verify()?;
        println!("switched warm8 + preencoded pending");
    }
    if std::env::var_os("OXIDE_PROFILE_WARM8").is_some() {
        let _ = model.forward_verify_tree_tokens_taps(&tree_tokens, &ancestors, &depths)?;
        println!("warmed full tree rows={}", tree_tokens.len());
    }
    if let Some(rows) = std::env::var("OXIDE_PROFILE_ROWS").ok().and_then(|v| v.parse::<usize>().ok()) {
        let keep = rows.clamp(1, tree_tokens.len());
        tree_tokens.truncate(keep);
        ancestors.truncate(keep);
        depths.truncate(keep);
        println!("truncated tree to {keep} rows ancestors={ancestors:?} depths={depths:?}");
    }
    let _ = model.forward_verify_tree_tokens_taps(&tree_tokens, &ancestors, &depths)?;
    if let Some((counts, padded)) = model.tree_counts() {
        let active = counts.iter().filter(|&&c| c > 0).count();
        let total: u32 = counts.iter().sum();
        let maxc = counts.iter().copied().max().unwrap_or(0);
        let lastp = padded.last().copied().unwrap_or(0);
        println!(
            "tree last layer active={active} total={total} max={maxc} padded_end={lastp} counts={counts:?}"
        );
    }
    let time =
        |model: &mut Qwen4Model, reps: usize| -> Result<(f64, f64), Box<dyn std::error::Error>> {
            let started = Instant::now();
            let mut gpu = 0.0f64;
            for _ in 0..reps {
                let _ = model.forward_verify_tree_tokens_taps(&tree_tokens, &ancestors, &depths)?;
                gpu += model.last_timing().map_or(0.0, |t| t.device_s);
            }
            Ok((
                started.elapsed().as_secs_f64() * 1e3 / reps as f64,
                gpu * 1e3 / reps as f64,
            ))
        };
    let (full, full_gpu) = time(&mut model, reps)?;
    println!(
        "profile all {full:.2}ms gpu {full_gpu:.2}ms per {}-row tree verify",
        tree_tokens.len()
    );
    let mut names = model.verify_tree_names();
    names.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
    for (name, count) in names.iter().take(top) {
        model.set_filter(Some(name));
        // Drain the command pre-encoded under the previous filter.
        let _ = model.forward_verify_tree_tokens_taps(&tree_tokens, &ancestors, &depths)?;
        let seconds = time(&mut model, 3);
        model.set_filter(None);
        match seconds {
            Ok((ms, gpu)) => println!("profile {name} {ms:.2}ms gpu {gpu:.2}ms count={count}"),
            Err(error) => println!("profile {name} error={error}"),
        }
    }
    Ok(())
}
