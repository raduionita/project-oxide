//! Runs block verify through `SpecDecoder` on self-generated text, not a pattern.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use oxide_engine::dflash2::{Dflash2Config, Dflash2Proposer};
use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use oxide_engine::spec::{NgramProposer, Proposer, SpecConfig, SpecDecoder, argmax};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .ok_or("usage: qwen4_spec <checkpoint> [pattern] [generated] [tokens] [depth]")?;
    let pattern_len = args.next().map_or(Ok(256usize), |v| v.parse())?;
    let generated_len = args.next().map_or(Ok(256usize), |v| v.parse())?;
    let gen_len = args.next().map_or(Ok(128usize), |v| v.parse())?;
    let depth = args.next().map_or(Ok(16usize), |v| v.parse())?;
    let flags: Vec<String> = args.collect();
    let check = flags.iter().any(|f| f == "check");
    let context = flags
        .iter()
        .find_map(|arg| arg.strip_prefix("ctx="))
        .map(str::parse::<usize>)
        .transpose()?;
    let prompt_file = flags
        .iter()
        .find_map(|arg| arg.strip_prefix("prompt="))
        .map(str::to_owned);
    // A draft directory selects the DFlash2 proposer and its tap layers.
    let draft_dir = flags
        .iter()
        .find_map(|arg| arg.strip_prefix("draft="))
        .map(str::to_owned);
    let pattern = [220u32, 15, 42, 7, 1234, 99, 8, 77];
    // A real corpus keeps the ngram proposal and routing realistic.
    let mut tokens: Vec<u32> = if let Some(path) = &prompt_file {
        let tokenizer = oxide_io::Tokenizer::from_dir(Path::new(&dir))?;
        let ids = tokenizer.encode(&std::fs::read_to_string(path)?)?;
        if ids.is_empty() {
            return Err("prompt file encoded to zero tokens".into());
        }
        ids.iter().copied().cycle().take(pattern_len).collect()
    } else {
        pattern.iter().copied().cycle().take(pattern_len).collect()
    };

    let taps = match &draft_dir {
        Some(draft) => Dflash2Config::from_dir(Path::new(draft))?.taps,
        None => Vec::new(),
    };
    let mut model = match (context, taps.is_empty()) {
        (Some(ctx), false) => {
            let weights = Arc::new(Qwen4Weights::load(Path::new(&dir))?);
            Qwen4Model::from_weights_with_context_taps(weights, ctx, &taps)
        }
        (None, false) => Qwen4Model::load_with_taps(Path::new(&dir), &taps)?,
        (Some(ctx), true) => Qwen4Model::load_with_context(Path::new(&dir), ctx)?,
        (None, true) => Qwen4Model::load(Path::new(&dir))?,
    };
    // The prompt is the model's own continuation, so it does not repeat.
    let mut logits = model.prefill(&tokens)?;
    let started = Instant::now();
    for _ in 0..generated_len {
        let token = argmax(&logits);
        tokens.push(token);
        logits = model.forward(token)?;
    }
    let plain_ms = started.elapsed().as_secs_f64() * 1000.0 / generated_len as f64;
    println!(
        "plain decode {} tokens at {:.2}ms each = {:.1} tok/s",
        generated_len,
        plain_ms,
        1000.0 / plain_ms
    );

    let prompt_len = tokens.len();
    // A greedy replay of the same length is what block verify must reproduce.
    let reference = if check {
        model.reset();
        let mut walk = model.prefill(&tokens)?;
        let mut out = Vec::with_capacity(gen_len);
        for _ in 0..gen_len {
            let token = argmax(&walk);
            out.push(token);
            walk = model.forward(token)?;
        }
        Some(out)
    } else {
        None
    };
    // Two-token windows only; unigram matches draft arbitrary continuations.
    // A 131K prompt holds up to 131K distinct bigrams, so the index must not clear at 65K.
    // The block size is the verify width, not a tree depth; run_block takes it directly.
    let spec_config = SpecConfig::off();
    let proposer: Box<dyn Proposer> = if let Some(draft) = &draft_dir {
        Box::new(Dflash2Proposer::load(Path::new(draft), model.weights())?)
    } else {
        Box::new(NgramProposer::new(2, 2, depth).with_capacity(1 << 18))
    };
    let mut decoder = SpecDecoder::new(model, proposer, spec_config)?;
    let started = Instant::now();
    let produced = decoder.run_block(&tokens, gen_len, depth)?;
    let seconds = started.elapsed().as_secs_f64();
    let stats = decoder.stats();
    let timings = decoder.timings();
    // The protocol counts generation, not the prompt prefill.
    let decode_s = timings.decode.as_secs_f64().max(1e-9);
    println!(
        "block verify prompt={} rows<= {} tokens={} seconds={seconds:.3} decode_seconds={decode_s:.3} tps={:.1}",
        prompt_len,
        depth + 1,
        produced.len(),
        produced.len() as f64 / decode_s
    );
    println!(
        "acceptance per_cycle={:.2} drafted={} accepted={} rejected={} bonus={} ratio={:.2}",
        stats.tokens_per_cycle(),
        stats.drafted,
        stats.accepted,
        stats.rejected,
        stats.bonus,
        stats.acceptance()
    );
    println!(
        "split draft={:.0}ms verify={:.0}ms replay={:.0}ms other={:.0}ms",
        stats.draft_ns as f64 / 1e6,
        stats.verify_ns as f64 / 1e6,
        stats.replay_ns as f64 / 1e6,
        decode_s * 1e3 - (stats.draft_ns + stats.verify_ns + stats.replay_ns) as f64 / 1e6
    );
    println!(
        "phases prefill={:.0}ms decode={:.0}ms total={:.0}ms last_token={}",
        timings.prefill.as_secs_f64() * 1000.0,
        timings.decode.as_secs_f64() * 1000.0,
        timings.total.as_secs_f64() * 1000.0,
        produced.last().copied().unwrap_or(0)
    );
    // The greedy continuation of the same prompt is the exact reference.
    let greedy = &tokens[prompt_len..];
    let agree = greedy
        .iter()
        .zip(produced.iter())
        .take(gen_len)
        .all(|(want, got)| want == got);
    println!("greedy_match={agree}");
    if let Some(reference) = reference {
        let first_diff = reference
            .iter()
            .zip(produced.iter())
            .position(|(want, got)| want != got);
        println!(
            "check match={} first_diff={:?}",
            first_diff.is_none(),
            first_diff
        );
    }
    Ok(())
}
