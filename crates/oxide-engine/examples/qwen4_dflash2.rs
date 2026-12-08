//! Runs the `DFlash2` block draft against the plain greedy loop.
//!
//! The draft only proposes; the target verifies every token, so the two token
//! sequences have to be identical. Any difference here is a driver bug, not a
//! draft quality problem.

use std::path::Path;
use std::time::Instant;

use oxide_io::Tokenizer;

use oxide_engine::dflash2::{Dflash2Config, Dflash2Proposer};
use oxide_engine::qwen4::Qwen4Model;
use oxide_engine::spec::{LanguageModel, SpecConfig, SpecDecoder, argmax};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let target_dir = args
        .next()
        .ok_or("usage: qwen4_dflash2 <target> <draft> [tokens]")?;
    let draft_dir = args
        .next()
        .ok_or("usage: qwen4_dflash2 <target> <draft> [tokens]")?;
    let tokens: usize = args
        .next()
        .map_or(Ok(24), |value| value.parse())
        .map_err(|_| "token count")?;
    // Real prose, so the draft is measured on the distribution it was trained for.
    let tokenizer = Tokenizer::from_dir(Path::new(&target_dir))?;
    let text = "The quick brown fox jumps over the lazy dog. A metal engine on Apple silicon reads its own shards and writes tokens. Speculative decoding drafts a few tokens, then the target verifies every one before it leaves the stream.";
    let prompt: Vec<u32> = tokenizer.encode(text)?.into_iter().take(48).collect();
    println!("prompt {} tokens", prompt.len());

    // The draft config names the target layers whose attention input it reads.
    let config = Dflash2Config::from_dir(Path::new(&draft_dir))?;
    // A shift of one reads the next layer's stage input instead, which is how a
    // "before layer i" capture maps onto a layer's own input.
    let shift: usize = args
        .next()
        .map_or(Ok(0), |value| value.parse())
        .map_err(|_| "layer shift")?;
    let layers: Vec<usize> = config.taps.iter().map(|layer| layer + shift).collect();
    let mut model = Qwen4Model::load_with_taps(Path::new(&target_dir), &layers)?;
    let taps = model.tap_layers();
    println!("tapped layers {taps:?}, {} taps wide", config.hidden);

    // Baseline: the plain greedy loop the spec path must match.
    model.reset();
    let started = Instant::now();
    // Same path as the speculative arm: a no-tap batch prefill uses different kernels.
    let (mut logits, _) = model.prefill_taps(&prompt)?;
    let prefill = started.elapsed();
    let first = Instant::now();
    let mut greedy = Vec::with_capacity(tokens);
    for index in 0..tokens {
        let token = argmax(&logits);
        greedy.push(token);
        if index + 1 < tokens {
            let (next, _) = model.forward_attn_taps(token)?;
            logits = next;
        }
    }
    let decode = first.elapsed();
    println!(
        "greedy {:.1} tok/s (prefill {:.0} ms, decode {:.0} ms)",
        tokens as f64 / decode.as_secs_f64(),
        prefill.as_secs_f64() * 1e3,
        decode.as_secs_f64() * 1e3
    );

    // Same prompt and weights, now with the block draft in front.
    let proposer = Dflash2Proposer::load(Path::new(&draft_dir), model.weights())?;
    let bytes = proposer.bytes();
    let config = SpecConfig {
        depth: 7,
        ..SpecConfig::default()
    };
    let mut decoder = SpecDecoder::new(model, proposer, config)?;
    let started = Instant::now();
    let speculative = decoder.run(&prompt, tokens)?;
    let total = started.elapsed();
    let stats = decoder.stats();
    println!(
        "dflash2 {:.1} tok/s (total {:.0} ms, {} cycles, {} drafted, {} accepted, {} rejected, {:.2} tok/cycle)",
        tokens as f64 / total.as_secs_f64(),
        total.as_secs_f64() * 1e3,
        stats.cycles,
        stats.drafted,
        stats.accepted,
        stats.rejected,
        if stats.cycles == 0 {
            0.0
        } else {
            stats.accepted as f64 / stats.cycles as f64 + 1.0
        }
    );
    println!(
        "draft {:.2} MiB resident, {} context rows",
        bytes as f64 / (1024.0 * 1024.0),
        decoder.proposer().ctx_rows()
    );
    println!(
        "draft {:.1} ms/cycle, verify {:.1} ms/cycle",
        stats.draft_ns as f64 / 1e6 / stats.cycles.max(1) as f64,
        stats.verify_ns as f64 / 1e6 / stats.cycles.max(1) as f64
    );
    println!(
        "split block {:.1} ms/cycle, select {:.1} ms/cycle",
        decoder.proposer().block_ms() / stats.cycles.max(1) as f64,
        decoder.proposer().select_ms() / stats.cycles.max(1) as f64
    );
    println!(
        "greedy head  {greedy_head:?}",
        greedy_head = &greedy[..greedy.len().min(8)]
    );
    println!(
        "draft head   {spec_head:?}",
        spec_head = &speculative[..speculative.len().min(8)]
    );
    println!("sequences identical: {}", greedy == speculative);
    if greedy != speculative {
        println!("greedy  {greedy:?}");
        println!("drafted {speculative:?}");
        return Err("draft changed the output".into());
    }
    Ok(())
}
