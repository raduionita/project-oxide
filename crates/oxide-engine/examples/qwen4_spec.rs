//! Runs block verify through `SpecDecoder` on self-generated text, not a pattern.

use std::path::Path;
use std::time::Instant;

use oxide_engine::qwen4::Qwen4Model;
use oxide_engine::spec::{NgramProposer, SpecConfig, SpecDecoder, argmax};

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
    let pattern = [220u32, 15, 42, 7, 1234, 99, 8, 77];
    let mut tokens: Vec<u32> = pattern.iter().copied().cycle().take(pattern_len).collect();

    let mut model = Qwen4Model::load(Path::new(&dir))?;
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
    let mut decoder = SpecDecoder::new(model, NgramProposer::new(2, 1, depth), SpecConfig::off())?;
    let started = Instant::now();
    let produced = decoder.run_block(&tokens, gen_len, depth)?;
    let seconds = started.elapsed().as_secs_f64();
    let stats = decoder.stats();
    let timings = decoder.timings();
    println!(
        "block verify prompt={} rows<= {} tokens={} seconds={seconds:.3} tps={:.1}",
        prompt_len,
        depth + 1,
        produced.len(),
        produced.len() as f64 / seconds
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
        "phases prefill={:.0}ms decode={:.0}ms total={:.0}ms last_token={}",
        timings.prefill.as_secs_f64() * 1000.0,
        timings.decode.as_secs_f64() * 1000.0,
        timings.total.as_secs_f64() * 1000.0,
        produced.last().copied().unwrap_or(0)
    );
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
