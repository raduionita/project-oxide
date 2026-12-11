//! Checks snapshot restore is bitwise and spec depths match plain greedy.

use std::path::Path;
use std::time::Instant;

use oxide_engine::qwen4::Qwen4Model;
use oxide_engine::spec::{NgramProposer, SpecConfig, SpecDecoder, Verifier, argmax};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args()
        .nth(1)
        .ok_or("usage: qwen4_spec <checkpoint>")?;
    let prompt = [220u32, 15, 42, 7, 1234, 99, 8, 77];

    // Snapshot self-check: replaying from a restored state must match bitwise.
    let mut model = Qwen4Model::load(Path::new(&dir))?;
    let mut token = 220u32;
    for _ in 0..4 {
        let logits = model.forward(token)?;
        token = argmax(&logits);
    }
    let blob = model.snapshot_state()?;
    let mut inputs = Vec::new();
    let mut first_run = Vec::new();
    for _ in 0..4 {
        let logits = model.forward(token)?;
        inputs.push(token);
        token = argmax(&logits);
        first_run.push((token, logits[token as usize]));
    }
    model.restore_state(&blob)?;
    let mut second_run = Vec::new();
    for input in &inputs {
        let logits = model.forward(*input)?;
        let next = argmax(&logits);
        second_run.push((next, logits[next as usize]));
    }
    assert_eq!(first_run, second_run, "snapshot restore diverged");
    println!(
        "snapshot     {} bytes restored, replay bitwise equal, tokens {:?}",
        blob.len(),
        first_run
            .iter()
            .map(|(token, _)| *token)
            .collect::<Vec<_>>()
    );
    drop(model);

    // Depth 0 is the plain greedy loop; depth 3 must emit the same tokens.
    let plain = run_depth(&dir, &prompt, 0)?;
    let spec = run_depth(&dir, &prompt, 3)?;
    assert_eq!(plain.0, spec.0, "spec output diverged from plain greedy");
    println!("depth 0      {:.1} tok/s tokens {:?}", plain.1, plain.0);
    println!("depth 3      {:.1} tok/s tokens {:?}", spec.1, spec.0);
    println!(
        "spec         {} cycle(s) · {} drafted · {} accepted ({:.1}%) · {} rejected · {:.2} token(s)/cycle",
        spec.2.cycles,
        spec.2.drafted,
        spec.2.accepted,
        spec.2.acceptance() * 100.0,
        spec.2.rejected,
        spec.2.tokens_per_cycle()
    );
    Ok(())
}

/// Runs one spec arm on a fresh model and returns tokens, tok/s and stats.
fn run_depth(
    dir: &str,
    prompt: &[u32],
    depth: usize,
) -> Result<(Vec<u32>, f64, oxide_engine::spec::SpecStats), Box<dyn std::error::Error>> {
    let model = Qwen4Model::load(Path::new(dir))?;
    let config = SpecConfig {
        depth,
        verifier: Verifier::Exact,
        greedy_tail: true,
    };
    let proposer = NgramProposer::new(4, 2, depth.max(1));
    let mut decoder = SpecDecoder::new(model, proposer, config)?;
    let started = Instant::now();
    let tokens = decoder.run(prompt, 64)?;
    let elapsed = started.elapsed().as_secs_f64();
    let tok_s = tokens.len() as f64 / elapsed.max(0.001);
    Ok((tokens, tok_s, decoder.stats()))
}
