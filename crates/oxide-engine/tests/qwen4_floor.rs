//! Qwen4 4-bit floor: the GPU plan has to stay inside the host reference.
//!
//! This one is heavy, so it is ignored by default. It needs the 32 GB
//! `Qwen4-35B-A3B` 4-bit snapshot in the HF cache and an A-series GPU:
//!
//! ```text
//! cargo test --release -p oxide-engine --test qwen4_floor -- --ignored --nocapture
//! ```

use std::path::{Path, PathBuf};
use std::sync::Arc;

use oxide_engine::qwen4::{Qwen4Config, Qwen4Model, Qwen4Weights};
use oxide_engine::{Gate, LogitDump, LogitHeader, LogitRecord, compare};
use oxide_io::Tokenizer;

/// Three prompts of ordinary prose, so the floor scores the distribution the model ships for.
const PROMPTS: [&str; 3] = [
    "The harbour at first light is a study in patience. Gulls work the shallows while the \
     boats come back one by one, engines ticking as they cool. A man on the quay counts \
     crates and writes the totals in pencil, and the wind flips the page before he can \
     stop it. Nothing here has changed for forty years, and that is the point of it.",
    "Every compiler eventually meets a program it cannot reason about. You inline until \
     the cost model lies, you vectorize until the alignment breaks, and then you sit with \
     the assembly and wonder which pass made the mess. The answer is usually the one you \
     added last, at three in the morning, with a comment that says this is fine.",
    "To measure a kernel honestly you need three things: a pinned binary, a declared cache \
     state, and the discipline to run the other arm again. Everything else is a story. \
     Numbers drift with heat and background load, so you interleave, repeat, and report \
     the spread instead of the best run you saw on a quiet afternoon.",
];
/// Hub repo of the packed checkpoint.
const REPO: &str = "models--mlx-community--Qwen4-35B-A3B-4bit";

fn snapshot_dir() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let root = Path::new(&home)
        .join(".cache/huggingface/hub")
        .join(REPO)
        .join("snapshots");
    let mut entries: Vec<PathBuf> = std::fs::read_dir(root)
        .ok()?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.is_dir())
        .collect();
    entries.sort();
    entries.pop()
}

/// Tokenizes a prompt and keeps the first 8 ids.
fn prompt(tokenizer: &Tokenizer, text: &str) -> Vec<u32> {
    let mut ids = tokenizer.encode(text).expect("prompt tokenizes");
    ids.truncate(8);
    ids
}

fn dump(
    engine: &str,
    config: &Qwen4Config,
    revision: &str,
    rows: &[(u32, u32, Vec<f32>)],
) -> LogitDump {
    LogitDump {
        header: LogitHeader {
            model: "mlx-community/Qwen4-35B-A3B-4bit".into(),
            revision: revision.into(),
            machine: "m3-max".into(),
            dtype: "q4".into(),
            engine: engine.into(),
            vocab: config.vocab,
            records: rows.len(),
        },
        records: rows
            .iter()
            .map(|(prompt, position, logits)| LogitRecord {
                prompt: *prompt,
                position: *position,
                logits: logits.clone(),
            })
            .collect(),
    }
}

/// Scores every position of every prompt and keeps one logit row per position.
fn run(
    model: &mut Qwen4Model,
    engine: &str,
    config: &Qwen4Config,
    revision: &str,
    tokenizer: &Tokenizer,
) -> LogitDump {
    let mut rows = Vec::with_capacity(PROMPTS.len() * 8);
    for (index, text) in PROMPTS.iter().enumerate() {
        let prompt = prompt(tokenizer, text);
        let prompt_index = index as u32;
        // Every prompt starts from an empty cache.
        model.reset();
        for (position, token) in prompt.iter().enumerate() {
            let mut logits = model.forward(*token).expect("forward succeeds");
            logits.truncate(config.vocab);
            rows.push((prompt_index, position as u32, logits));
        }
    }
    dump(engine, config, revision, &rows)
}

/// Argmax with the lowest index winning ties, matching the sampler.
fn argmax(values: &[f32]) -> u32 {
    let mut best = 0usize;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best as u32
}

/// Feeds a seed and returns the greedy continuation, so both arms can be compared token for token.
fn greedy(model: &mut Qwen4Model, seed: &[u32], steps: usize, vocab: usize) -> Vec<u32> {
    model.reset();
    let mut logits = Vec::new();
    for token in seed {
        logits = model.forward(*token).expect("forward succeeds");
    }
    let mut out = Vec::with_capacity(steps);
    for _ in 0..steps {
        let mut row = logits.clone();
        row.truncate(vocab);
        let next = argmax(&row);
        out.push(next);
        logits = model.forward(next).expect("forward succeeds");
    }
    out
}

#[test]
#[ignore = "needs the 32 GB Qwen4 snapshot in the HF cache"]
fn gpu_plan_holds_the_4bit_floor() {
    const STEPS: usize = 24;
    let Some(dir) = snapshot_dir() else {
        eprintln!("no Qwen4 snapshot in the HF cache, skipping");
        return;
    };
    let revision = dir
        .file_name()
        .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
    eprintln!("snapshot {revision} from {}", dir.display());

    // One copy of the weights, two arms over it.
    let weights = Arc::new(Qwen4Weights::load(&dir).expect("weights load"));
    let config = weights.config.clone();

    let tokenizer = Tokenizer::from_dir(&dir).expect("tokenizer loads");

    let seed: Vec<u32> = tokenizer
        .encode(PROMPTS[2])
        .expect("tokenizer encodes")
        .into_iter()
        .take(8)
        .collect();
    let mut cpu = Qwen4Model::from_weights(weights.clone());
    cpu.force_cpu();
    let cpu_tokens = greedy(&mut cpu, &seed, STEPS, config.vocab);
    let reference = run(&mut cpu, "oxide-cpu", &config, &revision, &tokenizer);
    drop(cpu);

    let mut gpu = Qwen4Model::from_weights(Arc::clone(&weights));
    let gpu_tokens = greedy(&mut gpu, &seed, STEPS, config.vocab);
    let candidate = run(&mut gpu, "oxide-gpu", &config, &revision, &tokenizer);

    // Identical greedy output is the behaviour that matters for a chat turn.
    let matched = cpu_tokens
        .iter()
        .zip(&gpu_tokens)
        .filter(|(a, b)| a == b)
        .count();
    eprintln!("greedy agreement {matched}/{STEPS}");
    eprintln!("cpu tokens {cpu_tokens:?}");
    eprintln!("gpu tokens {gpu_tokens:?}");

    let floor = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/floors/qwen4-35b-a3b.json");
    let gate = Gate::read(&floor).expect("floor file parses");
    let result = compare(&reference, &candidate, gate.near_tie).expect("dumps compare");
    eprintln!(
        "records {} mean kl {:.3e} p99 kl {:.3e} nll delta {:.3e} top-1 {:.6} flips {} far {}",
        result.records,
        result.mean_kl,
        result.p99_kl,
        result.nll_delta,
        result.top1_agreement,
        result.top1_flips,
        result.far_flips,
    );

    // Long prefixes amplify float noise in this stack, so track the worst row for evidence.
    let mut worst = 0.0f32;
    let mut where_at = (0u32, 0u32);
    for (left, right) in reference.records.iter().zip(&candidate.records) {
        for (a, b) in left.logits.iter().zip(&right.logits) {
            let diff = (a - b).abs();
            if diff > worst {
                worst = diff;
                where_at = (left.prompt, left.position);
            }
        }
    }
    eprintln!(
        "worst logit diff {worst:.6} at prompt {} position {}",
        where_at.0, where_at.1
    );

    let violations = gate.violations(&result);
    assert!(violations.is_empty(), "floor violations: {violations:?}");
}
