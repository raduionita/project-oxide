//! Prints the indexer score and bitmap state of the last 128-row batch.

use std::path::Path;

use oxide_engine::qwen4::Qwen4Model;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args()
        .nth(1)
        .ok_or("usage: qwen4_qsa_debug <ckpt>")?;
    let corpus = std::env::args()
        .nth(2)
        .ok_or("usage: qwen4_qsa_debug <ckpt> <corpus>")?;
    let rows = std::env::args()
        .nth(3)
        .map_or(Ok(4096usize), |v| v.parse())?;
    let tokenizer = oxide_io::Tokenizer::from_dir(Path::new(&dir))?;
    let ids = tokenizer.encode(&std::fs::read_to_string(&corpus)?)?;
    let tokens: Vec<u32> = ids.iter().copied().cycle().take(rows).collect();
    let mut model = Qwen4Model::load(Path::new(&dir))?;
    // A host fallback leaves the plan buffers uninitialized, which looks like a NaN bug.
    if let Some(error) = model.gpu_error() {
        return Err(format!("resident plan unavailable: {error}").into());
    }
    println!("pre  {:?}", model.debug_qsa_indices());
    let _ = model.prefill(&tokens)?;
    println!("post {:?}", model.debug_qsa_indices());
    if let Some(guard) = model.debug_guard() {
        println!("guard entries {guard:?}");
    }
    let (scores, bitmap, words, bad, hbad, mbad, nan_logits, max_hidden, max_mixed) =
        model.debug_qsa().ok_or("no QSA plan")?;
    println!(
        "merged nonfinite={} row={} col={} head={}",
        bad.0,
        bad.1,
        bad.2,
        bad.2 / 256
    );
    println!(
        "hidden nonfinite={} row={} col={} max={max_hidden:e}",
        hbad.0, hbad.1, hbad.2
    );
    println!(
        "mixed nonfinite={} row={} col={} max={max_mixed:e}",
        mbad.0, mbad.1, mbad.2
    );
    println!("logits nonfinite={nan_logits}");
    let blocks = words * 32;
    let keep = blocks.min(4096);
    let mut nan = 0usize;
    let mut finite = 0usize;
    for value in &scores {
        if value.is_finite() {
            finite += 1;
        } else {
            nan += 1;
        }
    }
    println!(
        "blocks={blocks} words={words} scores={} finite={finite} nonfinite={nan}",
        scores.len()
    );
    let row_scores = &scores[..keep];
    println!("row0 first8 {:?}", &row_scores[..8.min(keep)]);
    let mut empty = 0usize;
    let mut min_bits = usize::MAX;
    let mut max_bits = 0usize;
    for row in 0..128 {
        let mut count = 0usize;
        for w in 0..words {
            count += bitmap[row * words + w].count_ones() as usize;
        }
        if count == 0 {
            empty += 1;
        }
        min_bits = min_bits.min(count);
        max_bits = max_bits.max(count);
    }
    println!("bitmap rows=128 empty={empty} min_bits={min_bits} max_bits={max_bits}");

    // Stage bisect: the first step limit at which the guard turns 0xFF.
    let names = model.debug_batch_steps();
    let Some(mark) = names.iter().position(|name| *name == "mark_u32") else {
        println!("no mark step");
        return Ok(());
    };
    let baseline = mark + 20;
    let full = names.len();
    let mut best = full;
    let (mut lo, mut hi) = (baseline, full);
    while lo < hi {
        let mid = usize::midpoint(lo, hi);
        model.set_debug_step_limit(Some(mid));
        model.reset();
        let _ = model.prefill(&tokens);
        let guard = model.debug_qsa_indices().map_or([0u8; 16], |entry| entry.3);
        model.set_debug_step_limit(None);
        let bad = guard.iter().all(|byte| *byte == 0xFF);
        println!(
            "limit={mid} bad={bad} name={:?}",
            names.get(mid.saturating_sub(1))
        );
        if bad {
            best = mid;
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    println!(
        "first_bad_limit={best} step={:?}",
        names.get(best.saturating_sub(1))
    );
    Ok(())
}
