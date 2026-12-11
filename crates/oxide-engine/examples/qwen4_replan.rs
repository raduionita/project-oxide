//! Grows a live Qwen4 KV cache through the disk spill store.
//!
//! Fills a 32K cache, spills the live prefix, re-plans to 128K, restores it,
//! and checks that a continuation matches a snapshot taken before the move.

use std::path::{Path, PathBuf};
use std::time::Instant;

use oxide_engine::qwen4::Qwen4Model;
use oxide_engine::spill::SpillStore;
use oxide_io::Tokenizer;

fn argmax(values: &[f32]) -> u32 {
    let mut best = 0usize;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best as u32
}

fn gib(bytes: usize) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .ok_or("usage: qwen4_replan <model> [tokens] [spill_dir]")?;
    let count: usize = args.next().map_or(Ok(2048), |value| value.parse())?;
    let spill_dir: PathBuf = args.next().map_or_else(
        || std::env::temp_dir().join(format!("oxide-replan-{}", std::process::id())),
        PathBuf::from,
    );
    let tokenizer = Tokenizer::from_dir(Path::new(&dir))?;
    let seed = "Oxide keeps a Metal graph for every decoder layer and replays it token by token. The KV cache is one buffer per attention layer, so a longer context only needs new buffers and a copy. ";
    let mut tokens = tokenizer.encode(seed)?;
    let unit = tokens.clone();
    // Repeat the paragraph into a long prompt for the fill pass.
    while tokens.len() < count {
        tokens.extend_from_slice(&unit);
    }
    tokens.truncate(count);

    let mut model = Qwen4Model::load_with_context(Path::new(&dir), 32 * 1024)?;
    let started = Instant::now();
    model.prefill(&tokens)?;
    let prefill = started.elapsed().as_secs_f64();
    let logits = model.logits().to_vec();
    let before = model.memory_ledger();
    println!(
        "fill tokens={} ctx={} prefill_s={:.2} position={} ledger_gib weight={:.2} kv={:.2} scratch={:.2} host={:.2}",
        tokens.len(),
        model.context(),
        prefill,
        model.position(),
        gib(before.0),
        gib(before.1),
        gib(before.2),
        gib(before.3)
    );

    // Snapshot the pre-move state, so the same continuation can be replayed.
    let blob = model.snapshot_state()?;
    let config = model.config();
    let kv_dim = config.kv_heads * config.head_dim;
    let capacity = (count * kv_dim * 4 * config.layers * 2 + (1 << 20)) as u64;
    let mut store = SpillStore::open(&spill_dir, capacity)?;
    let started = Instant::now();
    let stats = model.replan_context(&mut store, 128 * 1024)?;
    let replan = started.elapsed().as_secs_f64();
    let after = model.memory_ledger();
    let (writes, reads, evictions) = store.counters();
    println!(
        "replan {:.2}s ctx={}->{} rows={} spilled_mib={:.2} restored_mib={:.2} evicted_host={} store_bytes={} writes={writes} reads={reads} evictions={evictions}",
        replan,
        stats.before_context,
        stats.after_context,
        stats.rows,
        stats.spilled_bytes as f64 / (1u64 << 20) as f64,
        stats.restored_bytes as f64 / (1u64 << 20) as f64,
        stats.evicted_experts,
        store.bytes()
    );
    println!(
        "ledger_gib after weight={:.2} kv={:.2} scratch={:.2} host={:.2} kv_before_gib={:.2} kv_after_gib={:.2}",
        gib(after.0),
        gib(after.1),
        gib(after.2),
        gib(after.3),
        gib(before.1),
        gib(after.1)
    );

    // First arm: continue past the re-plan for a few greedy tokens.
    let steps = 16usize;
    let mut next = argmax(&logits);
    let mut live_logits = Vec::with_capacity(steps);
    let mut live_tokens = Vec::with_capacity(steps);
    for _ in 0..steps {
        let out = model.forward(next)?;
        live_tokens.push(argmax(&out));
        live_logits.push(out);
        next = *live_tokens.last().unwrap_or(&0);
    }

    // Second arm: restore the pre-move snapshot and replay the same tokens.
    model.restore_state(&blob)?;
    let mut next = argmax(&logits);
    let mut max_abs = 0.0f64;
    let mut mismatches = 0usize;
    for (step, expected) in live_logits.iter().enumerate() {
        let out = model.forward(next)?;
        if out.len() == expected.len() {
            for (left, right) in out.iter().zip(expected) {
                max_abs = max_abs.max(f64::from((left - right).abs()));
            }
        } else {
            mismatches += 1;
        }
        if argmax(&out) != live_tokens[step] {
            mismatches += 1;
        }
        next = live_tokens[step];
    }
    println!(
        "continuation steps={steps} max_abs_logit_delta={max_abs:.6} argmax_mismatches={mismatches} tokens={live_tokens:?}"
    );
    let _ = std::fs::remove_dir_all(&spill_dir);
    Ok(())
}
