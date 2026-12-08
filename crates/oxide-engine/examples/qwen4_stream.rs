//! Loads Qwen4 with a small expert arena and optionally stages every slot.

use std::path::Path;
use std::process::Command;
use std::time::Instant;

use oxide_engine::qwen4::Qwen4Model;
use oxide_io::SlabIndex;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .ok_or("usage: qwen4_stream <checkpoint> [slots] [slab] [skip]")?;
    let slots = args.next().map_or(Ok(4usize), |value| value.parse())?;
    let slab = args.next();
    let mode = args.next().unwrap_or_default();
    let skip = mode == "skip";
    let compare = mode == "compare";
    let predict = mode == "predict";
    let dense = mode == "dense";
    let chunked = mode == "chunk";
    let report = mode == "report";
    let rounds = args.next().map_or(Ok(1usize), |value| value.parse())?;
    let hold = args.next().is_some_and(|value| value == "hold");
    let budget_gib = args.next().map_or(Ok(0u64), |value| value.parse())?;
    let ctx = args
        .next()
        .map_or(Ok(0usize), |value| parse_context(&value))?;
    let read_mib = args.next().map_or(Ok(0u64), |value| value.parse())?;
    let chunk = args.next().map_or(Ok(8usize), |value| value.parse())?;
    let baseline = rss_mib();
    println!("rss baseline {baseline} MiB");
    if mode == "slabonly" {
        // Slab-only load: config and tokenizer from the dir, weights from the slab.
        let slab_path = slab.ok_or("slabonly needs a slab path")?;
        let (index, reader) = SlabIndex::open(Path::new(&slab_path))?;
        let mut model = Qwen4Model::load_with_dense_slab(
            Path::new(&dir),
            Path::new(&slab_path),
            slots,
            if ctx == 0 { 131_072 } else { ctx },
        )?;
        let mut token = 220u32;
        let mut tokens = Vec::new();
        for _ in 0..rounds.max(4) {
            let logits = model.forward_streamed(token, &index, &reader)?;
            token = top_token(&logits).map_or(token, |(index, _)| index as u32);
            tokens.push(token);
        }
        let (hits, misses) = model.ple_cache_stats();
        let preads: u64 = model.ple_table_stats().iter().map(|table| table.2).sum();
        println!("slabonly tokens {tokens:?}, ple hits {hits} misses {misses} preads {preads}");
        return Ok(());
    }
    // A zero context keeps the checkpoint maximum.
    let mut model = if ctx > 0 {
        Qwen4Model::load_with_slots_context(Path::new(&dir), slots, ctx)?
    } else {
        Qwen4Model::load_with_slots(Path::new(&dir), slots)?
    };
    let resident = rss_mib();
    let (weights, kv, scratch, cache) = model.memory_ledger();
    println!(
        "rss after load {resident} MiB, context {}, ledger weights {} MiB kv {} MiB scratch {} MiB cache {} MiB",
        model.context(),
        weights >> 20,
        kv >> 20,
        scratch >> 20,
        cache >> 20
    );
    if budget_gib > 0 {
        // Leave a 512 MiB reserve for stacks and driver state outside the ledger.
        let cap = budget_gib * 1024;
        let cache = cap.saturating_sub(resident).saturating_sub(512);
        model.set_expert_cache_bytes((cache as usize) << 20)?;
        println!(
            "budget {budget_gib} GiB, resident {resident} MiB, cache {cache} MiB, cap {cap} MiB"
        );
        let (weights, kv, scratch, cache) = model.memory_ledger();
        println!(
            "ledger weights {weights} kv {kv} scratch {scratch} cache {cache} total {} bytes",
            weights + scratch + cache
        );
    }
    let config = model.config().clone();
    println!(
        "loaded {} layers, {} experts, {} slots per layer, hidden {}, intermediate {}",
        config.layers,
        config.experts,
        model.expert_slots(),
        config.hidden,
        config.moe_intermediate
    );
    assert_eq!(model.expert_slots(), slots);
    assert!(slots <= config.experts);

    // A small arena stages only the experts each router chooses.
    if let Some(slab) = slab {
        if chunked {
            let (index, reader) = SlabIndex::open(Path::new(&slab))?;
            if read_mib > 0 {
                reader.set_budget(read_mib << 20);
            }
            run_chunk(&mut model, &index, &reader, chunk)?;
            return Ok(());
        }
        if report {
            let (index, reader) = SlabIndex::open(Path::new(&slab))?;
            if read_mib > 0 {
                reader.set_budget(read_mib << 20);
            }
            run_report(&mut model, &index, &reader, rounds)?;
            return Ok(());
        }
        if dense {
            run_dense(model, &dir, &slab, slots, ctx, read_mib)?;
            return Ok(());
        }
        // Scope the slab handles so teardown sampling excludes their pages.
        {
            let (index, reader) = SlabIndex::open(Path::new(&slab))?;
            if read_mib > 0 {
                reader.set_budget(read_mib << 20);
            }
            println!("read budget {} MiB", reader.budget() >> 20);
            if compare {
                compare_modes(&mut model, &index, &reader, slots, &config)?;
            } else if predict {
                if slots >= config.experts {
                    return Err("predict mode needs a streamed arena".into());
                }
                // A varied sequence forces routing changes the predictor has to follow.
                let tokens = [220u32, 15, 220, 42, 7, 1234, 220, 99, 8, 77];
                let started = Instant::now();
                let mut logits = Vec::new();
                for token in tokens {
                    logits = model.forward_streamed(token, &index, &reader)?;
                }
                let top = logits
                    .iter()
                    .enumerate()
                    .max_by(|left, right| left.1.total_cmp(right.1));
                let (checks, hits, prefetched) = model.predictor_stats();
                let accuracy = if checks == 0 {
                    0.0
                } else {
                    hits as f64 * 100.0 / checks as f64
                };
                println!(
                    "predict {} tokens in {:.1?}, top token {top:?}, checks {checks} hits {hits} accuracy {accuracy:.1}%, prefetch {prefetched} regions",
                    tokens.len(),
                    started.elapsed()
                );
                let (hits, misses, evictions, bytes) = model.expert_cache_stats();
                println!(
                    "cache hits {hits} misses {misses} evictions {evictions} used {bytes} bytes"
                );
                let (shits, smisses, sevicts, prefetch) = model.expert_slot_stats();
                println!(
                    "slots hits {shits} misses {smisses} evictions {sevicts} prefetch {prefetch}"
                );
            } else if !skip {
                if slots >= config.experts {
                    for layer in 0..config.layers {
                        for expert in 0..slots {
                            model.upload_expert(&index, &reader, layer, expert, expert)?;
                        }
                        let table = (0..config.experts as u32).collect::<Vec<_>>();
                        model.set_expert_slots(layer, &table)?;
                    }
                }
                for round in 0..rounds {
                    model.reset();
                    let started = Instant::now();
                    let logits = if slots < config.experts {
                        model.forward_streamed(220, &index, &reader)?
                    } else {
                        model.forward(220)?
                    };
                    let top = logits
                        .iter()
                        .enumerate()
                        .max_by(|left, right| left.1.total_cmp(right.1));
                    println!(
                        "forward {round} tokens {}, top token {:?} in {:.1?}",
                        logits.len(),
                        top,
                        started.elapsed()
                    );
                    let (hits, misses, evictions, bytes) = model.expert_cache_stats();
                    println!(
                        "cache hits {hits} misses {misses} evictions {evictions} used {bytes} bytes"
                    );
                    let (shits, smisses, sevicts, prefetch) = model.expert_slot_stats();
                    println!(
                        "slots hits {shits} misses {smisses} evictions {sevicts} prefetch {prefetch}"
                    );
                    let (checks, hits, prefetched) = model.predictor_stats();
                    println!("predictor checks {checks} hits {hits} prefetch {prefetched}");
                    println!("rss after forward {round} {} MiB", rss_mib());
                }
            }
        }
    }
    model.release_memory();
    println!("cache after release {:?}", model.expert_cache_stats());
    println!("rss after release {} MiB", rss_mib());
    drop(model);
    println!("rss after drop {} MiB", rss_mib());
    if hold {
        println!("holding pid {}", std::process::id());
        std::thread::sleep(std::time::Duration::from_secs(30));
    }
    Ok(())
}

/// Runs the same tokens through the prompt and decode policies and compares logits.
fn compare_modes(
    model: &mut Qwen4Model,
    index: &SlabIndex,
    reader: &oxide_io::SlabReader,
    slots: usize,
    config: &oxide_engine::qwen4::Qwen4Config,
) -> Result<(), Box<dyn std::error::Error>> {
    if slots >= config.experts {
        println!("compare needs a streamed arena, not a fully resident one");
        return Ok(());
    }
    let tokens = [220u32, 220, 220, 220];
    model.reset();
    let started = Instant::now();
    let prompt = model.prefill_streamed(&tokens, index, reader)?;
    let prompt_time = started.elapsed();
    let (hits, misses, evictions, bytes) = model.expert_cache_stats();
    let (shits, smisses, sevicts, prefetch) = model.expert_slot_stats();
    println!(
        "prompt {} tokens in {:.1?}, cache hits {hits} misses {misses} evictions {evictions} used {bytes} bytes",
        tokens.len(),
        prompt_time
    );
    println!("prompt slots hits {shits} misses {smisses} evictions {sevicts} prefetch {prefetch}");

    model.reset();
    let started = Instant::now();
    let mut decode = Vec::new();
    for token in tokens {
        decode = model.forward_streamed(token, index, reader)?;
    }
    let decode_time = started.elapsed();
    let (hits, misses, evictions, bytes) = model.expert_cache_stats();
    let (shits, smisses, sevicts, prefetch) = model.expert_slot_stats();
    println!(
        "decode {} tokens in {:.1?}, cache hits {hits} misses {misses} evictions {evictions} used {bytes} bytes",
        tokens.len(),
        decode_time
    );
    println!("decode slots hits {shits} misses {smisses} evictions {sevicts} prefetch {prefetch}");
    // Slot placement and cache state must not change a result.
    let diff = prompt
        .iter()
        .zip(&decode)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0f32, f32::max);
    println!(
        "prompt and decode bitwise equal {}, max abs diff {diff}",
        prompt == decode
    );
    Ok(())
}

/// Runs greedy streamed tokens and prints the expert streaming report numbers.
fn run_report(
    model: &mut Qwen4Model,
    index: &SlabIndex,
    reader: &oxide_io::SlabReader,
    count: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    if count == 0 {
        return Err("report needs at least one token".into());
    }
    model.reset();
    // Warm up outside the samples so first-touch staging does not skew p99.
    let mut token = 220u32;
    for _ in 0..2 {
        let logits = model.forward_streamed(token, index, reader)?;
        token = top_token(&logits).map_or(token, |(at, _)| at as u32);
    }
    let (cache_h, cache_m, cache_e, _) = model.expert_cache_stats();
    let (slot_h, slot_m, slot_e, _) = model.expert_slot_stats();
    let (checks, pred_h, prefetched) = model.predictor_stats();
    let bytes0 = reader.bytes_read();
    let calls0 = reader.read_calls();
    let mut samples = Vec::with_capacity(count);
    for _ in 0..count {
        let started = Instant::now();
        let logits = model.forward_streamed(token, index, reader)?;
        samples.push(started.elapsed().as_secs_f64() * 1e3);
        token = top_token(&logits).map_or(token, |(at, _)| at as u32);
    }
    samples.sort_by(f64::total_cmp);
    let at = |quantile: f64| {
        let rank = (quantile * samples.len() as f64).ceil() as usize;
        samples[rank.clamp(1, samples.len()) - 1]
    };
    let (ch, cm, ce, _) = model.expert_cache_stats();
    let (sh, sm, se, _) = model.expert_slot_stats();
    let (checks2, pred_h2, prefetched2) = model.predictor_stats();
    let tokens = count as f64;
    let read_bytes = reader.bytes_read() - bytes0;
    let host_rate = rate(ch - cache_h, cm - cache_m);
    let slot_rate = rate(sh - slot_h, sm - slot_m);
    println!(
        "report {count} tokens median {:.2} ms p99 {:.2} ms max {:.2} ms, ssd {} bytes ({:.0}/token) in {} reads ({:.1}/token), host cache hits {} misses {} evictions {} hit rate {host_rate:.1}%, slots hits {} misses {} evictions {} hit rate {slot_rate:.1}%, evictions/token {:.2}, predictor checks {} hits {} prefetch {}",
        at(0.5),
        at(0.99),
        samples[samples.len() - 1],
        read_bytes,
        read_bytes as f64 / tokens,
        reader.read_calls() - calls0,
        (reader.read_calls() - calls0) as f64 / tokens,
        ch - cache_h,
        cm - cache_m,
        ce - cache_e,
        sh - slot_h,
        sm - slot_m,
        se - slot_e,
        (ce - cache_e) as f64 / tokens,
        checks2 - checks,
        pred_h2 - pred_h,
        prefetched2 - prefetched,
    );
    Ok(())
}

/// Hit percentage with an empty denominator reading as zero.
fn rate(hits: u64, misses: u64) -> f64 {
    let total = hits + misses;
    if total == 0 {
        0.0
    } else {
        hits as f64 * 100.0 / total as f64
    }
}

/// Compares a layer-major chunk against the single-token loop.
fn run_chunk(
    model: &mut Qwen4Model,
    index: &SlabIndex,
    reader: &oxide_io::SlabReader,
    chunk: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let planned = model.prefill_chunk_size();
    let len = chunk.min(planned);
    if len == 0 {
        return Err("chunked prefill plan is missing".into());
    }
    let pattern = [220u32, 15, 42, 7, 1234, 99, 8, 77];
    let tokens = (0..len)
        .map(|at| pattern[at % pattern.len()])
        .collect::<Vec<_>>();
    let (groups, experts, regions) = model.prefill_union_stats();
    let (hits, misses, evictions, prefetched) = model.expert_slot_stats();
    model.reset();
    let started = Instant::now();
    let chunked = model.prefill_chunk(&tokens, index, reader)?;
    let chunk_time = started.elapsed();
    let (groups2, experts2, regions2) = model.prefill_union_stats();
    let (hits2, misses2, evictions2, prefetched2) = model.expert_slot_stats();
    println!(
        "chunk {} tokens in {chunk_time:.1?}, top {:?}, union groups {} experts {} regions {}, slots hits {} misses {} evictions {} prefetch {}",
        len,
        top_token(&chunked),
        groups2 - groups,
        experts2 - experts,
        regions2 - regions,
        hits2 - hits,
        misses2 - misses,
        evictions2 - evictions,
        prefetched2 - prefetched
    );
    // Lookups saved by reading each unique PLE row once per chunk.
    let lookups = len * 16;
    let unique = model.ple_chunk_unique_rows();
    println!(
        "ple chunk unique rows {unique} of {lookups} lookups, {} row reads saved",
        lookups.saturating_sub(unique)
    );
    model.reset();
    let started = Instant::now();
    let sequential = model.prefill_streamed(&tokens, index, reader)?;
    let sequential_time = started.elapsed();
    let diff = chunked
        .iter()
        .zip(&sequential)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0f32, f32::max);
    println!(
        "sequential {} tokens in {sequential_time:.1?}, top {:?}, bitwise equal {}, max abs diff {diff}",
        len,
        top_token(&sequential),
        chunked == sequential
    );
    Ok(())
}

/// Compares a dense-streamed arm against the same checkpoint loaded eagerly.
fn run_dense(
    mut model: Qwen4Model,
    dir: &str,
    slab: &str,
    slots: usize,
    ctx: usize,
    read_mib: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let (index, reader) = SlabIndex::open(Path::new(slab))?;
    if read_mib > 0 {
        reader.set_budget(read_mib << 20);
    }
    let context = if ctx > 0 { ctx } else { model.context() };
    let tokens = [220u32, 15, 42, 7, 1234];
    model.reset();
    let mut eager = Vec::new();
    let started = Instant::now();
    for token in tokens {
        eager = model.forward_streamed(token, &index, &reader)?;
    }
    let eager_time = started.elapsed();
    let (weights, kv, scratch, cache) = model.memory_ledger();
    println!(
        "eager {} tokens in {eager_time:.1?}, top {:?}, ledger weights {} MiB kv {} MiB scratch {} MiB cache {} MiB",
        tokens.len(),
        top_token(&eager),
        weights >> 20,
        kv >> 20,
        scratch >> 20,
        cache >> 20
    );
    model.release_memory();
    drop(model);

    let mut streamed =
        Qwen4Model::load_with_dense_slab(Path::new(dir), Path::new(slab), slots, context)?;
    let (weights, kv, scratch, cache) = streamed.memory_ledger();
    println!(
        "dense ledger weights {} MiB kv {} MiB scratch {} MiB cache {} MiB",
        weights >> 20,
        kv >> 20,
        scratch >> 20,
        cache >> 20
    );
    streamed.reset();
    let mut logits = Vec::new();
    let started = Instant::now();
    for token in tokens {
        logits = streamed.forward_streamed(token, &index, &reader)?;
    }
    let dense_time = started.elapsed();
    let diff = eager
        .iter()
        .zip(&logits)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0f32, f32::max);
    println!(
        "dense {} tokens in {dense_time:.1?}, top {:?}, reads {} bytes, events {} value {}, bitwise equal {}, max abs diff {diff}",
        tokens.len(),
        top_token(&logits),
        streamed.dense_reads(),
        streamed.dense_events(),
        streamed.dense_event_value(),
        eager == logits
    );
    streamed.release_memory();
    println!("rss after dense release {} MiB", rss_mib());
    Ok(())
}

fn top_token(logits: &[f32]) -> Option<(usize, f32)> {
    logits
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(index, value)| (index, *value))
}

/// Parses a context length such as `32K` or `131072`.
fn parse_context(value: &str) -> Result<usize, Box<dyn std::error::Error>> {
    let upper = value.trim().to_ascii_uppercase();
    let parsed = match upper.strip_suffix('K') {
        Some(number) => number.parse::<usize>()? * 1024,
        None => upper.parse::<usize>()?,
    };
    Ok(parsed)
}

fn rss_mib() -> u64 {
    let pid = std::process::id().to_string();
    let output = Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .ok();
    output
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|text| text.trim().parse::<u64>().ok())
        .map_or(0, |kb| kb / 1024)
}
