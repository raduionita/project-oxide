//! Times resident prefill and decode at a fixed prompt length.

use std::path::Path;
use std::time::Instant;

use oxide_engine::qwen4::Qwen4Model;
use oxide_ops::quant_kernels::GpuAffine;

fn print_weight_copies(model: &Qwen4Model) {
    let mut totals = std::collections::BTreeMap::<&str, (usize, usize)>::new();
    let mut add = |name: &'static str, w: &GpuAffine| {
        let entry = totals.entry(name).or_default();
        entry.0 += w.w16.as_ref().map_or(0, |buffer| buffer.len());
        entry.1 += w.tiled.as_ref().map_or(0, |buffer| buffer.len())
            + w.tiled_meta.as_ref().map_or(0, |buffer| buffer.len());
    };
    let weights = model.weights();
    for layer in &weights.layers {
        if let Some(w) = &layer.gdn {
            add("gdn_in_qkv", &w.in_qkv);
            add("gdn_in_z", &w.in_z);
            add("gdn_in_ab", &w.in_a);
            add("gdn_in_ab", &w.in_b);
            add("gdn_out", &w.out_proj);
        }
        if let Some(w) = &layer.attn {
            add("attn_q", &w.q);
            add("attn_kv", &w.k);
            add("attn_kv", &w.v);
            add("attn_o", &w.o);
            if let Some(indexer) = &w.indexer {
                add("attn_indexer", &indexer.index_qk);
            }
        }
        add("shared_gate_up", &layer.moe.shared_gate);
        add("shared_gate_up", &layer.moe.shared_up);
        add("shared_down", &layer.moe.shared_down);
        if let Some(w) = &layer.ple {
            add("ple", &w.key);
            add("ple", &w.value);
        }
        for w in [&layer.attn_hc, &layer.mlp_hc] {
            add("hyper_up", &w.up);
            add("hyper_down", &w.down);
        }
    }
    add("final_mixer_up", &weights.final_mixer.up);
    add("final_mixer_down", &weights.final_mixer.down);
    add("lm_head", &weights.lm_head);
    for (name, (half, tiled)) in totals {
        println!("copies {name:16} half={half} tiled={tiled}");
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .ok_or("usage: qwen4_pp <checkpoint> [prompt_len] [decode] [profile]")?;
    let prompt_len = args.next().map_or(Ok(1024usize), |v| v.parse())?;
    let decode_len = args.next().map_or(Ok(64usize), |v| v.parse())?;
    // The profile flags ride at the end so the timing numbers stay positional.
    let rest: Vec<String> = args.collect();
    let profile = rest.iter().any(|arg| arg == "profile");
    // A pass-only run times three warm prefills without the per-kernel breakdown.
    let pass_only = rest.iter().any(|arg| arg == "pass");
    // A comma list cuts the per-kernel passes down to the names worth timing.
    let only: Vec<String> = rest
        .iter()
        .filter_map(|arg| arg.strip_prefix("only="))
        .flat_map(|list| list.split(','))
        .map(str::to_owned)
        .collect();
    let prompt_file = rest
        .iter()
        .find_map(|arg| arg.strip_prefix("prompt="))
        .map(str::to_owned);
    // A larger KV window is opt-in, so the default load stays at the 128K policy.
    let context = rest
        .iter()
        .find_map(|arg| arg.strip_prefix("ctx="))
        .map(str::parse::<usize>)
        .transpose()?;
    // A real corpus keeps routing realistic; the repeated pattern is only a fallback.
    let tokens: Vec<u32> = if let Some(path) = &prompt_file {
        let text = std::fs::read_to_string(path)?;
        let tokenizer = oxide_io::Tokenizer::from_dir(Path::new(&dir))?;
        let ids = tokenizer.encode(&text)?;
        if ids.is_empty() {
            return Err("prompt file encoded to zero tokens".into());
        }
        ids.iter().copied().cycle().take(prompt_len).collect()
    } else {
        let pattern = [220u32, 15, 42, 7, 1234, 99, 8, 77];
        pattern.iter().copied().cycle().take(prompt_len).collect()
    };
    let mut model = match context {
        Some(ctx) => Qwen4Model::load_with_context(Path::new(&dir), ctx)?,
        None => Qwen4Model::load(Path::new(&dir))?,
    };
    // A streamed load drops to the per-token path, which is far slower than the chunked one.
    if let Some(error) = model.gpu_error() {
        return Err(format!("resident plan unavailable: {error}").into());
    }
    println!("resident gpu_bytes={}", model.gpu_bytes());
    if std::env::var_os("OXIDE_WEIGHT_COPIES").is_some() {
        print_weight_copies(&model);
    }
    let (weights, kv, scratch, cache) = model.memory_ledger();
    println!(
        "resident metal={} ledger_weights={} kv={} scratch={} host_cache={}",
        model.device().allocated_memory(),
        weights,
        kv,
        scratch,
        cache
    );
    if rest.iter().any(|arg| arg == "steps") {
        let profile = model.profile_batch_steps(&tokens)?;
        for (name, seconds, count) in profile {
            println!("step {name:28} count={count:4} ms={:.2}", seconds * 1e3);
        }
        return Ok(());
    }
    let started = Instant::now();
    let logits = model.prefill(&tokens)?;
    // A NaN path is not a result.
    if !logits.iter().all(|value| value.is_finite()) {
        return Err("prefill produced non-finite logits".into());
    }
    let prefill_s = started.elapsed().as_secs_f64();
    if let Some(t) = model.last_timing() {
        println!(
            "prefill timing encode={:.3}ms wait={:.3}ms gpu={:.3}ms",
            t.encode_s * 1e3,
            t.wait_s * 1e3,
            t.device_s * 1e3
        );
    }
    // Decode starts from the prefill logits and chains the argmax token.
    let mut token = argmax(&logits);
    let started = Instant::now();
    for _ in 0..decode_len {
        let logits = model.forward(token)?;
        token = argmax(&logits);
    }
    let decode_s = started.elapsed().as_secs_f64();
    println!(
        "pp len={prompt_len} seconds={prefill_s:.3} tps={:.1} ms_per_token={:.3}",
        prompt_len as f64 / prefill_s,
        prefill_s * 1e3 / prompt_len as f64
    );
    println!(
        "decode tokens={decode_len} seconds={decode_s:.3} tps={:.1} last_token={token}",
        decode_len as f64 / decode_s
    );
    if let Some((encode, wait, gpu)) = model.timing() {
        println!(
            "token encode={:.3}ms wait={:.3}ms gpu={:.3}ms",
            encode * 1e3,
            wait * 1e3,
            gpu * 1e3
        );
    }
    if let Some(spec) = rest.iter().find_map(|arg| arg.strip_prefix("groups=")) {
        for group in spec.split(';') {
            let (label, list) = group.split_once('=').ok_or("group needs label=list")?;
            let leaked: &'static str = Box::leak(list.to_string().into_boxed_str());
            model.set_filter(Some(leaked));
            model.reset();
            let started = Instant::now();
            let logits = model.prefill(&tokens)?;
            if !logits.iter().all(|value| value.is_finite()) {
                return Err("filtered prefill produced non-finite logits".into());
            }
            let gpu = model.last_timing().map_or(0.0, |t| t.device_s);
            println!(
                "group {label:20} wall={:.2}ms gpu={:.2}ms",
                started.elapsed().as_secs_f64() * 1e3,
                gpu * 1e3
            );
            model.set_filter(None);
        }
    } else if let Some(list) = rest.iter().find_map(|arg| arg.strip_prefix("filter=")) {
        let leaked: &'static str = Box::leak(list.to_string().into_boxed_str());
        model.set_filter(Some(leaked));
        let started = Instant::now();
        model.reset();
        let logits = model.prefill(&tokens)?;
        if !logits.iter().all(|value| value.is_finite()) {
            return Err("filtered prefill produced non-finite logits".into());
        }
        let gpu = model.last_timing().map_or(0.0, |t| t.device_s);
        println!(
            "filter {list} wall={:.2}ms gpu={:.2}ms",
            started.elapsed().as_secs_f64() * 1e3,
            gpu * 1e3
        );
        model.set_filter(None);
    } else if profile {
        profile_chunk(&mut model, &tokens, &only)?;
    } else if pass_only {
        pass_bench(&mut model, &tokens)?;
    }
    Ok(())
}

// Times one prefill pass whole and then once per kernel family.
fn profile_chunk(
    model: &mut Qwen4Model,
    tokens: &[u32],
    only: &[String],
) -> Result<(), Box<dyn std::error::Error>> {
    let pass = |model: &mut Qwen4Model| -> Result<f64, Box<dyn std::error::Error>> {
        model.reset();
        let started = Instant::now();
        let logits = model.prefill(tokens)?;
        // A NaN path is not a speedup; refuse to time it.
        if !logits.iter().all(|value| value.is_finite()) {
            return Err("prefill produced non-finite logits".into());
        }
        Ok(started.elapsed().as_secs_f64())
    };
    let names = model.batch_names();
    let mut counts: Vec<(&'static str, usize)> = names.clone();
    for (name, count) in &counts {
        println!("available {name} {count}");
    }
    // A filtered profile keeps only the named kernels, which is what long context needs.
    if !only.is_empty() {
        counts.retain(|(name, _)| only.iter().any(|want| want == name));
    }
    let reps = if only.is_empty() { 3 } else { 1 };
    counts.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
    for (name, count) in &counts {
        println!("plan {name} {count}");
    }
    // A warm pass first, the timed ones after.
    let _ = pass(model)?;
    let mut all = Vec::new();
    for _ in 0..reps {
        all.push(pass(model)?);
    }
    let mean = all.iter().sum::<f64>() / all.len() as f64;
    println!("profile all {:.2}ms per pass", mean * 1e3);
    println!("profile all {} rows", tokens.len());
    let use_skip = std::env::args().any(|arg| arg == "skip");
    if use_skip {
        for (name, _) in &counts {
            model.set_skip(Some(name));
            let seconds = pass(model)?;
            model.set_skip(None);
            let net = (mean - seconds).max(0.0);
            println!("skip {name} {:.2}ms", net * 1e3);
        }
    } else {
        for (name, _) in &counts {
            model.set_filter(Some(name));
            let seconds = pass(model)?;
            model.set_filter(None);
            let gpu = model.last_timing().map_or(0.0, |t| t.device_s);
            println!(
                "profile {name} {:.2}ms gpu={:.2}ms",
                seconds * 1e3,
                gpu * 1e3
            );
        }
    }
    Ok(())
}

// Three warm prefills, reported as the mean pass and its rate.
fn pass_bench(model: &mut Qwen4Model, tokens: &[u32]) -> Result<(), Box<dyn std::error::Error>> {
    let pass = |model: &mut Qwen4Model| -> Result<f64, Box<dyn std::error::Error>> {
        model.reset();
        let started = Instant::now();
        let logits = model.prefill(tokens)?;
        // A NaN path is not a speedup; refuse to time it.
        if !logits.iter().all(|value| value.is_finite()) {
            return Err("prefill produced non-finite logits".into());
        }
        Ok(started.elapsed().as_secs_f64())
    };
    let _ = pass(model)?;
    let mut all = Vec::new();
    for _ in 0..3 {
        all.push(pass(model)?);
    }
    let mean = all.iter().sum::<f64>() / all.len() as f64;
    println!(
        "pass rows={} mean={:.2}ms tps={:.1}",
        tokens.len(),
        mean * 1e3,
        tokens.len() as f64 / mean
    );
    if let Some(t) = model.last_timing() {
        println!(
            "pass timing encode={:.3}ms wait={:.3}ms gpu={:.3}ms",
            t.encode_s * 1e3,
            t.wait_s * 1e3,
            t.device_s * 1e3
        );
    }
    Ok(())
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(index, _)| index as u32)
}
