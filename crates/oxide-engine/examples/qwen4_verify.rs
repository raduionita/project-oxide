//! Measures block verify on the resident model: draft, verify, roll back, commit.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use oxide_engine::qwen4::Qwen4Model;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .ok_or("usage: qwen4_verify <checkpoint> [prompt] [tokens] [depth] [check]")?;
    let prompt_len = args.next().map_or(Ok(128usize), |v| v.parse())?;
    let gen_len = args.next().map_or(Ok(256usize), |v| v.parse())?;
    let depth = args.next().map_or(Ok(30usize), |v| v.parse())?;
    // Flags can come in any order after the numbers.
    let flags: Vec<String> = args.collect();
    let context = flags
        .iter()
        .find_map(|arg| arg.strip_prefix("ctx="))
        .map(str::parse::<usize>)
        .transpose()?;
    let check = flags.iter().any(|f| f == "check");
    let profile = flags.iter().any(|f| f == "profile");
    let pattern = [220u32, 15, 42, 7, 1234, 99, 8, 77];
    let tokens: Vec<u32> = pattern.iter().copied().cycle().take(prompt_len).collect();
    let mut model = match context {
        Some(ctx) => Qwen4Model::load_with_context(Path::new(&dir), ctx)?,
        None => Qwen4Model::load(Path::new(&dir))?,
    };
    let logits = model.prefill(&tokens)?;
    // The draft table maps the last two tokens onto whatever followed them.
    let mut table: HashMap<(u32, u32), u32> = HashMap::new();
    for pair in tokens.windows(3) {
        table.insert((pair[0], pair[1]), pair[2]);
    }
    let mut history = tokens.clone();
    let mut pending = argmax(&logits);
    let mut produced: Vec<u32> = Vec::new();
    let mut cycles = 0usize;
    let mut snap_s = 0.0f64;
    let mut verify_s = 0.0f64;
    let mut rollback_s = 0.0f64;
    let mut accepted = 0usize;
    let mut drafted = 0usize;
    let mut full = 0usize;
    let mut restored = 0usize;
    let started = Instant::now();
    while produced.len() < gen_len {
        // Drafts are padded to a fixed length so the verify plan never changes shape.
        let mut drafts = Vec::with_capacity(depth + 1);
        // The window ends at the pending token, which is the one under test.
        let mut a = *history.last().unwrap_or(&0);
        let mut b = pending;
        for _ in 0..=depth {
            let next = table.get(&(a, b)).copied().unwrap_or(0);
            drafts.push(next);
            a = b;
            b = next;
        }
        if model.position() + drafts.len() + 1 >= model.context() {
            break;
        }
        let mut block = Vec::with_capacity(drafts.len() + 1);
        block.push(pending);
        block.extend_from_slice(&drafts);
        let at = Instant::now();
        let mark = model.snapshot_recurrent()?;
        snap_s += at.elapsed().as_secs_f64();
        let at = Instant::now();
        let rows = model.forward_verify(&block)?;
        verify_s += at.elapsed().as_secs_f64();
        // Row i must predict block i + 1; the first miss ends the accepted run.
        let vocab = rows.len() / block.len();
        let mut k = 0usize;
        while k < drafts.len() {
            let prediction = argmax(&rows[k * vocab..(k + 1) * vocab]);
            if prediction != drafts[k] {
                break;
            }
            k += 1;
        }
        let next = argmax(&rows[k * vocab..(k + 1) * vocab]);
        let committed = &block[..=k];
        if k < drafts.len() {
            // Rejected tail: put the state back and replay just the accepted rows.
            let at = Instant::now();
            model.restore_recurrent(mark)?;
            model.prefill(committed)?;
            rollback_s += at.elapsed().as_secs_f64();
            restored += 1;
        } else {
            full += 1;
        }
        drafted += drafts.len();
        accepted += k;
        produced.extend_from_slice(committed);
        // Only the windows the new tokens just closed need indexing.
        let joined = history.len() + committed.len();
        for at in history.len().saturating_sub(2)..joined {
            if at < 2 {
                continue;
            }
            let first = token_at(&history, committed, at - 2);
            let second = token_at(&history, committed, at - 1);
            let third = token_at(&history, committed, at);
            table.insert((first, second), third);
        }
        history.extend_from_slice(committed);
        pending = next;
        cycles += 1;
    }
    let seconds = started.elapsed().as_secs_f64();
    println!(
        "verify tokens={} cycles={} seconds={:.3} tps={:.1}",
        produced.len(),
        cycles,
        seconds,
        produced.len() as f64 / seconds
    );
    println!(
        "acceptance per_cycle={:.2} full={} rollbacks={} draft_hit={:.2}",
        accepted as f64 / cycles as f64,
        full,
        restored,
        accepted as f64 / drafted.max(1) as f64
    );
    println!(
        "phases snapshot={:.1}ms verify={:.1}ms rollback={:.1}ms per_cycle",
        snap_s * 1e3 / cycles as f64,
        verify_s * 1e3 / cycles as f64,
        rollback_s * 1e3 / cycles as f64
    );
    println!("plans_rebuilt={}", model.rebuild_count());
    println!("last_token={}", produced.last().copied().unwrap_or(0));
    if check {
        // Sequential greedy must produce the same stream, token for token.
        model.reset();
        let logits = model.prefill(&tokens)?;
        let mut token = argmax(&logits);
        let mut plain = Vec::with_capacity(produced.len());
        for _ in 0..produced.len() {
            plain.push(token);
            let logits = model.forward(token)?;
            token = argmax(&logits);
        }
        println!(
            "check match={} first_diff={:?}",
            plain == produced,
            plain.iter().zip(&produced).position(|(a, b)| a != b)
        );
    }
    if profile {
        // Same block length as the loop, so the profile matches the real pass.
        let pattern = [220u32, 15, 42, 7, 1234, 99, 8, 77];
        let block: Vec<u32> = (0..=depth).map(|i| pattern[i % pattern.len()]).collect();
        let passes = 3usize;
        let names = [
            "gemm_q4_simd",
            "gemm_q4_row8",
            "gemm_q4_reduce",
            "moe_gather_q4",
            "moe_gather_q4_16",
            "moe_act_slots",
            "moe_reduce",
            "moe_count",
            "moe_prefix",
            "moe_scatter",
            "zero_u32",
            "router_rows",
            "router_topk",
            "shared_logit_rows",
            "swiglu_rows",
            "head_rows",
            "hyper_mix",
            "hyper_post",
            "rmsnorm_rows",
            "gated_norm_rows",
            "q4_attn_qkv_rows",
            "q4_attn_decode_rows",
            "q4_gdn_scan",
            "q4_gdn_conv_scan",
            "q4_gdn_conv_advance",
            "q4_ple_gate",
            "q4_ple_conv",
        ];
        let mut counts = model.verify_names();
        counts.sort_by_key(|c| std::cmp::Reverse(c.1));
        for (name, count) in &counts {
            println!("plan {name:22} {count}");
        }
        model.set_filter(None);
        let at = Instant::now();
        for _ in 0..passes {
            model.forward_verify(&block)?;
        }
        println!(
            "profile all {:.1}ms per pass",
            at.elapsed().as_secs_f64() * 1e3 / passes as f64
        );
        for name in names {
            model.set_filter(Some(name));
            let at = Instant::now();
            for _ in 0..passes {
                model.forward_verify(&block)?;
            }
            println!(
                "profile {name:22} {:.2}ms per pass",
                at.elapsed().as_secs_f64() * 1e3 / passes as f64
            );
        }
        model.set_filter(None);
    }
    Ok(())
}

fn token_at(history: &[u32], tail: &[u32], at: usize) -> u32 {
    if at < history.len() {
        history[at]
    } else {
        tail[at - history.len()]
    }
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(index, _)| index as u32)
}
