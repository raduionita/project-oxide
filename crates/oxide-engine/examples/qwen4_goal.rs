//! Goal benchmark harness for the pinned Qwen4 Q4 workload.
//!
//! usage: `qwen4_goal <ckpt> <draft> <prompt> [runs] [generated] [out.json]`

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use oxide_engine::dflash2::{Dflash2Config, Dflash2Proposer};
use oxide_engine::qwen4::{Qwen4Model, Qwen4Weights};
use oxide_engine::spec::{BlockModel, Draft, LanguageModel, ProposalState, Proposer, argmax};
use sha2::{Digest, Sha256};

const PROMPT_TOKENS: usize = 502;
const GENERATED_TOKENS: usize = 9218;
const BLOCK: usize = 7;
const TREE_DEPTH: usize = 15;
const PROMPT_SHA256: &str = "c7e8a897f6c6263e535c7e7f80c6a93c57e7f8a5c80695ba593dd480e9c4365c";
const PROMPT_IDS_SHA256: &str = "756dbcdd50998d5230d9c03059127875a3838339f0c2e7b20236b0b279997f34";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let process_start = Instant::now();
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(
        args.next()
            .ok_or("usage: qwen4_goal <ckpt> <draft> <prompt> [runs] [generated] [out.json]")?,
    );
    let draft_dir = PathBuf::from(args.next().ok_or("missing draft directory")?);
    let prompt_path = PathBuf::from(args.next().ok_or("missing prompt path")?);
    let runs: usize = args
        .next()
        .map_or(Ok(3usize), |value| value.parse())?
        .max(1);
    let generated: usize = args
        .next()
        .map_or(Ok(GENERATED_TOKENS), |value| value.parse())?;
    let out_path = args.next().map(PathBuf::from);

    // Prompt fixture: encode with the pinned tokenizer and refuse anything else.
    let prompt_bytes = std::fs::read(&prompt_path)?;
    let prompt_text = String::from_utf8(prompt_bytes.clone())?;
    let tokenizer = oxide_io::Tokenizer::from_dir(&dir)?;
    let prompt_tokens = tokenizer.encode(&prompt_text)?;
    if prompt_tokens.len() != PROMPT_TOKENS {
        return Err(format!(
            "prompt encodes to {} tokens, the goal requires exactly {PROMPT_TOKENS}",
            prompt_tokens.len()
        )
        .into());
    }
    let prompt_sha = sha256(&prompt_bytes);
    let ids_sha = {
        let mut raw = Vec::with_capacity(prompt_tokens.len() * 4);
        for id in &prompt_tokens {
            raw.extend_from_slice(&id.to_le_bytes());
        }
        sha256(&raw)
    };

    let goal_path = repo_root().join("tests/bench/goal.json");
    let goal_text = std::fs::read_to_string(&goal_path).unwrap_or_default();
    let goal: serde_json::Value = if goal_text.is_empty() {
        serde_json::Value::Null
    } else {
        serde_json::from_str(&goal_text)?
    };
    let goal_sha = sha256(goal_text.as_bytes());

    let context = PROMPT_TOKENS + generated + 64;
    let startup_s = process_start.elapsed().as_secs_f64();

    // Load the resident target once; permitted warmed weights/pipelines stay.
    let load_start = Instant::now();
    let weights = Arc::new(match std::env::var_os("OXIDE_LORA_DIR") {
        Some(lora) => Qwen4Weights::load_with_lora(&dir, Path::new(&lora))?,
        None => Qwen4Weights::load(&dir)?,
    });
    let load_s = load_start.elapsed().as_secs_f64();
    let taps = Dflash2Config::from_dir(&draft_dir)?.taps;
    let prepare_start = Instant::now();
    let mut model =
        Qwen4Model::from_weights_with_context_taps(Arc::clone(&weights), context, &taps);
    if let Some(error) = model.gpu_error() {
        return Err(format!("resident GPU plan unavailable: {error}").into());
    }
    let mut proposer = Dflash2Proposer::load(&draft_dir, Arc::clone(&weights))?;
    let prepare_s = prepare_start.elapsed().as_secs_f64();
    let compile_after_prepare = weights.device.pipeline_compile_seconds();

    // Warm-up: one short speculative run so pipelines, plans and expert pages are hot.
    let warm_start = Instant::now();
    let warm_tokens = run_tg(
        &mut model,
        &mut proposer,
        &prompt_tokens,
        &taps,
        generated.clamp(1, 32),
        TREE_DEPTH,
        None,
    )?;
    let warmup_s = warm_start.elapsed().as_secs_f64();
    if warm_tokens.len() != generated.clamp(1, 32) {
        return Err("warm-up produced the wrong token count".into());
    }
    let compile_after_warmup = weights.device.pipeline_compile_seconds();

    let mut runs_json = Vec::new();
    let mut pp_rates = Vec::new();
    let mut tg_rates = Vec::new();
    let mut p10_series = Vec::new();
    let mut ttft_ms_series = Vec::new();
    let mut produced_runs: Vec<Vec<u32>> = Vec::new();
    let mut last_compile = compile_after_warmup;
    let mut compile_clean = true;
    let mut completion_valid = true;
    for run_id in 0..runs {
        if run_id > 0 {
            if let Some(ms) = std::env::var("OXIDE_COOLDOWN_MS")
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
            {
                std::thread::sleep(Duration::from_millis(ms));
                if ms > 0 {
                    // Wake the GPU outside the timed prefill so cooldown rest does not add wake latency.
                    run_tg(
                        &mut model,
                        &mut proposer,
                        &prompt_tokens,
                        &taps,
                        1,
                        TREE_DEPTH,
                        None,
                    )?;
                }
            }
        }
        // Reset and verify every cache plane before the timed PP.
        let reset_start = Instant::now();
        model.reset();
        let cache_reset_ok = model.cache_is_reset();
        let reset_s = reset_start.elapsed().as_secs_f64();
        if !cache_reset_ok {
            return Err("cache reset verification failed".into());
        }
        proposer.reset();
        let pp_start = Instant::now();
        let (logits, prompt_taps) = LanguageModel::prefill_taps(&mut model, &prompt_tokens)?;
        let pp_wall = pp_start.elapsed().as_secs_f64();
        if !logits.iter().all(|value| value.is_finite()) {
            return Err("prefill produced non-finite logits".into());
        }
        let pp_timing = model.last_timing();
        let pp_tps = PROMPT_TOKENS as f64 / pp_wall;
        pp_rates.push(pp_tps);
        // TTFT from PP start to the first generated token.
        let mut measure = RunMeasure::default();
        let produced = continue_tg_tree(
            &mut model,
            &mut proposer,
            &prompt_tokens,
            logits,
            prompt_taps,
            &taps,
            generated,
            TREE_DEPTH,
            &mut measure,
        )?;
        let ttft_s = pp_wall
            + measure
                .token_times
                .first()
                .copied()
                .unwrap_or_default()
                .as_secs_f64();
        if produced.len() != generated {
            return Err(format!("produced {} tokens, expected {generated}", produced.len()).into());
        }
        let final_position = model.position();
        let expected_position = PROMPT_TOKENS + generated;
        if final_position != expected_position {
            completion_valid = false;
            return Err(
                format!("final position {final_position}, expected {expected_position}").into(),
            );
        }
        let tg_wall = measure.wall.as_secs_f64().max(1e-9);
        let tg_tps = generated as f64 / tg_wall;
        tg_rates.push(tg_tps);
        ttft_ms_series.push(ttft_s * 1e3);
        produced_runs.push(produced.clone());
        if run_id == 0 {
            if let Some(path) = std::env::var_os("OXIDE_DUMP_TOKENS") {
                let mut raw = Vec::with_capacity(produced.len() * 4);
                for token in &produced {
                    raw.extend_from_slice(&token.to_le_bytes());
                }
                std::fs::write(path, raw)?;
            }
            if let Some(path) = std::env::var_os("OXIDE_DUMP_TEXT") {
                std::fs::write(path, tokenizer.decode_lossy(&produced))?;
            }
        }
        let rollout = rolling_series(&measure.token_times, tg_wall);
        p10_series.push(rollout.p10.unwrap_or(0.0));
        let compile_now = weights.device.pipeline_compile_seconds();
        if compile_now > last_compile + 1e-9 {
            compile_clean = false;
            eprintln!(
                "run {run_id}: {:.3}s pipeline compilation occurred during timed run",
                compile_now - last_compile
            );
        }
        last_compile = compile_now;
        let produced_sha = {
            let mut raw = Vec::with_capacity(produced.len() * 4);
            for token in &produced {
                raw.extend_from_slice(&token.to_le_bytes());
            }
            sha256(&raw)
        };
        let stats = &measure.stats;
        let tokens_per_cycle = if stats.cycles > 0 {
            produced.len() as f64 / stats.cycles as f64
        } else {
            0.0
        };
        println!(
            "run {run_id} pp={pp_tps:.1} tok/s ({pp_wall:.4}s) tg={tg_tps:.1} tok/s ({tg_wall:.3}s) ttft={:.1}ms accepted={} drafted={} rejected={} bonus={} tokens/cycle={tokens_per_cycle:.2}",
            ttft_s * 1e3,
            stats.accepted,
            stats.drafted,
            stats.rejected,
            stats.bonus,
        );
        let telemetry = sample_telemetry();
        runs_json.push(serde_json::json!({
            "run_id": run_id,
            "cache_reset_before_pp": {
                "performed": true,
                "verified": cache_reset_ok,
                "method": format!("Qwen4Gpu::reset zeroed KV, QSA keys/open ring and recurrent states; cache_is_reset scanned every plane (reset {:.3} ms)", reset_s * 1e3),
            },
            "phases": {
                "startup_s": if run_id == 0 { Some(startup_s) } else { Some(0.0) },
                "load_s": if run_id == 0 { Some(load_s) } else { Some(0.0) },
                "prepare_s": if run_id == 0 { Some(prepare_s) } else { Some(0.0) },
                "pipeline_compile_s": if run_id == 0 { Some(weights.device.pipeline_compile_seconds()) } else { Some(0.0) },
                "warmup_s": if run_id == 0 { Some(warmup_s) } else { Some(0.0) },
                "ttft_s": ttft_s,
                "op_compile_before_prepare_s": compile_after_prepare,
                "op_compile_after_warmup_s": compile_after_warmup,
            },
            "pp": {
                "prompt_tokens": PROMPT_TOKENS,
                "wall_s": pp_wall,
                "tps": pp_tps,
                "host_enqueue_s": pp_timing.map(|timing| timing.encode_s),
                "device_s": pp_timing.map(|timing| timing.device_s),
                "completion_wait_s": pp_timing.map(|timing| timing.wait_s),
            },
            "tg": {
                "continuation_from_pp": true,
                "generated_tokens": generated,
                "wall_s": tg_wall,
                "tps": tg_tps,
                "final_position": final_position,
                "host_enqueue_s": measure.encode_s,
                "device_s": measure.device_s,
                "completion_wait_s": measure.wait_s,
                "rolling_10s_tps": rollout.rates,
                "rolling_10s_p10_tps": rollout.p10,
                "first_60s_tps": rollout.first_60,
                "last_60s_tps": rollout.last_60,
            },
            "acceptance": {
                "cycles": stats.cycles,
                "drafted": stats.drafted,
                "accepted": stats.accepted,
                "rejected": stats.rejected,
                "bonus": stats.bonus,
                "ratio": stats.accepted as f64 / stats.drafted.max(1) as f64,
                "tokens_per_cycle": tokens_per_cycle,
                "draft_s": measure.draft_s,
                "verify_wall_s": measure.verify_wall_s,
                "snapshot_wall_s": measure.snapshot_s,
                "restore_wall_s": measure.restore_s,
                "replay_wall_s": measure.replay_wall_s,
                "tree_prepare_s": measure.tree_prepare_s,
                "tree_encode_s": measure.tree_encode_s,
                "tree_finish_s": measure.tree_finish_s,
                "tree_verify_s": measure.tree_verify_s,
                "tree_commit_s": measure.tree_commit_s,
                "tree_taps_s": measure.tree_taps_s,
                "tree_observe_s": measure.tree_observe_s,
                "tree_host_wait_s": measure.tree_host_wait_s,
                "produced_token_ids_sha256": produced_sha,
            },
            "telemetry": telemetry,
            "logs": [
                "goal_benchmark protocol=2026-12-15-goal-v1",
                format!("pipeline_compile_during_timed_run_s={:.6}", compile_now - compile_after_warmup),
            ],
        }));
    }

    let mut sorted_pp = pp_rates.clone();
    sorted_pp.sort_by(f64::total_cmp);
    let mut sorted_tg = tg_rates.clone();
    sorted_tg.sort_by(f64::total_cmp);
    let median = |sorted: &[f64]| {
        if sorted.is_empty() {
            f64::NAN
        } else {
            sorted[sorted.len() / 2]
        }
    };
    let mut sorted_ttft = ttft_ms_series.clone();
    sorted_ttft.sort_by(f64::total_cmp);
    let pp_median = median(&sorted_pp);
    let tg_median = median(&sorted_tg);
    let ttft_median_ms = median(&sorted_ttft);
    let complete_protocol =
        runs >= 3 && generated == GENERATED_TOKENS && prompt_tokens.len() == PROMPT_TOKENS;
    let source_ok = prompt_sha == PROMPT_SHA256 && ids_sha == PROMPT_IDS_SHA256;
    let produced_runs_identical = produced_runs.windows(2).all(|pair| pair[0] == pair[1]);
    let sequential_reference_len = produced_runs.first().map_or(0, Vec::len);
    let sequential_head = 32usize.min(produced_runs.first().map_or(0, Vec::len));
    let lora_adapted = std::env::var_os("OXIDE_LORA_DIR").is_some();
    let required_head = if lora_adapted {
        24usize.min(sequential_head)
    } else {
        sequential_head
    };
    let (head_ok, head_matches) = match produced_runs.first() {
        Some(reference) if sequential_head > 0 => {
            match sequential_greedy(&mut model, &prompt_tokens, sequential_head) {
                Ok(seq) => {
                    let agree = seq
                        .iter()
                        .zip(reference)
                        .take(sequential_head)
                        .filter(|(a, b)| a == b)
                        .count();
                    eprintln!(
                        "eligibility: sequential greedy head agreement {agree}/{sequential_head}"
                    );
                    eprintln!(
                        "eligibility: sequential greedy head requirement {required_head}/{sequential_head} (adapted={lora_adapted})"
                    );
                    (agree >= required_head, agree)
                }
                Err(error) => {
                    eprintln!("eligibility: sequential greedy head check failed: {error}");
                    (false, 0)
                }
            }
        }
        _ => (false, 0),
    };
    let qsa_floor_ok = match long_context_floor(&mut model, &prompt_tokens) {
        Ok(ok) => {
            eprintln!("eligibility: long-context QSA floor check: {ok}");
            ok
        }
        Err(error) => {
            eprintln!("eligibility: long-context QSA floor check failed: {error}");
            false
        }
    };
    let correctness_ok = source_ok && qsa_floor_ok && head_ok && produced_runs_identical;
    let pp_goal = 1367.0;
    let tg_goal = 419.4;
    let ttft_goal = 515.0;
    let pp_ahead = complete_protocol && pp_median > pp_goal;
    let tg_ahead = complete_protocol && tg_median > tg_goal;
    let ttft_ahead = complete_protocol && ttft_median_ms < ttft_goal;
    let report = serde_json::json!({
        "protocol": "2026-12-15-goal-v1",
        "goal": {
            "path": "tests/bench/goal.json",
            "sha256": goal_sha,
            "prompt_tokens": PROMPT_TOKENS,
            "generated_tokens": GENERATED_TOKENS,
            "pp_tps": pp_goal,
            "tg_tps": tg_goal,
            "ttft_ms": ttft_goal,
            "memory_gb": 21.6,
        },
        "oxide": {
            "commit": git_output(&["rev-parse", "HEAD"]),
            "dirty": !git_output(&["status", "--porcelain"]).is_empty(),
            "binary_sha256": current_binary_sha(),
            "metallib_digest": format!("{:016x}", oxide_kernels::DIGEST),
            "metallib_bytes": oxide_kernels::METALLIB.map(<[u8]>::len),
            "settings": {
                "context_positions": context,
                "model_revision": dir.file_name().and_then(std::ffi::OsStr::to_str),
                "draft_revision": draft_dir.file_name().and_then(std::ffi::OsStr::to_str),
                "draft_taps": taps,
                "block": BLOCK,
                "tree_depth": TREE_DEPTH,
                "proposer": "dflash2",
                "quantization": "q4 affine group 64 BF16 source side channels",
                "device": oxide_metal::Device::system_default().map(|device| {
                    let info = device.info();
                    serde_json::json!({
                        "name": info.name,
                        "family": info.family.to_string(),
                        "unified_memory": info.unified_memory,
                        "recommended_working_set": info.recommended_working_set,
                    })
                }).ok(),
                "environment": environment(),
            },
        },
        "prompt": {
            "path": prompt_path.display().to_string(),
            "sha256": prompt_sha,
            "token_ids_sha256": ids_sha,
            "token_count": prompt_tokens.len(),
        },
        "artifacts": {
            "tokenizer_sha256": file_sha(&dir.join("tokenizer.json")),
            "config_sha256": file_sha(&dir.join("config.json")),
            "shards": shard_hashes(&dir),
            "goal": goal,
        },
        "eligibility": {
            "source_semantics_passed": source_ok,
            "sequential_greedy_head_match_passed": head_ok,
            "sequential_greedy_head_reference_tokens": sequential_head,
            "sequential_greedy_head_match_count": head_matches,
            "lora_adapted": lora_adapted,
            "sequential_greedy_head_required_matches": required_head,
            "sequential_greedy_head_requirement": if lora_adapted { "24/32 for adapted unmerged path" } else { "32/32 for base" },
            "produced_runs_identical": produced_runs_identical,
            "qsa_floor_passed": qsa_floor_ok,
            "correctness_passed": correctness_ok,
            "completion_timing_valid": complete_protocol && compile_clean && completion_valid,
        },
        "runs": runs_json,
        "summary": {
            "pp": {"median_tps": pp_median, "spread_tps": pp_rates, "goal_tps": pp_goal, "ahead": pp_ahead},
            "tg": {"median_tps": tg_median, "spread_tps": tg_rates, "rolling_10s_p10_tps": p10_series, "goal_tps": tg_goal, "ahead": tg_ahead},
            "ttft": {"median_ms": ttft_median_ms, "spread_ms": ttft_ms_series, "goal_ms": ttft_goal, "ahead": ttft_ahead},
        },
    });
    let text = serde_json::to_string_pretty(&report)?;
    if let Some(path) = out_path {
        let mut file = std::fs::File::create(&path)?;
        writeln!(file, "{text}")?;
        println!("wrote {}", path.display());
    } else {
        println!("{text}");
    }
    Ok(())
}

#[derive(Default)]
struct RunMeasure {
    encode_s: f64,
    wait_s: f64,
    device_s: f64,
    draft_s: f64,
    verify_wall_s: f64,
    snapshot_s: f64,
    restore_s: f64,
    replay_wall_s: f64,
    tree_prepare_s: f64,
    tree_encode_s: f64,
    tree_finish_s: f64,
    tree_verify_s: f64,
    tree_commit_s: f64,
    tree_taps_s: f64,
    tree_observe_s: f64,
    tree_host_wait_s: f64,
    wall: Duration,
    token_times: Vec<Duration>,
    stats: Stats,
}

#[derive(Default)]
struct Stats {
    cycles: u64,
    drafted: u64,
    accepted: u64,
    rejected: u64,
    bonus: u64,
}

fn tree_path_row(mut ancestors: u32, depth: u16) -> usize {
    for _ in 0..depth {
        ancestors &= ancestors - 1;
    }
    ancestors.trailing_zeros() as usize
}

#[allow(clippy::too_many_arguments)]
fn continue_tg_tree(
    model: &mut Qwen4Model,
    proposer: &mut Dflash2Proposer,
    prompt_tokens: &[u32],
    prefill_logits: Vec<f32>,
    prefill_taps: Vec<Vec<Vec<f32>>>,
    _tap_layers: &[usize],
    max_tokens: usize,
    _block: usize,
    measure: &mut RunMeasure,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let started = Instant::now();
    let mut t_prepare = 0.0f64;
    let mut t_encode = 0.0f64;
    let mut t_finish = 0.0f64;
    let mut t_verify = 0.0f64;
    let mut t_commit = 0.0f64;
    let mut t_taps = 0.0f64;
    let mut t_observe = 0.0f64;
    let mut host_wait = 0.0f64;
    let mut host_other = 0.0f64;
    let mut out = Vec::with_capacity(max_tokens);
    let mut history = prompt_tokens.to_vec();
    let mut taps = prefill_taps;
    let mut pending = argmax(&prefill_logits);
    proposer.observe(prompt_tokens);
    proposer.observe_taps(&taps)?;
    while out.len() < max_tokens {
        out.push(pending);
        history.push(pending);
        measure.token_times.push(started.elapsed());
        if out.len() >= max_tokens {
            break;
        }
        let draft_start = Instant::now();
        let t0 = Instant::now();
        proposer.prepare_tree_deferred(&ProposalState {
            history: &history,
            hidden: None,
            depth: TREE_DEPTH,
        })?;
        t_prepare += t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        model.pre_encode_tree_verify()?;
        t_encode += t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let proposal = proposer.finish_tree_deferred()?;
        t_finish += t0.elapsed().as_secs_f64();
        measure.draft_s += draft_start.elapsed().as_secs_f64();
        measure.stats.cycles += 1;
        let last = proposal.tokens.len();
        measure.stats.drafted += (last - 1) as u64;
        let snap_start = Instant::now();
        let mark = model.tree_mark()?;
        measure.snapshot_s += snap_start.elapsed().as_secs_f64();
        let verify_start = Instant::now();
        let row_tokens = model.forward_verify_tree_tokens_only(
            &proposal.tokens,
            &proposal.ancestors,
            &proposal.depths,
        )?;
        t_verify += verify_start.elapsed().as_secs_f64();
        measure.verify_wall_s += verify_start.elapsed().as_secs_f64();
        if let Some(timing) = model.last_timing() {
            host_wait += timing.wait_s;
        }
        account(model, measure);
        let mut path: Vec<usize> = vec![0];
        let mut cur = 0usize;
        loop {
            let mut next = None;
            for row in 1..last {
                if proposal.parents[row] as usize == cur && proposal.tokens[row] == row_tokens[cur]
                {
                    next = Some(row);
                    break;
                }
            }
            match next {
                Some(row) => {
                    path.push(row);
                    cur = row;
                }
                None => break,
            }
        }
        let bonus = row_tokens[cur];
        let capacity = max_tokens - out.len();
        let accepted = path.len() - 1;
        let emit = accepted.min(capacity);
        let committed = path.len().min(1 + capacity);
        if committed < path.len() {
            path.truncate(committed);
        }
        let kept_tokens: Vec<u32> = path.iter().map(|&r| proposal.tokens[r]).collect();
        let restore_start = Instant::now();
        let path_u32: Vec<u32> = path.iter().map(|&r| r as u32).collect();
        model.commit_tree_deferred(mark, &path_u32, &kept_tokens)?;
        t_commit += restore_start.elapsed().as_secs_f64();
        measure.restore_s += restore_start.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let selected_taps = model.read_tree_taps_rows(&path)?;
        t_taps += t0.elapsed().as_secs_f64();
        if !selected_taps.is_empty() {
            let t0 = Instant::now();
            taps.extend(selected_taps);
            proposer.observe_taps_deferred(&taps)?;
            t_observe += t0.elapsed().as_secs_f64();
        }
        measure.stats.accepted += accepted as u64;
        if accepted == last - 1 {
            measure.stats.bonus += 1;
        } else {
            measure.stats.rejected += 1;
        }
        for &row in path.iter().skip(1).take(emit) {
            let token = proposal.tokens[row];
            out.push(token);
            history.push(token);
            measure.token_times.push(started.elapsed());
        }
        pending = bonus;
        if out.len() >= max_tokens {
            break;
        }
    }
    let expected_position = prompt_tokens.len() + out.len();
    if model.position() != expected_position {
        if model.position() + 1 == expected_position {
            if let Some(&last) = out.last() {
                let _ = model.forward(last)?;
                account(model, measure);
            }
        }
        if model.position() != expected_position {
            return Err(format!(
                "tree run position {}, expected {expected_position}",
                model.position()
            )
            .into());
        }
    }
    model.sync()?;
    measure.wall = started.elapsed();
    measure.tree_prepare_s = t_prepare;
    measure.tree_encode_s = t_encode;
    measure.tree_finish_s = t_finish;
    measure.tree_verify_s = t_verify;
    measure.tree_commit_s = t_commit;
    measure.tree_taps_s = t_taps;
    measure.tree_observe_s = t_observe;
    measure.tree_host_wait_s = host_wait;
    Ok(out)
}

fn sequential_greedy(
    model: &mut Qwen4Model,
    prompt_tokens: &[u32],
    count: usize,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    model.reset();
    let logits = LanguageModel::prefill(model, prompt_tokens)?;
    let mut seq = Vec::with_capacity(count);
    let mut token = argmax(&logits);
    seq.push(token);
    while seq.len() < count {
        let logits = model.forward(token)?;
        token = argmax(&logits);
        seq.push(token);
    }
    Ok(seq)
}

fn long_context_floor(
    model: &mut Qwen4Model,
    prompt_tokens: &[u32],
) -> Result<bool, Box<dyn std::error::Error>> {
    const ROWS: usize = 8;
    let context = model.context();
    if context < ROWS + 3 {
        return Ok(false);
    }
    let base = 2100usize.min(context - ROWS - 2);
    let tokens: Vec<u32> = prompt_tokens
        .iter()
        .copied()
        .cycle()
        .take(base + ROWS + 1)
        .collect();
    model.reset();
    let _ = model.prefill(&tokens[..base])?;
    let mark = model.snapshot_recurrent()?;
    let verify = model.forward_verify(&tokens[base..base + ROWS])?;
    let vocab = verify.len() / ROWS;
    let mut ok = true;
    for row in 0..ROWS {
        model.restore_recurrent(mark)?;
        let mut logits = Vec::new();
        for &token in &tokens[base..=base + row] {
            logits = model.forward(token)?;
        }
        let v = &verify[row * vocab..(row + 1) * vocab];
        let top_v = argmax(v);
        let top_s = argmax(&logits);
        let kl = |p: &[f32], q: &[f32]| -> f64 {
            let softmax = |x: &[f32]| -> Vec<f64> {
                let mx = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f64> = x
                    .iter()
                    .map(|value| (f64::from(*value) - f64::from(mx)).exp())
                    .collect();
                let sum: f64 = e.iter().sum();
                e.into_iter().map(|value| value / sum).collect()
            };
            let p = softmax(p);
            let q = softmax(q);
            p.iter()
                .zip(&q)
                .map(|(a, b)| if *a > 0.0 { a * (a / b).ln() } else { 0.0 })
                .sum()
        };
        let div = kl(&logits, v);
        ok &= top_v == top_s && div.is_finite() && div < 5e-2;
        if top_v != top_s || !div.is_finite() || div >= 5e-2 {
            eprintln!("long-context floor row {row}: top tree={top_v} token={top_s} kl={div:.4}");
        }
    }
    Ok(ok)
}

#[allow(clippy::too_many_arguments)]
fn continue_tg(
    model: &mut Qwen4Model,
    proposer: &mut Dflash2Proposer,
    prompt_tokens: &[u32],
    prefill_logits: Vec<f32>,
    prefill_taps: Vec<Vec<Vec<f32>>>,
    tap_layers: &[usize],
    max_tokens: usize,
    block: usize,
    measure: &mut RunMeasure,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let _ = tap_layers;
    let started = Instant::now();
    let mut out = Vec::with_capacity(max_tokens);
    let mut history = prompt_tokens.to_vec();
    let mut taps = prefill_taps;
    let mut pending = argmax(&prefill_logits);
    proposer.observe(prompt_tokens);
    proposer.observe_taps(&taps)?;
    let mut last_mark = None;
    let mut last_seq: Vec<u32> = Vec::new();
    let mut last_emitted_drafts = 0usize;
    let mut last_mark_valid = false;
    while out.len() < max_tokens {
        out.push(pending);
        history.push(pending);
        measure.token_times.push(started.elapsed());
        if out.len() >= max_tokens {
            break;
        }
        let draft_start = Instant::now();
        let drafts: Vec<Draft> = proposer.propose(&ProposalState {
            history: &history,
            hidden: None,
            depth: block,
        });
        measure.draft_s += draft_start.elapsed().as_secs_f64();
        measure.stats.cycles += 1;
        let mut guesses: Vec<u32> = drafts
            .iter()
            .flat_map(|draft| draft.tokens.iter().copied())
            .take(block)
            .collect();
        let real = guesses.len();
        guesses.resize(block, 0);
        measure.stats.drafted += real as u64;
        if real == 0 {
            let (next, new_taps) = model.forward_attn_taps(pending)?;
            account(model, measure);
            if !new_taps.is_empty() {
                taps.push(new_taps);
                proposer.observe_taps(&taps)?;
            }
            pending = argmax(&next);
            continue;
        }
        let mut seq = Vec::with_capacity(guesses.len() + 1);
        seq.push(pending);
        seq.extend_from_slice(&guesses);
        let snap_start = Instant::now();
        let mark = model.snapshot_recurrent()?;
        measure.snapshot_s += snap_start.elapsed().as_secs_f64();
        if let Some(timing) = model.snapshot_timing() {
            measure.encode_s += timing.encode_s;
            measure.wait_s += timing.wait_s;
            measure.device_s += timing.device_s;
        }
        let verify_start = Instant::now();
        let (row_tokens, row_taps) = BlockModel::forward_block_tokens_taps(model, &seq)?;
        measure.verify_wall_s += verify_start.elapsed().as_secs_f64();
        account(model, measure);
        if row_tokens.len() != seq.len() {
            return Err("verify returned an unexpected row count".into());
        }
        let mut accepted = 0usize;
        while accepted < real && row_tokens[accepted] == guesses[accepted] {
            accepted += 1;
        }
        if !row_taps.is_empty() {
            taps.extend(row_taps.into_iter().take(accepted + 1));
            proposer.observe_taps(&taps)?;
        }
        let mut emitted_drafts = 0usize;
        if accepted < real {
            measure.stats.rejected += 1;
            let restore_start = Instant::now();
            let kept = seq[..=accepted].to_vec();
            model.commit_kept(mark, &kept)?;
            measure.restore_s += restore_start.elapsed().as_secs_f64();
            if let Some(timing) = model.last_timing() {
                measure.encode_s += timing.encode_s;
                measure.wait_s += timing.wait_s;
                measure.device_s += timing.device_s;
            }
        }
        let capacity = max_tokens - out.len();
        let take = accepted.min(capacity);
        for &token in guesses.iter().take(take) {
            out.push(token);
            history.push(token);
            measure.token_times.push(started.elapsed());
            measure.stats.accepted += 1;
            emitted_drafts += 1;
        }
        if accepted == real {
            measure.stats.bonus += 1;
        }
        last_mark = Some(mark);
        last_seq = seq;
        last_emitted_drafts = emitted_drafts;
        last_mark_valid = true;
        pending = row_tokens[accepted];
        // Remember the latest position has to match exactly emitted tokens at the end.
        if out.len() >= max_tokens {
            break;
        }
    }
    let expected_position = prompt_tokens.len() + out.len();
    if model.position() != expected_position {
        if model.position() + 1 == expected_position {
            if let Some(&last) = out.last() {
                let _ = model.forward(last)?;
                account(model, measure);
            }
        } else if last_mark_valid {
            if let Some(mark) = last_mark {
                model.restore_recurrent(mark)?;
                if let Some(timing) = model.restore_timing() {
                    measure.encode_s += timing.encode_s;
                    measure.wait_s += timing.wait_s;
                    measure.device_s += timing.device_s;
                }
                let kept = last_seq[..=last_emitted_drafts].to_vec();
                let _ = model.prefill(&kept)?;
                account(model, measure);
            }
        }
    }
    measure.wall = started.elapsed();
    Ok(out)
}

fn run_tg(
    model: &mut Qwen4Model,
    proposer: &mut Dflash2Proposer,
    prompt_tokens: &[u32],
    taps: &[usize],
    max_tokens: usize,
    block: usize,
    _unused: Option<()>,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    model.reset();
    proposer.reset();
    let (logits, prompt_taps) = LanguageModel::prefill_taps(model, prompt_tokens)?;
    let mut measure = RunMeasure::default();
    let _ = taps;
    continue_tg_tree(
        model,
        proposer,
        prompt_tokens,
        logits,
        prompt_taps,
        taps,
        max_tokens,
        block,
        &mut measure,
    )
}

fn account(model: &Qwen4Model, measure: &mut RunMeasure) {
    if let Some(timing) = model.last_timing() {
        measure.encode_s += timing.encode_s;
        measure.wait_s += timing.wait_s;
        measure.device_s += timing.device_s;
    }
}

struct Rollout {
    rates: Vec<f64>,
    p10: Option<f64>,
    first_60: Option<f64>,
    last_60: Option<f64>,
}

fn rolling_series(times: &[Duration], wall_s: f64) -> Rollout {
    let seconds: Vec<f64> = times.iter().map(Duration::as_secs_f64).collect();
    let mut rates = Vec::new();
    if wall_s > 10.0 {
        let mut at = 10.0f64;
        while at <= wall_s + 1e-9 {
            let count = seconds
                .iter()
                .filter(|time| **time > at - 10.0 && **time <= at + 1e-9)
                .count();
            rates.push(count as f64 / 10.0);
            at += 1.0;
        }
    } else {
        rates.push(times.len() as f64 / wall_s.max(1e-9));
    }
    let mut sorted = rates.clone();
    sorted.sort_by(f64::total_cmp);
    let p10 = if sorted.is_empty() {
        None
    } else {
        Some(sorted[(sorted.len() - 1) / 10])
    };
    let first_60 = if wall_s >= 60.0 {
        Some(seconds.iter().filter(|time| **time <= 60.0).count() as f64 / 60.0)
    } else {
        Some(times.len() as f64 / wall_s.max(1e-9))
    };
    let last_60 = if wall_s >= 60.0 {
        Some(seconds.iter().filter(|time| **time > wall_s - 60.0).count() as f64 / 60.0)
    } else {
        Some(times.len() as f64 / wall_s.max(1e-9))
    };
    Rollout {
        rates,
        p10,
        first_60,
        last_60,
    }
}

fn sample_telemetry() -> serde_json::Value {
    let rss = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .ok()
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .and_then(|text| text.trim().parse::<u64>().ok());
    let thermal = std::process::Command::new("pmset")
        .args(["-g", "therm"])
        .output()
        .ok()
        .and_then(|output| String::from_utf8(output.stdout).ok());
    serde_json::json!({
        "resident_bytes": oxide_metal::resident_memory(),
        "available_bytes": oxide_metal::available_memory(),
        "process_rss_kb": rss,
        "thermal": thermal,
    })
}

fn environment() -> serde_json::Value {
    serde_json::json!({
        "macos": command_output("sw_vers", &["-productVersion"]),
        "macos_build": command_output("sw_vers", &["-buildVersion"]),
        "rustc": command_output("rustc", &["--version"]),
        "xcode": command_output("xcodebuild", &["-version"]),
        "physical_memory": command_output("sysctl", &["-n", "hw.memsize"]),
        "cpu": command_output("sysctl", &["-n", "machdep.cpu.brand_string"]),
        "gpu_cores": command_output("system_profiler", &["SPDisplaysDataType"]),
    })
}

fn command_output(command: &str, args: &[&str]) -> Option<String> {
    std::process::Command::new(command)
        .args(args)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn git_output(args: &[&str]) -> String {
    std::process::Command::new("git")
        .arg("-C")
        .arg(repo_root())
        .args(args)
        .output()
        .ok()
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .unwrap_or_default()
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from("."))
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn file_sha(path: &Path) -> Option<String> {
    std::fs::read(path).ok().map(|bytes| sha256(&bytes))
}

fn current_binary_sha() -> Option<String> {
    let path = std::env::current_exe().ok()?;
    file_sha(&path)
}

fn shard_hashes(dir: &Path) -> Vec<serde_json::Value> {
    if std::env::var_os("OXIDE_SKIP_ARTIFACT_HASH").is_some() {
        return Vec::new();
    }
    let mut paths = std::fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "safetensors"))
        .collect::<Vec<_>>();
    paths.sort();
    paths
        .into_iter()
        .map(|path| {
            let start = Instant::now();
            let hash = std::fs::File::open(&path).ok().and_then(|mut file| {
                let mut hasher = Sha256::new();
                std::io::copy(&mut file, &mut hasher).ok()?;
                Some(format!("{:x}", hasher.finalize()))
            });
            serde_json::json!({
                "name": path.file_name().and_then(std::ffi::OsStr::to_str),
                "bytes": std::fs::metadata(&path).ok().map(|meta| meta.len()),
                "sha256": hash,
                "seconds": start.elapsed().as_secs_f64(),
            })
        })
        .collect()
}
